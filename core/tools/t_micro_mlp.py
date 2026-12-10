#!/usr/bin/env python3
"""micro_mlp, written from its description only: x is 128 x 512 (fp16), eight 512 x 512 (fp16) weights, and one
timed call runs   h = x;  for w in ws: h = F.silu(h @ w)   = 16 small kernels launched from Python.

What does the time between the two CUDA events around that loop actually measure, and how does it react to
what happens on the CPU? Three quantities, each the median of --n calls:
  events   GPU idle when the first event is recorded: the GPU executes each kernel as the CPU launches it
  queued   a long kernel is queued first, so all 16 kernels are waiting when the GPU reaches the first event:
           pure GPU time of the 16 kernels
  launch   wall time of the Python loop alone (nothing waited for): pure CPU time to launch the 16 kernels
and `events` again under CPU disturbances: the other hyperthread of the core busy, a busy process on the very
same CPU, and a pause before every call (the CPU has gone idle, as it does while waiting for a window).

  CUDA_VISIBLE_DEVICES=<card> t_micro_mlp.py --cpu 16 [--n 2000] [--out FILE]
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", type=int, required=True, help="pin this process here")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--mode", choices=["char", "plain", "window"], default="char",
                    help="char: the characterisation below; plain: --n `events` calls back to back; window: the same calls "
                         "inside PAOD windows (the card needs an arbiter)")
    ap.add_argument("--want-ms", type=float, default=30.0)
    ap.add_argument("--timing", choices=["idle", "kb128", "kb256"], default="idle",
                    help="plain/window modes: idle = GPU idle at the start event (CPU-paced reading); kb128/kb256 = the KernelBench "
                         "steps with a fill of that many MiB queued in front and not waited for")
    ap.add_argument("--spin-ms", type=float, default=40.0, help="window mode: poll this long for a grant before sleeping (0: sleep at once)")
    ap.add_argument("--diag", action="store_true",
                    help="window mode: per window also record the share of the window this thread spent on the CPU, the speed of an "
                         "empty loop at its start and end, how long begin() and end() took, which CPU the thread ran on, and (from "
                         "/proc/schedstat) for how much of the window, and of the wait before it, other tasks ran on this CPU and on "
                         "its hyperthread sibling")
    ap.add_argument("--handshake", help="plain mode: write DIR/ready after the warm-up and wait for DIR/go")
    ap.add_argument("--out")
    a = ap.parse_args()
    os.sched_setaffinity(0, {a.cpu})
    sib = [int(x) for x in open(f"/sys/devices/system/cpu/cpu{a.cpu}/topology/thread_siblings_list").read().replace("-", ",").split(",")]
    sib = [c for c in sib if c != a.cpu]
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    x = torch.randn(128, 512, device=dev, dtype=torch.float16)
    ws = [(torch.randn(512, 512, device=dev) / 512 ** 0.5).to(torch.float16) for _ in range(8)]
    blocker = torch.empty((32, 1024, 1024), dtype=torch.int64, device=dev)       # 256 MiB, takes about a millisecond to fill
    Event = torch.cuda.Event

    def body():
        h = x
        for w in ws:
            h = F.silu(h @ w)
        return h

    def events():
        torch.cuda.synchronize(dev)
        s, e = Event(enable_timing=True), Event(enable_timing=True)
        s.record(); body(); e.record()
        torch.cuda.synchronize(dev)
        return s.elapsed_time(e)

    def kb(n_mib):
        def f():
            torch.cuda.synchronize(dev)
            s, e = Event(enable_timing=True), Event(enable_timing=True)
            dummy = torch.empty((n_mib // 8, 1024, 1024), dtype=torch.int64, device=dev)
            dummy.fill_(42)
            del dummy
            s.record(); body(); e.record()
            torch.cuda.synchronize(dev)
            return s.elapsed_time(e)
        return f

    def queued():
        torch.cuda.synchronize(dev)
        s, e = Event(enable_timing=True), Event(enable_timing=True)
        blocker.fill_(1)
        s.record(); body(); e.record()
        torch.cuda.synchronize(dev)
        return s.elapsed_time(e)

    def launch():
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        body()
        t1 = time.perf_counter()
        torch.cuda.synchronize(dev)
        return (t1 - t0) * 1e3

    def stats(fn, n, pause=0.0):
        v = []
        for _ in range(n):
            if pause:
                time.sleep(pause)
            v.append(fn())
        v.sort()
        return {"median": st.median(v), "p05": v[int(0.05 * len(v))], "p95": v[int(0.95 * len(v))], "max": v[-1], "n": len(v)}

    def summary(v):
        v = sorted(v)
        return {"median": st.median(v), "p05": v[int(0.05 * len(v))], "p95": v[int(0.95 * len(v))], "max": v[-1], "n": len(v)}

    if a.mode != "char":
        if a.timing != "idle":
            events = kb(int(a.timing[2:]))             # same loop, the other way of placing the start event
        with torch.no_grad():
            for _ in range(200):
                events()
            if a.mode == "plain":
                if a.handshake:
                    open(os.path.join(a.handshake, "ready"), "w").close()
                    while not os.path.exists(os.path.join(a.handshake, "go")):
                        time.sleep(0.005)
                out = dict(summary([events() for _ in range(a.n)]), mode="plain")
            else:
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                import paod
                rc = paod.attach("GPU-" + str(torch.cuda.get_device_properties(dev).uuid))
                if rc != 0:
                    print(json.dumps({"ok": False, "err": f"attach returned {rc}"}))
                    return 1
                paod.set_wait_spin_ms(a.spin_ms)
                recs, nwin, nclean, waits, freqs = [], 0, 0, [], []     # (position in window, ms)
                diag = []
                pc = time.perf_counter
                r2000 = range(2000)

                def tight():                           # empty loop: follows the core frequency only
                    t0 = pc()
                    for _ in r2000:
                        pass
                    return (pc() - t0) * 1e6

                tight_base = st.median(tight() for _ in range(1000)) if a.diag else None
                import ctypes
                getcpu = ctypes.CDLL(None).sched_getcpu
                watch = [a.cpu] + sib

                def ran_ns():                          # time tasks have run on this CPU and on its hyperthread sibling (ns)
                    out = dict.fromkeys(watch, 0)
                    with open("/proc/schedstat") as f:
                        for line in f:
                            if line.startswith("cpu"):
                                q = line.split()
                                c = int(q[0][3:])
                                if c in out:
                                    out[c] = int(q[7])
                    return out

                occ, last_end = [], None               # per window: who else ran on the core, in the window and while waiting
                t_stop = time.time() + 120
                while len(recs) < a.n and time.time() < t_stop:
                    w = paod.Window(a.want_ms, 2.0, timeout_s=30.0)
                    tb0 = pc()
                    if w.begin() != 0:
                        continue
                    got = []
                    if a.diag:
                        r0 = ran_ns()
                        tw0, c0, cpu0 = pc(), time.thread_time(), getcpu()
                        if last_end is not None:       # since the end of the previous window: the thread was waiting
                            dt = (tw0 - last_end[0]) * 1e9
                            mine = (c0 - last_end[1]) * 1e9
                            occ.append(("wait", (r0[a.cpu] - last_end[2][a.cpu] - mine) / dt,
                                        sum(r0[c] - last_end[2][c] for c in sib) / dt if sib else 0.0, dt / 1e6))
                        ts = tight()
                    while w.remaining_ms() > (1.5 if a.timing == "idle" else 3.0):
                        got.append(events())
                    if a.diag:
                        te = tight()
                        tw1, c1 = pc(), time.thread_time()
                        r1 = ran_ns()
                        dt = (tw1 - tw0) * 1e9
                        occ.append(("window", (r1[a.cpu] - r0[a.cpu] - (c1 - c0) * 1e9) / dt,
                                    sum(r1[c] - r0[c] for c in sib) / dt if sib else 0.0, dt / 1e6))
                        last_end = (tw1, c1, r1)
                    w.end()
                    if a.diag:
                        diag.append(((c1 - c0) / (tw1 - tw0), ts / tight_base, te / tight_base, (tw0 - tb0) * 1e3, (pc() - tw1) * 1e3, cpu0,
                                     (tw1 - tw0) * 1e3))
                    nwin += 1
                    waits.append((w.grant.grant_mono_ns - w.grant.request_mono_ns) / 1e6)
                    try:                               # frequency the core ran at during this window (APERF/MPERF)
                        freqs.append(int(open(f"/sys/devices/system/cpu/cpu{a.cpu}/cpufreq/scaling_cur_freq").read()) / 1000)
                    except OSError:
                        pass
                    if w.clean:
                        nclean += 1
                        recs += list(enumerate(got))
                allv = [v for _, v in recs]
                pos = {}
                for k, v in recs:
                    key = "1st" if k == 0 else "2nd" if k == 1 else "3rd" if k == 2 else "4th-10th" if k < 10 else "later"
                    pos.setdefault(key, []).append(v)
                out = dict(summary(allv), mode="window", windows=nwin, clean=nclean, spin_ms=a.spin_ms,
                           wait_ms_median=round(st.median(waits), 2) if waits else None,
                           core_mhz_median=round(st.median(freqs)) if freqs else None,
                           by_position={k: round(st.median(v), 4) for k, v in pos.items()},
                           without_first_three=round(st.median([v for k, v in recs if k >= 3]), 4))
                if diag:
                    md = lambda i: round(st.median(d[i] for d in diag), 3)
                    out["diag"] = {"cpu_share_in_window": md(0), "empty_loop_at_start_x": md(1), "empty_loop_at_end_x": md(2),
                                   "begin_ms": md(3), "end_ms": md(4), "ran_on_cpus": sorted(set(d[5] for d in diag))}
                    # time inside windows in which this thread was not on the CPU (taken off it by something else)
                    lost = [(1.0 - d[0]) * d[6] for d in diag]
                    out["diag"].update(cpu_share_min=round(min(d[0] for d in diag), 4),
                                       windows_off_cpu_over_half_ms=sum(1 for x in lost if x > 0.5),
                                       off_cpu_ms_largest=[round(x, 2) for x in sorted(lost)[-5:]],
                                       off_cpu_ms_total=round(sum(lost), 2), in_window_s=round(sum(d[6] for d in diag) / 1e3, 3))
                    for kind in ("window", "wait"):    # share of the time in which OTHER tasks ran on this CPU / on its sibling
                        o = [x for x in occ if x[0] == kind]
                        if o:
                            tot = sum(x[3] for x in o)
                            out["diag"][kind] = {"n": len(o), "ms_median": round(st.median(x[3] for x in o), 2),
                                                 "others_on_this_cpu": round(sum(x[1] * x[3] for x in o) / tot, 4),
                                                 "sibling_busy": round(sum(x[2] * x[3] for x in o) / tot, 4),
                                                 "sibling_busy_p90": round(sorted(x[2] for x in o)[int(0.9 * (len(o) - 1))], 4),
                                                 "sibling_busy_max": round(max(x[2] for x in o), 4)}
        out.update(ok=True, cpu=a.cpu, timing=a.timing)
        print(json.dumps(out))
        if a.out:
            json.dump(out, open(a.out, "w"))
        return 0

    with torch.no_grad():
        for _ in range(200):
            events(); queued(); launch()
        rows = []

        def add(name, fn, n=a.n, pause=0.0):
            r = stats(fn, n, pause)
            rows.append((name, r))
            print(f"  {name:58s} median {r['median']:.4f} ms   p05 {r['p05']:.4f}   p95 {r['p95']:.4f}   max {r['max']:.3f}   (n {r['n']})", flush=True)

        print(f"micro_mlp on {torch.cuda.get_device_name(0)}, process pinned to cpu {a.cpu} (other hyperthread: {sib})")
        add("events: GPU idle at the start", events)
        add("queued: all 16 kernels already waiting (GPU only)", queued)
        add("launch: the Python loop alone (CPU only)", launch)
        add("events again (repeatability)", events)
        if sib:
            p = subprocess.Popen(["taskset", "-c", str(sib[0]), sys.executable, "-I", "-c", "while True: pass"])
            time.sleep(0.5)
            add(f"events, busy loop on the other hyperthread (cpu {sib[0]})", events)
            add("launch, same disturbance", launch)
            p.kill(); p.wait()
        p = subprocess.Popen(["taskset", "-c", str(a.cpu), sys.executable, "-I", "-c", "while True: pass"])
        time.sleep(0.5)
        add(f"events, busy loop on the same cpu {a.cpu}", events, n=max(200, a.n // 5))
        add("queued, same disturbance (GPU only)", queued, n=max(200, a.n // 5))
        p.kill(); p.wait()
        time.sleep(0.5)
        add("events, 20 ms pause before every call", events, n=300, pause=0.02)
        add("events, 200 ms pause before every call", events, n=60, pause=0.2)
        add("queued, 20 ms pause before every call (GPU only)", queued, n=300, pause=0.02)
        add("events once more, undisturbed", events)
    if a.out:
        json.dump({"gpu": torch.cuda.get_device_name(0), "cpu": a.cpu, "rows": rows}, open(a.out, "w"))


if __name__ == "__main__":
    sys.exit(main())
