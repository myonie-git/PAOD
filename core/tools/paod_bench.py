#!/usr/bin/env python3
"""Time one KernelBench operator with a benchmark harness's trial steps, optionally inside PAOD windows.

A trial: synchronize, fill a 256 MiB tensor to evict
the L2 cache, record a CUDA event, run the operator, record a second event, synchronize; the trial's
time is the GPU time between the two events.

  paod_bench.py FILE.py --mode plain    trials back to back (alone on the card this is the exclusive reference)
  paod_bench.py FILE.py --mode chunk    the same trials in bursts of --chunk with --gap-ms pauses, no windows
                                       (separates "bursts" from "sharing the card")
  paod_bench.py FILE.py --mode window   trials inside exclusive windows asked from the arbiter; a window's trials
                                       are kept only if its report is clean

Window mode: before a trial the remaining window must cover the longest trial seen so far (wall time,
times --safety, plus 0.3 ms); otherwise the window is given back and a new one is asked for. The first
--win-warm trials of every window are run and recorded but not counted.
Prints one JSON object (also written to --out).
"""
import argparse
import json
import os
import sys
import time

SEED = 42


def load(path):
    ctx = {}
    exec(compile(open(path).read(), path, "exec"), ctx)
    return ctx["Model"], ctx["get_init_inputs"], ctx["get_inputs"]


class Hw:
    """Hardware state of the card (NVML): SM clock, temperature, power, clock-event reasons. A read takes
    about a millisecond, so it is done between windows or bursts, never inside a timed trial."""

    def __init__(self, uuid):
        self.h = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv, self.h = nv, nv.nvmlDeviceGetHandleByUUID(uuid.encode() if hasattr(uuid, "encode") else uuid)
            self.reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
        except Exception as e:  # noqa: BLE001  informative only
            self.err = repr(e)[:120]

    def read(self):
        if self.h is None:
            return None
        nv, h = self.nv, self.h
        try:
            return [nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                    round(nv.nvmlDeviceGetPowerUsage(h) / 1000, 1), int(self.reasons(h)),
                    nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)]
        except Exception:  # noqa: BLE001
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--mode", choices=["plain", "chunk", "window"], default="plain")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--want-ms", type=float, default=18.0)
    ap.add_argument("--min-ms", type=float, default=0.0, help="0 = one trial's estimated need")
    ap.add_argument("--settle-ms", type=float, default=0.0, help="window mode, diagnostics: after the card is ours, leave it "
                                                                "idle this long before the first trial of the window (ask for "
                                                                "a window long enough with --want-ms)")
    ap.add_argument("--win-warm", type=int, default=0, help="uncounted trials at the start of every window")
    ap.add_argument("--safety", type=float, default=1.25)
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--gap-ms", type=float, default=80.0)
    ap.add_argument("--pace-ms", type=float, default=0.0, help="window mode: wait this long between windows")
    ap.add_argument("--spin-ms", type=float, default=0.0, help="poll this long for a grant before sleeping")
    ap.add_argument("--cpu", type=int, default=-1, help="pin the process to this CPU before timing")
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--hw", action="store_true", help="record the card's clock, temperature, power and clock-event "
                                                      "reasons: after every window or burst, every 10 trials in plain mode")
    ap.add_argument("--handshake", help="directory: after the warm-up write DIR/ready and wait for DIR/go before timing "
                                        "(lets a test stop the host first, e.g. to compare with pausing the service)")
    ap.add_argument("--out")
    a = ap.parse_args()

    t_proc = time.time()
    import torch
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.cuda.synchronize(dev)
    if a.mode == "window":
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import paod
        rc = paod.attach("GPU-" + str(torch.cuda.get_device_properties(dev).uuid))
        if rc != 0:
            print(json.dumps({"ok": False, "err": f"attach returned {rc} (1 = the card has no arbiter)"}))
            return 1
        paod.set_wait_spin_ms(a.spin_ms)
    Model, get_init_inputs, get_inputs = load(a.file)
    out = {"problem": os.path.basename(a.file)[:-3], "mode": a.mode, "pid": os.getpid(), "args": vars(a)}
    hw = Hw("GPU-" + str(torch.cuda.get_device_properties(dev).uuid)) if a.hw else None
    hws = []                                     # [trial count so far, sm_mhz, temp, power_w, reasons]

    def hw_read(n):
        if hw is not None:
            r = hw.read()
            if r:
                hws.append([n] + r)
    with torch.no_grad():
        torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
        inputs = get_inputs()
        torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
        init_inputs = get_init_inputs()
        f32 = torch.float32
        inputs = [x.to(device=dev, dtype=f32) if isinstance(x, torch.Tensor) else x for x in inputs]
        init_inputs = [x.to(device=dev, dtype=f32) if isinstance(x, torch.Tensor) else x for x in init_inputs]
        model = Model(*init_inputs).to(device=dev, dtype=f32)
        torch.cuda.synchronize(dev)

        def trial():
            """One trial; returns (GPU ms between the events, wall ms of the whole trial)."""
            w0 = time.perf_counter()
            torch.cuda.synchronize(dev)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device=dev)
            dummy.fill_(42)
            del dummy
            s.record()
            model(*inputs)
            e.record()
            torch.cuda.synchronize(dev)
            return s.elapsed_time(e), (time.perf_counter() - w0) * 1e3

        for _ in range(a.warmup):
            model(*inputs)
            torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        if a.cpu >= 0:
            os.sched_setaffinity(0, {a.cpu})
        if a.handshake:
            open(os.path.join(a.handshake, "ready"), "w").close()
            while not os.path.exists(os.path.join(a.handshake, "go")):
                time.sleep(0.005)
        t_timing = time.time()
        times, recs, wins = [], [], []          # recs: [gpu_ms, wall_ms, window index, index in window, counted]
        if a.mode == "plain":
            trial()                              # the first trial is discarded
            for k in range(a.trials):
                if k % 10 == 0:
                    hw_read(k)
                g, w = trial()
                times.append(g)
                recs.append([round(g, 5), round(w, 4), -1, k, 1])
            hw_read(a.trials)
        elif a.mode == "chunk":
            wi = 0
            while len(times) < a.trials:
                for k in range(a.chunk + a.win_warm):
                    g, w = trial()
                    cnt = int(k >= a.win_warm)
                    recs.append([round(g, 5), round(w, 4), wi, k, cnt])
                    if cnt:
                        times.append(g)
                wi += 1
                hw_read(len(times))
                time.sleep(a.gap_ms / 1e3)
        else:
            # How long one trial takes alone on the card is not known yet. Two trials while sharing the card
            # give an upper bound; half of it is the first guess (sharing costs about 2x). From the first clean
            # window on, the estimate is the longest of the last 16 trials measured inside windows.
            shared = max(trial()[1], trial()[1])
            est, recent = shared / 2.0, []
            want = a.want_ms
            t_stop = time.time() + a.timeout_s
            wi = fails = empty = 0
            while len(times) < a.trials and time.time() < t_stop:
                need = est * a.safety + 0.3
                w = paod.Window(max(want, need), a.min_ms if a.min_ms > 0 else need, timeout_s=30.0)
                if w.begin() != 0:
                    fails += 1
                    wins.append({"rc": w.rc})
                    if w.rc == paod.UNMANAGED or fails > 20:
                        out["err"] = f"no window: rc {w.rc}"
                        break
                    continue
                got = []
                k = 0
                if a.settle_ms > 0:              # the card is ours and idle: let its state settle before timing
                    time.sleep(a.settle_ms / 1e3)
                    if hw is not None:           # what the card looks like at the first trial (costs about 1 ms)
                        r = hw.read()
                        if r:
                            out.setdefault("hw_after_settle", []).append(r)
                # until one trial has been measured inside a window the guess may be far off: just try one
                while (not recent and k == 0) or w.remaining_ms() > est * a.safety + 0.3:
                    g, wall = trial()
                    got.append([round(g, 5), round(wall, 4), wi, k, int(k >= a.win_warm)])
                    recent = (recent + [wall])[-16:]
                    est = max(recent)
                    k += 1
                left = w.remaining_ms()
                w.end()
                ok = w.clean
                hw_read(len(times) + k)
                wins.append({"rc": 0, "seq": w.grant.win_seq, "len_ms": round(w.grant.length_ns / 1e6, 3),
                             "wait_ms": round((w.grant.grant_mono_ns - w.grant.request_mono_ns) / 1e6, 3),
                             "trials": k, "left_ms": round(left, 3), "flags": w.report.flags, "end_rc": w.end_rc,
                             "hosts": w.report.hosts, "used_ms": round(w.report.used_ns / 1e6, 3),
                             "clock_mhz": w.report.clock_mhz, "power_w": w.report.power_w, "temp_c": w.report.temp_c,
                             "hw_reasons": w.report.hw_reasons})
                for r in got:
                    if not ok:
                        r[4] = 0
                    recs.append(r)
                    if r[4]:
                        times.append(r[0])
                wi += 1
                if k == 0:
                    # the window was shorter than one trial needs: ask for more, give up if the arbiter has no more
                    empty += 1
                    if empty >= 3:
                        out["err"] = (f"one trial needs about {need:.1f} ms alone on the card; the longest window "
                                      f"granted was {max(x.get('len_ms', 0) for x in wins):.1f} ms")
                        break
                    want = max(want, need * 1.2)
                    time.sleep(0.05)
                else:
                    empty = 0
                if a.pace_ms > 0:
                    time.sleep(a.pace_ms / 1e3)
            out["est_trial_wall_ms"] = round(est, 3)
            out["shared_trial_wall_ms"] = round(shared, 3)
            out["stats"] = paod.stats()
        t_done = time.time()
    times = times[:a.trials]
    srt = sorted(times)
    n = len(srt)
    out.update({"ok": n > 0, "n": n, "times_ms": [round(t, 5) for t in times], "recs": recs, "windows": wins,
                "t_proc": t_proc, "t_timing": t_timing, "t_done": t_done, "timing_wall_s": round(t_done - t_timing, 3)})
    if n:
        out.update({"median_ms": round((srt[(n - 1) // 2] + srt[n // 2]) / 2, 5), "mean_ms": round(sum(srt) / n, 5),
                    "min_ms": round(srt[0], 5), "p95_ms": round(srt[min(n - 1, int(0.95 * n))], 5), "max_ms": round(srt[-1], 5)})
    if hws:
        out["hw"] = hws
        ck = sorted(h[1] for h in hws)
        out["sm_mhz_median"], out["sm_mhz_min"], out["sm_mhz_max"] = ck[len(ck) // 2], ck[0], ck[-1]
        out["temp_median"] = sorted(h[2] for h in hws)[len(hws) // 2]
        out["power_w_median"] = sorted(h[3] for h in hws)[len(hws) // 2]
        out["hw_reasons"] = sorted({h[4] for h in hws})
    if wins:
        good = [w for w in wins if w.get("rc") == 0]
        out["n_windows"] = len(good)
        out["n_windows_clean"] = sum(1 for w in good if (w["flags"] & (0x3F | 0x1000)) == 0 and w["end_rc"] == 0)
        out["n_windows_revoked"] = sum(1 for w in good if w["flags"] & 1)
        out["n_windows_clock_event"] = sum(1 for w in good if w.get("hw_reasons"))
        ck = sorted(w["clock_mhz"] for w in good if w.get("clock_mhz"))
        if ck:
            out["win_clock_mhz"] = [ck[0], ck[len(ck) // 2], ck[-1]]
        out["n_not_granted"] = len(wins) - len(good)
    txt = json.dumps(out)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    brief = {k: out.get(k) for k in ("problem", "mode", "ok", "n", "median_ms", "mean_ms", "min_ms", "p95_ms", "max_ms",
                                     "timing_wall_s", "n_windows", "n_windows_clean", "n_windows_revoked", "n_not_granted",
                                     "n_windows_clock_event", "win_clock_mhz",
                                     "est_trial_wall_ms", "sm_mhz_median", "sm_mhz_min", "sm_mhz_max", "temp_median",
                                     "power_w_median", "hw_reasons", "err") if out.get(k) is not None}
    print(json.dumps(brief), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
