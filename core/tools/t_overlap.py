#!/usr/bin/env python3
"""t_overlap.py GPU_INDEX [GUEST_LIB] [OUT_JSON]: timed sections that overlap (two threads, or two streams of one
thread) under automatic windowing.

Same setting as t_trial_records.py (busy host, fixed slack, the experimental policy's arbiter flags, PAOD_AUTO=1). Two guests:
  threads   two Python threads, each on its own stream, each timing 150 trials of a 0.3 ms matmul (record, kernel, a
            0.3 ms sleep so that the other thread starts its trial meanwhile, record, synchronize on its end event)
  streams   one thread timing two streams at once: record on A, kernel on A, record on B, kernel on B, record on A,
            record on B, synchronize; 150 such pairs
Per-stream detection pairs each start event with the next event recorded on the same stream, so every reading the
program takes is tied to its own trial; with one global pair (the library before this change) an event recorded on the
other stream ends the trial, and readings are left without a trial or tied to a wrong one. Expected here: every reading
tied to its trial (flag 1 or 0, none -1), the overlap reported once on stderr, no trial dropped as never ended, and
most readings clean (a trial still open when a window reaches its deadline is flagged, not hidden).
GUEST_LIB: another libpaod_guest.so to run the same guests with (to show the old behavior).
"""
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.dirname(HERE)
ROOT = os.path.dirname(CORE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import slackshm  # noqa: E402
import t_auto_event as T  # noqa: E402

EXPERIMENTAL_ARBITER_FLAGS = ["--slack-fraction", "1.0", "--credit-borrow", "--step-duty", "--max-window-us", "60000"]

WORKER = r"""
import ctypes, json, sys, threading, time, torch
mode, n = sys.argv[1], int(sys.argv[2])
lib = ctypes.CDLL(None)
lib.paod_reading_mark.restype = ctypes.c_uint64
a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
for _ in range(5):
    torch.matmul(a, b)
torch.cuda.synchronize()
m0 = lib.paod_reading_mark()
times = {}
if mode == "threads":
    def timer(name):
        st = torch.cuda.Stream()
        out = times.setdefault(name, [])
        with torch.cuda.stream(st):
            for i in range(n):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(st)
                torch.matmul(a, b)
                time.sleep(0.0003)                   # lets the other thread start its trial: the two overlap
                e.record(st)
                e.synchronize()
                out.append(s.elapsed_time(e))
                time.sleep(0.0005)
    th = [threading.Thread(target=timer, args=(k,)) for k in ("t1", "t2")]
    [t.start() for t in th]
    [t.join() for t in th]
else:
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    times["a"], times["b"] = [], []
    for i in range(n):
        s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s1.record(sa)
        with torch.cuda.stream(sa):
            torch.matmul(a, b)
        s2.record(sb)
        with torch.cuda.stream(sb):
            torch.matmul(a, b)
        e1.record(sa)
        e2.record(sb)
        torch.cuda.synchronize()
        times["a"].append(s1.elapsed_time(e1))
        times["b"].append(s2.elapsed_time(e2))
        time.sleep(0.0005)
m1 = lib.paod_reading_mark()
lib.paod_auto_settle()
out = (ctypes.c_int8 * max(1, m1 - m0))()
lib.paod_reading_flags(ctypes.c_uint64(m0), ctypes.c_uint64(m1 - m0), out)
c = (ctypes.c_uint64 * 8)()
lib.paod_trial_counts(c)
print(json.dumps({"readings": m1 - m0, "flags": list(out)[:m1 - m0], "counts": list(c),
                  "median_ms": {k: sorted(v)[len(v) // 2] for k, v in times.items() if v}}))
"""


def main():
    card = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    guest_lib = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else os.path.join(CORE, "build/libpaod_guest.so")
    out_json = sys.argv[3] if len(sys.argv) > 3 else ""
    uuid, clean_cpu, prep_cpus = T.get_clean_cpu(card)
    tmp = f"/dev/shm/paod-overlap-{os.getpid()}"
    gate = os.path.join(tmp, "gate")
    os.makedirs(gate, exist_ok=True)
    wpy, hpy = os.path.join(tmp, "w.py"), os.path.join(tmp, "h.py")
    open(wpy, "w").write(WORKER)
    open(hpy, "w").write(T.HOST_LOOP)
    base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(card))
    prep = ",".join(str(c) for c in prep_cpus[:8]) if prep_cpus else "0"
    shm = os.path.join(tmp, "slack")
    sw = slackshm.Writer(shm)
    stop = [False]

    def pub():
        while not stop[0]:
            sw.publish({"publish_mono_ns": time.monotonic_ns(), "publish_real_ns": time.time_ns(),
                        "hold_us": 18000, "hold_maxtok_us": 120000, "arrival_headroom_us": 400000,
                        "n_inflight": 2, "n_waiting": 0, "n_decoding": 2, "bind_kind": 2, "bind_req_id": 1,
                        "limit_ttft_us": 500000, "limit_tpot_us": 30000, "max_hold_us": 1000000,
                        "credit_hold_us": 95000, "step_duty_ppm": 392857, "bank_flags": 3})
            time.sleep(0.004)

    threading.Thread(target=pub, daemon=True).start()
    time.sleep(0.02)
    procs, res, fails = [], {"gpu": card, "guest_lib": guest_lib}, []
    try:
        procs.append(subprocess.Popen([os.path.join(CORE, "build/paod-arbiter"), "--dir", gate, "--gpu",
                                       f"{uuid}={shm}"] + EXPERIMENTAL_ARBITER_FLAGS,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(0.1)
        procs.append(subprocess.Popen([os.path.join(CORE, "build/paod-awake"), str(clean_cpu), "",
                                       os.path.join(gate, f"gate-{uuid}")],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        procs.append(subprocess.Popen(["taskset", "-c", prep, sys.executable, hpy],
                                      env=dict(base, PAOD_DIR=gate,
                                               LD_PRELOAD=os.path.join(CORE, "build/libpaod_host.so"))))
        time.sleep(1.5)
        genv = dict(base, PAOD_DIR=gate, PAOD_GPU=uuid, PAOD_CLEAN_CPU=str(clean_cpu), PAOD_AUTO="1",
                    LD_PRELOAD=guest_lib)
        for mode in ("threads", "streams"):
            p = subprocess.run(["taskset", "-c", prep, sys.executable, wpy, mode, "150"], env=genv,
                               capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                raise RuntimeError(p.stderr[-1500:])
            r = json.loads(p.stdout.strip().splitlines()[-1])
            fl = r["flags"]
            tied = sum(1 for f in fl if f in (0, 1))
            clean = sum(1 for f in fl if f == 1)
            notes = [l for l in p.stderr.splitlines() if l.startswith("paod:")]
            overlap_note = any("overlap" in l for l in notes)
            stale_note = any("not ended" in l for l in notes)
            res[mode] = {"readings": r["readings"], "tied": tied, "clean": clean, "untied": r["readings"] - tied,
                         "counts": r["counts"], "median_ms": r["median_ms"], "stderr": notes}
            ok = r["readings"] == 300 and tied == 300 and overlap_note and not stale_note and clean >= 0.8 * 300
            print(f"[{'ok  ' if ok else 'FAIL'}] {mode}: {r['readings']} readings, {tied} tied to their trial "
                  f"({clean} clean, {tied - clean} flagged), {r['readings'] - tied} without a trial; trials across two "
                  f"windows {r['counts'][4]}; overlap reported {overlap_note}; medians {r['median_ms']}")
            for l in notes:
                print("       " + l[:200])
            if not ok:
                fails.append(mode)
    finally:
        stop[0] = True
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        if out_json:
            json.dump(res, open(out_json, "w"), indent=1)
        subprocess.run(["rm", "-rf", tmp])
    print("ALL OVERLAP CHECKS PASSED" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
