#!/usr/bin/env python3
"""t_trial_records.py GPU_INDEX [OUT_JSON]: do the per-trial records of automatic windowing mark exactly the trials that
did not run alone?

Same setting as t_auto_event.py: a busy host under libpaod_host.so, a fixed slack file, the arbiter with the
experimental policy's flags, guests with PAOD_AUTO=1 timing a 2 ms matmul in KernelBench's own trial loop (synchronize, new
events, a 256 MB L2 flush, record, kernel, record, synchronize). Three runs:

  1 overruns     trials 20, 45, 70 and 95 of 120 run the kernel 12 times (about 26 ms, longer than any window the
                 slack allows), so their windows are taken back at the deadline. Expected: exactly those four readings
                 are flagged, nothing else.
  2 host churn   short-lived host processes start and stop while the guest measures, so some windows see the set of
                 host processes change (HOSTSET). Expected: every trial's verdict agrees with the arbiter's own record of
                 its window (its CSV log): clean windows give clean trials, breached windows give trials that are not
                 clean, and in windows taken back at the deadline only trials not finished by then are flagged.
  3 KernelBench  KernelBench's own time_execution_with_cuda_event under PAOD_AUTOPATCH=wrap, with two injected
                 overruns among 50 trials. Expected: both readings replaced by readings of clean trials run again.

KernelBench's source: $KB_SRC (required).
"""
import csv
import json
import os
import random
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
import t_auto_event as T  # noqa: E402  (get_clean_cpu, HOST_LOOP)

EXPERIMENTAL_ARBITER_FLAGS = ["--slack-fraction", "1.0", "--credit-borrow", "--step-duty", "--max-window-us", "60000"]
KB_SRC = os.environ.get("KB_SRC") or sys.exit("set KB_SRC to KernelBench's src directory")
BREACH = 0x3F | 0x1000

LOOP_WORKER = r"""
import ctypes, json, sys, torch
n = int(sys.argv[1]); inject = set(int(x) for x in sys.argv[2].split(",") if x)
lib = ctypes.CDLL(None)
lib.paod_reading_mark.restype = ctypes.c_uint64
a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
def fn(long):
    for _ in range(12 if long else 1):
        torch.matmul(a, b)
for _ in range(5):
    fn(False)
    torch.cuda.synchronize()
torch.cuda.empty_cache()
m0 = lib.paod_reading_mark()
times = []
for t in range(n):                                  # KernelBench's trial loop, unchanged in substance
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
    dummy.fill_(42)
    del dummy
    s.record()
    fn(t in inject)
    e.record()
    torch.cuda.synchronize()
    times.append(s.elapsed_time(e))
m1 = lib.paod_reading_mark()
lib.paod_auto_settle()
out = (ctypes.c_int8 * (m1 - m0))()
lib.paod_reading_flags(ctypes.c_uint64(m0), ctypes.c_uint64(m1 - m0), out)
c = (ctypes.c_uint64 * 8)()
lib.paod_trial_counts(c)
print(json.dumps({"times": times, "flags": list(out), "counts": list(c)}))
"""

KB_WORKER = r"""
import importlib, json, os, sys, types, torch
src, inject = sys.argv[1], set(int(x) for x in sys.argv[2].split(",") if x)
pkg = types.ModuleType("kernelbench"); pkg.__path__ = [os.path.join(src, "kernelbench")]
sys.modules["kernelbench"] = pkg
timing = importlib.import_module("kernelbench.timing")       # wrapped at import by sitecustomize (PAOD_AUTOPATCH=wrap)
import paod_kb
a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
calls = [0]
def kernel_fn():
    long = calls[0] in inject                                  # call numbers: warm-up calls first, then the trials
    calls[0] += 1
    for _ in range(12 if long else 1):
        torch.matmul(a, b)
f = timing.get_timing_function("cuda_event")
times = f(kernel_fn, [], num_warmup=3, num_trials=50, discard_first=1, verbose=False)
print(json.dumps({"times": times, "report": dict(paod_kb.last), "function": f.__module__ + "." + f.__name__,
                  "calls": calls[0]}))
"""

HOST_BLIP = r"""
import torch
a = torch.randn(1024, 1024, device="cuda")
for _ in range(20):
    a = a @ a
torch.cuda.synchronize()
"""


def read_arbiter_windows(log_dir):
    rows = []
    for fn in os.listdir(log_dir):
        if not fn.startswith("windows-"):
            continue
        cols = None
        for line in open(os.path.join(log_dir, fn)):
            if line.startswith("# seq"):
                cols = line[2:].strip().split(",")
                continue
            if line.startswith("#") or not line.strip() or cols is None:
                continue
            v = line.strip().split(",")
            if len(v) == len(cols):
                rows.append({k: int(x) for k, x in zip(cols, v) if x.lstrip("-").isdigit()})
    return rows


def read_trial_log(path, pid=None):
    recs = []
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if pid is None or r["pid"] == pid:
                recs.append(r)
    return recs


def agreement(recs, windows):
    """Each trial's verdict against the arbiter's own record of the window it ended in."""
    by_grant = sorted(windows, key=lambda w: w.get("t_grant", 0))
    grants = [w.get("t_grant", 0) for w in by_grant]
    import bisect
    ok = bad = unmatched = 0
    examples = []
    for r in recs:
        i = bisect.bisect_left(grants, r["win_t0"] - 1000000)
        w = None
        for j in range(max(0, i - 2), min(len(by_grant), i + 3)):
            if abs(grants[j] - r["win_t0"]) <= 1000000:         # the same grant (within 1 ms)
                w = by_grant[j]
                break
        if w is None:
            unmatched += 1
            continue
        flags = w["flags"]
        deadline = w["t_grant"] + w["granted_us"] * 1000
        if (flags & (BREACH | 0x200)) == 0x01:                  # taken back at the deadline only
            expect = (not r["split"]) and r["t_done"] > 0 and r["t_done"] <= deadline
        else:
            expect = (flags & BREACH) == 0 and not r["split"]
        if bool(r["clean"]) == bool(expect):
            ok += 1
        else:
            bad += 1
            if len(examples) < 5:
                examples.append({"trial": r["trial"], "clean": r["clean"], "window_flags": flags, "split": r["split"],
                                 "t_done_minus_deadline_us": (r["t_done"] - deadline) / 1e3 if r["t_done"] else None})
    return {"agree": ok, "disagree": bad, "unmatched": unmatched, "examples": examples}


def main():
    card = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    out_json = sys.argv[2] if len(sys.argv) > 2 else ""
    uuid, clean_cpu, prep_cpus = T.get_clean_cpu(card)
    tmp = f"/dev/shm/paod-trials-{os.getpid()}"
    gate, logd = os.path.join(tmp, "gate"), os.path.join(tmp, "log")
    os.makedirs(gate, exist_ok=True)
    os.makedirs(logd, exist_ok=True)
    files = {}
    for name, text in (("loop.py", LOOP_WORKER), ("kb.py", KB_WORKER), ("host.py", T.HOST_LOOP), ("blip.py", HOST_BLIP)):
        files[name] = os.path.join(tmp, name)
        open(files[name], "w").write(text)
    base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(card))
    prep = ",".join(str(c) for c in prep_cpus[:8]) if prep_cpus else "0"
    host_env = dict(base, PAOD_DIR=gate, LD_PRELOAD=os.path.join(CORE, "build/libpaod_host.so"))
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
    procs = []
    res = {"gpu": card}
    fails = []
    try:
        arb = subprocess.Popen([os.path.join(CORE, "build/paod-arbiter"), "--dir", gate, "--gpu", f"{uuid}={shm}",
                                "--log", logd] + EXPERIMENTAL_ARBITER_FLAGS,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        procs.append(arb)
        time.sleep(0.1)
        procs.append(subprocess.Popen([os.path.join(CORE, "build/paod-awake"), str(clean_cpu), "",
                                       os.path.join(gate, f"gate-{uuid}")],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        procs.append(subprocess.Popen(["taskset", "-c", prep, sys.executable, files["host.py"]], env=host_env))
        time.sleep(1.5)
        tlog = os.path.join(tmp, "trials.jsonl")
        genv = dict(base, PAOD_DIR=gate, PAOD_GPU=uuid, PAOD_CLEAN_CPU=str(clean_cpu), PAOD_AUTO="1",
                    PAOD_TRIAL_LOG=tlog, LD_PRELOAD=os.path.join(CORE, "build/libpaod_guest.so"))

        def run_loop(n, inject):
            p = subprocess.run(["taskset", "-c", prep, sys.executable, files["loop.py"], str(n),
                                ",".join(str(x) for x in sorted(inject))], env=genv, capture_output=True, text=True,
                               timeout=600)
            if p.returncode != 0:
                raise RuntimeError(p.stderr[-1500:])
            return json.loads(p.stdout.strip().splitlines()[-1]), p.stderr, p

        # ---- 1. overruns at known trials
        inject = {20, 45, 70, 95}
        r1, err1, p1 = run_loop(120, inject)
        flagged = {i for i, f in enumerate(r1["flags"]) if f != 1}
        med = sorted(r1["times"])[60]
        res["overruns"] = {"injected": sorted(inject), "flagged": sorted(flagged), "flags_count": len(r1["flags"]),
                           "median_ms": med, "injected_ms": [round(r1["times"][i], 3) for i in sorted(inject)],
                           "counts": r1["counts"], "stderr_summary": [l for l in err1.splitlines() if "paod:" in l]}
        ok1 = flagged == inject and len(r1["flags"]) == 120
        print(f"[{'ok  ' if ok1 else 'FAIL'}] overruns: injected {sorted(inject)}, flagged {sorted(flagged)} "
              f"(median {med:.3f} ms, injected trials read {res['overruns']['injected_ms']})")
        print("       exit line:", res["overruns"]["stderr_summary"])
        if not ok1:
            fails.append("overruns")

        # ---- 2. host processes come and go while the guest measures
        blips, blip_stop = [], [False]

        def churn():
            rng = random.Random(1)
            while not blip_stop[0]:
                time.sleep(rng.uniform(0.3, 0.9))
                t0 = time.monotonic_ns()
                q = subprocess.run(["taskset", "-c", prep, sys.executable, files["blip.py"]], env=host_env,
                                   capture_output=True, text=True)
                blips.append((t0, time.monotonic_ns(), q.returncode))

        th = threading.Thread(target=churn, daemon=True)
        th.start()
        r2, err2, p2 = run_loop(400, set())
        blip_stop[0] = True
        th.join(timeout=30)
        time.sleep(0.3)
        windows = read_arbiter_windows(logd)
        pids = sorted({r["pid"] for r in read_trial_log(tlog)})
        recs2 = read_trial_log(tlog, pids[-1] if pids else None)
        ag = agreement(recs2, windows)
        n_breached = sum(1 for r in recs2 if not r["clean"])
        # which window flags the trials that were not clean saw (from the arbiter's record of their windows)
        gmap = {w["t_grant"]: w for w in windows if "t_grant" in w}
        why = {}
        for r in recs2:
            if r["clean"]:
                continue
            w = min(gmap.items(), key=lambda kv: abs(kv[0] - r["win_t0"]))[1] if gmap else None
            key = hex(w["flags"]) if w else "none"
            why[key] = why.get(key, 0) + 1
        win_flags = {}
        for w in windows:
            win_flags[hex(w.get("flags", 0))] = win_flags.get(hex(w.get("flags", 0)), 0) + 1
        hostset_windows = sum(1 for w in windows if w.get("flags", 0) & 0x04)
        res["host_churn"] = {"host_processes": len(blips), "trials": len(recs2), "not_clean": n_breached,
                             "not_clean_by_window_flags": why, "arbiter_windows_by_flags": win_flags,
                             "arbiter_windows_with_hostset": hostset_windows, **ag,
                             "stderr_summary": [l for l in err2.splitlines() if "paod:" in l]}
        ok2 = ag["disagree"] == 0 and ag["unmatched"] == 0 and len(recs2) == 400 and hostset_windows > 0
        print(f"[{'ok  ' if ok2 else 'FAIL'}] host churn: {len(blips)} short host processes, {hostset_windows} windows "
              f"with HOSTSET in the arbiter's log; {len(recs2)} trials, {n_breached} not clean; verdicts agree with the "
              f"arbiter's window record for {ag['agree']}, disagree {ag['disagree']}, unmatched {ag['unmatched']}")
        print("       trials not clean, by their window's flags:", why, "| all windows by flags:", win_flags)
        if ag["examples"]:
            print("       disagreements:", ag["examples"])
        if not ok2:
            fails.append("host churn")

        # ---- 3. KernelBench's own timing function, wrapped
        kenv = dict(genv, PAOD_AUTOPATCH="wrap",
                    PYTHONPATH=os.path.join(CORE, "sitecustom") + (":" + base["PYTHONPATH"] if base.get("PYTHONPATH") else ""))
        kinject = {3 + 1 + 5, 3 + 1 + 30}                      # 3 warm-up calls, 1 discarded trial, then trials 5 and 30
        p3 = subprocess.run(["taskset", "-c", prep, sys.executable, files["kb.py"], KB_SRC,
                             ",".join(str(x) for x in sorted(kinject))], env=kenv, capture_output=True, text=True,
                            timeout=600)
        if p3.returncode != 0:
            raise RuntimeError(p3.stderr[-1500:])
        r3 = json.loads(p3.stdout.strip().splitlines()[-1])
        t3 = sorted(r3["times"])
        rep = r3["report"]
        outliers = [round(x, 3) for x in r3["times"] if x > 3 * t3[len(t3) // 2]]
        res["kernelbench_wrap"] = {"function": r3["function"], "report": rep, "outliers": outliers,
                                   "median_ms": t3[len(t3) // 2], "n": len(r3["times"]), "calls": r3["calls"]}
        ok3 = (rep.get("checked") and rep.get("not_clean", 0) >= 2 and rep.get("left", 1) == 0 and not outliers
               and len(r3["times"]) == 50)
        print(f"[{'ok  ' if ok3 else 'FAIL'}] KernelBench wrapped ({r3['function']}): report {rep}, outliers {outliers}, "
              f"median {t3[len(t3) // 2]:.3f} ms, kernel calls {r3['calls']}")
        if not ok3:
            fails.append("kernelbench wrap")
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
    print("ALL PER-TRIAL RECORD CHECKS PASSED" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
