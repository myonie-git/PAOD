#!/usr/bin/env python3
"""Test of paod.run_trials on an idle card with its own arbiter (no service: every request is granted at once,
so what is tested is only how the trial runner sizes and uses its windows).

  CUDA_VISIBLE_DEVICES=<card> t_trials.py [--max-window-us 60000] [--trials 60]

Cases, each run the old way (discarded trials inside windows, requests without a pad), the new way, and the new
way with the steady-state time of one trial passed in (est_ms, as a harness can from its warm-up calls):
  short     a trial of about 5 ms
  long      a trial of about 30 ms: one trial with its safety margin is longer than the 30 ms normally asked for,
            so every request asks for exactly what it needs
  slowfirst a trial of about 12 ms whose first call takes four times as long (stands for the one-time costs of
            the first trial after empty_cache, which on a 4090 with real operators make it about twice as long)
  too-long  a trial longer than the longest window: must be reported as such, quickly
Before each case the harness steps are repeated: 3 warm-up calls, torch.cuda.empty_cache() (so the first trial has
to allocate again and is slow), then the trials with the first one discarded.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-window-us", type=int, default=60000)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda:0")
    uuid = "GPU-" + str(torch.cuda.get_device_properties(dev).uuid)
    run = os.environ.get("T_TRIALS_RUN") or f"/dev/shm/t-trials-{os.getpid()}"
    os.makedirs(run, exist_ok=True)
    arb = subprocess.Popen([os.path.join(HERE, "build", "paod-arbiter"), "--gpu", uuid, "--log", run,
                            "--max-window-us", str(a.max_window_us)], stdout=open(os.path.join(run, "arbiter.log"), "w"),
                           stderr=subprocess.STDOUT)
    time.sleep(0.5)
    sys.path.insert(0, HERE)
    import paod
    rc = paod.attach(uuid)
    if rc != 0:
        arb.terminate()
        sys.exit(f"attach returned {rc}")
    paod.set_wait_spin_ms(40.0)
    Event = torch.cuda.Event

    def make(n, first_reps=1):
        m = torch.randn(n, n, device=dev)
        state = {"reps": first_reps}

        def trial():
            reps, state["reps"] = state["reps"], 1
            for _ in range(reps - 1):              # the first call of a "slowfirst" trial does the work several times
                m @ m
            torch.cuda.synchronize(dev)
            s, e = Event(enable_timing=True), Event(enable_timing=True)
            dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device=dev)
            dummy.fill_(42)
            del dummy
            s.record()
            m @ m
            e.record()
            torch.cuda.synchronize(dev)
            return s.elapsed_time(e)
        return trial

    def wall_of(trial, k=8):
        v = []
        for _ in range(k):
            t0 = time.perf_counter(); trial(); v.append((time.perf_counter() - t0) * 1e3)
        return sorted(v)[len(v) // 2]

    out = {"gpu": torch.cuda.get_device_name(0), "max_window_ms": a.max_window_us / 1e3, "cases": []}
    print(f"{out['gpu']}, arbiter max window {a.max_window_us / 1e3:.0f} ms (as the guest reads it: {paod.max_window_ms()} ms)")
    with torch.no_grad():
        t4096 = wall_of(make(4096))
        size = lambda ms: int(4096 * (ms / t4096) ** (1 / 3))
        cases = [("short", size(5.0), 1), ("long", size(34.0), 1), ("slowfirst", size(13.0), 4),
                 ("too-long", size(a.max_window_us / 1e3 * 1.3), 1)]
        print(f"{'case':10s} {'way':4s} {'one trial':>10s} {'first':>8s} {'values':>7s} {'windows':>8s} {'revoked':>8s} {'unused':>7s} "
              f"{'primed':>7s} {'median':>9s} {'took':>7s}  error")
        for name, n, first_reps in cases:
            for way, kw in (("old", {"prime_outside": False, "pad_ms": 0.0}), ("new", {}), ("hint", {"est_ms": None})):
                trial = make(n)
                for _ in range(3):
                    trial()
                steady = wall_of(trial, 5)
                if "est_ms" in kw:                 # what the harness passes: one trial in steady state
                    kw = dict(kw, est_ms=steady)
                del trial
                trial = make(n, first_reps)
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                r = paod.run_trials(trial, a.trials, want_ms=30.0, discard_first=1, timeout_s=25.0, **kw)
                took = time.perf_counter() - t0
                w = r["windows"]
                rev = sum(1 for x in w if x["flags"] & paod.WF_REVOKED)
                unused = sum(1 for x in w if x["trials"] == 0)
                vals = sorted(r["values"])
                medv = vals[len(vals) // 2] if vals else float("nan")
                print(f"{name:10s} {way:4s} {steady:8.1f}ms {r.get('first_ms') or float('nan'):6.1f}ms {len(vals):7d} {len(w):8d} {rev:8d} "
                      f"{unused:7d} {r.get('primed', 0):7d} {medv:7.2f}ms {took:6.1f}s  {r['err'] or ''}", flush=True)
                out["cases"].append({"case": name, "way": way, "steady_wall_ms": steady, "values": len(vals), "windows": len(w),
                                     "revoked": rev, "unused": unused, "primed": r.get("primed", 0), "median_ms": medv, "first_ms": r.get("first_ms"),
                                     "seconds": took, "err": r["err"]})
                del trial
                torch.cuda.empty_cache()
    arb.terminate()
    arb.wait()
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
