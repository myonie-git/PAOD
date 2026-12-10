#!/usr/bin/env python3
"""Two candidates of one operator, B a little more work than A, compared in windows two ways:
    seq    all trials of A, then all trials of B (two measurements one after the other); ratio of the medians
    pair   A and B in alternation inside the same windows (paod.run_ab); median of the per-pair ratios
Each way REPEATS times (default 8); prints every estimate of B/A so that their spread can be seen.
    t_ab.py direct        no windows, A and B in alternation on the idle card: the reference ratio
The candidates: a product of two SIZE x SIZE matrices (A) and of a SIZE x SIZE by a SIZE x (SIZE + EXTRA) matrix (B).
"""
import json
import os
import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "pair"
size = int(os.environ.get("SIZE", "2048"))
extra = int(os.environ.get("EXTRA", "48"))
reps = int(os.environ.get("REPEATS", "8"))
n = int(os.environ.get("TRIALS", "60"))
import torch

dev = torch.device("cuda:0")
torch.manual_seed(1)
x = torch.randn(size, size, device=dev)
ya = torch.randn(size, size, device=dev)
yb = torch.randn(size, size + extra, device=dev)


def timed(fn):
    torch.cuda.synchronize(dev)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    torch.cuda.synchronize(dev)
    return s.elapsed_time(e)


ta = lambda: timed(lambda: x @ ya)
tb = lambda: timed(lambda: x @ yb)
med = lambda v: sorted(v)[len(v) // 2]
EST = float(os.environ.get("EST_MS", "5"))          # about one trial of A, for the first window's size
out = {"mode": mode, "size": size, "extra": extra, "trials": n}
with torch.no_grad():
    for _ in range(10):
        ta(), tb()
    if mode == "direct":
        pairs = []
        for i in range(400):
            pairs.append((ta(), tb()) if i % 2 else (tb(), ta())[::-1])
        out.update(a_ms=round(med([a for a, _ in pairs]), 4), b_ms=round(med([b for _, b in pairs]), 4),
                   ratio=round(med([b / a for a, b in pairs]), 4))
    else:
        sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import paod

        paod.attach(os.environ.get("PAOD_GPU"))
        paod.set_wait_spin_ms(40)
        est, a_meds, wins, t0 = [], [], 0, time.time()
        for _ in range(reps):
            if mode == "seq":
                ra = paod.run_trials(ta, n, want_ms=30.0, timeout_s=120, est_ms=EST)
                rb = paod.run_trials(tb, n, want_ms=30.0, timeout_s=120, est_ms=EST)
                if ra["values"] and rb["values"]:
                    est.append(med(rb["values"]) / med(ra["values"]))
                    a_meds.append(med(ra["values"]))
                wins += len(ra["windows"]) + len(rb["windows"])
            else:
                r = paod.run_ab(ta, tb, n, want_ms=30.0, timeout_s=120, est_ms=2 * EST)
                if r.get("ratio"):
                    est.append(r["ratio"])
                    a_meds.append(r["a_ms"])
                wins += len(r["windows"])
        out.update(estimates=[round(v, 4) for v in est], lo=round(min(est), 4), hi=round(max(est), 4),
                   median=round(med(est), 4), a_ms=[round(v, 3) for v in a_meds], windows=wins,
                   seconds=round(time.time() - t0, 1))
print(json.dumps(out))
