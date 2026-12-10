#!/usr/bin/env python3
"""A long operator (a chain of matrix products, several hundred ms on the card) that times itself, once with CUDA
events and once with the wall clock, like any benchmark script would. Run unchanged in three ways:
    alone                 python t_longop.py
    segmented             PAOD_SEGMENT=1 [PAOD_SEGMENT_CLOCK=1] LD_PRELOAD=libpaod_guest.so python t_longop.py
    sharing, no windows   python t_longop.py          (next to a service)
N = products in the chain (default 40), SIZE = matrix side (default 4096), REPS = timed runs (default 10).
Prints the medians of both timings; in segmented mode also the wall time minus the waits for windows
(paod.paused_ms), how many windows the run used and how the library chunked the work.
"""
import json
import os
import sys
import time

import torch

n = int(os.environ.get("N", "40"))
size = int(os.environ.get("SIZE", "4096"))
reps = int(os.environ.get("REPS", "10"))
dev = torch.device("cuda:0")
torch.manual_seed(1)
x = torch.randn(size, size, device=dev)
x /= x.norm()
ios = None
if os.environ.get("PAOD_SEGMENT") == "1":
    sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import paod as ios


def chain():
    y = x
    for _ in range(n):
        y = y @ x
    return y


med = lambda v: sorted(v)[len(v) // 2]
with torch.no_grad():
    for _ in range(2):
        chain()
    torch.cuda.synchronize(dev)
    ev, wall, net = [], [], []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        p0 = ios.paused_ms() if ios else 0.0
        t0 = time.perf_counter()
        s.record()
        chain()
        e.record()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        p1 = ios.paused_ms() if ios else 0.0
        ev.append(s.elapsed_time(e))
        wall.append((t1 - t0) * 1e3)
        # with PAOD_SEGMENT_CLOCK=1 the wall clock already leaves the waits out
        net.append((t1 - t0) * 1e3 - (0.0 if os.environ.get("PAOD_SEGMENT_CLOCK") == "1" else p1 - p0))
out = {"n": n, "size": size, "reps": reps, "events_ms": round(med(ev), 3), "wall_ms": round(med(wall), 3),
       "wall_minus_waits_ms": round(med(net), 3), "events_min_max": [round(min(ev), 2), round(max(ev), 2)]}
if ios:
    out["segment"] = ios.segment_info()
    out["waited_ms_total"] = round(ios.paused_ms(), 1)
print(json.dumps(out))
