#!/usr/bin/env python3
"""An end-to-end run that times itself the way a user's script would: ResNet-50 inference over BATCHES batches of BS
images (random weights and data), timed as one unit with the wall clock and with CUDA events. Hundreds of kernels
per batch, CPU work between them. Run unchanged alone, next to a service, or in segmented mode
(PAOD_SEGMENT=1 PAOD_SEGMENT_CLOCK=1 with the guest library preloaded).
BS (default 16), BATCHES (default 8), REPS (default 8). Prints the medians and images per second.
"""
import json
import os
import sys
import time

import torch
import torchvision

bs = int(os.environ.get("BS", "16"))
nb = int(os.environ.get("BATCHES", "8"))
reps = int(os.environ.get("REPS", "8"))
dev = torch.device("cuda:0")
torch.manual_seed(1)
model = torchvision.models.resnet50(weights=None).to(dev).eval()
data = [torch.randn(bs, 3, 224, 224) for _ in range(nb)]            # on the CPU: every batch is copied to the card
ios = None
if os.environ.get("PAOD_SEGMENT") == "1":
    sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import paod as ios


def run():
    n = 0
    for x in data:
        y = model(x.to(dev))
        n += int(y.argmax(1).sum().item() >= 0) * x.shape[0]         # a result comes back to the CPU every batch
    return n


med = lambda v: sorted(v)[len(v) // 2]
with torch.no_grad():
    run()
    torch.cuda.synchronize(dev)
    ev, wall = [], []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record()
        n = run()
        e.record()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        ev.append(s.elapsed_time(e))
        wall.append((t1 - t0) * 1e3)
out = {"bs": bs, "batches": nb, "reps": reps, "events_ms": round(med(ev), 2), "wall_ms": round(med(wall), 2),
       "images_per_s": round(bs * nb / (med(wall) / 1e3), 1), "wall_min_max": [round(min(wall), 1), round(max(wall), 1)]}
if ios:
    out["segment"] = ios.segment_info()
    out["waited_ms_total"] = round(ios.paused_ms(), 1)
print(json.dumps(out))
