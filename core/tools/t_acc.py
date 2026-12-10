#!/usr/bin/env python3
"""An accuracy-style test as a separate program: ResNet-50 (fixed random weights) classifies BATCHES batches of BS
fixed random images; "accuracy" is the share of images whose class equals a fixed pseudo-label. What matters here is
not the number but that it is the SAME whether the program runs alone, next to a service, or in segmented mode
(PAOD_SEGMENT=1 with the guest library preloaded): the program prints a hash of every class it predicted and a hash
of the raw scores, bit for bit. Run unchanged in all three ways.
BS (default 32), BATCHES (default 40). Prints one JSON line with the two hashes, the accuracy and the wall time.
"""
import hashlib
import json
import os
import sys
import time

import torch
import torchvision

bs = int(os.environ.get("BS", "32"))
nb = int(os.environ.get("BATCHES", "40"))
dev = torch.device("cuda:0")
torch.manual_seed(1)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
model = torchvision.models.resnet50(weights=None).to(dev).eval()
g = torch.Generator().manual_seed(2)
ios = None
if os.environ.get("PAOD_SEGMENT") == "1":
    sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import paod as ios

h_cls, h_raw = hashlib.sha256(), hashlib.sha256()
right = total = 0
t0 = time.time()                      # wall time on purpose: how long the user waits, waits for windows included
with torch.no_grad():
    for i in range(nb):
        x = torch.randn(bs, 3, 224, 224, generator=g)
        y = model(x.to(dev)).float().cpu()
        cls = y.argmax(1)
        h_cls.update(cls.numpy().tobytes())
        h_raw.update(y.numpy().tobytes())
        label = torch.randint(0, 1000, (bs,), generator=g)
        right += int((cls == label).sum())
        total += bs
out = {"images": total, "accuracy": round(right / total, 5), "classes_sha": h_cls.hexdigest()[:16], "scores_sha": h_raw.hexdigest()[:16],
       "wall_s": round(time.time() - t0, 2)}
if ios:
    out["segment"] = ios.segment_info()
    out["waited_s"] = round(ios.paused_ms() / 1e3, 2)
print(json.dumps(out))
