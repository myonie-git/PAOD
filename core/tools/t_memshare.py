#!/usr/bin/env python3
"""t_memshare.py owner|borrower DIR: can one process use GPU memory that another process owns, without copying it?

owner     allocates GB gigabytes on the card (the stand-in for a service's reserved pool), fills them with a pattern,
          exports the allocation (CUDA IPC, through PyTorch) into DIR/handle.pkl and waits for DIR/done; then checks what
          the borrower wrote and reports how much memory the card shows as used.
borrower  opens the handle, checks the owner's pattern, times a matrix product whose operands and result lie in the
          borrowed memory against the same product in memory of its own, writes a mark for the owner, and reports how
          much memory the card shows as used.

Environment: GB (2).
"""
import os
import pickle
import sys
import time

import torch
from torch.multiprocessing import reductions

mode, d = sys.argv[1], sys.argv[2]
gb = float(os.environ.get("GB", "2"))
n = int(gb * (1 << 30) / 4)
dev = torch.device("cuda")


def used_mb():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1 << 20))


if mode == "owner":
    t = torch.arange(n, dtype=torch.float32, device=dev)
    torch.cuda.synchronize()
    _, args = reductions.reduce_tensor(t)
    pickle.dump(args, open(os.path.join(d, "handle.pkl"), "wb"))
    print(f"owner: {gb:g} GB allocated and exported; the card shows {used_mb()} MiB used", flush=True)
    for _ in range(600):
        if os.path.exists(os.path.join(d, "done")):
            break
        time.sleep(0.1)
    torch.cuda.synchronize()
    print(f"owner: after the borrower: element 7 is {t[7].item():.0f} (the borrower wrote 424242), "
          f"element 8 is {t[8].item():.0f} (untouched, 8); the card shows {used_mb()} MiB used", flush=True)
    sys.exit(0)

x = torch.zeros(1, device=dev)
base = used_mb()
for _ in range(300):
    if os.path.exists(os.path.join(d, "handle.pkl")):
        break
    time.sleep(0.1)
time.sleep(0.3)
t0 = time.monotonic()
t = reductions.rebuild_cuda_tensor(*pickle.load(open(os.path.join(d, "handle.pkl"), "rb")))
torch.cuda.synchronize()
t_map = (time.monotonic() - t0) * 1e3
ok = t[123456].item() == 123456.0
print(f"borrower: opened {gb:g} GB of the owner's memory in {t_map:.1f} ms; the owner's pattern is there: {ok}; "
      f"the card showed {base} MiB used before (owner + this process), {used_mb()} MiB after opening", flush=True)
m = 4096
k = m * m
a, b, c = t[:k].view(m, m), t[k:2 * k].view(m, m), t[2 * k:3 * k].view(m, m)


def bench(a, b, out):
    for _ in range(5):
        torch.matmul(a, b, out=out)
    torch.cuda.synchronize()
    ts = []
    for _ in range(30):
        t0 = time.monotonic()
        torch.matmul(a, b, out=out)
        torch.cuda.synchronize()
        ts.append((time.monotonic() - t0) * 1e3)
    return sorted(ts)[len(ts) // 2]


a.normal_()
b.normal_()
shared_ms = bench(a, b, c)
a2, b2, c2 = (torch.randn(m, m, device=dev) for _ in range(3))
own_ms = bench(a2, b2, c2)
print(f"borrower: a {m}x{m} matrix product, operands and result in the borrowed memory {shared_ms:.3f} ms, "
      f"in its own memory {own_ms:.3f} ms; the card shows {used_mb()} MiB used", flush=True)
t[7] = 424242.0
torch.cuda.synchronize()
open(os.path.join(d, "done"), "w").write("1")
time.sleep(1.0)
