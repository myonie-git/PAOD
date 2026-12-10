#!/usr/bin/env python3
"""t_lend.py owner|borrower FILE [DIR]: does lending work between two plain processes?

owner     (run with LD_PRELOAD=build/libpaod_host.so PAOD_LEND=1) brings every tensor of the safetensors FILE
          to the card the way a serving engine's loader does, reports the card's memory, waits for DIR/done.
borrower  takes the same FILE's tensors from the owner's memory (paod_lend.shared_safetensors), reports how many
          it got, how long it took and what the card's memory did; compares one tensor in full with the file; times a
          matrix product on a lent tensor and on a private copy of it; times the same product with a borrowed input.
"""
import os
import sys
import time

import torch

mode, f = sys.argv[1], sys.argv[2]
d = sys.argv[3] if len(sys.argv) > 3 else "."
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def used_mb():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1 << 20))


if mode == "owner":
    from safetensors import safe_open
    keep = {}
    t0 = time.monotonic()
    with safe_open(f, framework="pt") as so:
        for k in so.keys():
            keep[k] = so.get_tensor(k).to("cuda")
    torch.cuda.synchronize()
    print(f"owner: {len(keep)} tensors on the card in {time.monotonic() - t0:.1f} s; the card shows {used_mb()} MiB used", flush=True)
    open(os.path.join(d, "ready"), "w").close()
    for _ in range(3000):
        if os.path.exists(os.path.join(d, "done")):
            break
        time.sleep(0.1)
    print(f"owner: leaving; the card shows {used_mb()} MiB used", flush=True)
    sys.exit(0)

import paod_lend
from safetensors.torch import load_file

torch.zeros(1, device="cuda")
before = used_mb()
t0 = time.monotonic()
sh, st = paod_lend.shared_safetensors(f)
torch.cuda.synchronize()
t_map = time.monotonic() - t0
print(f"borrower: {st['shared']} tensors ({st['shared_bytes'] / 2**30:.2f} GiB) taken from the engine's memory in {t_map * 1e3:.0f} ms, "
      f"{st['missing']} not found ({st['missing_bytes'] / 2**20:.1f} MiB), {st['failed']} failed the check; "
      f"the card showed {before} MiB before, {used_mb()} MiB after", flush=True)
if not sh:
    sys.exit(1)
cpu = load_file(f)
name = max(sh, key=lambda k: sh[k].numel() if sh[k].dim() == 2 else 0)
w = sh[name]
same = bool(torch.equal(w, cpu[name].to("cuda")))
print(f"borrower: {name} {tuple(w.shape)} {w.dtype}: equal to the file in full: {same}")
own = cpu[name].to("cuda").float()
lent = w                                             # stays where it is; converted inside the timed product
x = torch.randn(w.shape[1], 64, device="cuda")


def timed(fn, n=20):
    fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(n):
        a = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append(time.perf_counter() - a)
    return sorted(t)[len(t) // 2] * 1e3


xb = x.to(w.dtype)
ownb = cpu[name].to("cuda")
print(f"borrower: product with the weight: private copy {timed(lambda: ownb @ xb):.3f} ms, the engine's copy {timed(lambda: lent @ xb):.3f} ms")
a_own = torch.randn(4096, 4096, device="cuda")
b_own = torch.randn(4096, 4096, device="cuda")
m0 = used_mb()
a_dum = paod_lend.dummy((4096, 4096), torch.float32)
b_dum = paod_lend.dummy((4096, 4096), torch.float32)
print(f"borrower: 4096x4096 product: inputs of its own {timed(lambda: a_own @ b_own):.3f} ms, borrowed inputs {timed(lambda: a_dum @ b_dum):.3f} ms; "
      f"borrowed inputs are finite: {bool(torch.isfinite(a_dum).all())}; taking them changed the card's memory by {used_mb() - m0} MiB "
      f"(two inputs of their own are {2 * 4096 * 4096 * 4 >> 20} MiB)")
open(os.path.join(d, "done"), "w").close()
