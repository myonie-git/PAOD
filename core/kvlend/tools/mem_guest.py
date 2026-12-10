#!/usr/bin/env python3
"""A test command that needs a lot of device memory: allocates MIB, fills it, then multiplies matrices for SECONDS.
  mem_guest.py MIB SECONDS DONE_FILE        MEM_GUEST_IDLE=1: holds the memory without computing"""
import os, sys, time
import torch
mib, sec, done = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
att = os.environ.get("PAOD_ATTEMPT")
t0 = time.time()
buf = torch.empty(mib * 262144, dtype=torch.int32, device="cuda")
buf.fill_(int(att or 0))
torch.cuda.synchronize()
print(f"mem_guest attempt {att} pid {os.getpid()}: allocated and filled {mib} MiB in {time.time() - t0:.2f} s", flush=True)
a = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
b = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
t1, n, last = time.time(), 0, time.time()
idle = os.environ.get("MEM_GUEST_IDLE") == "1"
while time.time() - t1 < sec:
    if idle:
        time.sleep(0.1)
        continue
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    n += 20
    if time.time() - last >= 5:
        print(f"mem_guest attempt {att}: {n} products, {time.time() - t1:.0f} s", flush=True)
        last = time.time()
ok = bool((buf[:: 1 << 20] == int(att or 0)).all().item())
with open(done, "a") as f:
    f.write(f"attempt {att} done: {n} products in {time.time() - t1:.1f} s, memory intact {ok}\n")
print(f"mem_guest attempt {att} done, memory intact {ok}", flush=True)
