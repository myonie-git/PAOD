#!/usr/bin/env python3
"""t_room.py MIB [WINDOW_MS]: a guest that does not fit next to the engine asks it for room, inside one window.

Run with libpaod_guest.so preloaded on the engine's card (PAOD_GPU, PAOD_DIR). The engine must run with
libpaod_host.so and PAOD_SWAP=1. Writes the request (MIB) for every engine process that keeps a table in the
gate directory, takes a window, and inside it allocates MIB of device memory, fills it, reads a checksum, frees it.
Prints what the card's free memory did and how long each step took.
"""
import glob
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paod

need = int(sys.argv[1])
win_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 3000.0


def free_mb():
    f, _ = torch.cuda.mem_get_info()
    return f >> 20


torch.zeros(1, device="cuda")
torch.cuda.synchronize()
print(f"guest: the card has {free_mb()} MiB free; asking the engine for {need} MiB")
d = os.environ.get("PAOD_DIR", "/dev/shm/paod-gate")
for t in glob.glob(os.path.join(d, "lend-*.tbl")):
    pid = int(open(t).readline().split()[1])
    with open(os.path.join(d, f"swap-{pid}.req"), "w") as fh:
        fh.write(str(need))
w = paod.Window(win_ms, min_ms=win_ms / 3, timeout_s=60)
t0 = time.monotonic()
rc = w.begin()
t1 = time.monotonic()
if rc != 0:
    raise SystemExit(f"no window (rc {rc})")
f_in = free_mb()
x = torch.empty(need << 20, dtype=torch.uint8, device="cuda")
x.fill_(3)
s = int(x[::4096].sum())
torch.cuda.synchronize()
t2 = time.monotonic()
f_use = free_mb()
del x
torch.cuda.empty_cache()
torch.cuda.synchronize()
t3 = time.monotonic()
w.end()
t4 = time.monotonic()
print(f"guest: window after {1e3 * (t1 - t0):.0f} ms, granted {w.grant.length_ns / 1e6:.0f} ms; free in the window {f_in} MiB; "
      f"allocated and filled {need} MiB in {1e3 * (t2 - t1):.0f} ms (checksum {'ok' if s == 3 * ((need << 20) // 4096) else 'WRONG'}), "
      f"free then {f_use} MiB; freed in {1e3 * (t3 - t2):.0f} ms; window held {1e3 * (t4 - t1):.0f} ms; flags {w.report.flags:#x}")
time.sleep(1.5)
print(f"guest: 1.5 s later the card has {free_mb()} MiB free")
