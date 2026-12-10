#!/usr/bin/env python3
"""t_fault_guest.py MODE [ARG]: a guest that goes wrong in a chosen way while it holds a window, next to a real service.

Run with libpaod_guest.so preloaded on the service's card. It first works normally for a few seconds (a matrix
product in each window), then:
  normal    keeps working normally for ARG seconds (default 20)
  kill      is killed (SIGKILL) inside a window, with its work on the card
  abort     aborts inside a window (SIGABRT: a core dump where the system writes one)
  oob       launches a kernel that writes far outside its array (a memory fault on the card)
  assert    makes a kernel hit a device-side assertion (index out of range)
  spin      launches a kernel that never ends, inside a window
  long      launches one product that runs for seconds, inside a window
  oom       allocates device memory until the driver refuses, holds it ARG seconds (default 10), then leaves normally
  fill      allocates all free device memory but ARG MiB (default 64) and holds it for 25 s
Prints one line before the fault, so that the time of the fault is known.
"""
import os
import resource
import signal
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paod

mode = sys.argv[1]
arg = float(sys.argv[2]) if len(sys.argv) > 2 else None
torch.zeros(1, device="cuda")
a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")


def free_mb():
    f, _ = torch.cuda.mem_get_info()
    return f >> 20


def normal(seconds):
    t_end, n, clean = time.monotonic() + seconds, 0, 0
    while time.monotonic() < t_end:
        with paod.Window(15, min_ms=8, timeout_s=10) as w:
            if w.granted:
                (a @ b).sum().item()
                n += 1
        clean += bool(w.clean)
        time.sleep(0.05)
    return n, clean


if mode == "normal":                                 # the comparison: a guest that behaves
    n, clean = normal(float(arg or 20.0))
    print(f"guest[normal]: {n} windows, {clean} clean", flush=True)
    sys.exit(0)
n, clean = normal(4.0)
print(f"guest[{mode}] pid {os.getpid()}: {n} normal windows ({clean} clean); fault at {time.time():.3f}", flush=True)
if mode in ("oom", "fill"):
    keep, step = [], 256 << 20
    if mode == "fill":
        left = int(arg if arg is not None else 64)
        while free_mb() - left > 8:
            keep.append(torch.empty(min(step, (free_mb() - left) << 20), dtype=torch.uint8, device="cuda"))
    else:
        try:
            while True:
                keep.append(torch.empty(step, dtype=torch.uint8, device="cuda"))
        except RuntimeError as e:                    # torch.OutOfMemoryError
            print(f"guest[{mode}]: the driver refused after {len(keep) * step >> 20} MiB: {str(e)[:70]!r}", flush=True)
    for k in keep:
        k.fill_(1)
    torch.cuda.synchronize()
    print(f"guest[{mode}]: holding {sum(k.numel() for k in keep) >> 20} MiB, {free_mb()} MiB free on the card", flush=True)
    t_end = time.monotonic() + (25.0 if mode == "fill" else (arg or 10.0))
    while time.monotonic() < t_end:
        with paod.Window(15, min_ms=8, timeout_s=10) as w:
            if w.granted:
                (a @ b).sum().item()
        time.sleep(0.05)
    print(f"guest[{mode}]: leaving normally", flush=True)
    sys.exit(0)

v = torch.ones(1024, device="cuda")
if mode in ("oob", "spin"):
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    from numba import cuda

    @cuda.jit
    def k_oob(x, where):
        x[where] = 1.0

    @cuda.jit
    def k_spin(x):
        i = 0
        while x[0] == x[0]:
            i += 1
        x[1] = i

    d = cuda.as_cuda_array(v)
    if mode == "oob":
        k_oob[1, 1](d, 5)                            # compile and run once correctly, outside the faulty window
        cuda.synchronize()
resource.setrlimit(resource.RLIMIT_CORE, (256 << 20, 256 << 20))
w = paod.Window(15, min_ms=8, timeout_s=10)
w.begin()
c = a @ b                                            # work of ours is on the card
if mode == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
elif mode == "abort":
    os.abort()
elif mode == "oob":
    k_oob[1, 1](d, 1 << 40)
    cuda.synchronize()
elif mode == "assert":
    idx = torch.full((16,), 10 ** 6, device="cuda")
    print(v[idx].sum().item())
elif mode == "spin":
    k_spin[1, 1](d)
    cuda.synchronize()
elif mode == "long":
    n_big = int(arg or 14000)
    x = torch.randn(n_big, n_big, device="cuda")
    t0 = time.monotonic()
    (x @ x).sum().item()
    print(f"guest[long]: the product took {time.monotonic() - t0:.2f} s", flush=True)
w.end()
print(f"guest[{mode}]: the faulty step returned; window flags {w.report.flags:#x}", flush=True)
