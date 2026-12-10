"""A stand-in host for smoke tests: one thread that keeps the GPU busy, one short step after another.
Each step is a few kernels and a blocking copy of one value back to the CPU (the same shape, seen from
the driver, as a decode step). Prints the step-time distribution so a held step is visible.

  t_hostloop.py SECONDS [N]        N = matrix size (default 2048)
"""
import sys
import time

import torch

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
# HOST_ON_S / HOST_OFF_S: work for ON seconds, rest for OFF seconds, and so on (a service whose load comes and goes,
# so that the state of the card drifts); default: work all the time
import os
on_s, off_s = float(os.environ.get("HOST_ON_S", "0")), float(os.environ.get("HOST_OFF_S", "0"))
x = torch.randn(n, n, device="cuda")
x = x / x.norm()
torch.cuda.synchronize()
for _ in range(20):
    (x @ x).sum().item()
t_end = time.perf_counter() + secs
ts = []
while True:
    t0 = time.perf_counter()
    y = x @ x
    y = torch.relu(y) + x
    s = y.sum().item()
    t1 = time.perf_counter()
    ts.append(t1 - t0)
    if t1 >= t_end:
        break
    if on_s > 0 and off_s > 0 and (t1 - (t_end - secs)) % (on_s + off_s) >= on_s:
        time.sleep(min(off_s, 0.05))
ts.sort()
k = len(ts)
print(f"steps {k} mean {1e3 * sum(ts) / k:.3f} ms p50 {1e3 * ts[k // 2]:.3f} p99 {1e3 * ts[int(k * .99)]:.3f} "
      f"max {1e3 * ts[-1]:.3f} ms; steps over 5 ms: {sum(1 for t in ts if t > 5e-3)}", flush=True)
