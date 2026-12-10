#!/usr/bin/env python3
"""An operator that runs on two cards at once, measured without windows or inside windows that cover both cards.

    t_twocard.py direct [N]              no windows: N trials (default 100) after warm-up
    t_twocard.py window [N] [TIMEOUT_S]  through paod.run_trials; PAOD_GPU names both cards ("UUID,UUID")

One trial (KIND=pipeline, the default): a matrix product on the first card, the result copied to the second card,
a product there, one value copied back. KIND=exchange: the two cards send each other a tensor and add what they
received (the shape of an all-reduce between two cards). SIZE = matrix side (default 2048, float32).
The value of a trial is the wall time from its first call until both cards are synchronized, in ms.
"""
import json
import os
import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "direct"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
tmo = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
kind = os.environ.get("KIND", "pipeline")
size = int(os.environ.get("SIZE", "2048"))
import torch

d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
torch.manual_seed(1)
x0 = torch.randn(size, size, device=d0)
x0 /= x0.norm()
x1 = torch.randn(size, size, device=d1)
x1 /= x1.norm()


def sync():
    torch.cuda.synchronize(d0)
    torch.cuda.synchronize(d1)


def op():
    if kind == "exchange":
        a = x0.to(d1, non_blocking=True)
        b = x1.to(d0, non_blocking=True)
        r0 = x0 + b
        r1 = x1 + a
        return r0, r1
    y = x0 @ x0
    z = y.to(d1)
    w = z @ z
    return w.sum().to(d0)


def one_trial():
    sync()
    t0 = time.perf_counter()
    op()
    sync()
    return (time.perf_counter() - t0) * 1e3


out = {"mode": mode, "kind": kind, "size": size, "ok": False}
with torch.no_grad():
    warm = [one_trial() for _ in range(8)]
    if mode == "direct":
        v = sorted(one_trial() for _ in range(n))
        out.update(ok=True, n=len(v))
    else:
        sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import paod

        rc = paod.attach(os.environ.get("PAOD_GPU"))
        paod.set_wait_spin_ms(float(os.environ.get("PAOD_SPIN_MS", "40")))
        t0 = time.time()
        r = paod.run_trials(one_trial, n, want_ms=float(os.environ.get("WANT_MS", "30")), discard_first=1, timeout_s=tmo,
                               est_ms=min(warm[-3:]) + 1.0)
        w = r["windows"]
        v = sorted(r["values"])
        out.update(ok=r["err"] is None, err=r["err"], n=len(v), windows=len(w),
                   revoked=sum(1 for x in w if x["flags"] & paod.WF_REVOKED),
                   dirty=sum(1 for x in w if x["flags"] & ~(paod.WF_REVOKED | 0x100)),
                   unused=sum(1 for x in w if x["trials"] == 0), timing_s=round(time.time() - t0, 1), attach=rc,
                   lens=[round(x["len_ms"], 1) for x in w[:3]])
    if v:
        q = lambda p: round(v[int(p * (len(v) - 1))], 4)
        out.update(median_ms=q(.5), p10_ms=q(.1), p90_ms=q(.9), min_ms=round(v[0], 4))
print(json.dumps(out))
