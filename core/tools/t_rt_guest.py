#!/usr/bin/env python3
"""One KernelBench operator measured through paod.run_trials, with the steps of a benchmark harness
(5 warm-up calls, empty_cache, 100 trials with the first discarded), printing how the windows were used.
    paod-run --gpu N -- python t_rt_guest.py OP.py [TIMEOUT_S]
"""
import json
import os
import sys
import time

op = sys.argv[1]
tmo = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
t_start = time.time()
import torch

sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paod

dev = torch.device("cuda:0")
ctx = {}
exec(compile(open(op).read(), op, "exec"), ctx)
out = {"op": os.path.basename(op)[:28], "ok": False}
with torch.no_grad():
    torch.manual_seed(42); torch.cuda.manual_seed(42)
    inputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in ctx["get_inputs"]()]
    torch.manual_seed(42); torch.cuda.manual_seed(42)
    init = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in ctx["get_init_inputs"]()]
    model = ctx["Model"](*init).to(dev)
    torch.cuda.synchronize(dev)
    warm = []
    for _ in range(5):
        t_w = time.perf_counter()
        model(*inputs)
        torch.cuda.synchronize(dev)
        warm.append(time.perf_counter() - t_w)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    rc = paod.attach(os.environ.get("PAOD_GPU"))
    paod.set_wait_spin_ms(float(os.environ.get("PAOD_SPIN_MS", "40")))

    def one_trial():
        torch.cuda.synchronize(dev)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device=dev)
        dummy.fill_(42)
        del dummy
        s.record()
        model(*inputs)
        e.record()
        torch.cuda.synchronize(dev)
        return s.elapsed_time(e)

    t0 = time.time()
    kw = {}                                       # as a harness would, when the library takes it
    if "est_ms" in paod.run_trials.__code__.co_varnames and os.environ.get("T_RT_NO_HINT") != "1":
        kw["est_ms"] = min(warm[-3:]) * 1e3 + 1.0
    r = paod.run_trials(one_trial, 100, want_ms=30.0, discard_first=1, timeout_s=tmo, **kw)
    w = r["windows"]
    v = sorted(r["values"])
    out.update(ok=r["err"] is None, err=r["err"], n=len(v), median_ms=round(v[len(v) // 2], 4) if v else None,
               windows=len(w), revoked=sum(1 for x in w if x["flags"] & paod.WF_REVOKED),
               unused=sum(1 for x in w if x["trials"] == 0), not_granted=r.get("not_granted"),
               primed=r.get("primed"), relaxed=r.get("relaxed"), first_ms=round(r["first_ms"], 1) if r.get("first_ms") else None,
               hint_ms=round(r["hint_ms"], 1) if r.get("hint_ms") else None,
               wall_ms=round(sorted(x["len_ms"] for x in w)[len(w) // 2], 1) if w else None,
               lens=[round(x["len_ms"], 1) for x in w[:4]], timing_s=round(time.time() - t0, 1), attach=rc)
pg = paod.pageable_info() if hasattr(paod, "pageable_info") else {"allocations": 0}
if pg["allocations"]:
    out["pageable_mb"] = round(pg["bytes"] / (1 << 20))          # PAOD_PAGEABLE=1: this guest's memory was pageable
    if hasattr(paod, "paging_info"):                          # did the driver move its pages, and inside windows?
        out["paging"] = paod.paging_info()
        if "r" in dir():
            out["paged_windows_dropped"] = r.get("paged")
print(json.dumps(out))
