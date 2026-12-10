#!/usr/bin/env python3
"""t_uvm.py hog|job: can a job whose memory does not fit next to a service still run, by letting the driver page it?

With "managed" memory the driver moves pages between the card and the host on demand, so a process may allocate more
than the card has free. PyTorch can be given another allocator at start; ALLOC_SO is a small library whose allocation
function is cudaMallocManaged. Nothing in the job's own code changes.

  hog  the stand-in for a service: takes HOG_GB of ordinary (not pageable) memory and holds it for SECS seconds.
  job  allocates JOB_GB in PIECE_GB tensors and runs a matrix product inside each of them in turn, ROUNDS times over
       all of them. With ALLOC_SO set the memory is managed; without, ordinary. Prints whether the allocation worked,
       the time per product in the first round (pages arrive) and in later rounds, and what the card shows as used.

Environment: HOG_GB (19), SECS (120), JOB_GB (8), PIECE_GB (1), ROUNDS (3), ALLOC_SO.
"""
import json
import os
import sys
import time

import torch

mode = sys.argv[1]
dev = torch.device("cuda")


def used_mb():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1 << 20))


if mode == "hog":
    gb = float(os.environ.get("HOG_GB", "19"))
    t = torch.empty(int(gb * (1 << 30)), dtype=torch.uint8, device=dev)
    t.fill_(1)
    torch.cuda.synchronize()
    print(json.dumps({"hog_gb": gb, "card_used_mb": used_mb()}), flush=True)
    grow = float(os.environ.get("GROW_GB", "0"))
    if grow:
        # later the service needs more: does it get it although a job's pageable memory has filled the card?
        time.sleep(float(os.environ.get("GROW_AFTER_S", "30")))
        before = used_mb()
        t0 = time.monotonic()
        try:
            t2 = torch.empty(int(grow * (1 << 30)), dtype=torch.uint8, device=dev)
            t2.fill_(2)
            torch.cuda.synchronize()
            print(json.dumps({"grow_gb": grow, "got_it": True, "took_ms": round((time.monotonic() - t0) * 1e3, 1),
                              "card_used_before_mb": before, "card_used_after_mb": used_mb()}), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"grow_gb": grow, "got_it": False, "error": repr(e)[:160], "card_used_before_mb": before}), flush=True)
    time.sleep(float(os.environ.get("SECS", "120")))
    sys.exit(0)

so = os.environ.get("ALLOC_SO")
if so:
    torch.cuda.memory.change_current_allocator(torch.cuda.memory.CUDAPluggableAllocator(so, "pd_managed_alloc", "pd_managed_free"))
t_job0 = time.monotonic()
job_gb = float(os.environ.get("JOB_GB", "8"))
piece = float(os.environ.get("PIECE_GB", "1"))
rounds = int(os.environ.get("ROUNDS", "3"))
out = {"managed": bool(so), "job_gb": job_gb, "card_used_before_mb": used_mb()}
m = 4096                                   # three 4096 x 4096 float matrices = 192 MB touched per product
pieces = []
try:
    for _ in range(int(job_gb / piece)):
        pieces.append(torch.empty(int(piece * (1 << 30) / 4), dtype=torch.float32, device=dev))
    torch.cuda.synchronize()
    out["allocated"] = True
except Exception as e:  # noqa: BLE001
    out["allocated"] = False
    out["error"] = repr(e)[:160]
    print(json.dumps(out))
    sys.exit(1)
out["card_used_after_alloc_mb"] = used_mb()
k = m * m
per_round = []
for r in range(rounds):
    ts = []
    for p in pieces:
        a, b, c = p[:k].view(m, m), p[k:2 * k].view(m, m), p[2 * k:3 * k].view(m, m)
        t0 = time.monotonic()
        if r == 0:
            if os.environ.get("TOUCH_ALL"):
                p.fill_(0.0)                   # the whole piece becomes resident: the job really uses all it asked for
            a.fill_(0.5)
            b.fill_(0.25)
        torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        ts.append((time.monotonic() - t0) * 1e3)
    per_round.append(round(sorted(ts)[len(ts) // 2], 2))
    if os.environ.get("ROUND_SLEEP_S"):
        time.sleep(float(os.environ["ROUND_SLEEP_S"]))
out["product_ms_median_per_round"] = per_round
out["check"] = sorted({round(float(p[2 * k].item()), 3) for p in pieces})          # every piece: 4096 * 0.5 * 0.25 = 512
out["card_used_end_mb"] = used_mb()
out["wall_s"] = round(time.monotonic() - t_job0, 2)
if os.environ.get("PAOD_HOME"):          # run under the guest library (PAOD_PAGEABLE=1, perhaps PAOD_SEGMENT=1)
    sys.path.insert(0, os.environ["PAOD_HOME"])
    import paod
    out["managed"] = out["managed"] or paod.pageable_info()["allocations"] > 0
    out["paging"] = paod.paging_info()
    out["segment"] = paod.segment_info()
    out["waited_s"] = round(paod.paused_ms() / 1e3, 2)
if os.environ.get("OUT_JSON"):
    json.dump(out, open(os.environ["OUT_JSON"], "w"))
print(json.dumps(out))
