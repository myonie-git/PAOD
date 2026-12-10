#!/usr/bin/env python3
"""t_paged.py: does the guest library notice when pageable memory of the guest is moved during a window?

Run through t_paged.sh (arbiter on an idle card, this program preloaded with PAOD_PAGEABLE=1). The program holds
JOB_GB of pageable memory in 1 GiB pieces; a "product" multiplies two 4096 x 4096 matrices that lie in one piece
(192 MB touched). Each step runs in a window of its own and prints whether the library marked the window as paged:

  first touch   a product in memory that was never touched: the pages appear on the card inside the window
  again         the same product: nothing has to move
  resident      a product in another piece, after every piece was filled outside windows
  -- a second process (t_uvm.py hog, ordinary memory, not preloaded) now takes all of the card but LEAVE_GB; the driver
     pushes this program's pages to host memory to make room --
  after push    one product per piece: the pages have to come back
  second pass   the same products again
  run_trials    20 trials of a product in a region not used since the push: the paged window is dropped, the rest is
                clean
  too big       trials that sweep TOO_BIG_GB of the pieces (more than fits next to the hog): every window is paged and
                run_trials gives up with a message instead of returning times with paging in them

Environment: JOB_GB (6), LEAVE_GB (2.0), TOO_BIG_GB (3), PY (python for the hog, default sys.executable).
"""
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paod  # noqa: E402

dev = torch.device("cuda")
m = 4096
k = m * m
job_gb = int(os.environ.get("JOB_GB", "6"))
leave_gb = float(os.environ.get("LEAVE_GB", "2.0"))
too_big = int(os.environ.get("TOO_BIG_GB", "3"))


def card_mb():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1 << 20)), round(total / (1 << 20))


def product(p, region=0):
    o = region * 3 * k
    a, b, c = p[o:o + k].view(m, m), p[o + k:o + 2 * k].view(m, m), p[o + 2 * k:o + 3 * k].view(m, m)
    torch.matmul(a, b, out=c)
    torch.cuda.synchronize()


def in_window(fn, want_ms=40.0):
    w = paod.Window(want_ms, 0.0, timeout_s=30)
    if w.begin() != 0:
        return {"rc": w.rc}
    t0 = time.perf_counter()
    fn()
    ms = (time.perf_counter() - t0) * 1e3
    w.end()
    return {"paged": w.paged, "clean": w.clean, "flags": hex(w.report.flags), "ms": round(ms, 2)}


def show(name, r):
    print(json.dumps({"step": name, **r}), flush=True)


torch.zeros(1, device=dev)
pieces = [torch.empty(1 << 28, dtype=torch.float32, device=dev) for _ in range(job_gb)]       # 1 GiB each, untouched
torch.cuda.synchronize()
show("start", {"pageable": paod.pageable_info(), "paging": paod.paging_info(), "card_used_mb": card_mb()[0]})
if not paod.paging_info()["available"]:
    sys.exit("the driver's page counters are not available: nothing to test")

show("first touch", in_window(lambda: product(pieces[0])))
show("again", in_window(lambda: product(pieces[0])))
for p in pieces:
    p.fill_(0.5)
torch.cuda.synchronize()
show("resident", in_window(lambda: product(pieces[1])))
before = paod.paging_info()

used, total = card_mb()
hog_gb = round((total - leave_gb * 1024) / 1024 - 0.6, 2)          # 0.6 GiB: the two processes' own (ordinary) overhead
env = {k_: v for k_, v in os.environ.items() if k_ != "LD_PRELOAD" and not k_.startswith("PAOD_")}
env.update(HOG_GB=str(hog_gb), SECS="600")
hog = subprocess.Popen([os.environ.get("PY", sys.executable), os.path.join(os.path.dirname(os.path.abspath(__file__)), "t_uvm.py"), "hog"],
                       env=env, stdout=subprocess.PIPE, text=True)
try:
    line = hog.stdout.readline().strip()
    after = paod.paging_info()
    show("hog", {"hog": json.loads(line) if line.startswith("{") else line, "card_used_mb": card_mb()[0],
                 "pushed_out_mb": round(after["out_mb"] - before["out_mb"]), "inside_windows_mb": after["out_mb_windows"]})
    r1 = [in_window(lambda p=p: product(p)) for p in pieces]
    show("after push", {"paged": [x.get("paged") for x in r1], "ms": [x.get("ms") for x in r1]})
    r2 = [in_window(lambda p=p: product(p)) for p in pieces]
    show("second pass", {"paged": [x.get("paged") for x in r2], "ms": [x.get("ms") for x in r2]})

    def trial():
        t0 = time.perf_counter()
        product(pieces[2], region=1)                              # filled before the push, not used since
        return (time.perf_counter() - t0) * 1e3

    r = paod.run_trials(trial, 20, want_ms=40.0, discard_first=0, timeout_s=120)
    v = sorted(r["values"])
    show("run_trials", {"n": len(v), "err": r["err"], "paged_windows_dropped": r["paged"],
                        "median_ms": round(v[len(v) // 2], 3) if v else None, "max_ms": round(v[-1], 3) if v else None,
                        "windows": len(r["windows"])})

    def sweep():
        t0 = time.perf_counter()
        for p in pieces[:too_big]:
            p.add_(1.0)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    t0 = time.time()
    r = paod.run_trials(sweep, 5, want_ms=40.0, discard_first=0, timeout_s=300, paged_limit=3)
    show("too big", {"n": len(r["values"]), "err": r["err"], "paged_windows_dropped": r["paged"],
                     "took_s": round(time.time() - t0, 1)})
    show("end", {"paging": paod.paging_info(), "stats": paod.stats()})
finally:
    hog.terminate()
    hog.wait(timeout=30)
