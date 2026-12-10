#!/usr/bin/env python3
"""A burst test written against the ordinary window interface, for the cards of a training job that lends its waits.

    paod-run --gpu N [--timeout S] -- python guest_paod.py OUT.json

The three operations and the trial of guest.py (a 32 MiB fill, then the operation between two CUDA events), but the
windows are asked for with paod.run_trials, as any measurement program under the daemon does: the program does not
know whether a window is a wait of the training job or the arbiter's gate. It writes down which it was.

  G_N          readings per operation and round (150); rounds go on until SIGTERM
  G_OPS        which of the operations, in this order (default: matmul_4096,attn_proj,gelu_micro). A wait of a
               data-parallel job is lent in short leases (PP2_SLACK_GRACE_US, 4 ms), so on a slow card leave out the
               operations whose trial does not fit: on an RTX 2080 Ti matmul_4096 takes 3.1 ms
  G_BATCH      readings asked for per run_trials call (10): the duty file is looked at between calls
  G_DUTY_FILE  ask for windows only while this file exists (train_ddp2.py --duty-file switches it: the same training
               run is its own control)
  G_READY, G_GO  write READY when set up, start when GO exists
  G_SECONDS    stop by itself after this long (for the reference run on an idle card)

OUT: {"ops": {name: [[round, ms], ...]}, "windows": [[epoch, op, source, flags, trials, len_ms, wait_ms, used_ms], ...],
"errs": {...}, "hint_ms": {...}, "stats": paod.stats(), "bubble": paod.bubble_info()}; source 1 = a wait.
"""
import gc, json, os, signal, sys, time
sys.path.insert(0, os.environ.get("PAOD_HOME") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import torch
import torch.nn as nn
import paod

out = sys.argv[1]
N = int(os.environ.get("G_N", "150")); BATCH = int(os.environ.get("G_BATCH", "10"))
DUTY = os.environ.get("G_DUTY_FILE", ""); READY = os.environ.get("G_READY", ""); GO = os.environ.get("G_GO", "")
SECONDS = float(os.environ.get("G_SECONDS", "0"))
dev = torch.device("cuda:0")
l2 = torch.empty((32 * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
a1 = torch.randn((4096, 4096), dtype=torch.float16, device=dev); b1 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
a2 = torch.randn((2048, 4096), dtype=torch.float16, device=dev); b2 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
x3 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
gelu = nn.GELU()
ops = {"matmul_4096": lambda: torch.matmul(a1, b1), "attn_proj": lambda: torch.matmul(a2, b2), "gelu_micro": lambda: gelu(x3)}
if os.environ.get("G_OPS"):
    ops = {k: ops[k] for k in os.environ["G_OPS"].split(",")}
for fn in ops.values():
    for _ in range(10):
        fn()
torch.cuda.synchronize()
s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)


def trial(fn):
    l2.fill_(42)
    s_ev.record(); fn(); e_ev.record()
    torch.cuda.synchronize()
    return s_ev.elapsed_time(e_ev)


# what one trial takes in steady state, wall time, before any window: the size of the first request
hint = {}
for name, fn in ops.items():
    ts = []
    for _ in range(8):
        t0 = time.perf_counter_ns(); trial(fn); ts.append((time.perf_counter_ns() - t0) / 1e6)
    hint[name] = min(ts)
res = {"ops": {k: [] for k in ops}, "windows": [], "errs": {}, "hint_ms": hint}
stop = []


def dump(*_):
    res["stats"] = paod.stats(); res["bubble"] = paod.bubble_info()
    json.dump(res, open(out, "w"))
    if _:
        os._exit(0)


signal.signal(signal.SIGTERM, dump)
gc.collect(); gc.freeze(); gc.disable()          # a full collection inside a window overruns it (see guest.py)
if READY:
    open(READY, "w").write("READY")
while GO and not os.path.exists(GO):
    time.sleep(0.005)
t_stop = time.monotonic() + SECONDS if SECONDS else None
rnd = 0
while t_stop is None or time.monotonic() < t_stop:
    for name, fn in ops.items():
        r, got = res["ops"][name], 0
        while got < N and (t_stop is None or time.monotonic() < t_stop):
            if DUTY and not os.path.exists(DUTY):
                time.sleep(0.02)
                continue
            x = paod.run_trials(lambda: trial(fn), min(BATCH, N - got), est_ms=hint[name], timeout_s=5.0, prime_outside=False)
            now = time.time()
            r.extend([rnd, v] for v in x["values"])
            got += len(x["values"])
            res["windows"].extend([round(now, 4), name, w.get("source", 0), w["flags"], w["trials"], round(w["len_ms"], 3),
                                   round(w["wait_ms"], 3), round(w.get("used_ms", 0.0), 3)] for w in x["windows"])
            if x["err"]:
                res["errs"][x["err"][:60]] = res["errs"].get(x["err"][:60], 0) + 1
    rnd += 1
dump()
