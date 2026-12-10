#!/usr/bin/env python3
"""An all-reduce between two cards with one process per card (torch.distributed over NCCL), measured without
windows or inside windows that cover both cards.

    t_allreduce.py direct [N]              no windows: N trials (default 100) after warm-up
    t_allreduce.py window [N] [TIMEOUT_S]  rank 0 runs paod.run_trials; PAOD_GPU names both cards ("UUID,UUID")

Rank 0 is this process (first visible card); rank 1 is a child process on the second card. Rank 0 holds the
windows. Rank 1 only works when rank 0 starts a trial (a counter in shared memory that rank 1 polls without
sleeping), so the GPU work of both ranks falls inside rank 0's windows. One trial: both ranks call all_reduce on a
tensor of SIZE float32 values (default 16777216 = 64 MB); the value is the wall time on rank 0 from the start
until both ranks have synchronized their cards, in ms. RANK1_CPU pins the child.
"""
import ctypes
import json
import multiprocessing as mp
import os
import sys
import time


def rank1(go, done, port, size, cpu):
    if cpu >= 0:
        os.sched_setaffinity(0, {cpu})
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=1, world_size=2)
    dev = torch.device("cuda:1")
    x = torch.ones(size, device=dev)
    last = 0
    with torch.no_grad():
        while True:
            g = go.value
            if g < 0:
                break
            if g != last:
                dist.all_reduce(x, op=dist.ReduceOp.MAX)
                torch.cuda.synchronize(dev)
                last = g
                done.value = g
    dist.destroy_process_group()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "direct"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    tmo = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
    size = int(os.environ.get("SIZE", str(1 << 24)))
    port = int(os.environ.get("DIST_PORT", "29517"))
    ctx = mp.get_context("spawn")
    go, done = ctx.Value(ctypes.c_long, 0, lock=False), ctx.Value(ctypes.c_long, 0, lock=False)
    child = ctx.Process(target=rank1, args=(go, done, port, size, int(os.environ.get("RANK1_CPU", "-1"))), daemon=True)
    child.start()
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=2)
    d0 = torch.device("cuda:0")
    x0 = torch.ones(size, device=d0)

    def one_trial():
        torch.cuda.synchronize(d0)
        t0 = time.perf_counter()
        k = go.value + 1
        go.value = k
        dist.all_reduce(x0, op=dist.ReduceOp.MAX)
        torch.cuda.synchronize(d0)
        while done.value != k:
            pass
        return (time.perf_counter() - t0) * 1e3

    out = {"mode": mode, "kind": "allreduce-2proc", "size": size, "ok": False}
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
                       unused=sum(1 for x in w if x["trials"] == 0), timing_s=round(time.time() - t0, 1), attach=rc)
        if v:
            q = lambda p: round(v[int(p * (len(v) - 1))], 4)
            out.update(median_ms=q(.5), p10_ms=q(.1), p90_ms=q(.9), min_ms=round(v[0], 4))
    go.value = -1
    child.join(timeout=20)
    print(json.dumps(out))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
