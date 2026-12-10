#!/usr/bin/env python3
"""CPU-only 4-stage 1F1B driver for the ppb2 logic, on the mock NCCL/CUDA (mock_gpu.c).

  mock_pp.py train OUT_DIR N_STEPS F_MS B_MS [--split] [--megatron-order] [--stagger-ms X]
  mock_pp.py guest SLOT SECONDS OUT_JSON [--die-after-windows K]

train: starts 4 rank processes (each with MOCK_DEV=rank).  The schedule, the grouping of sends and
receives, and the step-start barrier (an all-reduce) copy test_pp_1f1b.py.  --split runs the P2P on a
communicator split from the world one, created at the first P2P use after a per-rank delay of
rank*stagger ms (the "freshly created communicator" case of problem 1).  --megatron-order puts the
receive before the send in send+receive groups on odd ranks (Megatron's _p2p_ops order).
Writes OUT_DIR/rank{r}.json with step times.
guest: waits for windows on SLOT, "works" in 1 ms sleeps while the remaining time allows, as a
real guest's loop does; --die-after-windows K kills itself with SIGKILL inside window K.
"""
import ctypes, json, os, signal, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_CORE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# Set by the runners: the mock driver's directory (libnccl.so.2, libcuda.so.1) and the library under test.
MOCK_DIR = os.environ.get("PPB2_MOCK_DIR", os.path.join(_CORE, "build", "ppb2-mock"))
PPB2_LIB = os.environ.get("PPB2_LIB", os.path.join(_CORE, "build", "libppb2.so"))


def rank_main(rank, out_dir, n_steps, F, B, split, mega, stagger):
    ctypes.CDLL(os.path.join(MOCK_DIR, "libnccl.so.2"), mode=ctypes.RTLD_GLOBAL)
    G = ctypes.CDLL(None)          # global lookup: the LD_PRELOADed interposer comes first
    M = ctypes.CDLL(os.path.join(MOCK_DIR, "libnccl.so.2"))
    M.mock_compute.argtypes = [ctypes.c_uint64]
    world = 4
    class UID(ctypes.Structure):
        _fields_ = [("internal", ctypes.c_char * 128)]
    uid = UID()
    uid.internal = b"WORLDID" + os.environ.get("MOCK_SHM", "/x").encode()[-8:]
    comm = ctypes.c_void_p()
    G.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, UID, ctypes.c_int]
    vp, sz, ci = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    G.ncclSend.argtypes = [vp, sz, ci, ci, vp, vp]
    G.ncclRecv.argtypes = [vp, sz, ci, ci, vp, vp]
    G.ncclAllReduce.argtypes = [vp, vp, sz, ci, ci, vp, vp]
    assert G.ncclCommInitRank(ctypes.byref(comm), world, uid, rank) == 0
    p2pcomm = [None]

    def pc():
        if p2pcomm[0] is None:
            if split:
                time.sleep(rank * stagger / 1000.0)
                nc = ctypes.c_void_p()
                G.ncclCommSplit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
                assert G.ncclCommSplit(comm, 0, rank, ctypes.byref(nc), None) == 0
                p2pcomm[0] = nc
            else:
                p2pcomm[0] = comm
        return p2pcomm[0]

    def send(peer):
        G.ncclSend(None, ctypes.c_size_t(1), 0, peer, pc(), None)

    def recv(peer):
        G.ncclRecv(None, ctypes.c_size_t(1), 0, peer, pc(), None)

    def group(ops):
        G.ncclGroupStart()
        for o, p in ops:
            (send if o == "s" else recv)(p)
        G.ncclGroupEnd()

    def sr(send_peer, recv_peer):
        if mega and rank % 2 == 1:
            group([("r", recv_peer), ("s", send_peer)])
        else:
            group([("s", send_peer), ("r", recv_peer)])

    pattern = os.environ.get("MOCK_PATTERN", "")
    if pattern == "dp":
        # data parallelism (r8 test): per step a forward of F ms, then a backward of B ms in K pieces, each followed by
        # one gradient all-reduce (bucket sizes 4M, 8M x (K-2), 54M elements: DDP-like, the same in every step), an
        # optimizer step of 1 ms and a sync.  No P2P at all.  MOCK_DP_SLOW: factor of rank 3's compute (others 1.0);
        # MOCK_DP_VAR=1: every rank draws a factor per step instead (lognormal, sigma 0.35); MOCK_DP_EXTRA=n: one more
        # all-reduce of 1 element after every n-th step (a loss reduction for logging, breaks the period).
        import random
        K = int(os.environ.get("MOCK_DP_BUCKETS", "12"))
        slow = float(os.environ.get("MOCK_DP_SLOW", "1.5"))
        var = os.environ.get("MOCK_DP_VAR", "0") == "1"
        extra = int(os.environ.get("MOCK_DP_EXTRA", "0"))
        sizes = [4 << 20] + [8 << 20] * (K - 2) + [54 << 20]
        rng = random.Random(1000 + rank)
        times, facs = [], []
        for step in range(n_steps):
            f = min(max(rng.lognormvariate(0.0, 0.35), 0.5), 2.5) if var else (slow if rank == world - 1 else 1.0)
            facs.append(f)
            t0 = time.perf_counter()
            M.mock_compute(int(F * f * 1e6))
            for b in range(K):
                M.mock_compute(int(B * f / K * 1e6))
                G.ncclAllReduce(None, None, ctypes.c_size_t(sizes[b]), 7, 0, comm, None)
            M.mock_compute(int(1e6))
            if extra and step % extra == extra - 1:
                G.ncclAllReduce(None, None, ctypes.c_size_t(1), 7, 0, comm, None)
            M.mock_sync()
            times.append((time.perf_counter() - t0) * 1e3)
        json.dump({"rank": rank, "step_ms": times, "factors": facs, "median_ms_from3": statistics.median(times[3:])},
                  open(os.path.join(out_dir, f"rank{rank}.json"), "w"))
        return
    if pattern == "dpa":
        # asynchronous data parallelism (r9 test, needs MOCK_ASYNC=1): per step a forward (GPU gf ms in 6 pieces, host
        # lf ms), then K backward pieces (GPU gb/K, host lb/K each), each followed by a gradient all-reduce that is
        # posted and not waited for; then sync, optimizer 1 ms, sync.  MOCK_DPA: slowcard (rank 3's GPU times x 1.25),
        # slowfwd (rank 3's forward x 1.8, its backward as the others'),
        # var (every rank draws a GPU factor per step, lognormal sigma 0.35), slowmode (launch-bound ranks; with
        # probability 0.4 a rank spends 34 ms on the host before its forward and 42 ms after its first bucket, as a
        # rank that meets a new sequence length did on an H100 machine; GPU forward 6-26 ms).
        import random
        K = int(os.environ.get("MOCK_DP_BUCKETS", "12"))
        scen = os.environ.get("MOCK_DPA", "slowcard")
        sizes = [4 << 20] + [8 << 20] * (K - 2) + [54 << 20]
        rng = random.Random(1000 + rank)
        nst = ctypes.c_void_p(1)

        def cpu(ms):
            if ms > 0:
                time.sleep(ms / 1000.0)

        def pieces(g_ms, l_ms, n):
            for _ in range(n):
                M.mock_compute(int(g_ms / n * 1e6)); cpu(l_ms / n)
        times, info = [], []
        for step in range(n_steps):
            gf, gb, lf, lb, pre_f, pre_b = F, B, 2.0, 4.0, 0.0, 0.0
            if scen == "slowcard":
                fac = 1.25 if rank == world - 1 else 1.0
                gf *= fac; gb *= fac
            elif scen == "slowfwd":                      # the slow card is late before the first bucket only
                if rank == world - 1:
                    gf *= 1.8
            elif scen == "var":
                fac = min(max(rng.lognormvariate(0.0, 0.35), 0.5), 2.5)
                gf *= fac; gb *= fac
            elif scen == "slowmode":
                gf = 6.0 + 20.0 * rng.random(); gb = 2.0 * gf; lf, lb = 8.0, 20.0
                if rng.random() < 0.4:
                    pre_f, pre_b = 34.0, 42.0
            info.append([round(gf, 2), round(gb, 2), pre_f])
            t0 = time.perf_counter()
            cpu(pre_f); pieces(gf, lf, 6)
            for b in range(K):
                pieces(gb / K, lb / K, 1)
                G.ncclAllReduce(None, None, ctypes.c_size_t(sizes[b]), 7, 0, comm, nst)
                if b == 0:
                    cpu(pre_b)
            M.mock_sync(); M.mock_compute(int(1e6)); M.mock_sync()
            times.append((time.perf_counter() - t0) * 1e3)
        json.dump({"rank": rank, "step_ms": times, "info": info, "median_ms_from3": statistics.median(times[3:])},
                  open(os.path.join(out_dir, f"rank{rank}.json"), "w"))
        return
    if pattern in ("adv1", "adv2", "adv3"):
        # adversarial 2-rank patterns for the send+receive hold (ranks 2, 3 only join the barriers)
        times = []
        for step in range(n_steps):
            G.ncclAllReduce(None, None, ctypes.c_size_t(1), 0, 0, comm, None)
            M.mock_sync()
            t0 = time.perf_counter()
            for k in range(4):
                if pattern == "adv3":
                    # adv1, but B's CPU reaches its receive 30 ms late (after A started holding)
                    if rank == 0:
                        M.mock_compute(int(F * 1e6)); group([("s", 1), ("r", 1)])
                    elif rank == 1:
                        time.sleep(0.03); group([("r", 0)]); M.mock_compute(int(B * 1e6)); group([("s", 0)])
                elif pattern == "adv1":
                    # A=0: {send x, recv y}; B=1: {recv x}, compute, {send y}
                    if rank == 0:
                        M.mock_compute(int(F * 1e6)); group([("s", 1), ("r", 1)])
                    elif rank == 1:
                        group([("r", 0)]); M.mock_compute(int(B * 1e6)); group([("s", 0)])
                else:
                    # H=0: {recv t}, compute, {send s, recv u}; P=1: {send t, recv s}, compute, {send u}
                    if rank == 0:
                        group([("r", 1)]); M.mock_compute(int(F * 1e6)); group([("s", 1), ("r", 1)])
                    elif rank == 1:
                        group([("s", 0), ("r", 0)]); M.mock_compute(int(B * 1e6)); group([("s", 0)])
            M.mock_sync()
            times.append((time.perf_counter() - t0) * 1e3)
        json.dump({"rank": rank, "step_ms": times, "median_ms_from3": statistics.median(times[3:])},
                  open(os.path.join(out_dir, f"rank{rank}.json"), "w"))
        return
    fwd = lambda: M.mock_compute(int(F * 1e6))
    bwd = lambda: M.mock_compute(int(B * 1e6))
    n_micro = 8
    times = []
    for step in range(n_steps):
        G.ncclAllReduce(None, None, ctypes.c_size_t(1), 0, 0, comm, None)   # barrier
        M.mock_sync()
        t0 = time.perf_counter()
        n_warm = min(world - rank - 1, n_micro)
        n_1f1b = n_micro - n_warm
        pending = 0
        for _ in range(n_warm):
            if rank > 0: group([("r", rank - 1)])
            fwd()
            if rank < world - 1: group([("s", rank + 1)])
            pending += 1
        if n_1f1b > 0:
            if rank > 0: group([("r", rank - 1)])
            for i in range(n_1f1b):
                fwd(); pending += 1
                if rank == world - 1:
                    pass
                elif i < n_1f1b - 1:
                    sr(rank + 1, rank + 1)
                else:
                    group([("s", rank + 1)]); group([("r", rank + 1)])
                bwd(); pending -= 1
                if i < n_1f1b - 1:
                    if rank > 0: sr(rank - 1, rank - 1)
                elif rank > 0:
                    group([("s", rank - 1)])
        while pending:
            group([("r", rank + 1)])
            bwd(); pending -= 1
            if rank > 0: group([("s", rank - 1)])
        M.mock_compute(int(1e6))     # optimizer step
        M.mock_sync()
        times.append((time.perf_counter() - t0) * 1e3)
    json.dump({"rank": rank, "step_ms": times, "median_ms_from3": statistics.median(times[3:])},
              open(os.path.join(out_dir, f"rank{rank}.json"), "w"))


def guest_main(slot, seconds, out, die_after):
    lib = ctypes.CDLL(PPB2_LIB)
    lib.pp_guest_wait_window.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.pp_guest_remaining_ns.argtypes = [ctypes.c_int]; lib.pp_guest_remaining_ns.restype = ctypes.c_uint64
    lib.pp_guest_end_window.argtypes = [ctypes.c_int, ctypes.c_uint64]
    t_end = time.time() + seconds
    wins, work_ms, overrun = 0, 0.0, 0
    while time.time() < t_end:
        rem = ctypes.c_uint64(0)
        if lib.pp_guest_wait_window(slot, int(3.2e6), 1000, ctypes.byref(rem)) != 0:
            continue
        wins += 1
        t0 = time.perf_counter_ns()
        while lib.pp_guest_remaining_ns(slot) > 1.35e6:
            time.sleep(0.001); work_ms += 1
            if die_after and wins == die_after:
                os.kill(os.getpid(), signal.SIGKILL)
        lib.pp_guest_end_window(slot, time.perf_counter_ns() - t0)
    json.dump({"windows": wins, "work_ms": work_ms}, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "rank":
        rank_main(int(a[2]), a[3], int(a[4]), float(a[5]), float(a[6]), a[7] == "1", a[8] == "1", float(a[9]))
    elif a[1] == "guest":
        da = int(a[a.index("--die-after-windows") + 1]) if "--die-after-windows" in a else 0
        guest_main(int(a[2]), float(a[3]), a[4], da)
    elif a[1] == "train":
        out, n, F, B = a[2], int(a[3]), float(a[4]), float(a[5])
        split = "--split" in a; mega = "--megatron-order" in a
        stg = float(a[a.index("--stagger-ms") + 1]) if "--stagger-ms" in a else 0.0
        os.makedirs(out, exist_ok=True)
        ps = []
        for r in range(4):
            env = dict(os.environ, MOCK_DEV=str(r))
            ps.append(subprocess.Popen([sys.executable, __file__, "rank", str(r), out, str(n), str(F), str(B),
                                        "1" if split else "0", "1" if mega else "0", str(stg)], env=env))
        rc = [p.wait() for p in ps]
        print("rank exit codes", rc)
        sys.exit(max(rc) if max(rc) > 0 else (0 if min(rc) == 0 else 1))
