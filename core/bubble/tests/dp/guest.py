#!/usr/bin/env python3
"""Guest for ppb2 tests: three small operations, each preceded by a 32 MiB fill, timed in one of three modes.

  guest.py idle   CARD OUT                         5 trials, then 5 ms sleep (the exclusive reference)
  guest.py wait   CARD OUT READY GO                same start-up, then does nothing (control)
  guest.py bubble CARD OUT RANK SHM READY GO SO    trials only inside windows granted by ppb2

Bubble readings are [window, position, ms, rem_ms, cat, grant_ms, round]: rem_ms is the time left when the window
was granted to this guest, cat the window category (0 pure receive, 1 send+receive, 2 collective, from
pp2_window_cat), grant_ms the full window length (deadline - open; 0 if the window had already closed when read),
round the pass over the three operations. Idle readings are [burst, position, ms]. A per-window list "windows" holds
[window, op, cat, rem_ms, grant_ms, readings, used_ms]. A window is waited for at most 20 s, in waits of 1 s, so
that SIGTERM is served quickly; SIGTERM writes OUT and exits.
PPB_CYCLE=1: after PPB_N readings of each operation, start again with the first one (round + 1), until SIGTERM, so
that the guest asks for windows for the whole run.
PPB_NULL="name=ms,name=ms,...": a guest that takes its windows but submits nothing to the card.  In a window, in
place of each trial it spins on the CPU for the given wall time of that operation (ms per trial, taken from an
earlier run with the real guest) and records that number as the reading.  Windows are occupied as with the real
guest, but the card never switches to this process.  For telling what the training pays for: the hold itself or
the guest's work on the card.
PPB_DUTY_FILE=path: the guest asks for windows only while this file exists.  While it does not exist the guest
sleeps in 20 ms pieces; nothing then waits on its slot, so the library holds nothing there.  For switching the
guests on and off inside one training run (the same training process is its own control).
PPB_GC=off: after the set-up, collect once, freeze what exists and switch Python's garbage collector off.  With
it on (the default) the interpreter runs one full collection per stream, about 80 ms with torch loaded, when the
reading records reach about 23,900; if that falls inside a window the guest overruns it and the host revokes the
window after its 50 ms grace.  The records are plain lists of numbers, so nothing needs collecting.
Every bubble reading has an eighth field, the time from the start of its window to the end of the trial in ms
(after the synchronize, so the card has finished it), and every record in "windows" an eighth field, the wall time
(epoch) at which the window started for this guest, so that windows and trials can be put on the same time axis as
the training's own calls.
"""
import ctypes, gc, json, os, signal, sys, time
mode, card, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = card
if mode == "bubble":
    rank, shm, ready, go, so = int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
    os.environ["PP_BUBBLE_SHM"] = shm
import torch
import torch.nn as nn
dev = torch.device("cuda:0")
N = int(os.environ.get("PPB_N", "150"))
CYCLE = os.environ.get("PPB_CYCLE", "0") == "1"
NULL_NS = {k: int(float(v) * 1e6) for k, v in (kv.split("=") for kv in os.environ.get("PPB_NULL", "").split(",") if kv)}
DUTY = os.environ.get("PPB_DUTY_FILE", "")
l2 = torch.empty((32 * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
a1 = torch.randn((4096, 4096), dtype=torch.float16, device=dev); b1 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
a2 = torch.randn((2048, 4096), dtype=torch.float16, device=dev); b2 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
x3 = torch.randn((4096, 4096), dtype=torch.float16, device=dev)
gelu = nn.GELU()
ops = {"matmul_4096": lambda: torch.matmul(a1, b1), "attn_proj": lambda: torch.matmul(a2, b2), "gelu_micro": lambda: gelu(x3)}
for fn in ops.values():
    for _ in range(10):
        fn()
torch.cuda.synchronize()
s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
res = {}
if os.environ.get("PPB_GC", "on") == "off":
    gc.collect(); gc.freeze(); gc.disable()


def dump(*_):
    json.dump(res, open(out, "w"))
    if _:
        os._exit(0)


signal.signal(signal.SIGTERM, dump)


def trial(fn):
    l2.fill_(42)
    s_ev.record(); fn(); e_ev.record()
    torch.cuda.synchronize()
    return s_ev.elapsed_time(e_ev)


def wait_go(ready, go):
    open(ready, "w").write("READY")
    while not os.path.exists(go):
        time.sleep(0.005)


if mode == "idle":
    for name, fn in ops.items():
        r = res[name] = []
        for i in range(N):
            if i % 5 == 0:
                time.sleep(0.005)
            r.append([i // 5, i % 5, trial(fn)])
elif mode == "wait":
    wait_go(sys.argv[4], sys.argv[5])
elif mode == "bubble":
    lib = ctypes.CDLL(so)
    lib.pp_guest_wait_window.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.pp_guest_wait_window.restype = ctypes.c_int
    lib.pp_guest_remaining_ns.argtypes = [ctypes.c_int]; lib.pp_guest_remaining_ns.restype = ctypes.c_uint64
    lib.pp_guest_end_window.argtypes = [ctypes.c_int, ctypes.c_uint64]; lib.pp_guest_end_window.restype = None
    lib.pp2_window_cat.argtypes = [ctypes.c_int]; lib.pp2_window_cat.restype = ctypes.c_int
    lib.pp2_window_grant_ns.argtypes = [ctypes.c_int]; lib.pp2_window_grant_ns.restype = ctypes.c_uint64
    wait_go(ready, go)
    w = 0
    rnd = 0
    wins = res["windows"] = []
    while True:
        for name, fn in ops.items():
            r = res.setdefault(name, [])
            n0 = len(r)
            est_ns = int(3.2e6)
            hist = [2.0]                # readings (ms) the estimate is taken from; 2.0 gives the initial 3.2 ms
            while len(r) - n0 < N:
                if DUTY and not os.path.exists(DUTY):
                    time.sleep(0.02)
                    continue
                rem = ctypes.c_uint64(0)
                # 20 s without a window ends the operation; waited in 1 s pieces so that
                # SIGTERM (handled between Python bytecodes) is served within about 1 s
                got = False
                for _ in range(20):
                    if lib.pp_guest_wait_window(rank, est_ns, 1000, ctypes.byref(rem)) == 0:
                        got = True
                        break
                if not got:
                    break
                cat = lib.pp2_window_cat(rank)
                grant_ms = lib.pp2_window_grant_ns(rank) / 1e6
                t_w0 = time.perf_counter_ns(); tw = time.time(); pos = 0
                while len(r) - n0 < N:
                    if NULL_NS:
                        t_n = time.perf_counter_ns()
                        while time.perf_counter_ns() - t_n < NULL_NS[name]:
                            pass
                        ms = NULL_NS[name] / 1e6
                    else:
                        ms = trial(fn)
                    r.append([w, pos, ms, rem.value / 1e6, cat, grant_ms, rnd, (time.perf_counter_ns() - t_w0) / 1e6]); pos += 1
                    hist.append(ms)
                    # smaller of the last two readings: one stalled reading (100 ms and more were seen once per
                    # stream) must not push the estimate above every window and end the operation
                    est_ns = int((min(hist[-2:]) * 1.35 + 0.5) * 1e6)
                    if lib.pp_guest_remaining_ns(rank) < est_ns:
                        break
                used = time.perf_counter_ns() - t_w0
                lib.pp_guest_end_window(rank, used)
                wins.append([w, name, cat, round(rem.value / 1e6, 4), round(grant_ms, 4), pos, round(used / 1e6, 4), round(tw, 6)])
                w += 1
        rnd += 1
        if not CYCLE:
            break
dump()
