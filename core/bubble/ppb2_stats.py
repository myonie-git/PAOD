#!/usr/bin/env python3
"""Print the ppb2 statistics of a run as JSON.

    PP_BUBBLE_SHM=/name python ppb2_stats.py [path/to/libppb2.so] [--slots 0,1,2,3] [--hist]

Reads the shared memory named by PP_BUBBLE_SHM (as the training and guest processes do) through
the library's own accessors, so the field list always matches the library that wrote it.
Times are converted to milliseconds; the histogram (with --hist) has log2 bins of microseconds:
bin i counts waits of [2^i, 2^(i+1)) us (bin 0 also counts waits under 1 us).
"""
import ctypes, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ["recv", "sr", "coll"]


def load(so):
    lib = ctypes.CDLL(so)
    lib.pp2_get_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.pp2_get_stats.restype = ctypes.c_int
    lib.pp2_stats_fields.restype = ctypes.c_char_p
    lib.pp_get_rank_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    lib.pp2_hist_dims.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    return lib


def slot_stats(lib, slot, hist=False):
    names = [n for n in lib.pp2_stats_fields().decode().split(",") if n]
    nc, nb = ctypes.c_int(), ctypes.c_int()
    lib.pp2_hist_dims(ctypes.byref(nc), ctypes.byref(nb))
    n = len(names) + nc.value * nb.value
    buf = (ctypes.c_uint64 * n)()
    if lib.pp2_get_stats(slot, buf, n) < 0:
        return None
    d = {}
    for i, k in enumerate(names):
        v = int(buf[i])
        if "_ns" in k or k.startswith("hold_ns") or k.startswith("lent_ns"):
            d[k.replace("_ns", "_ms")] = round(v / 1e6, 3)
        else:
            d[k] = v
    if hist:
        h = {}
        for c in range(nc.value):
            row = [int(buf[len(names) + c * nb.value + b]) for b in range(nb.value)]
            last = max([i for i, x in enumerate(row) if x] or [0])
            h[CATS[c] if c < len(CATS) else str(c)] = row[: last + 1]
        d["hist_log2_us"] = h
    v1 = (ctypes.c_uint64 * 6)()
    lib.pp_get_rank_stats(slot, v1)
    d["v1"] = {"held_waits": int(v1[0]), "held_ms": round(v1[1] / 1e6, 3), "windows": int(v1[2]),
               "lent_ms": round(v1[3] / 1e6, 3), "host_wait_guest_ms": round(v1[4] / 1e6, 3),
               "early": int(v1[5])}
    return d


def main():
    args = sys.argv[1:]
    so = os.path.join(os.path.dirname(HERE), "build", "libppb2.so")
    slots = [0, 1, 2, 3]
    hist = False
    wait_file = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--slots":
            slots = [int(x) for x in args[i + 1].split(",")]; i += 2; continue
        if a == "--hist":
            hist = True; i += 1; continue
        if a == "--wait-file":       # load first, then read as soon as the file exists (snapshot at a mark)
            wait_file = args[i + 1]; i += 2; continue
        so = a; i += 1
    if not os.environ.get("PP_BUBBLE_SHM"):
        sys.exit("set PP_BUBBLE_SHM")
    lib = load(so)
    if wait_file:
        import time
        t_end = time.time() + 600
        while not os.path.exists(wait_file) and time.time() < t_end:
            time.sleep(0.001)
    out = {}
    for s in slots:
        st = slot_stats(lib, s, hist)
        if st is not None and st.get("pid"):
            out[f"slot_{s}"] = st
    print(json.dumps(out))


if __name__ == "__main__":
    main()
