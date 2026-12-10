#!/usr/bin/env python3
"""Bookkeeping tests of libpaod_kvlend.so on a CPU mock of the driver (no GPU): run_mock.sh builds both and runs them.
  test_mock.py            every scenario, one line each, with 2 MiB and 8 MiB chunks (exit status 1 if any fails)
  test_mock.py SCENARIO   one scenario in this process (the library comes from LD_PRELOAD)
MOCK_STRICT_UNMAP=1: the mock accepts only one mapping per cuMemUnmap (the wording of cuda.h); MOCK_NEED_CTX=1: driver
calls fail on a thread without a context (as the real driver does). The native_* scenarios drive the engine's own
virtual-memory calls the way vLLM 0.34's extensible KV cache does (reserve, create, map, grant access per run).
"""
import ctypes, json, os, subprocess, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
MiB = 1 << 20
CH = 8 * MiB


def setup(total_mib):
    mock = ctypes.CDLL(os.path.join(HERE, "libcuda.so.1"), mode=ctypes.RTLD_GLOBAL)
    mock.mock_set_total.argtypes = [ctypes.c_uint64]
    mock.mock_used.restype = ctypes.c_uint64
    mock.mock_take.argtypes = [ctypes.c_uint64]
    mock.mock_give.argtypes = [ctypes.c_uint64]
    mock.mock_state.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    mock.mock_failed_unmaps.restype = ctypes.c_ulong
    mock.mock_failed_maps.restype = ctypes.c_ulong
    mock.mock_set_total(total_mib * MiB)
    g = ctypes.CDLL(None)                       # the preloaded library's dlsym, as libcudart would call it
    g.dlsym.restype = ctypes.c_void_p
    g.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    alloc = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)(g.dlsym(mock._handle, b"cuMemAlloc_v2"))
    free = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)(g.dlsym(mock._handle, b"cuMemFree_v2"))
    lib = ctypes.CDLL(os.environ["LD_PRELOAD"])
    lib.kv_vmm_punch_range.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.kv_vmm_punch_range.restype = ctypes.c_size_t
    lib.kv_vmm_refill_all.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    lib.kv_vmm_refill_all.restype = ctypes.c_int

    def a(mib):
        p = ctypes.c_uint64(0)
        rc = alloc(ctypes.byref(p), mib * MiB)
        assert rc == 0, rc
        return p.value

    def refill():
        n = ctypes.c_size_t(0)
        rc = lib.kv_vmm_refill_all(ctypes.byref(n))
        return rc, n.value // MiB

    used = lambda: mock.mock_used() // MiB
    return mock, lib, a, free, refill, used


def states(mock, base, mib):
    """how many 8 MiB chunks of the region are: accessible, mapped without access, not mapped"""
    c = [0, 0, 0]
    for off in range(0, mib * MiB, CH):
        c[2 - mock.mock_state(base + off, CH)] += 1
    return {"ok": c[0], "no_access": c[1], "unmapped": c[2]}


def refill_fail():
    mock, lib, a, free, refill, used = setup(2048)
    A, B = a(256), a(256)
    p = lib.kv_vmm_punch_range(A + 64 * MiB, 128 * MiB) + lib.kv_vmm_punch_range(B, 128 * MiB)
    u_punched = used()
    take = 2048 - u_punched - 100                     # a guest leaves 100 MiB free
    mock.mock_take(take * MiB)
    rc1, n1 = refill()
    u_after_fail = used() - take
    mock.mock_give(take * MiB)
    rc2, n2 = refill()
    sa, sb = states(mock, A, 256), states(mock, B, 256)
    good = rc2 == 0 and sa["ok"] == 32 and sb["ok"] == 32 and used() == 512 and u_after_fail == u_punched
    return {"punched_mib": p // MiB, "first_refill_rc": rc1, "host_mib_after_failed_refill": u_after_fail, "host_mib_before_it": u_punched,
            "second_refill_rc": rc2, "A": sa, "B": sb, "host_mib_end": used(), "PASS": good}


def overlap_punch():
    mock, lib, a, free, refill, used = setup(2048)
    C = a(256)
    p1 = lib.kv_vmm_punch_range(C + 64 * MiB, 64 * MiB)
    p2 = lib.kv_vmm_punch_range(C + 32 * MiB, 128 * MiB)      # overlaps the first hole
    u = used()
    rc, n = refill()
    s = states(mock, C, 256)
    good = (p1 + p2) // MiB == 128 and u == 128 and rc == 0 and s["ok"] == 32 and used() == 256
    return {"reported_punched_mib": (p1 + p2) // MiB, "host_mib_while_punched": u, "refill_rc": rc, "C": s, "host_mib_end": used(), "PASS": good}


def free_punched():
    mock, lib, a, free, refill, used = setup(2048)
    D = a(256)
    lib.kv_vmm_punch_range(D, 128 * MiB)
    rc = free(D)
    return {"free_rc": rc, "host_mib_after_free": used(), "PASS": rc == 0 and used() == 0}


def table():
    mock, lib, a, free, refill, used = setup(16384)
    for _ in range(300):
        a(32)                                             # weights
    E = a(256)                                            # the KV pool comes last
    p = lib.kv_vmm_punch_range(E, 128 * MiB)
    return {"punched_mib_of_last_region": p // MiB, "PASS": p // MiB == 128}


def big_span_thread():
    """a hole of 96 chunks (the refill releases its lock on the way), punched and refilled from a thread that has no context"""
    import threading
    mock, lib, a, free, refill, used = setup(4096)
    if not hasattr(lib, "kv_vmm_punch_blocks"):
        return {"skipped": "library has no batch call", "PASS": False}
    lib.kv_vmm_punch_blocks.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.kv_vmm_punch_blocks.restype = ctypes.c_size_t
    mock.mock_make_current()
    rc_ctx = lib.kv_vmm_capture_context()
    F = a(1024)
    r = {}
    def work():
        ids = (ctypes.c_uint64 * 96)(*range(16, 112))
        r["punched"] = lib.kv_vmm_punch_blocks(F, CH, ids, 96) // MiB
        r["used_punched"] = used()
        r["refill"] = refill()
    th = threading.Thread(target=work)
    th.start(); th.join()
    s = states(mock, F, 1024)
    good = rc_ctx == 0 and r["punched"] == 768 and r["used_punched"] == 256 and r["refill"] == (0, 768) and s["ok"] == 128 and used() == 1024
    return {"capture_rc": rc_ctx, **r, "F": s, "host_mib_end": used(), "failed_unmaps": mock.mock_failed_unmaps(), "PASS": good}


def refill_batches():
    """lent blocks come back a batch at a time; a batch that does not fit leaves everything as it was"""
    mock, lib, a, free, refill, used = setup(2048)
    if not hasattr(lib, "kv_vmm_refill_blocks"):
        return {"skipped": "library has no batch refill", "PASS": False}
    A = ctypes.POINTER(ctypes.c_uint64)
    lib.kv_vmm_punch_blocks.argtypes = [ctypes.c_uint64, ctypes.c_size_t, A, ctypes.c_size_t]
    lib.kv_vmm_punch_blocks.restype = ctypes.c_size_t
    lib.kv_vmm_refill_blocks.argtypes = [ctypes.c_uint64, ctypes.c_size_t, A, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.kv_vmm_refill_blocks.restype = ctypes.c_int
    G = a(512)                                            # 64 blocks of 8 MiB
    ids = list(range(8, 56))                              # 48 blocks lent
    arr = (ctypes.c_uint64 * len(ids))(*ids)
    p = lib.kv_vmm_punch_blocks(G, CH, arr, len(ids)) // MiB
    take = 2048 - used() - 100                            # a guest leaves 100 MiB free
    mock.mock_take(take * MiB)
    def batch(lst):
        n = ctypes.c_size_t(0)
        rc = lib.kv_vmm_refill_blocks(G, CH, (ctypes.c_uint64 * len(lst))(*lst), len(lst), ctypes.byref(n))
        return rc, n.value // MiB
    u0 = used() - take
    r_fail = batch(ids[:16])                              # 128 MiB needed, 100 free
    u1 = used() - take
    mock.mock_give(take * MiB)
    r1 = batch(ids[:16])
    s1 = states(mock, G, 512)
    r2 = batch(ids[16:])
    r3 = batch(ids)                                       # nothing left to do
    s2 = states(mock, G, 512)
    good = (p == 384 and r_fail == (-2, 0) and u0 == u1 and r1 == (0, 128) and s1 == {"ok": 32, "no_access": 0, "unmapped": 32}
            and r2 == (0, 256) and r3 == (0, 0) and s2["ok"] == 64 and used() == 512)
    return {"punched": p, "batch_without_memory": r_fail, "first": r1, "after_first": s1, "second": r2, "again": r3, "end": s2, "PASS": good}

class Prop(ctypes.Structure):                         # CUmemAllocationProp
    _fields_ = [("type", ctypes.c_int), ("handle_types", ctypes.c_int), ("loc_type", ctypes.c_int), ("loc_id", ctypes.c_int),
                ("win32", ctypes.c_void_p), ("flags", ctypes.c_ubyte * 8)]


def drv(mock):
    """the driver calls as an engine gets them: through dlsym, so the interposer's versions where it has one"""
    g = ctypes.CDLL(None)
    g.dlsym.restype = ctypes.c_void_p
    g.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    U = ctypes.POINTER(ctypes.c_uint64)
    def f(name, *at):
        return ctypes.CFUNCTYPE(ctypes.c_int, *at)(g.dlsym(mock._handle, name.encode()))
    return types.SimpleNamespace(
        reserve=f("cuMemAddressReserve", U, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_ulonglong),
        create=f("cuMemCreate", U, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong),
        map=f("cuMemMap", ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_ulonglong),
        access=f("cuMemSetAccess", ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t),
        unmap=f("cuMemUnmap", ctypes.c_uint64, ctypes.c_size_t),
        release=f("cuMemRelease", ctypes.c_uint64),
        afree=f("cuMemAddressFree", ctypes.c_uint64, ctypes.c_size_t),
        retain=f("cuMemRetainAllocationHandle", U, ctypes.c_void_p),
        props=f("cuMemGetAllocationPropertiesFromHandle", ctypes.c_void_p, ctypes.c_uint64),
        export=f("cuMemExportToShareableHandle", ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_ulonglong))


ACC = (ctypes.c_int * 3)(1, 0, 3)


def reserve(d, size):
    va = ctypes.c_uint64(0)
    assert d.reserve(ctypes.byref(va), size, 0, 0, 0) == 0
    return va.value


def commit(d, va, size, ht=0):
    """create a handle, map it at va, grant access: what vLLM does for one run of granules"""
    h = ctypes.c_uint64(0)
    p = Prop(1, ht, 1, 0)
    assert d.create(ctypes.byref(h), size, ctypes.addressof(p), 0) == 0
    assert d.map(va, size, 0, h.value, 0) == 0
    assert d.access(va, size, ctypes.addressof(ACC), 1) == 0
    return h.value


def ranges(lib):
    U = ctypes.POINTER(ctypes.c_uint64)
    lib.kv_vmm_punch_ranges.argtypes = [U, U, ctypes.c_size_t]
    lib.kv_vmm_punch_ranges.restype = ctypes.c_size_t
    lib.kv_vmm_refill_ranges.argtypes = [U, U, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.kv_vmm_refill_ranges.restype = ctypes.c_int
    lib.kv_vmm_holes_in.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.kv_vmm_holes_in.restype = ctypes.c_size_t
    def arrs(rs):
        return (ctypes.c_uint64 * len(rs))(*[x for x, _ in rs]), (ctypes.c_uint64 * len(rs))(*[y for _, y in rs])
    def punch(rs):
        a, b = arrs(rs)
        return lib.kv_vmm_punch_ranges(a, b, len(rs)) // MiB
    def refill(rs):
        a, b = arrs(rs)
        n = ctypes.c_size_t(0)
        rc = lib.kv_vmm_refill_ranges(a, b, len(rs), ctypes.byref(n))
        return rc, n.value // MiB
    return punch, refill


def st2(mock, base, nbytes, win=2 * MiB):
    """how many 2 MiB windows are: accessible, mapped without access, not mapped"""
    c = [0, 0, 0]
    for off in range(0, nbytes, win):
        c[2 - mock.mock_state(base + off, win)] += 1
    return {"ok": c[0], "no_access": c[1], "unmapped": c[2]}


def mock_extra(mock):
    mock.mock_failed_access.restype = ctypes.c_ulong
    mock.mock_handles_live.restype = ctypes.c_int


def native_cycle():
    """the engine's own mapping: lend a middle part, the engine grants access over the whole run again (lent holes
    inside), give it back, the engine unmaps and releases"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    va = reserve(d, 64 * MiB)
    h = commit(d, va, 64 * MiB)
    u0 = used()
    p = punch([(va + 16 * MiB, 32 * MiB)])
    u1 = used()
    rc_acc = d.access(va, 64 * MiB, ctypes.addressof(ACC), 1)
    s_mid = st2(mock, va, 64 * MiB)
    holes = lib.kv_vmm_holes_in(va, 64 * MiB) // MiB
    rc, n = refill_r([(va + 16 * MiB, 32 * MiB)])
    s_end = st2(mock, va, 64 * MiB)
    rc_un, rc_rel, rc_af = d.unmap(va, 64 * MiB), d.release(h), d.afree(va, 64 * MiB)
    good = (h >> 40 == 0x4B564E and u0 == 64 and p == 32 and u1 == 32 and rc_acc == 0
            and s_mid == {"ok": 16, "no_access": 0, "unmapped": 16} and holes == 32 and (rc, n) == (0, 32)
            and s_end["ok"] == 32 and (rc_un, rc_rel, rc_af) == (0, 0, 0) and used() == 0 and mock.mock_handles_live() == 0
            and mock.mock_failed_unmaps() == 0 and mock.mock_failed_access() == 0)
    return {"handle_is_ours": h >> 40 == 0x4B564E, "used": [u0, u1, used()], "punched": p, "access_over_holes_rc": rc_acc,
            "mid": s_mid, "refill": [rc, n], "end": s_end, "unmap_release_free": [rc_un, rc_rel, rc_af],
            "handles_live": mock.mock_handles_live(), "failed_access": mock.mock_failed_access(), "PASS": good}


def native_refill_fail():
    """a refill the card has no memory for touches nothing; it succeeds once the memory is back"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    va = reserve(d, 256 * MiB)
    h = commit(d, va, 256 * MiB)
    p = punch([(va + 64 * MiB, 128 * MiB)])
    take = 1024 - used() - 100
    mock.mock_take(take * MiB)
    u0 = used() - take
    r1 = refill_r([(va, 256 * MiB)])
    u1 = used() - take
    s1 = st2(mock, va, 256 * MiB)
    mock.mock_give(take * MiB)
    r2 = refill_r([(va, 256 * MiB)])
    s2 = st2(mock, va, 256 * MiB)
    d.unmap(va, 256 * MiB)
    d.release(h)
    good = (p == 128 and r1 == (-2, 0) and u0 == u1 == 128 and s1["unmapped"] == 64 and r2 == (0, 128) and s2["ok"] == 128
            and used() == 0)
    return {"punched": p, "refill_without_memory": r1, "host_mib": [u0, u1], "after": s1, "refill": r2, "end": s2, "PASS": good}


def native_alias():
    """a handle mapped at a second address while still mapped is refused (its memory could not be lent once); mapped
    again after the first mapping is gone, it works"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    v1, v2 = reserve(d, 16 * MiB), reserve(d, 16 * MiB)
    h = commit(d, v1, 16 * MiB)
    rc2 = d.map(v2, 16 * MiB, 0, h, 0)
    s1 = st2(mock, v1, 16 * MiB)
    rc_un = d.unmap(v1, 16 * MiB)
    rc3 = d.map(v2, 16 * MiB, 0, h, 0)
    rc_acc = d.access(v2, 16 * MiB, ctypes.addressof(ACC), 1)
    s2 = st2(mock, v2, 16 * MiB)
    d.unmap(v2, 16 * MiB)
    d.release(h)
    good = rc2 == 801 and s1["ok"] == 8 and rc_un == 0 and rc3 == 0 and rc_acc == 0 and s2["ok"] == 8 and used() == 0
    return {"second_map_while_mapped": rc2, "first": s1, "map_after_unmap": rc3, "second": s2, "PASS": good}


def native_handles():
    """properties of a handle of the library, export refused, a small exportable allocation left to the driver,
    retain adds a reference, memory released when the mapping and the last reference are gone"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    va = reserve(d, 64 * MiB)
    h = commit(d, va, 64 * MiB, ht=1)              # POSIX_FD, large: made of chunks
    p = Prop()
    rc_p = d.props(ctypes.addressof(p), h)
    fd = ctypes.c_int(0)
    rc_e = d.export(ctypes.byref(fd), h, 1, 0)
    hs = ctypes.c_uint64(0)
    q = Prop(1, 1, 1, 0)
    rc_c = d.create(ctypes.byref(hs), 4 * MiB, ctypes.addressof(q), 0)   # small exportable: the driver's own
    rc_e2 = d.export(ctypes.byref(fd), hs.value, 1, 0)
    d.release(hs.value)
    hr = ctypes.c_uint64(0)
    rc_r = d.retain(ctypes.byref(hr), ctypes.c_void_p(va + 8 * MiB))
    rel1 = d.release(h)
    u_after_rel1 = used()
    rc_un = d.unmap(va, 64 * MiB)
    u_after_unmap = used()
    rel2 = d.release(hr.value)
    good = (rc_p == 0 and p.handle_types == 1 and p.type == 1 and rc_e == 801 and rc_c == 0 and hs.value >> 40 == 0
            and rc_e2 == 0 and rc_r == 0 and hr.value == h and rel1 == 0 and u_after_rel1 == 64 and rc_un == 0
            and u_after_unmap == 64 and rel2 == 0 and used() == 0 and mock.mock_handles_live() == 0)
    return {"props": [rc_p, p.type, p.handle_types], "export_ours": rc_e, "small_exportable": [rc_c, rc_e2],
            "retain": [rc_r, hr.value == h], "used": [u_after_rel1, u_after_unmap, used()], "PASS": good}


def native_release_while_mapped():
    """the engine releases its handle right after mapping (common): the memory lives on in the mapping, can be lent
    and given back, and goes when the mapping goes"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    va = reserve(d, 32 * MiB)
    h = commit(d, va, 32 * MiB)
    rel = d.release(h)
    u0 = used()
    p = punch([(va + 8 * MiB, 16 * MiB)])
    u1 = used()
    r = refill_r([(va, 32 * MiB)])
    s = st2(mock, va, 32 * MiB)
    rc_un = d.unmap(va, 32 * MiB)
    good = rel == 0 and u0 == 32 and p == 16 and u1 == 16 and r == (0, 16) and s["ok"] == 16 and rc_un == 0 and used() == 0 \
        and mock.mock_handles_live() == 0
    return {"release": rel, "used": [u0, u1, used()], "punched": p, "refill": r, "PASS": good}


def native_planes():
    """vLLM's layer-outermost layout: one segment per layer, 70 blocks of 256 KiB each (17.5 MiB, so the segments do not
    start on 2 MiB boundaries); blocks 20..51 lent in every layer free the chunks lying wholly inside them only"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    S, C, L = 256 * 1024, 70, 3
    seg = C * S
    va = reserve(d, 54 * MiB)
    h = commit(d, va, 54 * MiB)
    rs = [(va + l * seg + 20 * S, 32 * S) for l in range(L)]
    p = punch(rs)
    holes = [lib.kv_vmm_holes_in(x, n) // MiB for x, n in rs]
    edges = [mock.mock_state(va + l * seg + b * S, S) for l in range(L) for b in (19, 52)]
    r = refill_r(rs)
    s = st2(mock, va, 54 * MiB)
    d.unmap(va, 54 * MiB)
    d.release(h)
    # 2 MiB chunks: 3, 3 and 4 chunks inside the layers' ranges; 8 MiB chunks (54 MiB = 6 x 8 + 3 x 2): only [40, 48) MiB
    exp = (20, [6, 6, 8]) if os.environ.get("KV_VMM_CHUNK_MB", "8") == "2" else (8, [0, 0, 8])
    good = p == exp[0] and holes == exp[1] and edges == [2] * 6 and r == (0, exp[0]) and s["ok"] == 27 and used() == 0
    return {"punched_mib": p, "holes_per_layer_mib": holes, "neighbours_untouched": edges == [2] * 6, "refill": r, "PASS": good}


def native_big_thread():
    """1 GiB of the engine's own mapping lent and given back from a helper thread that has no context of its own
    (refill releases its lock every 64 chunks)"""
    import threading
    mock, lib, a, free, refill, used = setup(4096)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    mock.mock_make_current()
    rc_ctx = lib.kv_vmm_capture_context()
    va = reserve(d, 1024 * MiB)
    h = commit(d, va, 1024 * MiB)
    r = {}
    def work():
        r["punched"] = punch([(va, 1024 * MiB)])
        r["used_punched"] = used()
        r["refill"] = refill_r([(va, 1024 * MiB)])
    th = threading.Thread(target=work)
    th.start(); th.join()
    s = st2(mock, va, 1024 * MiB)
    d.unmap(va, 1024 * MiB)
    d.release(h)
    good = rc_ctx == 0 and r["punched"] == 1024 and r["used_punched"] == 0 and r["refill"] == (0, 1024) and s["ok"] == 512 \
        and used() == 0 and mock.mock_failed_unmaps() == 0
    return {"capture_rc": rc_ctx, **r, "end_ok": s["ok"], "PASS": good}


def native_split_return():
    """blocks 20..51 lent in every layer, given back in two halves: each half has every byte mapped when it comes
    back, although a chunk punched for the whole run straddles the cut in the layers that start off a chunk boundary"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    S, C, L = 256 * 1024, 70, 3
    seg = C * S
    va = reserve(d, 54 * MiB)
    h = commit(d, va, 54 * MiB)
    p = punch([(va + l * seg + 20 * S, 32 * S) for l in range(L)])
    r1 = refill_r([(va + l * seg + 20 * S, 16 * S) for l in range(L)])
    first = [mock.mock_state(va + l * seg + b * S, S) for l in range(L) for b in range(20, 36)]
    r2 = refill_r([(va + l * seg + 36 * S, 16 * S) for l in range(L)])
    s = st2(mock, va, 54 * MiB)
    d.unmap(va, 54 * MiB)
    d.release(h)
    exp = 20 if os.environ.get("KV_VMM_CHUNK_MB", "8") == "2" else 8
    good = p == exp and r1[0] == 0 and all(x == 2 for x in first) and r2[0] == 0 and r1[1] + r2[1] == exp and s["ok"] == 27
    return {"punched": p, "first_half": r1, "first_half_blocks_all_mapped": all(x == 2 for x in first), "second_half": r2,
            "PASS": good}


def native_mixed():
    """a handle that is not a whole number of large chunks: large chunks for its bulk, 2 MiB ones for its tail (two
    regions behind one mapping); lent and given back across the boundary; unmapped and released as one"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    d = drv(mock)
    punch, refill_r = ranges(lib)
    lib.kv_vmm_region_at.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    lib.kv_vmm_region_at.restype = ctypes.c_int
    def chunk(x):
        b, n, c = ctypes.c_uint64(0), ctypes.c_size_t(0), ctypes.c_size_t(0)
        return c.value >> 20 if lib.kv_vmm_region_at(x, ctypes.byref(b), ctypes.byref(n), ctypes.byref(c)) else 0
    va = reserve(d, 22 * MiB)
    h = commit(d, va, 22 * MiB)
    big = int(os.environ.get("KV_VMM_CHUNK_MB", "8"))
    chunks = [chunk(va), chunk(va + 21 * MiB)]
    p = punch([(va + 2 * MiB, 18 * MiB)])                 # [2, 20) MiB: crosses the 16 MiB boundary when big = 8
    u1 = used()
    rc_acc = d.access(va, 22 * MiB, ctypes.addressof(ACC), 1)
    r = refill_r([(va + 10 * MiB, 2 * MiB)])              # one piece in the middle: every chunk touching it comes back
    s1 = st2(mock, va, 22 * MiB)
    r2 = refill_r([(va, 22 * MiB)])
    s2 = st2(mock, va, 22 * MiB)
    rc_un, rc_rel = d.unmap(va, 22 * MiB), d.release(h)
    if big == 8:   # chunks [0,8) [8,16) of 8 MiB, [16,18) [18,20) [20,22) of 2 MiB: inside [2,20): [8,16) [16,18) [18,20)
        exp = {"chunks": [8, 2], "punched": 12, "used": 10, "first": (0, 8), "rest": (0, 4)}
    else:
        exp = {"chunks": [2, 2], "punched": 18, "used": 4, "first": (0, 2), "rest": (0, 16)}
    good = (chunks == exp["chunks"] and p == exp["punched"] and u1 == exp["used"] and rc_acc == 0 and r == exp["first"]
            and r2 == exp["rest"] and s2["ok"] == 11 and (rc_un, rc_rel) == (0, 0) and used() == 0 and mock.mock_handles_live() == 0
            and mock.mock_failed_access() == 0)
    return {"chunk_mib_head_tail": chunks, "punched": p, "used": u1, "middle_back": r, "rest_back": r2, "end_ok": s2["ok"],
            "PASS": good}


def alloc_mixed():
    """cuMemAlloc of 36 MiB: 4 large chunks and 2 of 2 MiB behind one pointer; lent across the boundary, given back,
    freed with a hole in each part"""
    mock, lib, a, free, refill, used = setup(1024)
    mock_extra(mock)
    punch, refill_r = ranges(lib)
    A = a(36)
    p1 = punch([(A + 30 * MiB, 6 * MiB)])               # [30,36)
    p2 = punch([(A + 8 * MiB, 8 * MiB)])                # [8,16): one large chunk, or 4 of 2 MiB
    u = used()
    r = refill_r([(A + 31 * MiB, 1 * MiB)])            # touches the chunk [30,32) only
    s1 = st2(mock, A, 36 * MiB)
    rc = free(A)
    # 8 MiB: chunks [0,8) .. [24,32) and [32,34) [34,36): [30,36) frees the two small ones; [31,32) lies in a mapped chunk
    exp = ([6, 8], 22, (0, 2)) if os.environ.get("KV_VMM_CHUNK_MB", "8") == "2" else ([4, 8], 24, (0, 0))
    good = [p1, p2] == exp[0] and u == exp[1] and r == exp[2] and s1["unmapped"] == 6 and rc == 0 and used() == 0 \
        and mock.mock_handles_live() == 0 and mock.mock_failed_unmaps() == 0
    return {"punched": [p1, p2], "used": u, "refill_touching": r, "states": s1, "free_rc": rc, "used_end": used(), "PASS": good}


def train_oom_wait():
    """a training process that gave memory away: an allocation that fails for lack of memory writes <dir>/need and
    waits until the memory is back (here a burst test frees it after 0.3 s), then succeeds; small and large ones"""
    import threading, time
    mock, lib, a, free, refill, used = setup(1024)
    d = os.path.join(HERE, "train-" + str(os.getpid()))
    os.makedirs(d, exist_ok=True)
    lib.kv_vmm_train_mode.argtypes = [ctypes.c_char_p]
    lib.kv_vmm_train_mode(d.encode())
    g = ctypes.CDLL(None)
    g.dlsym.restype = ctypes.c_void_p
    g.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    alloc = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)(g.dlsym(mock._handle, b"cuMemAlloc_v2"))
    r, seen = {}, []
    def give(n):                                      # the burst test goes away; the request is there until then
        try:
            seen.append(open(os.path.join(d, "need")).read().split())
        except OSError:
            seen.append(None)
        mock.mock_give(n)
    for mib in (16, 256):
        take = 1024 - used() - 8                      # a burst test holds everything but 8 MiB
        mock.mock_take(take * MiB)
        t = threading.Timer(0.3, give, args=(take * MiB,))
        t.start()
        p = ctypes.c_uint64(0)
        t0 = time.time()
        rc = alloc(ctypes.byref(p), mib * MiB)
        r[mib] = (rc, round(time.time() - t0, 2))
        t.join()
    gone = not os.path.exists(os.path.join(d, "need"))  # answered: removed
    good = (r[16][0] == 0 and r[256][0] == 0 and r[16][1] >= 0.25 and r[256][1] >= 0.25 and gone
            and seen[0] and int(seen[0][0]) == os.getpid() and int(seen[1][1]) == 2 and int(seen[1][2]) == 256 * MiB)
    return {"rc_s": {str(k): v for k, v in r.items()}, "need_while_waiting": seen, "removed_after": gone, "PASS": good}


UUID0 = "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"     # what the mock's cuDeviceGetUuid gives device 0


def _regions(lib):
    st = (ctypes.c_uint64 * 4)()
    lib.kv_vmm_stats(st)
    return int(st[0])


def node_nomark():
    """installed for the node, the card not marked for lending: memory stays the driver's"""
    mock, lib, a, free, refill, used = setup(1024)
    a(256)
    n = _regions(lib)
    return {"regions": n, "PASS": n == 0}


def node_mark():
    """installed for the node, the card marked (<gate dir>/kvlend-<UUID>): memory made of chunks"""
    mock, lib, a, free, refill, used = setup(1024)
    a(256)
    n = _regions(lib)
    return {"regions": n, "PASS": n >= 1}


def node_guest():
    """a burst test the daemon started (PAOD_ROLE=guest) on a marked card: the library does nothing, dlsym hands out
    the driver's own functions"""
    mock, lib, a, free, refill, used = setup(1024)
    a(256)
    g = ctypes.CDLL(None)
    g.dlsym.restype = ctypes.c_void_p
    g.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    own = g.dlsym(mock._handle, b"cuMemAlloc_v2") == ctypes.cast(mock.cuMemAlloc_v2, ctypes.c_void_p).value
    n = _regions(lib)
    return {"regions": n, "driver_function_handed_out": own, "PASS": n == 0 and own}


def node_python():
    """installed for the node with a card marked: a Python process starts with the adapter in front of PYTHONPATH"""
    pp = os.environ.get("PYTHONPATH", "")
    exp = os.path.join(HERE, "kvlend-adapter")
    ok = pp.split(":")[0] == exp and os.environ.get("PAOD_KVLEND_AUTO") == "1"
    return {"PYTHONPATH_first": pp.split(":")[0], "PAOD_KVLEND_AUTO": os.environ.get("PAOD_KVLEND_AUTO"), "PASS": ok}


def dlsym_versions():
    """dlsym is the library's under both versions of the C library"""
    mock, lib, a, free, refill, used = setup(64)
    libc = ctypes.CDLL(None)
    libc.dlvsym.restype = ctypes.c_void_p
    libc.dlvsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    maps = [l.split() for l in open("/proc/self/maps") if len(l.split()) >= 6]
    def where(x):
        for f in maps:
            lo, hi = (int(v, 16) for v in f[0].split("-"))
            if x and lo <= x < hi:
                return os.path.basename(f[5])
        return "?"
    new, old = where(libc.dlvsym(None, b"dlsym", b"GLIBC_2.34")), where(libc.dlvsym(None, b"dlsym", b"GLIBC_2.2.5"))
    mine = os.path.basename(os.environ["LD_PRELOAD"])
    return {"GLIBC_2.34": new, "GLIBC_2.2.5": old, "PASS": new == mine and old == mine}


SCEN = {"refill_fail": refill_fail, "overlap_punch": overlap_punch, "free_punched": free_punched, "table": table,
        "big_span_thread": big_span_thread, "refill_batches": refill_batches, "native_cycle": native_cycle,
        "native_refill_fail": native_refill_fail, "native_alias": native_alias, "native_handles": native_handles,
        "native_release_while_mapped": native_release_while_mapped, "native_planes": native_planes,
        "native_big_thread": native_big_thread, "native_split_return": native_split_return, "native_mixed": native_mixed, "alloc_mixed": alloc_mixed, "dlsym_versions": dlsym_versions, "node_nomark": node_nomark, "node_mark": node_mark,
        "node_guest": node_guest, "node_python": node_python, "train_oom_wait": train_oom_wait}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(SCEN[sys.argv[1]]()))
        sys.exit(0)
    rows = []
    for chunk in ("2", "8"):
        for sc in SCEN:
            for label, extra in (("", {}), ("strict unmap", {"MOCK_STRICT_UNMAP": "1"}), ("no pre-check", {"KV_VMM_TEST_NO_PRECHECK": "1"})):
                if label == "no pre-check" and sc != "refill_fail":
                    continue
                if label == "strict unmap" and (sc in ("table", "dlsym_versions", "train_oom_wait") or sc.startswith("node_")):
                    continue
                if sc == "refill_batches" and label:
                    continue
                if sc in ("big_span_thread", "native_big_thread"):
                    if label:
                        continue
                    extra = {"MOCK_NEED_CTX": "1"}
                env = dict(os.environ, LD_PRELOAD=os.path.join(HERE, "libkvlend.so"), KV_VMM_CHUNK_MB=chunk, **extra)
                env.pop("PYTHONPATH", None)
                gate = os.path.join(HERE, "gate-" + sc)
                if sc.startswith("node_"):           # installed for the node: no launcher variable, the card marked or not
                    os.makedirs(gate, exist_ok=True)
                    if sc != "node_nomark":
                        os.makedirs(os.path.join(gate, "kvlend-" + UUID0), exist_ok=True)
                    env["PAOD_DIR"] = gate
                    if sc == "node_guest":
                        env["PAOD_ROLE"] = "guest"
                else:                                # started by the launcher: every card
                    env["PAOD_KVLEND_DIR"] = os.path.join(HERE, "ctl")
                p = subprocess.run([sys.executable, __file__, sc], env=env, capture_output=True, text=True)
                try:
                    r = json.loads(p.stdout.strip().splitlines()[-1])
                except Exception:
                    r = {"PASS": False, "crash": (p.stderr or "")[-300:]}
                rows.append((chunk, sc, label, r))
                print(f"{chunk} MiB  {sc:28s} {label:12s} {'PASS' if r.get('PASS') else 'FAIL'}  {json.dumps({k: v for k, v in r.items() if k != 'PASS'})}")
    sys.exit(0 if all(r.get("PASS") for _, _, _, r in rows) else 1)
