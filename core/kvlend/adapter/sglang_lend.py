"""Lending adapter for SGLang (loaded by sitecustomize.py when SGLang's scheduler module is imported): lends free
KV-cache memory of the engine to burst tests and takes it back when the service needs it. The engine runs as it is.

Same protocol with the daemon as the vLLM adapter (kvlend_proto.py; PAOD_KVLEND_DIR), same library
(libpaod_kvlend.so in LD_PRELOAD), same rules: lend what the daemon asks for out of the free pool down to a reserve
plus a margin, take everything back as soon as the free pool less the queued prompts falls under the reserve (the daemon
stops the processes on lent memory at once), a first batch then larger ones, every batch back in the pool as soon as
it is mapped.

Where the memory is. SGLang keeps K and V of every layer in a buffer of its own: token (or page) t of layer l at
buffer + t * row bytes. Its free pool is a list of free token (page) ids on the device, handed out from the front; the
prefix cache is a separate tree whose tokens are not in that list. A chunk can be unmapped only when every id with
bytes in it is lent, so ids are lent chunk by chunk (kvlend_units.py): a piece is the range of ids one chunk covers,
4096 tokens with 8 MiB chunks and 2 KiB per token. The key and the value buffer of a layer lie one after the other in
one allocation, so the pieces of the value buffers begin 2719 tokens off those of the key buffers and overlap them. A
piece is lent when all its ids are free (the highest first: the allocator hands out the lowest ids first after
sorting): its ids leave the free list and its chunks are unmapped; the other half of those ids' memory comes free
when the overlapping pieces are taken too, which the highest-first order does next.

Free memory in SGLang is the free list plus what only the prefix cache holds (SGLang evicts it when it needs memory):
lending counts both, and when the free list alone is short it first evicts the coldest cached prefixes through
SGLang's own eviction (the counterpart of vLLM's free queue, which holds cached blocks in eviction order); the service
takes its memory back when free plus evictable, less the queued prompts, falls under the reserve. lendable_bytes in
state.json is what the pieces with all ids free hold (counted once a second: the free list is on the device) plus a
share of the evictable ids, the share being what evicting gave in earlier lends (evicted ids need not complete a piece).

Accounting. Lent ids are taken out of the free list, so admission (which reads the allocator) does not count them.
SGLang's pool statistics (its self-check, load reports, metrics and usage) come from one place,
SchedulerPoolStatsObserver._get_token_info; there lent ids count as available: the self-check stays balanced and lent
memory is not counted as used.
"""
import os
import time

S = {"lib": None, "geom": None, "ok": None, "q": None, "done": [], "polls": 0, "steps": 0, "held": None,
     "tag_of": {}, "tags": {}, "phase": "idle", "cur": None, "cmdq": [], "cmd_read": 0, "cmd_done": 0, "pruned": 0,
     "cmd_mtime": None, "reclaim_seq": 0, "reclaim": None, "pids": {}, "last_state": None, "last_write": 0.0,
     "fallback_done": False, "sched": None, "eff": 0.9, "wf": 0, "wf_t": 0.0, "reserve": None, "margin": None, "err": None,
     "busy": None,
     "batch": int(os.environ.get("PAOD_KVLEND_SGL_BATCH_TOKENS", str(1 << 17))),
     "first": int(os.environ.get("PAOD_KVLEND_SGL_FIRST_TOKENS", str(1 << 15))),
     "guard": int(os.environ.get("PAOD_KVLEND_GUARD_STEPS", "3")),
     "fallback_s": float(os.environ.get("PAOD_KVLEND_FALLBACK_KILL_S", "5"))}
S["dir"] = os.environ.get("PAOD_KVLEND_DIR")         # None: installed for the node, found by the card at the first step
S["logbuf"] = []
P = None
U = None


def _log(d):
    import json
    d["t"] = round(time.time(), 4)
    if S["dir"] is None:
        if len(S["logbuf"]) < 100:
            S["logbuf"].append(d)
        return
    try:
        with open(os.path.join(S["dir"], "adapter.log"), "a") as f:
            for x in S["logbuf"] + [d]:
                f.write(json.dumps(x) + "\n")
        S["logbuf"] = []
    except OSError:
        pass


def _libpath():
    """the library as loaded in this process (from LD_PRELOAD, or /etc/ld.so.preload when installed for the node)"""
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                if "libpaod_kvlend" in line:
                    return line.split(None, 5)[-1].strip()
    except OSError:
        pass
    return None


def _lib():
    import ctypes
    if S["lib"] is None:
        path = _libpath()
        if not path:
            raise RuntimeError("libpaod_kvlend.so is not loaded in this process")
        lib = ctypes.CDLL(path)
        u64p, szp = ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t)
        lib.kv_vmm_punch_ranges.argtypes = [u64p, u64p, ctypes.c_size_t]
        lib.kv_vmm_punch_ranges.restype = ctypes.c_size_t
        lib.kv_vmm_refill_ranges.argtypes = [u64p, u64p, ctypes.c_size_t, szp]
        lib.kv_vmm_refill_ranges.restype = ctypes.c_int
        lib.kv_vmm_regions_in.argtypes = [ctypes.c_uint64, ctypes.c_size_t, u64p, u64p, u64p, ctypes.c_size_t]
        lib.kv_vmm_regions_in.restype = ctypes.c_size_t
        lib.kv_vmm_capture_context.restype = ctypes.c_int
        lib.kv_vmm_lend_dir.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.kv_vmm_lend_dir.restype = ctypes.c_int
        S["lib"] = lib
    return S["lib"]


# ---- geometry and estimates
def _ranges(runs):
    out = []
    for a, b in runs:
        for p in S["geom"]["planes"]:
            out.append((p["addr"] + a * p["stride"], (b - a) * p["stride"]))
    return out


def _arrays(rs):
    import ctypes
    return (ctypes.c_uint64 * len(rs))(*[x for x, _ in rs]), (ctypes.c_uint64 * len(rs))(*[n for _, n in rs])


def _geometry(sched):
    import ctypes
    alloc = sched.token_to_kv_pool_allocator
    kv = alloc.get_kvcache()
    page = int(getattr(alloc, "page_size", 1) or 1)
    bufs = list(getattr(kv, "k_buffer", None) or []) + list(getattr(kv, "v_buffer", None) or [])
    if not bufs:
        return None, f"no k_buffer/v_buffer in {type(kv).__name__} (only MHA pools are covered)"
    units = int(alloc.size // page) + 1                    # ids 1 .. size/page; 0 is a padded slot
    planes, M = [], 64
    rb, rs, rc = (ctypes.c_uint64 * M)(), (ctypes.c_uint64 * M)(), (ctypes.c_uint64 * M)()
    for t in bufs:
        stride = int(t.stride(0) * t.element_size()) * page   # bytes of one id (token or page)
        addr = int(t.data_ptr())
        n = _lib().kv_vmm_regions_in(addr, units * stride, rb, rs, rc, M)
        regions = [(rb[i], rs[i], rc[i]) for i in range(n)]
        covered = sum(min(r[0] + r[1], addr + units * stride) - max(r[0], addr) for r in regions)
        if not regions or covered < units * stride:
            return None, "the KV cache is not memory made of chunks (libpaod_kvlend.so not preloaded?)"
        planes.append({"addr": addr, "stride": stride, "regions": regions, "chunk": max(r[2] for r in regions)})
    bpc = max(-(-p["chunk"] // p["stride"]) for p in planes)
    pieces = U.pieces_of(planes, units)                    # the chunks as ranges of ids
    g = {"planes": planes, "page": page, "units": units, "unit_bytes": sum(p["stride"] for p in planes), "bpc": bpc,
         "pieces": pieces, "min_piece": int((pieces["hi"] - pieces["lo"]).min()) if len(pieces["lo"]) else 0}
    if not len(pieces["lo"]):
        return g, "no chunk lies inside the KV cache"
    return g, None


# ---- helper thread
def _punch(runs, not_before, gen):
    """Unmap the chunks under these runs, a part at a time (about 64 driver calls), giving way to the service:
    - not once a reclaim has started since they were taken (gen): what is still mapped goes back to the free list
      with the rest;
    - not while prompts wait to be computed (more than S["busy"] ids of them): unmapping and a prefill slow each
      other down several times over. One part every 2 s goes on all the same, so that a lend ends."""
    while S["steps"] < not_before:
        if gen != S["reclaim_seq"]:
            return 0, 0.0
        time.sleep(0.001)
    n, t0 = 0, time.perf_counter()
    for part in U.prefixes(runs, S["geom"]["pieces"]["part"]):
        t_wait = time.time()
        while gen == S["reclaim_seq"] and S.get("demand", 0) > (S["busy"] or 0) and time.time() - t_wait < 2.0:
            time.sleep(0.005)
        if gen != S["reclaim_seq"]:
            break
        a, b = _arrays(_ranges(part))
        n += _lib().kv_vmm_punch_ranges(a, b, len(a))
    return n, (time.perf_counter() - t0) * 1e3


def _refill(runs, timeout_s):
    import ctypes
    a, b = _arrays(_ranges(runs))
    n = ctypes.c_size_t(0)
    t0, deadline, tries = time.perf_counter(), time.time() + timeout_s, 0
    while True:
        rc = _lib().kv_vmm_refill_ranges(a, b, len(a), ctypes.byref(n))
        tries += 1
        if rc != -2 or time.time() > deadline:
            break
        time.sleep(0.002)
    return rc, n.value, tries, (time.perf_counter() - t0) * 1e3, time.time()


def _worker():
    while True:
        job = S["q"].get()
        try:
            if job[0] == "punch":
                S["done"].append(("punched", job[1], job[2], job[3]) + _punch(job[2], job[4], job[5]))
            else:
                for runs in job[2]:
                    r = _refill(runs, job[3])
                    S["done"].append(("mapped", job[1], runs) + r)
                    if r[0] != 0:
                        break
        except Exception as e:                             # noqa: BLE001
            S["done"].append(("error", repr(e)[:200]))


# ---- the free list (scheduler thread only)
def _free_ids(alloc):
    """all free ids (merged and sorted on the host)"""
    import numpy as np
    parts = [alloc.free_pages]
    rel = getattr(alloc, "release_pages", None)
    if rel is not None and len(rel):
        parts.append(rel)
    ids = np.concatenate([x.detach().to("cpu").numpy() for x in parts]) if parts else np.zeros(0, dtype=np.int64)
    ids.sort()
    return ids


def _take(alloc, ids):
    """remove ids (a host int64 array) from the free list"""
    import torch
    lent = torch.as_tensor(ids, dtype=alloc.free_pages.dtype, device=alloc.free_pages.device)
    alloc.free_pages = alloc.free_pages[~torch.isin(alloc.free_pages, lent)]
    rel = getattr(alloc, "release_pages", None)
    if rel is not None and len(rel):
        alloc.release_pages = rel[~torch.isin(rel, lent)]


def _give(alloc, ids):
    import torch
    back = torch.as_tensor(ids, dtype=alloc.free_pages.dtype, device=alloc.free_pages.device)
    alloc.free_pages = torch.cat((alloc.free_pages, back))
    if getattr(alloc, "need_sort", False):
        alloc.free_pages, _ = torch.sort(alloc.free_pages)


def _held_count():
    return 0 if S["held"] is None else int(S["held"].sum())


def _runs_of(tag=None):
    import numpy as np
    if S["held"] is None:
        return []
    ids = np.nonzero(S["held"])[0]
    if tag is not None:
        ids = np.array([i for i in ids if S["tag_of"].get(int(i)) == tag], dtype=np.int64)
    return _runs(ids)


def _runs(ids):
    import numpy as np
    if len(ids) == 0:
        return []
    cut = np.nonzero(np.diff(ids) != 1)[0]
    starts = np.concatenate(([0], cut + 1))
    ends = np.concatenate((cut + 1, [len(ids)]))
    return [(int(ids[s]), int(ids[e - 1]) + 1) for s, e in zip(starts, ends)]


def _batches(runs, first, size):
    out, cur, n, cap = [], [], 0, first
    for a, b in runs:
        while a < b:
            k = min(b - a, cap - n)
            cur.append((a, a + k))
            n += k
            a += k
            if n >= cap:
                out.append(cur)
                cur, n, cap = [], 0, size
    if cur:
        out.append(cur)
    return out


# ---- scheduler thread
def _find_dir(lib):
    """<gate dir>/kvlend-<UUID> of this engine's card, if the daemon lends from it and no other engine there does"""
    import ctypes
    import json
    buf = ctypes.create_string_buffer(512)
    if not lib.kv_vmm_lend_dir(buf, len(buf)):
        return f"card does not lend ({buf.value.decode() or 'no card'})"
    d = buf.value.decode()
    try:
        with open(os.path.join(d, P.STATE)) as f:
            x = json.load(f)
        pid = int(x.get("pid") or 0)
        if pid and pid != os.getpid() and time.time() - float(x.get("t") or 0) < 5.0:
            os.kill(pid, 0)
            return f"another engine (pid {pid}) lends from this card"
    except (OSError, ValueError):
        pass
    S["dir"] = d
    return None


def _init(sched):
    import queue
    import threading
    import numpy as np
    lib = _lib()
    ctx = lib.kv_vmm_capture_context()
    if S["dir"] is None:
        why = _find_dir(lib)
        if why is not None:
            S["ok"], S["err"] = False, why
            return
    try:
        g, why = _geometry(sched)
    except Exception as e:                                 # noqa: BLE001
        g, why = None, f"KV cache geometry: {e!r}"[:300]
    if why is None and ctx != 0:
        why = "no CUDA context in the scheduler thread"
    S["geom"], S["ok"], S["err"] = g, why is None, why
    if g:
        S["held"] = np.zeros(g["units"] + 1, dtype=bool)
        page = g["page"]
        ctxlen = int(getattr(sched, "max_req_input_len", 0) or getattr(sched.model_config, "context_len", 16384))
        env = os.environ.get("PAOD_KVLEND_RESERVE_TOKENS")
        S["reserve"] = -(-int(env or (ctxlen + 4096)) // page)          # in ids
        S["margin"] = max(-(-4096 // page), S["reserve"] // 4)
        S["busy"] = int(os.environ.get("PAOD_KVLEND_BUSY_TOKENS", "0")) // page or S["margin"]   # unmapping waits above this
    S["q"] = queue.Queue()
    threading.Thread(target=_worker, name="kvlend-vmm", daemon=True).start()
    S["cmd_read"] = S["cmd_done"] = P.last_command_seq(S["dir"])
    S["cmd_mtime"] = P.cmdseq_mtime(S["dir"])
    gl = None
    if g:
        gl = {k: v for k, v in g.items() if k not in ("planes", "pieces")}
        gl["buffers"] = len(g["planes"])
        gl["pieces"] = U.summary(g["pieces"])
        p0 = g["planes"][0]
        gl["first_buffers"] = [{"addr": q["addr"], "regions": [[r[0] - q["addr"], r[1], r[2]] for r in q["regions"]]}
                               for q in (g["planes"][0], g["planes"][len(g["planes"]) // 2])]
        mib = {}
        for p in g["planes"]:
            for r in p["regions"]:
                k = str(r[2] >> 20)
                mib[k] = mib.get(k, 0) + (r[1] >> 20)
        gl["mib_by_chunk_mib"] = mib
    _log({"ev": "init", "engine": "sglang", "usable": S["ok"], "why": why, "reserve_ids": S["reserve"], "geometry": gl,
          "free_ids": int(sched.token_to_kv_pool_allocator.available_size() // max(1, (g or {}).get("page", 1)))})


def _demand(sched):
    """ids the queued and partly computed prompts still need"""
    page = (S["geom"] or {}).get("page", 1)
    need = 0
    try:
        for r in getattr(sched, "waiting_queue", []) or []:
            n = len(r.origin_input_ids) - len(getattr(r, "prefix_indices", []) or [])
            need += -(-max(0, n) // page) + 1
        cr = getattr(sched, "chunked_req", None)
        if cr is not None:
            done = len(getattr(cr, "prefix_indices", []) or [])
            need += -(-max(0, len(cr.origin_input_ids) - done) // page) + 1
    except (AttributeError, TypeError):
        pass
    return need


def _free_now(sched):
    page = (S["geom"] or {}).get("page", 1)
    return int(sched.token_to_kv_pool_allocator.available_size() // page)


def _evictable(sched):
    """ids held only by the prefix cache (SGLang evicts them itself when it needs memory)"""
    page = (S["geom"] or {}).get("page", 1)
    try:
        return int(sched.tree_cache.evictable_size() // page)
    except Exception:                                      # noqa: BLE001
        return 0


def _evict(sched, ids):
    """evict the coldest cached prefixes (SGLang's own LRU eviction) until about `ids` more ids are free"""
    page = (S["geom"] or {}).get("page", 1)
    try:
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        r = sched.tree_cache.evict(EvictParams(num_tokens=int(ids * page)))
        return int(getattr(r, "num_tokens_evicted", 0) // page)
    except Exception as e:                                 # noqa: BLE001
        _log({"ev": "evict_error", "what": repr(e)[:200]})
        return 0


def _state(sched, now, force=False):
    g = S["geom"] or {}
    free, evict = _free_now(sched), _evictable(sched)
    room = max(0, free + evict - S.get("demand", 0) - (S["reserve"] or 0) - (S["margin"] or 0))
    lendable = 0
    if S["ok"] and S["phase"] != "reclaiming":
        if now - S["wf_t"] > 1.0:                          # the free list is on the device: a copy, once a second
            S["wf"], S["wf_t"] = _whole_free(sched), now
        lendable = int(min(room * g.get("unit_bytes", 0), S["wf"] + evict * g.get("unit_bytes", 0) * S["eff"]))
    st = {"pid": os.getpid(), "engine": "sglang", "usable": bool(S["ok"]), "err": S["err"], "block_bytes": g.get("unit_bytes"),
          "total_blocks": g.get("units"), "free_blocks": free, "reserve_blocks": S["reserve"], "lent_blocks": _held_count(),
          "lent_bytes": sum(t.get("bytes", 0) for t in S["tags"].values()), "phase": S["phase"], "cmd_done": S["cmd_done"],
          "lendable_bytes": lendable, "demand_blocks": S.get("demand", 0), "tags": S["tags"], "reclaim_seq": S["reclaim_seq"],
          "reclaim": S["reclaim"], "room_blocks": room, "margin_blocks": S["margin"], "evictable_blocks": evict,
          "running": len(getattr(getattr(sched, "running_batch", None), "reqs", []) or []),
          "waiting": len(getattr(sched, "waiting_queue", []) or [])}
    key = {k: v for k, v in st.items() if k not in ("running", "waiting", "free_blocks", "demand_blocks", "lendable_bytes",
                                                     "room_blocks", "evictable_blocks")}
    if force or key != S["last_state"] or now - S["last_write"] > (0.5 if S["phase"] == "idle" else 0.02):
        S["last_state"], S["last_write"] = key, now
        st["t"] = now
        P.write_json(os.path.join(S["dir"], P.STATE), st)


def _finish_cmd():
    c = S["cur"]
    if c is not None:
        S["cmd_done"] = max(S["cmd_done"], c["seq"])
    S["cur"] = None
    if S["phase"] in ("lending", "returning"):
        S["phase"] = "idle"


def _start_reclaim(sched, reason):
    S["reclaim_seq"] += 1
    if S["cur"] is not None:
        if S["cur"]["op"] == "lend":
            S["tags"].get(S["cur"]["tag"], {})["done"] = True
        _finish_cmd()
    S["phase"] = "reclaiming"
    S["reclaim"] = {"seq": S["reclaim_seq"], "reason": reason, "t": time.time(), "free_at_trigger": _free_now(sched),
                    "demand_at_trigger": S.get("demand", 0), "lent_blocks": _held_count(), "blocks_back": 0,
                    "unmapped_mib": sum(t.get("bytes", 0) for t in S["tags"].values()) >> 20,
                    "unmapping_dropped": sum(t.get("pending", 0) for t in S["tags"].values()), "mapped_mib": 0,
                    "first_back_ms": None, "all_back_ms": None, "fallback_killed": None}
    S["fallback_done"] = False
    _state(sched, time.time(), force=True)
    S["q"].put(("refill", "reclaim", _batches(_runs_of(), S["first"], S["batch"]), 120.0))
    _log({"ev": "reclaim_start", **{k: S["reclaim"][k] for k in ("seq", "reason", "free_at_trigger", "demand_at_trigger", "lent_blocks",
                                                                   "unmapped_mib", "unmapping_dropped")}})


def _apply_done(sched):
    import numpy as np
    alloc = sched.token_to_kv_pool_allocator
    while S["done"]:
        d = S["done"].pop(0)
        if d[0] == "punched":
            tag, runs, est, nbytes, ms = d[1:]
            t = S["tags"].get(tag)
            if t is not None:
                t["pending"] -= 1
                t["bytes"] += nbytes
                t["est_pending"] -= est
                t["unmap_ms"] = round(t.get("unmap_ms", 0) + ms, 1)
        elif d[0] == "mapped":
            kind, runs, rc, nbytes, tries, ms, t_done = d[1:]
            if rc != 0:
                S["err"] = f"mapping memory again failed ({rc}) for {kind}"
                _log({"ev": "map_failed", "kind": kind, "rc": rc, "calls": tries, "ms": round(ms, 1), "still_lent": _held_count()})
                if kind == "reclaim":
                    S["phase"] = "idle"
                continue
            ids = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in runs]) if runs else np.zeros(0, dtype=np.int64)
            ids = ids[S["held"][ids]]
            S["held"][ids] = False
            S["wf_t"] = 0.0                                # what can be lent has changed
            for i in ids.tolist():
                tg = S["tag_of"].pop(i, None)
                if tg in S["tags"]:
                    S["tags"][tg]["blocks"] -= 1
            _give(alloc, ids)
            now = time.time()
            if kind == "reclaim" and S["reclaim"] is not None:
                R = S["reclaim"]
                R["blocks_back"] += len(ids)
                R["mapped_mib"] += nbytes >> 20
                if R["first_back_ms"] is None:
                    R["first_back_ms"] = round((now - R["t"]) * 1e3, 1)
                    _log({"ev": "reclaim_first_batch", "seq": R["seq"], "ids": len(ids), "ms": R["first_back_ms"],
                          "mapped_mib": nbytes >> 20})
                if not _held_count():
                    R["all_back_ms"] = round((now - R["t"]) * 1e3, 1)
                    S["tags"] = {}
                    S["phase"] = "idle"
                    _log({"ev": "reclaim_done", "seq": R["seq"], "ids": R["blocks_back"], "ms": R["all_back_ms"],
                          "first_batch_ms": R["first_back_ms"], "mapped_mib": R["mapped_mib"]})
            elif kind.startswith("return:"):
                tag = kind[7:]
                t = S["tags"].get(tag)
                if t is not None and t["blocks"] <= 0:
                    S["tags"].pop(tag, None)
                    S["pids"].pop(tag, None)
                    _log({"ev": "returned", "tag": tag, "ms": round((now - t.get("t_return", now)) * 1e3, 1)})
                    if S["cur"] is not None and S["cur"].get("tag") == tag:
                        _finish_cmd()
        else:
            S["err"] = d[1]
            _log({"ev": "helper_error", "what": d[1]})


def _commands():
    m = P.cmdseq_mtime(S["dir"])
    if m != S["cmd_mtime"]:
        S["cmd_mtime"] = m
        for c in P.commands_after(S["dir"], S["cmd_read"]):
            S["cmd_read"] = c["seq"]
            S["cmdq"].append(c)
    while S["cur"] is None and S["cmdq"]:
        m = S["cmdq"].pop(0)
        op, tag = m.get("op"), m.get("tag")
        if op == "pids":
            S["pids"][tag] = [int(x) for x in m.get("pids") or []]
            S["cmd_done"] = m["seq"]
        elif op == "lend":
            if S["phase"] == "reclaiming" or not S["ok"]:
                S["tags"][tag] = {"blocks": 0, "bytes": 0, "done": True, "pending": 0, "est_pending": 0,
                                  "refused": "the service is taking its memory back" if S["ok"] else S["err"]}
                S["cmd_done"] = m["seq"]
                continue
            S["tags"][tag] = {"blocks": 0, "bytes": 0, "asked": int(m.get("bytes", 0)), "est_pending": 0, "pending": 0,
                              "picking": True, "done": False, "refused": None, "t_lend": time.time(),
                              "whole_free_at_start": _whole_free(S["sched"]) if S["sched"] is not None else 0}
            S["cur"] = m
            S["phase"] = "lending"
        elif op == "return":
            t = S["tags"].get(tag)
            runs = _runs_of(tag)
            if S["phase"] == "reclaiming" or t is None or not runs:
                S["tags"].pop(tag, None)
                S["pids"].pop(tag, None)
                S["cmd_done"] = m["seq"]
                continue
            t["t_return"] = time.time()
            S["cur"] = m
            S["phase"] = "returning"
            S["q"].put(("refill", "return:" + tag, _batches(runs, S["batch"], S["batch"]), 30.0))
        else:
            S["cmd_done"] = m["seq"]
    if S["cmd_done"] > S["pruned"] + 16 and S["cur"] is None and not S["cmdq"]:
        S["pruned"] = S["cmd_done"]
        P.prune_commands(S["dir"], S["cmd_done"])


def _free_mask(sched):
    """True for the ids in SGLang's free list (a copy from the device)"""
    import numpy as np
    n = S["geom"]["units"]
    m = np.zeros(n + 1, dtype=bool)
    ids = _free_ids(sched.token_to_kv_pool_allocator)
    m[ids[(ids > 0) & (ids <= n)]] = True
    return m


def _whole_free(sched):
    """bytes that could be lent now: the pieces whose ids are all free"""
    return U.whole_bytes(S["geom"]["pieces"], _free_mask(sched))


def _pick(sched, room, want):
    """pieces whose ids are all free, the highest first, at most `room` ids and about `want` bytes: id ranges, bytes"""
    import numpy as np
    P_ = S["geom"]["pieces"]
    free = _free_mask(sched)
    w = np.nonzero(U.whole(P_, free))[0]
    order = w[np.argsort(-P_["hi"][w], kind="stable")].tolist()
    return U.choose(P_, free, S["held"], order, room, want)


def _lend_step(sched):
    import numpy as np
    c = S["cur"]
    if c is None or c["op"] != "lend":
        return
    tag = c["tag"]
    t = S["tags"][tag]
    if t["picking"]:
        remaining = t["asked"] - t["bytes"] - t["est_pending"]
        keep = S.get("demand", 0) + S["reserve"] + S["margin"]
        if remaining > 0:
            g = S["geom"]
            want = min(S["batch"], -(-remaining // g["unit_bytes"]) + 4 * g["bpc"])
            short = want - max(0, _free_now(sched) - keep)
            if short > 0 and _evictable(sched) > 0:             # the free list alone is short: cold cached prefixes go
                t["evicted"] = t.get("evicted", 0) + _evict(sched, min(short, _evictable(sched)))
        room = min(S["batch"], max(0, _free_now(sched) - keep))
        runs, est = _pick(sched, room, remaining) if remaining > 0 and room >= S["geom"]["min_piece"] else ([], 0)
        if runs:
            ids = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in runs])
            _take(sched.token_to_kv_pool_allocator, ids)
            S["held"][ids] = True
            for i in ids.tolist():
                S["tag_of"][i] = tag
            t["blocks"] += len(ids)
            t["est_pending"] += est
            t["pending"] += 1
            S["wf_t"] = 0.0
            S["q"].put(("punch", tag, U.to_unmap(S["geom"]["pieces"], runs, S["held"]), est, S["steps"] + S["guard"],
                        S["reclaim_seq"]))
        elif t["pending"] == 0:
            t["picking"] = False
    if not t["picking"] and t["pending"] == 0:
        t["done"] = True
        t["ms"] = round((time.time() - t["t_lend"]) * 1e3, 1)
        if t.get("evicted", 0) > 0:                        # what evicting gave: evicted ids need not complete a unit
            gained = max(0, t["bytes"] - t.get("whole_free_at_start", 0))
            S["eff"] = max(0.05, min(1.0, 0.5 * S["eff"] + 0.5 * min(1.0, gained / (t["evicted"] * S["geom"]["unit_bytes"]))))
        _log({"ev": "lent", "tag": tag, "ids": t["blocks"], "asked": t["asked"], "bytes": t["bytes"], "ms": t["ms"],
              "evicted_ids": t.get("evicted", 0), "whole_free_at_start": t.get("whole_free_at_start"),
              "unmap_ms": t.get("unmap_ms"), "free_ids": _free_now(sched), "evict_share": round(S["eff"], 3)})
        _finish_cmd()


def _fallback(now):
    R = S["reclaim"]
    if S["phase"] != "reclaiming" or R is None or S["fallback_done"] or R["blocks_back"] or now - R["t"] < S["fallback_s"]:
        return
    import signal
    S["fallback_done"] = True
    killed = []
    for tag, pids in S["pids"].items():
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
    R["fallback_killed"] = killed
    _log({"ev": "fallback_kill", "seq": R["seq"], "pids": killed, "after_s": round(now - R["t"], 2)})


def _poll(sched):
    S["polls"] += 1
    S["steps"] += 1
    if S["ok"] is None:
        _init(sched)
    now = time.time()
    if S["ok"]:
        S["demand"] = _demand(sched)
        _apply_done(sched)
        _commands()
        if S["phase"] != "reclaiming":
            _lend_step(sched)
            free = _free_now(sched) + _evictable(sched)            # SGLang frees cached prefixes itself when it needs them
            if _held_count() and free - S["demand"] < S["reserve"]:
                _start_reclaim(sched, "low" if free < S["reserve"] else "demand")
        _fallback(now)
    elif S["dir"] is not None:
        m = P.cmdseq_mtime(S["dir"])
        if m != S["cmd_mtime"]:
            S["cmd_mtime"] = m
            for c in P.commands_after(S["dir"], S["cmd_read"]):
                S["cmd_read"] = S["cmd_done"] = c["seq"]
                if c.get("op") == "lend":
                    S["tags"][c.get("tag")] = {"blocks": 0, "bytes": 0, "done": True, "pending": 0, "refused": S["err"]}
    if S["dir"] is not None:
        _state(sched, now)


def _say_once(why):
    """installed for the node, with no control directory to log to: one line on the engine's stderr"""
    import sys
    if not S.get("said") and S["dir"] is None:
        S["said"] = True
        sys.stderr.write(f"paod kvlend: this engine does not lend: {why}\n")


def _safe_poll(sched):
    try:
        _poll(sched)
        if S["ok"] is False and S["dir"] is None and not str(S["err"]).startswith("card does not lend"):
            _say_once(S["err"])
    except Exception as e:                                  # the adapter must never take the engine down by itself
        S["err"] = repr(e)[:300]
        _log({"ev": "error", "what": repr(e)[:300]})
        _say_once(S["err"])


def install(module, proto):
    """patch SGLang's scheduler module (called by sitecustomize.py once it is imported)"""
    global P, U
    P = proto
    import kvlend_units
    U = kvlend_units
    import sys
    cls = module.Scheduler
    orig_next = cls.get_next_batch_to_run

    def get_next_batch_to_run(self, *a, **k):
        S["sched"] = self
        _safe_poll(self)
        return orig_next(self, *a, **k)
    cls.get_next_batch_to_run = get_next_batch_to_run

    # while idle the scheduler sleeps in 1 s polls of its sockets: cut into 50 ms pieces with a look in between
    idle = sys.modules.get("sglang.srt.managers.scheduler_components.idle_sleeper")
    if idle is not None and hasattr(idle, "IdleSleeper"):
        orig_sleep = idle.IdleSleeper.maybe_sleep

        def maybe_sleep(self, *a, **k):
            t_end = time.time() + 1.0
            while time.time() < t_end:
                if self.poller.poll(50):
                    break
                if S["sched"] is not None:
                    _safe_poll(S["sched"])
            saved = self.poller.poll
            self.poller.poll = lambda timeout=None: []    # the original's own wait is already done
            try:
                return orig_sleep(self, *a, **k)
            finally:
                self.poller.poll = saved
        idle.IdleSleeper.maybe_sleep = maybe_sleep

    # pool statistics: lent ids count as available (not used); the self-check stays balanced
    obs = sys.modules.get("sglang.srt.managers.scheduler_components.pool_stats_observer")
    if obs is not None and hasattr(obs, "SchedulerPoolStatsObserver"):
        orig_info = obs.SchedulerPoolStatsObserver._get_token_info

        def _get_token_info(self, *a, **k):
            ps = orig_info(self, *a, **k)
            lent = _held_count() * ((S["geom"] or {}).get("page", 1))
            if lent:
                ps.full_available_size += lent
                ps.full_num_used -= lent
                ps.full_token_usage = ps.full_num_used / ps.full_capacity if ps.full_capacity else 0.0
            return ps
        obs.SchedulerPoolStatsObserver._get_token_info = _get_token_info
    _log({"ev": "patched", "engine": "sglang", "idle": idle is not None, "stats": obs is not None})
