"""Lending adapter for vLLM 0.34 (and, through sglang_lend.py, SGLang): lends free KV-cache memory of the engine to
burst tests and takes it back when the service needs it. Put on PYTHONPATH by the node daemon for `paod-run --host --kv-lend PORT`. The engine is started as
it is: no code, configuration or argument of it changes.

Two ways in, the engine started as it is either way:
  installed for the node (root lists libpaod_host.so and libpaod_kvlend.so in /etc/ld.so.preload): the library
      puts this directory in front of PYTHONPATH of Python processes and sets PAOD_KVLEND_AUTO=1; the adapter finds
      its control directory by the card the engine runs on, <gate dir>/kvlend-<GPU UUID>, made by the daemon for the
      cards it lends from (an engine on another card leaves everything alone)
  started by paod-run --host --kv-lend: PAOD_KVLEND_DIR (the control directory) and LD_PRELOAD set by the daemon
Optional: PAOD_KVLEND_RESERVE_BLOCKS (free blocks always kept; default: one maximum-length request + 64),
  PAOD_KVLEND_BATCH (blocks moved per scheduling step, 512), PAOD_KVLEND_FIRST (first batch taken back, 128),
  PAOD_KVLEND_FALLBACK_KILL_S (5), PAOD_KVLEND_GUARD_STEPS (steps between taking blocks and unmapping them, 3),
  PAOD_KVLEND_BUSY_BLOCKS (unmapping waits while the prompts not yet computed need more blocks than this; default:
  the margin).
  Test aid: PAOD_KVLEND_DUMP_FREE=PREFIX writes the free block ids to PREFIX.NNNN.json every
  PAOD_KVLEND_DUMP_EVERY_S (5) seconds.

Where the memory is. vLLM 0.34 keeps the KV cache in one reserved range it maps itself (the extensible KV cache): one
segment per layer (block b of a layer at segment + b * stride) in the default layer-outermost layout, one segment for
all in a block-outermost one. A chunk can be unmapped only when every block with bytes in it is lent, so blocks are lent
chunk by chunk (kvlend_units.py): a piece is the range of block ids one chunk covers, in every layer the same, 32
blocks with 8 MiB chunks and 256 KiB per block, found from where the library put the chunks (vLLM maps the first 2 MiB
of a layer by itself, so the pieces start at block 8). A piece is lent when all its blocks are free; its memory is
exactly its blocks' bytes, and no other block leaves the pool. Started with --no-enable-extensible-kv-cache, vLLM
allocates the cache with cuMemAlloc instead; that works as well.

How. Everything that touches vLLM's block pool runs in the engine's own thread: at the start of every scheduling step
and, while the engine is idle, every 50 ms (the idle wait for requests is cut into 50 ms pieces). The driver calls that
unmap and map memory run in one helper thread, so the engine never waits for them.
  lend    the pieces whose blocks are all free, the one whose newest block has been free for the longest first (the
          free queue is in the order vLLM would evict), are taken out of the pool, their prefix-cache entries dropped,
          and their memory unmapped a few steps later (no work of the engine still in flight can touch them), a
          part at a time and not while prompts wait to be computed (a prefill and unmapping slow each other down)
  return  their memory is mapped again (fresh pages, same addresses) and they go back to the front of the free queue
  reclaim when blocks are lent and the free blocks, less what the requests already in the engine still need for their
          prompts (waiting ones whole, running ones the part not yet computed, plus one block each), fall under the
          reserve: reclaim_seq goes up (the daemon then stops the processes on lent memory at once), the memory is
          mapped again a batch at a time as it comes free (a first batch of PAOD_KVLEND_FIRST blocks, then
          PAOD_KVLEND_BATCH), every batch going back to the pool at once. Unmapping still queued for a lend is
          dropped (those blocks are still mapped and go back with the rest). If the memory has not come free after
          PAOD_KVLEND_FALLBACK_KILL_S, the adapter kills the processes the daemon named for the lent memory itself.
vLLM's kv_cache_usage_perc does not count lent blocks as used (they come back when requests need them); lent_blocks and
lent_bytes are in state.json. lendable_bytes there is what the pieces with all blocks free hold (counted at most twice
a second), no more than the free blocks above the reserve.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_dir = os.environ.get("PAOD_KVLEND_DIR")
_auto = os.environ.get("PAOD_KVLEND_AUTO") == "1"

if _dir or _auto:
    import importlib.abc
    import importlib.util

    sys.path.insert(0, _HERE)
    import kvlend_proto as P  # noqa: E402
    import kvlend_units as U  # noqa: E402

    _MODS = ("vllm.v1.core.sched.scheduler", "vllm.v1.engine.core", "sglang.srt.managers.scheduler")
    S = {"lib": None, "geom": None, "ok": None, "q": None, "done": [], "polls": 0, "idle_polls": 0, "steps": 0,
         "held": {}, "tag_of": {}, "tags": {}, "phase": "idle", "cur": None, "cmdq": [], "cmd_read": 0, "cmd_done": 0,
         "cmd_mtime": None, "reclaim_seq": 0, "reclaim": None, "pids": {}, "last_state": None, "last_write": 0.0,
         "fallback_done": False, "core": None, "init_tries": 0, "eff": None, "dir": _dir, "logbuf": [], "pruned": 0,
         "batch": int(os.environ.get("PAOD_KVLEND_BATCH", "512")),
         "first": int(os.environ.get("PAOD_KVLEND_FIRST", "128")),
         "guard": int(os.environ.get("PAOD_KVLEND_GUARD_STEPS", "3")),
         "fallback_s": float(os.environ.get("PAOD_KVLEND_FALLBACK_KILL_S", "5")),
         "dump": os.environ.get("PAOD_KVLEND_DUMP_FREE"), "dump_t": 0.0, "dump_n": 0,
         "dump_every": float(os.environ.get("PAOD_KVLEND_DUMP_EVERY_S", "5")),
         "wf": 0, "wf_t": 0.0, "busy": None, "reserve": None, "err": None}

    def _log(d):
        import json
        import time
        d["t"] = round(time.time(), 4)
        if S["dir"] is None:                              # the control directory is found at the first step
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
            u64p = ctypes.POINTER(ctypes.c_uint64)
            szp = ctypes.POINTER(ctypes.c_size_t)
            lib.kv_vmm_punch_ranges.argtypes = [u64p, u64p, ctypes.c_size_t]
            lib.kv_vmm_punch_ranges.restype = ctypes.c_size_t
            lib.kv_vmm_refill_ranges.argtypes = [u64p, u64p, ctypes.c_size_t, szp]
            lib.kv_vmm_refill_ranges.restype = ctypes.c_int
            lib.kv_vmm_region_at.argtypes = [ctypes.c_uint64, u64p, szp, szp]
            lib.kv_vmm_region_at.restype = ctypes.c_int
            lib.kv_vmm_regions_in.argtypes = [ctypes.c_uint64, ctypes.c_size_t, u64p, u64p, u64p, ctypes.c_size_t]
            lib.kv_vmm_regions_in.restype = ctypes.c_size_t
            lib.kv_vmm_largest_region.argtypes = [u64p, szp]
            lib.kv_vmm_largest_region.restype = ctypes.c_int
            lib.kv_vmm_capture_context.restype = ctypes.c_int
            lib.kv_vmm_lend_dir.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.kv_vmm_lend_dir.restype = ctypes.c_int
            S["lib"] = lib
        return S["lib"]

    def _ranges(runs):
        """address ranges of block runs [b0, b1) in every segment"""
        out = []
        for b0, b1 in runs:
            for p in S["geom"]["planes"]:
                out.append((p["addr"] + b0 * p["stride"], (b1 - b0) * p["stride"]))
        return out

    def _arrays(rs):
        import ctypes
        return (ctypes.c_uint64 * len(rs))(*[a for a, _ in rs]), (ctypes.c_uint64 * len(rs))(*[n for _, n in rs])

    # ---- the helper thread: driver calls only
    def _punch(runs, not_before, gen):
        """Unmap the chunks under these runs, a part at a time (about 64 driver calls), giving way to the service:
        - not once a reclaim has started since they were taken (gen): what is still mapped goes back to the
          pool with the rest;
        - not while prompts wait to be computed (more than S["busy"] blocks of them): unmapping and a prefill slow each
          other down several times over. One part every 2 s goes on all the same, so that a lend ends."""
        import time
        while S["steps"] < not_before:                    # work of the engine that may still touch them is done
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
        """map memory under these runs again, waiting (2 ms steps) while the card does not have it"""
        import ctypes
        import time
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
                if job[0] == "punch":                      # ("punch", tag, runs, estimate, not_before, reclaim_seq)
                    S["done"].append(("punched", job[1], job[2], job[3]) + _punch(job[2], job[4], job[5]))
                else:                                      # ("refill", kind, batches, timeout)
                    for runs in job[2]:
                        r = _refill(runs, job[3])
                        S["done"].append(("mapped", job[1], runs) + r)
                        if r[0] != 0:
                            break
            except Exception as e:                         # noqa: BLE001
                S["done"].append(("error", repr(e)[:200]))

    # ---- engine thread
    def _runner():
        core = S["core"]
        ex = getattr(core, "model_executor", None)
        dw = getattr(ex, "driver_worker", None)
        w = getattr(dw, "worker", dw)
        return getattr(w, "model_runner", None)

    def _geometry(sched):
        """segments of the KV cache: (address of block 0, bytes per block); None, why when it cannot be found"""
        import ctypes
        pool = sched.kv_cache_manager.block_pool
        mr = _runner()
        kv = getattr(mr, "extensible_kv_cache", None) if mr is not None else None
        if kv is not None:
            base = int(kv.buffer.base_ptr)
            segs = list(zip(kv.segment_offsets, kv.segment_strides))
            kind, committed = "extensible", int(kv.num_committed_blocks)
        else:
            cfg = sched.kv_cache_config
            tensors = [t for t in cfg.kv_cache_tensors if not getattr(t, "host_resident", False)]
            if not tensors:
                return None, "no KV cache tensors"
            b, req = ctypes.c_uint64(0), ctypes.c_size_t(0)
            _lib().kv_vmm_largest_region(ctypes.byref(b), ctypes.byref(req))
            if req.value < tensors[0].size:
                return None, "the KV cache is not memory made of chunks (libpaod_kvlend.so not preloaded?)"
            base, cap = b.value, cfg.num_blocks
            seen = {}
            for t in tensors:
                layers = getattr(t, "layers", None) or [None]
                lstride = getattr(t, "layer_stride", 0) or 0
                for li in range(len(layers)):
                    seen.setdefault(t.offset + li * lstride, t.block_stride)
            segs = sorted(seen.items())
            if len(segs) == 1 and segs[0][1] * cap < tensors[0].size:      # one stride for all (block-outermost)
                st = segs[0][1]
                segs = [(i * st * cap, st) for i in range(tensors[0].size // (st * cap))]
            kind, committed = "allocation", cap
        planes = []
        M = 64
        rb, rs, rc = (ctypes.c_uint64 * M)(), (ctypes.c_uint64 * M)(), (ctypes.c_uint64 * M)()
        for off, stride in segs:
            addr = base + int(off)
            n = _lib().kv_vmm_regions_in(addr, committed * int(stride), rb, rs, rc, M)
            regions = [(rb[i], rs[i], rc[i]) for i in range(n)]
            covered = sum(min(r[0] + r[1], addr + committed * int(stride)) - max(r[0], addr) for r in regions)
            if not regions or covered < committed * int(stride):
                return None, ("the KV cache is not memory made of chunks (libpaod_kvlend.so not preloaded, or "
                              "KV_VMM_HOOK_NATIVE=0)")
            planes.append({"addr": addr, "stride": int(stride), "regions": regions,
                           "chunk": max(r[2] for r in regions)})
        bpc = max(-(-p["chunk"] // p["stride"]) for p in planes)          # blocks the largest chunk spans
        pieces = U.pieces_of(planes, committed)                           # the chunks as ranges of block ids
        g = {"kind": kind, "planes": planes, "num_blocks": pool.num_gpu_blocks, "committed": committed,
             "block_bytes": sum(p["stride"] for p in planes), "bpc": bpc, "pieces": pieces,
             "min_piece": int((pieces["hi"] - pieces["lo"]).min()) if len(pieces["lo"]) else 0,
             "block_tokens": getattr(sched, "block_size", None)}
        if committed < pool.num_gpu_blocks:
            return g, f"the pool has {pool.num_gpu_blocks} blocks but only {committed} are backed by memory"
        if not len(pieces["lo"]):
            return g, "no chunk lies inside the KV cache"
        return g, None

    def _init(sched):
        import queue
        import threading
        if S["core"] is None and S["init_tries"] < 200:   # the engine core is seen when its loop starts
            S["init_tries"] += 1
            return
        pool = sched.kv_cache_manager.block_pool
        lib = _lib()
        ctx = lib.kv_vmm_capture_context()
        if S["dir"] is None:                              # installed for the node: the card's lending directory
            why = _find_dir(lib)
            if why is not None:
                S["ok"], S["err"] = False, why
                return
        try:
            g, why = _geometry(sched)
        except Exception as e:                            # noqa: BLE001
            g, why = None, f"KV cache geometry: {e!r}"[:300]
        if why is None and ctx != 0:
            why = "no CUDA context in the engine thread"
        S["geom"] = g
        S["ok"] = why is None
        S["err"] = why
        mml = None
        for src in (sched, getattr(sched, "vllm_config", None)):
            mml = mml or getattr(src, "max_model_len", None)
        try:
            mml = mml or sched.vllm_config.model_config.max_model_len
        except AttributeError:
            pass
        bt = (g or {}).get("block_tokens") or 16
        env = os.environ.get("PAOD_KVLEND_RESERVE_BLOCKS")
        S["reserve"] = int(env) if env else -(-int(mml or 16384) // bt) + 64
        S["margin"] = max(64, S["reserve"] // 4)        # lending stops this far above the reserve: no reclaim at once
        S["busy"] = int(os.environ.get("PAOD_KVLEND_BUSY_BLOCKS", "0")) or S["margin"]   # unmapping waits above this
        total = pool.num_gpu_blocks - 1

        def usage():                                    # lent blocks are not in use
            if not total:
                return 0
            return max(0.0, 1.0 - (pool.get_num_free_blocks() + len(S["held"])) / total)
        pool.get_usage = usage
        S["q"] = queue.Queue()
        threading.Thread(target=_worker, name="kvlend-vmm", daemon=True).start()
        S["cmd_read"] = S["cmd_done"] = P.last_command_seq(S["dir"])  # commands left from before are not replayed
        S["cmd_mtime"] = P.cmdseq_mtime(S["dir"])
        gl = None
        if g:
            gl = {k: v for k, v in g.items() if k not in ("planes", "pieces")}
            gl["segments"] = len(g["planes"])
            gl["pieces"] = U.summary(g["pieces"])
            p0 = g["planes"][0]
            gl["first_segment"] = {"addr": p0["addr"], "stride": p0["stride"], "regions": len(p0["regions"]),
                                   "chunk_mib": [r[2] >> 20 for r in p0["regions"]]}
            mib = {}
            for p in g["planes"]:
                for r in p["regions"]:
                    k = str(r[2] >> 20)
                    mib[k] = mib.get(k, 0) + (min(r[0] + r[1], p["addr"] + g["committed"] * p["stride"]) - max(r[0], p["addr"]) >> 20)
            gl["mib_by_chunk_mib"] = mib
        _log({"ev": "init", "usable": S["ok"], "why": why, "reserve_blocks": S["reserve"], "max_model_len": mml,
              "free_blocks": pool.get_num_free_blocks(), "geometry": gl})

    def _find_dir(lib):
        """<gate dir>/kvlend-<UUID> of this engine's card, if the daemon lends from it and no other engine there does;
        None when found, else why not"""
        import ctypes
        import json
        import time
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

    def _demand(sched):
        """blocks the requests in the engine still need for their prompts (a burst of long prompts shows here at once,
        while the free blocks only fall step by step as their prefill proceeds)"""
        bt = (S["geom"] or {}).get("block_tokens") or 16
        need = 0
        try:
            for r in sched.running:
                rem = r.num_prompt_tokens - r.num_computed_tokens
                if rem > 0:
                    need += -(-rem // bt) + 1
            for r in sched.waiting:
                need += -(-max(0, r.num_prompt_tokens - r.num_computed_tokens) // bt) + 1
        except (AttributeError, TypeError):
            pass
        return need

    def _state(sched, pool, now, force=False):
        g = S["geom"] or {}
        free_real = pool.get_num_free_blocks()
        room = max(0, free_real - S.get("demand", 0) - S["reserve"] - S.get("margin", 0))
        lendable = 0
        if S["ok"] and S["phase"] != "reclaiming":
            if now - S["wf_t"] > 0.5:                     # a pass over the blocks (about 1 ms): not at every step
                S["wf"], S["wf_t"] = _whole_free(pool), now
            lendable = min(room * (g.get("block_bytes") or 0), S["wf"])
        st = {"pid": os.getpid(), "usable": bool(S["ok"]), "err": S["err"], "block_bytes": g.get("block_bytes"),
              "total_blocks": pool.num_gpu_blocks - 1, "free_blocks": free_real, "reserve_blocks": S["reserve"],
              "lent_blocks": len(S["held"]), "lent_bytes": sum(t.get("bytes", 0) for t in S["tags"].values()),
              "phase": S["phase"], "cmd_done": S["cmd_done"], "lendable_bytes": lendable,
              "demand_blocks": S.get("demand", 0), "tags": S["tags"], "reclaim_seq": S["reclaim_seq"],
              "reclaim": S["reclaim"], "running": len(sched.running), "waiting": len(sched.waiting)}
        # what the daemon acts on goes out at once; counts that move every step at most every 20 ms
        key = {k: v for k, v in st.items() if k not in ("running", "waiting", "free_blocks", "demand_blocks", "lendable_bytes")}
        if force or key != S["last_state"] or now - S["last_write"] > (0.5 if S["phase"] == "idle" else 0.02):
            S["last_state"] = key
            S["last_write"] = now
            st["t"] = now
            P.write_json(os.path.join(S["dir"], P.STATE), st)

    def _finish_cmd():
        c = S["cur"]
        if c is not None:
            S["cmd_done"] = max(S["cmd_done"], c["seq"])
        S["cur"] = None
        if S["phase"] in ("lending", "returning"):
            S["phase"] = "idle"

    def _runs_of(tag=None):
        """lent blocks (of one tag, or all) as runs of consecutive ids"""
        ids = sorted(i for i, tg in S["tag_of"].items() if tag is None or tg == tag)
        runs, s0, prev = [], None, None
        for i in ids:
            if s0 is None:
                s0 = prev = i
            elif i == prev + 1:
                prev = i
            else:
                runs.append((s0, prev + 1))
                s0 = prev = i
        if s0 is not None:
            runs.append((s0, prev + 1))
        return runs

    def _batches(runs, first, size):
        out, cur, n, cap = [], [], 0, first
        for b0, b1 in runs:
            while b0 < b1:
                k = min(b1 - b0, cap - n)
                cur.append((b0, b0 + k))
                n += k
                b0 += k
                if n >= cap:
                    out.append(cur)
                    cur, n, cap = [], 0, size
        if cur:
            out.append(cur)
        return out

    def _start_reclaim(sched, pool, reason):
        import time
        S["reclaim_seq"] += 1
        if S["cur"] is not None:                         # a lend or a return in progress ends here
            if S["cur"]["op"] == "lend":
                S["tags"].get(S["cur"]["tag"], {})["done"] = True
            _finish_cmd()
        S["phase"] = "reclaiming"
        S["reclaim"] = {"seq": S["reclaim_seq"], "reason": reason, "t": time.time(), "free_at_trigger": pool.get_num_free_blocks(),
                        "demand_at_trigger": S.get("demand", 0),
                        "waiting": len(sched.waiting), "running": len(sched.running), "lent_blocks": len(S["held"]),
                        "unmapped_mib": sum(t.get("bytes", 0) for t in S["tags"].values()) >> 20,
                        "unmapping_dropped": sum(t.get("pending", 0) for t in S["tags"].values()), "mapped_mib": 0,
                        "blocks_back": 0, "first_back_ms": None, "all_back_ms": None, "fallback_killed": None}
        S["fallback_done"] = False
        _state(sched, pool, time.time(), force=True)     # at once: the daemon is waiting for this
        S["q"].put(("refill", "reclaim", _batches(_runs_of(), S["first"], S["batch"]), 120.0))
        _log({"ev": "reclaim_start", **{k: S["reclaim"][k] for k in ("seq", "reason", "free_at_trigger", "demand_at_trigger", "waiting",
                                                                       "running", "lent_blocks", "unmapped_mib", "unmapping_dropped")}})

    def _apply_done(sched, pool):
        import time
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
                    _log({"ev": "map_failed", "kind": kind, "rc": rc, "calls": tries, "ms": round(ms, 1), "still_lent": len(S["held"])})
                    if kind == "reclaim":                  # the next step starts a new reclaim with what is left
                        S["phase"] = "idle"
                    continue
                back = []
                for b0, b1 in runs:
                    for i in range(b0, b1):
                        blk = S["held"].pop(i, None)
                        if blk is None:
                            continue
                        back.append(blk)
                        tg = S["tag_of"].pop(i, None)
                        if tg in S["tags"]:
                            S["tags"][tg]["blocks"] -= 1
                pool.free_block_queue.prepend_n(back)
                S["wf_t"] = 0.0                              # what can be lent has changed
                now = time.time()
                if kind == "reclaim" and S["reclaim"] is not None:
                    R = S["reclaim"]
                    R["blocks_back"] += len(back)
                    R["mapped_mib"] += nbytes >> 20
                    if R["first_back_ms"] is None:
                        R["first_back_ms"] = round((now - R["t"]) * 1e3, 1)
                        _log({"ev": "reclaim_first_batch", "seq": R["seq"], "blocks": len(back), "ms": R["first_back_ms"],
                              "map_calls": tries, "mapped_mib": nbytes >> 20, "free_blocks": pool.get_num_free_blocks()})
                    if not S["held"]:
                        R["all_back_ms"] = round((now - R["t"]) * 1e3, 1)
                        S["tags"] = {}
                        S["phase"] = "idle"
                        _log({"ev": "reclaim_done", "seq": R["seq"], "blocks": R["blocks_back"], "ms": R["all_back_ms"],
                              "first_batch_ms": R["first_back_ms"], "mapped_mib": R["mapped_mib"],
                              "free_blocks": pool.get_num_free_blocks()})
                elif kind.startswith("return:"):
                    tag = kind[7:]
                    t = S["tags"].get(tag)
                    if t is not None and t["blocks"] <= 0:
                        S["tags"].pop(tag, None)
                        S["pids"].pop(tag, None)
                        _log({"ev": "returned", "tag": tag, "ms": round((now - t.get("t_return", now)) * 1e3, 1),
                              "free_blocks": pool.get_num_free_blocks()})
                        if S["cur"] is not None and S["cur"].get("tag") == tag:
                            _finish_cmd()
            else:
                S["err"] = d[1]
                _log({"ev": "helper_error", "what": d[1]})

    def _commands(pool):
        import time
        m = P.cmdseq_mtime(S["dir"])
        if m != S["cmd_mtime"]:                           # the daemon wrote a command since the last look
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
                                  "picking": True, "done": False, "refused": None, "t_lend": time.time()}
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
        if S["cmd_done"] > S.get("pruned", 0) + 16 and S["cur"] is None and not S["cmdq"]:
            S["pruned"] = S["cmd_done"]
            P.prune_commands(S["dir"], S["cmd_done"])     # executed ones, now and then; the newest stays

    def _held_mask(pool):
        import numpy as np
        m = np.zeros(len(pool.blocks), dtype=bool)
        if S["held"]:
            m[list(S["held"])] = True
        return m

    def _whole_free(pool):
        """bytes that could be lent now: the pieces whose blocks are all in vLLM's free queue (not referenced, not the
        null block, not lent already)"""
        import numpy as np
        held = S["held"]
        free = np.fromiter((b.ref_cnt == 0 and not getattr(b, "is_null", False) and b.block_id not in held
                            for b in pool.blocks), dtype=bool, count=len(pool.blocks))
        return U.whole_bytes(S["geom"]["pieces"], free)

    def _pick(pool, room, want):
        """pieces whose blocks are all in the free queue, the piece whose newest block is oldest first (the queue is in
        the order vLLM would evict), at most `room` blocks and about `want` bytes: block ranges [(b0, b1)], their bytes"""
        import numpy as np
        P_ = S["geom"]["pieces"]
        q = pool.free_block_queue
        pos = np.full(len(pool.blocks), -1, dtype=np.int64)
        blk, tail, i = q.fake_free_list_head.next_free_block, q.fake_free_list_tail, 0
        while blk is not None and blk is not tail:
            if not getattr(blk, "is_null", False):
                pos[blk.block_id] = i
            blk = blk.next_free_block
            i += 1
        free = pos >= 0
        w = np.nonzero(U.whole(P_, free))[0].tolist()
        w.sort(key=lambda k: int(pos[P_["lo"][k]:P_["hi"][k]].max()))
        return U.choose(P_, free, _held_mask(pool), w, room, want)

    def _lend_step(pool):
        import time
        c = S["cur"]
        if c is None or c["op"] != "lend":
            return
        tag = c["tag"]
        t = S["tags"][tag]
        if t["picking"]:
            remaining = t["asked"] - t["bytes"] - t["est_pending"]
            room = min(S["batch"], max(0, pool.get_num_free_blocks() - S.get("demand", 0) - S["reserve"] - S["margin"]))
            picked, est = (_pick(pool, room, remaining) if remaining > 0 and room >= S["geom"]["min_piece"] else ([], 0))
            if picked:
                q = pool.free_block_queue
                for b0, b1 in picked:
                    for i in range(b0, b1):
                        b = pool.blocks[i]
                        q.remove(b)
                        pool._maybe_evict_cached_block(b)
                        S["held"][i] = b
                        S["tag_of"][i] = tag
                    t["blocks"] += b1 - b0
                t["est_pending"] += est
                t["pending"] += 1
                S["wf_t"] = 0.0                              # what is left to lend has changed
                S["q"].put(("punch", tag, U.to_unmap(S["geom"]["pieces"], picked, _held_mask(pool)), est,
                            S["steps"] + S["guard"], S["reclaim_seq"]))
            elif t["pending"] == 0:
                t["picking"] = False                     # enough, or nothing more to lend now
        if not t["picking"] and t["pending"] == 0:
            t["done"] = True
            t["ms"] = round((time.time() - t["t_lend"]) * 1e3, 1)
            _log({"ev": "lent", "tag": tag, "blocks": t["blocks"], "asked": t["asked"], "bytes": t["bytes"],
                  "ms": t["ms"], "unmap_ms": t.get("unmap_ms"), "free_blocks": pool.get_num_free_blocks(),
                  "bytes_per_block": round(t["bytes"] / t["blocks"]) if t["blocks"] else None})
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

    def _dump_free(sched, pool, now):
        """test aid (PAOD_KVLEND_DUMP_FREE=path prefix): the ids of the free blocks in queue order, every few seconds,
        to see how the blocks in use scatter over the ids under a load (tools/sim_kv_frag.py reads these files)"""
        S["dump_t"] = now
        q = pool.free_block_queue
        ids, blk, tail = [], q.fake_free_list_head.next_free_block, q.fake_free_list_tail
        while blk is not None and blk is not tail:
            ids.append(blk.block_id)
            blk = blk.next_free_block
        P.write_json(f'{S["dump"]}.{S["dump_n"]:04d}.json',
                     {"t": now, "num_blocks": pool.num_gpu_blocks, "free": ids, "held": sorted(S["held"]),
                      "running": len(sched.running), "waiting": len(sched.waiting)})
        S["dump_n"] += 1

    def _poll(sched, idle=False):
        import time
        S["polls"] += 1
        S["steps"] += 1
        if idle:
            S["idle_polls"] += 1
        pool = sched.kv_cache_manager.block_pool
        if S["ok"] is None:
            _init(sched)
            if S["ok"] is None:
                return
        now = time.time()
        if S["ok"]:
            S["demand"] = _demand(sched)
            _apply_done(sched, pool)
            _commands(pool)                                   # while reclaiming: lends refused, returns void
            if S["phase"] != "reclaiming":
                _lend_step(pool)
                free = pool.get_num_free_blocks()
                if S["held"] and free - S["demand"] < S["reserve"]:
                    _start_reclaim(sched, pool, "low" if free < S["reserve"] else "demand")
            _fallback(now)
            if S["dump"] and now - S["dump_t"] >= S["dump_every"]:
                _dump_free(sched, pool, now)
        elif S["dir"] is not None:
            m = P.cmdseq_mtime(S["dir"])
            if m != S["cmd_mtime"]:                           # answer, so that the daemon does not wait
                S["cmd_mtime"] = m
                for c in P.commands_after(S["dir"], S["cmd_read"]):
                    S["cmd_read"] = S["cmd_done"] = c["seq"]
                    if c.get("op") == "lend":
                        S["tags"][c.get("tag")] = {"blocks": 0, "bytes": 0, "done": True, "pending": 0, "refused": S["err"]}
        if S["dir"] is not None:
            _state(sched, pool, now)

    def _say_once(why):
        """installed for the node, with no control directory to log to: one line on the engine's stderr"""
        if not S.get("said") and S["dir"] is None:
            S["said"] = True
            sys.stderr.write(f"paod kvlend: this engine does not lend: {why}\n")

    def _safe_poll(sched, idle=False):
        try:
            _poll(sched, idle)
            if S["ok"] is False and S["dir"] is None and not str(S["err"]).startswith("card does not lend"):
                _say_once(S["err"])
        except Exception as e:                                # the adapter must never take the engine down by itself
            S["err"] = repr(e)[:300]
            _log({"ev": "error", "what": repr(e)[:300]})
            _say_once(S["err"])

    # ---- hooks
    def _patch_scheduler(module):
        cls = module.Scheduler
        orig = cls.schedule

        def schedule(self, *a, **k):
            _safe_poll(self)
            return orig(self, *a, **k)
        cls.schedule = schedule

    def _install_idle(core):
        """while the engine waits for requests, look at the commands every 50 ms (same thread as the steps)"""
        import queue
        q = getattr(core, "input_queue", None)
        if q is None or getattr(q, "_kvlend", False):
            return
        orig_get = q.get

        def get(block=True, timeout=None):
            if not block or timeout is not None:
                return orig_get(block, timeout)
            while True:
                try:
                    return orig_get(True, 0.05)
                except queue.Empty:
                    sched = getattr(core, "scheduler", None)
                    if sched is not None and hasattr(sched, "kv_cache_manager"):
                        _safe_poll(sched, idle=True)
        q.get = get
        q._kvlend = True

    def _patch_core(module):
        for name in dir(module):
            cls = getattr(module, name)
            if isinstance(cls, type) and "run_busy_loop" in cls.__dict__:
                orig = cls.__dict__["run_busy_loop"]

                def run_busy_loop(self, *a, _orig=orig, **k):
                    if S["core"] is None:
                        S["core"] = self                      # for the model runner: where the KV cache is
                    try:
                        _install_idle(self)
                    except Exception as e:                    # noqa: BLE001
                        _log({"ev": "idle_hook_error", "what": repr(e)[:300]})
                    return _orig(self, *a, **k)
                setattr(cls, "run_busy_loop", run_busy_loop)

    class _Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self.busy = set()

        def find_spec(self, fullname, path, target=None):
            if fullname not in _MODS or fullname in self.busy:
                return None
            self.busy.add(fullname)
            try:
                spec = importlib.util.find_spec(fullname)
            except Exception:                                 # noqa: BLE001
                spec = None
            finally:
                self.busy.discard(fullname)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            orig = spec.loader.exec_module

            def exec_module(module, _orig=orig, _name=fullname):
                _orig(module)
                try:
                    if _name.startswith("sglang."):
                        import sglang_lend                    # SGLang: an adapter of its own (sglang_lend.py)
                        sglang_lend.install(module, P)
                    else:
                        (_patch_scheduler if _name.endswith("scheduler") else _patch_core)(module)
                except Exception as e:                        # noqa: BLE001
                    _log({"ev": "patch_error", "module": _name, "what": repr(e)[:300]})
            try:
                spec.loader.exec_module = exec_module
            except Exception:                                 # noqa: BLE001
                pass
            return spec

    sys.meta_path.insert(0, _Finder())

    if _auto:                                                  # training jobs on cards the daemon lends from (train_lend.py)
        try:
            _g = os.environ.get("PAOD_DIR") or "/dev/shm/paod-gate"
            if any(n.startswith("trainlend-") for n in os.listdir(_g)):
                import train_lend
                train_lend.start(P)
        except OSError:
            pass

# a sitecustomize of the environment itself still runs
try:
    import importlib.machinery
    import importlib.util as _ilu
    _spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _HERE])
    if _spec is not None and _spec.loader is not None and os.path.abspath(os.path.dirname(_spec.origin or "")) != _HERE:
        _m = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_m)
except Exception:  # noqa: BLE001
    pass
