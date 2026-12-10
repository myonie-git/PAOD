#!/usr/bin/env python3
"""Offline check of what the vLLM adapter lends (no engine, no GPU): its own functions on the layout of a real run and,
with --dumps, on the free lists a real engine wrote (PAOD_KVLEND_DUMP_FREE, tools/t_kvfrag_e2e.sh).

   t_units_offline.py                      pieces for the layouts seen in real runs (vLLM and SGLang), what the adapters
                                           choose on them, dropping of queued unmapping
   t_units_offline.py --dumps DIR          for every free list: the vLLM adapter's choice against the count of whole
                                           free chunks made independently (sim_kv_frag.aligned)
The free queue and the blocks are vLLM's own classes when vLLM can be imported, stand-ins with the same fields otherwise.
"""
import glob
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "adapter")
MIB = 1 << 20
BASE = 0x7f0000000000


def load_adapter():
    os.environ["PAOD_KVLEND_DIR"] = tempfile.mkdtemp(prefix="kvlend-offline-")
    spec = importlib.util.spec_from_file_location("kvlend_vllm_adapter", os.path.join(ADAPTER, "sitecustomize.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def layout(n_blocks, chunk_mib, layers=32, stride=256 << 10):
    """one segment per layer as the library cuts it under vLLM 0.34: the first 2 MiB mapped by themselves, then the
    rest in chunks of chunk_mib with what is left in 2 MiB"""
    planes, seg = [], n_blocks * stride
    for l in range(layers):
        a = BASE + l * (seg + 64 * MIB)
        rest = seg - 2 * MIB
        big = rest // (chunk_mib * MIB) * (chunk_mib * MIB)
        regions = [(a, 2 * MIB, 2 * MIB)]
        if big:
            regions.append((a + 2 * MIB, big, chunk_mib * MIB))
        if rest - big:
            regions.append((a + 2 * MIB + big, rest - big, 2 * MIB))
        planes.append({"addr": a, "stride": stride, "regions": regions, "chunk": chunk_mib * MIB})
    return planes


class Blk:
    __slots__ = ("block_id", "ref_cnt", "is_null", "prev_free_block", "next_free_block", "_block_hash")

    def __init__(self, i):
        self.block_id, self.ref_cnt, self.is_null = i, 0, False
        self.prev_free_block = self.next_free_block = self._block_hash = None


class Queue:
    """the fields of vLLM's FreeKVCacheBlockQueue that the adapter uses"""

    def __init__(self, blocks):
        self.fake_free_list_head, self.fake_free_list_tail = Blk(-1), Blk(-1)
        prev = self.fake_free_list_head
        for b in blocks:
            prev.next_free_block, b.prev_free_block = b, prev
            prev = b
        prev.next_free_block, self.fake_free_list_tail.prev_free_block = self.fake_free_list_tail, prev
        self.num_free_blocks = len(blocks)

    def remove(self, b):
        b.prev_free_block.next_free_block, b.next_free_block.prev_free_block = b.next_free_block, b.prev_free_block
        b.prev_free_block = b.next_free_block = None
        self.num_free_blocks -= 1


def real_classes():
    try:
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock
        return KVCacheBlock, FreeKVCacheBlockQueue
    except Exception:                                       # noqa: BLE001
        return None


class Pool:
    def __init__(self, n_blocks, free_ids, classes):
        if classes:
            B, Q = classes
            self.blocks = [B(i) for i in range(n_blocks)]
        else:
            self.blocks = [Blk(i) for i in range(n_blocks)]
        free = set(free_ids)
        for b in self.blocks:
            b.ref_cnt = 0 if b.block_id in free else 1
        self.blocks[0].is_null = True
        order = [self.blocks[i] for i in free_ids]
        self.free_block_queue = classes[1](order) if classes else Queue(order)
        self.num_gpu_blocks = n_blocks

    def get_num_free_blocks(self):
        return self.free_block_queue.num_free_blocks


def geometry(A, n_blocks, chunk_mib):
    planes = layout(n_blocks, chunk_mib)
    pieces = A.U.pieces_of(planes, n_blocks)
    return {"planes": planes, "num_blocks": n_blocks, "committed": n_blocks, "block_bytes": sum(p["stride"] for p in planes),
            "pieces": pieces, "min_piece": int((pieces["hi"] - pieces["lo"]).min())}


def take(A, pool, picked):
    for a, b in picked:
        for i in range(a, b):
            blk = pool.blocks[i]
            pool.free_block_queue.remove(blk)
            A.S["held"][i] = blk


def lend_all(A, pool, room=512):
    """what the adapter's lend step does, step after step, until nothing more is found: blocks taken, bytes freed"""
    blocks = est_sum = 0
    while True:
        picked, est = A._pick(pool, room, 1 << 62)
        if not picked:
            return blocks, est_sum
        take(A, pool, picked)
        blocks += sum(b - a for a, b in picked)
        est_sum += est


def sglang_layout(m, layers=32, chunk_mib=8):
    """SGLang as seen in a real run: per layer one allocation holding the key buffer and right after it the value
    buffer (m ids of 2 KiB each), cut into chunks from the allocation's start, what is left in 2 MiB"""
    planes, st = [], 2048
    size = -(-2 * m * st // (2 * MIB)) * (2 * MIB)
    big = size // (chunk_mib * MIB) * (chunk_mib * MIB)
    for l in range(layers):
        a = BASE + l * (size + 64 * MIB)
        regions = [(a, big, chunk_mib * MIB)] + ([(a + big, size - big, 2 * MIB)] if size - big else [])
        planes.append({"addr": a, "stride": st, "regions": regions})
    for l in range(layers):
        a = BASE + l * (size + 64 * MIB)
        regions = [(a, big, chunk_mib * MIB)] + ([(a + big, size - big, 2 * MIB)] if size - big else [])
        planes.append({"addr": a + m * st, "stride": st, "regions": regions})
    return planes


def main():
    A = load_adapter()
    ok = True

    def check(name, cond, what=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {what}")

    if len(sys.argv) > 2 and sys.argv[1] == "--dumps":
        sys.path.insert(0, HERE)
        import sim_kv_frag as F
        classes = real_classes()
        snaps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[2], "free.*.json")))]
        n = snaps[0]["num_blocks"]
        print(f"{len(snaps)} free lists, {n} blocks, free queue and blocks: {'vLLM classes' if classes else 'stand-ins'}")
        for chunk_mib, P in ((8, 32), (4, 16), (2, 8)):
            A.S["geom"] = geometry(A, n, chunk_mib)
            F.set_blocks(n)
            bad, tot_a, tot_s, order_bad, wf_bad = 0, 0, 0, 0, 0
            for s in snaps:
                ref = F.aligned(set(s["free"]), P) * MIB
                pos = {b: i for i, b in enumerate(s["free"])}
                A.S["held"] = {}
                pool = Pool(n, s["free"], classes)
                wf_bad += A._whole_free(pool) != ref
                newest = []                                   # one piece at a time: the oldest must come first
                for _ in range(12):
                    picked, est = A._pick(pool, P, 1)
                    if not picked:
                        break
                    newest.append(max(pos[i] for a, b in picked for i in range(a, b)))
                    take(A, pool, picked)
                order_bad += newest != sorted(newest)
                A.S["held"] = {}
                pool = Pool(n, s["free"], classes)
                blocks, mine = lend_all(A, pool)
                tot_a, tot_s = tot_a + mine, tot_s + ref
                bad += mine != ref or blocks * 8 * MIB != mine or A._whole_free(pool) != 0
            check(f"{chunk_mib} MiB chunks: the adapter takes every piece with all blocks free and no other block", bad == 0,
                  f"{len(snaps)} lists, adapter {tot_a / len(snaps) / 2**30:.2f} GiB a list, independent count {tot_s / len(snaps) / 2**30:.2f} GiB")
            check(f"{chunk_mib} MiB chunks: the lendable figure equals it", wf_bad == 0)
            check(f"{chunk_mib} MiB chunks: oldest pieces first", order_bad == 0)
    else:
        import numpy as np
        for n, chunk_mib, want in ((7504, 8, {"8": 2, "32": 234}), (7488, 8, {"8": 4, "32": 233}), (12064, 8, {"8": 4, "32": 376}),
                                   (7488, 4, {"8": 2, "16": 467}), (7488, 2, {"8": 936})):
            P = geometry(A, n, chunk_mib)["pieces"]
            sm = A.U.summary(P)
            check(f"vLLM pieces, {n} blocks, {chunk_mib} MiB chunks", sm["by_ids"] == want and sm["disjoint"] and int((P["hi"] - P["lo"]).sum()) == n
                  and (int(P["lo"][0]), int(P["hi"][0])) == (0, 8) and sm["mib"] == n * 8, f"{sm}")
        # vLLM, everything free but the null block: all pieces but the first go, exactly their blocks
        n = 7488
        A.S["geom"], A.S["held"] = geometry(A, n, 8), {}
        pool = Pool(n, list(range(1, n)), None)
        blocks, est = lend_all(A, pool)
        check("vLLM, all free: every piece but the one with the null block", blocks == n - 8 and est == (n - 8) * 8 * MIB, f"{blocks} blocks, {est >> 20} MiB")
        # SGLang: the value buffers' pieces lie 2719 ids off the key buffers'
        import sglang_lend as G
        G.U = A.U
        m = 496993
        Ps = A.U.pieces_of(sglang_layout(m), m)
        sm = A.U.summary(Ps)
        klo = sorted(int(x) % 4096 for x, y in zip(Ps["lo"], Ps["hi"]) if y - x == 4096)
        check("SGLang pieces: two families of 4096 ids, offsets 0 and 2719, overlapping",
              not sm["disjoint"] and set(klo) == {0, 2719} and klo.count(0) == 121 and klo.count(2719) == 120, f"{sm}")
        G.S["geom"] = {"units": m, "unit_bytes": 64 * 2048, "pieces": Ps, "min_piece": int((Ps["hi"] - Ps["lo"]).min())}
        G.S["held"] = np.zeros(m + 1, dtype=bool)
        free_ids = np.arange(1, m, dtype=np.int64)
        G._free_ids = lambda alloc: free_ids

        class Sched:
            token_to_kv_pool_allocator = None
        wf = G._whole_free(Sched)
        # one step of 131072 ids, the highest first
        runs, est = G._pick(Sched, 1 << 17, 1 << 62)
        ids = sum(b - a for a, b in runs)
        check("SGLang, one step from the top: one run of ids, nearly all of its memory freed",
              len(runs) == 1 and runs[0][1] >= m - 4096 and est >= 0.93 * ids * 64 * 2048, f"{runs}, {est >> 20} MiB of {ids * 64 * 2048 >> 20} MiB held")
        total_ids = total = 0
        while True:
            runs, est = G._pick(Sched, 1 << 17, 1 << 62)
            if not runs:
                break
            for a, b in runs:
                G.S["held"][a:b] = True
            keep = ~G.S["held"][free_ids]
            free_ids = free_ids[keep]
            total_ids += sum(b - a for a, b in runs)
            total += est
        check("SGLang, all free: everything the pieces hold is lent, step by step", total == wf and G._whole_free(Sched) == 0
              and total >= 0.99 * total_ids * 64 * 2048, f"{total >> 20} MiB lent, lendable figure {wf >> 20} MiB, {total_ids} ids held")
        # a layer whose chunks do not start on a block boundary: its pieces are one block longer and overlap the others
        pl = layout(7488, 8)
        pl[5] = dict(pl[5], regions=[(r[0] + 4096, r[1], r[2]) for r in pl[5]["regions"]])
        Po = A.U.pieces_of(pl, 7488)
        check("a segment off the block grid: its chunks need one block more each", not Po["disjoint"] and "33" in A.U.summary(Po)["by_ids"])
        check("merge of adjacent ranges", A.U.merge([(40, 72), (8, 40), (104, 136)]) == [(8, 72), (104, 136)])
        check("a range as growing prefixes", list(A.U.prefixes([(8, 200), (300, 310)], 64)) == [[(8, 72)], [(8, 136)], [(8, 200)], [(300, 310)]])
        check("a part is about 64 driver calls", [geometry(A, 7488, c)["pieces"]["part"] for c in (8, 4, 2)] == [63, 31, 16]
              and Ps["part"] in range(4000, 4200), f"{[geometry(A, 7488, c)['pieces']['part'] for c in (8, 4, 2)]}, SGLang {Ps['part']}")
        h = np.zeros(200, dtype=bool)
        h[8:40] = True
        h[72:104] = True
        check("a range widened to the ids taken before around it, within a limit",
              A.U.widen([(40, 72)], h, 64) == [(8, 104)] and A.U.widen([(40, 72)], h, 16) == [(24, 88)])
        check("what is handed to the library: the pieces themselves in vLLM, widened by one piece at most in SGLang",
              A.U.to_unmap(geometry(A, 7488, 8)["pieces"], [(40, 72)], h) == [(40, 72)] and Ps["longest"] == 4096)
        # unmapping queued before a reclaim is dropped without a call into the library
        A.S["reclaim_seq"], A.S["steps"] = 3, 10
        check("queued unmapping dropped after a reclaim", A._punch([(8, 40)], 0, 2)[0] == 0)
        A.S["steps"] = 0
        import threading
        import time
        r = []
        t = threading.Thread(target=lambda: r.append(A._punch([(8, 40)], 5, 3)))
        t.start()
        time.sleep(0.05)
        A.S["reclaim_seq"] = 4                                # the reclaim starts while it waits for its steps
        t.join(2)
        check("unmapping waiting for its steps dropped when a reclaim starts", r == [(0, 0.0)])
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
