#!/usr/bin/env python3
"""How much free KV memory each way of lending can take from vLLM, as the blocks in use scatter over the block ids.

   sim_kv_frag.py                         simulation of vLLM's block pool under loads (table)
   sim_kv_frag.py --dumps DIR LOAD.json   the same sums on the free lists of a real engine (written by the adapter with
                                          PAOD_KVLEND_DUMP_FREE under the load of t_frag_load.py), and the simulation
                                          of the same loads for the same pool size

Geometry (vLLM 0.34 default, Llama-3.1-8B): blocks of 64 tokens, 256 KiB per block per layer, 32 layers (8 MiB per block
over all layers). Each layer's memory: one 2 MiB mapping (blocks 0-7, block 0 is the null block), then the bulk, cut by
the library into pieces of 2, 4 or 8 MiB (8, 16 or 32 blocks), what is left of it in 2 MiB pieces.
A piece can be unmapped when all its blocks are free. Ways of choosing:
  aligned P   every piece of P blocks whose blocks are all free (the most that piece size allows without moving blocks;
              this is how the adapter chooses now)
  runs P      an earlier, simpler rule, for comparison: runs of consecutive free ids among the oldest 4096 free blocks,
              at least two pieces long, whole runs taken, pieces lying wholly inside them unmapped
The simulation follows vLLM's BlockPool: new blocks from the head of the free queue, a finished request's blocks back to
the tail in reverse order, one block more every 64 generated tokens; no prefix-cache hits.
"""
import collections
import glob
import json
import os
import random
import statistics
import sys

BT, LAYERS, MIB_PER_BLOCK = 64, 32, 8
N, PAGES = 0, {}


def set_blocks(n):
    """piece grids of a pool of n blocks: {blocks per piece: [(b0, b1, MiB over all layers)]}"""
    global N, PAGES
    N, PAGES = n, {}
    for P in (8, 16, 32):
        out, b = [(0, 8, 2 * LAYERS)], 8
        while b + P <= n:
            out.append((b, b + P, P * MIB_PER_BLOCK))
            b += P
        while b + 8 <= n:
            out.append((b, b + 8, 2 * LAYERS))
            b += 8
        PAGES[P] = out


def aligned(free, P):
    return sum(m for b0, b1, m in PAGES[P][1:] if all(b in free for b in range(b0, b1)))


def runs(queue, P, scan=4096):
    q, held, min_run = list(queue), set(), 2 * P
    while True:
        ids = sorted(q[:scan])
        rs, s0, prev = [], None, None
        for b in ids:
            if s0 is None:
                s0 = prev = b
            elif b == prev + 1:
                prev = b
            else:
                rs.append((s0, prev + 1))
                s0 = prev = b
        if s0 is not None:
            rs.append((s0, prev + 1))
        rs = [r for r in rs if r[1] - r[0] >= min_run]
        if not rs:
            break
        take = set()
        for b0, b1 in rs:
            take.update(range(b0, b1))
        held |= take
        q = [b for b in q if b not in take]
    freed = sum(m for b0, b1, m in PAGES[P] if all(b in held for b in range(b0, b1)))
    return freed, len(held) * MIB_PER_BLOCK - freed


def sums(order):
    fs = set(order)
    r8, waste = runs(order, 32)
    return (len(fs) * MIB_PER_BLOCK, aligned(fs, 8), aligned(fs, 16), aligned(fs, 32), r8, waste, runs(order, 8)[0])


HEAD = "   free  aligned2M  aligned4M  aligned8M  runs8M(old)  taken,not freed  runs2M   GiB"


def show(label, rows, extra=""):
    m = [statistics.mean(c) / 1024 for c in zip(*rows)]
    print(f"{label:22s} {m[0]:6.1f}   {m[1]:6.1f}     {m[2]:6.1f}     {m[3]:6.1f}     {m[4]:6.1f}        {m[5]:6.1f}      {m[6]:6.1f}   {extra}")
    sys.stdout.flush()


def simulate(C, prompt, out, steps=16000, warm=4000, every=800, seed=1):
    rng = random.Random(seed)
    q = collections.OrderedDict((b, None) for b in range(1, N))

    def alloc(n):
        return [q.popitem(last=False)[0] for _ in range(n)]

    def free(blocks):
        for b in reversed(blocks):
            q[b] = None
    running, rows = [], []
    for t in range(steps):
        while len(running) < C:
            p, o = rng.randint(*prompt), rng.randint(*out)
            need = -(-(p + 1) // BT)
            if need > len(q) - 64:
                break
            running.append({"blocks": alloc(need), "len": p + 1, "end": p + o})
        nxt = []
        for r in running:
            r["len"] += 1
            if r["len"] > r["end"]:
                free(r["blocks"])
                continue
            if r["len"] > len(r["blocks"]) * BT:
                if not q:
                    free(r["blocks"])
                    continue
                r["blocks"] += alloc(1)
            nxt.append(r)
        running = nxt
        if t >= warm and (t - warm) % every == 0:
            rows.append(sums(list(q)))
    return rows


WORK = {"long": ((256, 4096), (64, 512)), "short": ((128, 1024), (64, 512)), "test": ((1000, 1000), (150, 150))}

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--dumps":
        snaps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[2], "free.*.json")))]
        load = json.load(open(sys.argv[3]))
        set_blocks(snaps[0]["num_blocks"])
        print(f"{len(snaps)} free lists, pool of {N} blocks ({N * MIB_PER_BLOCK / 1024:.1f} GiB)")
        print(f"{'':22s}{HEAD}")
        for ph in load["phases"]:
            a = ph["t0"] + 0.4 * (ph["t1"] - ph["t0"])
            sel = [s for s in snaps if a <= s["t"] <= ph["t1"]]
            if sel:
                show(f"engine, {ph['conc']} streams", [sums(s["free"]) for s in sel],
                     f"({len(sel)} lists, running {statistics.mean(s['running'] for s in sel):.0f}, waiting {statistics.mean(s['waiting'] for s in sel):.0f})")
            show(f"simulation, {ph['conc']} streams", simulate(ph["conc"], *WORK["long"]))
    else:
        set_blocks(7504)
        print(f"{'':22s}{HEAD}   (pool of {N} blocks, mean of 15 moments)")
        for name, Cs in (("test", (8,)), ("long", (8, 16, 32, 48, 64, 128)), ("short", (8, 32, 64, 128, 192))):
            for C in Cs:
                show(f"{name}, {C} streams", simulate(C, *WORK[name]))
