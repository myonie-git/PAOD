"""What can be lent: the chunks of the cache, each as the range of block (or token) ids that have bytes in it.

The library builds the engine's memory from chunks (8 MiB by default, what is left of an allocation in 2 MiB) and can
unmap a chunk only as a whole. The KV cache has several parts with the same ids (one per layer in vLLM, a key and a
value buffer per layer in SGLang); id i lies at addr + i * stride in each. A chunk can be unmapped when every id with
bytes in it is out of the engine's hands, so the adapters take ids out of the free list chunk by chunk:

  piece   a range of ids [lo, hi) covered by one or more chunks (all chunks with exactly that range, their bytes added
          up). When all its ids are free it can be lent: its ids leave the free list and its chunks are unmapped.

In vLLM every layer has the same grid, so the pieces do not overlap and are 32 blocks with 8 MiB chunks and 256 KiB per
block (vLLM maps the first 2 MiB of a layer by itself, so they are [0, 8), [8, 40), [40, 72), ...): a piece's memory
is exactly its blocks' bytes. In SGLang the key and the value buffer of a layer lie one after the other in one
allocation, the value buffer's chunks begin 2719 tokens off the key buffer's: the pieces of the two overlap, and an id
is free of the engine only once it is taken, so taking one piece frees its own chunks and holds ids whose other half
comes free when the neighbouring pieces are taken too.

A chunk with bytes outside the cache's ids (memory it shares with something else) is in no piece and is never unmapped.
"""
import numpy as np


def pieces_of(planes, n_ids):
    """planes: [{"addr": address of id 0, "stride": bytes per id, "regions": [(base, size, chunk bytes), ...]}].
    Returns {"lo", "hi", "bytes": arrays sorted by lo then hi, "n": n_ids, "disjoint": no two pieces share an id}."""
    acc, cnt = {}, {}
    for p in planes:
        addr, st = p["addr"], p["stride"]
        for rb, rs, cb in p["regions"]:
            x = rb
            while x + cb <= rb + rs:
                if x >= addr:
                    lo, hi = (x - addr) // st, -(-(x + cb - addr) // st)
                    if hi <= n_ids:
                        acc[(lo, hi)] = acc.get((lo, hi), 0) + cb
                        cnt[(lo, hi)] = cnt.get((lo, hi), 0) + 1
                x += cb
    keys = sorted(acc)
    lo = np.asarray([k[0] for k in keys], dtype=np.int64)
    hi = np.asarray([k[1] for k in keys], dtype=np.int64)
    chunks = sum(cnt.values())
    return {"lo": lo, "hi": hi, "bytes": np.asarray([acc[k] for k in keys], dtype=np.int64), "n": n_ids,
            "disjoint": bool(len(keys) < 2 or (hi[:-1] <= lo[1:]).all()),
            "longest": int((hi - lo).max()) if len(keys) else 0,
            # ids whose unmapping is about 64 driver calls: the helper thread unmaps this much between two looks at
            # whether the service has started to take its memory back or has prompts waiting
            "part": max(1, int(64 * n_ids / chunks)) if chunks else max(1, n_ids)}


def whole(P, mask):
    """for a boolean array over the ids: which pieces have all their ids set"""
    c = np.concatenate(([0], np.cumsum(mask[:P["n"]], dtype=np.int64)))
    return (c[P["hi"]] - c[P["lo"]]) == (P["hi"] - P["lo"])


def whole_bytes(P, free):
    """bytes that come free if every piece whose ids are all free is taken"""
    return int(P["bytes"][whole(P, free)].sum())


def choose(P, free, held, order, room, want):
    """Take pieces (indices in `order`, each with all its ids free) while the ids newly taken stay within `room` and the
    bytes of the pieces taken are below `want`. Returns the ids to take as ranges [(a, b)] and the bytes that come free
    by taking them on top of `held` (with overlapping pieces more than the pieces taken: a piece half held before)."""
    new = np.zeros(P["n"], dtype=bool)
    taken, low = 0, 0
    for k in order:
        a, b = int(P["lo"][k]), int(P["hi"][k])
        add = (b - a) - int(new[a:b].sum())
        if low >= want or taken + add > room:
            break
        new[a:b] = True
        taken += add
        low += int(P["bytes"][k])
    if not taken:
        return [], 0
    est = int(P["bytes"][whole(P, held[:P["n"]] | new) & ~whole(P, held)].sum())
    return runs(np.nonzero(new)[0]), est


def runs(ids):
    """sorted ids as ranges [(a, b)] of consecutive ones"""
    if len(ids) == 0:
        return []
    cut = np.nonzero(np.diff(ids) != 1)[0]
    starts = np.concatenate(([0], cut + 1))
    ends = np.concatenate((cut + 1, [len(ids)]))
    return [(int(ids[s]), int(ids[e - 1]) + 1) for s, e in zip(starts, ends)]


def prefixes(ranges, n):
    """each range as growing prefixes, n ids more at a time: [(a, a + n)], [(a, a + 2n)], ... The library skips chunks
    already unmapped, so unmapping prefix after prefix unmaps the same chunks as the whole range at once, also those
    that lie across the steps, and can stop in between."""
    for a, b in ranges:
        e = a
        while e < b:
            e = min(b, e + n)
            yield [(a, e)]


def widen(ranges, held, limit):
    """Each range widened to the held ids around it, at most `limit` ids either way: a chunk across the boundary with
    ids taken before comes free too, and it lies within the longest piece of the boundary (unmapping skips chunks
    already unmapped; without the limit a range would grow to everything lent so far and be walked again every time)."""
    out, n = [], len(held)
    for a, b in ranges:
        lo, hi = max(0, a - limit), min(n, b + limit)
        while a - 1 >= lo and held[a - 1]:
            a -= 1
        while b < hi and held[b]:
            b += 1
        out.append((a, b))
    return merge(out)


def to_unmap(P, ranges, held):
    """the ranges to hand to the library for ids just taken: themselves when no two pieces overlap (a piece is its own
    chunks), widened to their held neighbours otherwise"""
    return merge(ranges) if P["disjoint"] else widen(ranges, held, P["longest"])


def merge(ranges):
    """adjacent or overlapping [a, b) ranges as one (fewer address ranges for the library)"""
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def summary(P):
    """for the log: how many pieces of which size, and the bytes they hold"""
    s = {}
    for a, b in zip(P["lo"].tolist(), P["hi"].tolist()):
        s[str(b - a)] = s.get(str(b - a), 0) + 1
    return {"pieces": int(len(P["lo"])), "by_ids": s, "mib": int(P["bytes"].sum() >> 20), "disjoint": P["disjoint"]}
