#!/usr/bin/env python3
"""Decode libpaod_trace.so output.

  trace_dump.py counts  <dir>                 call counts per process (non-zero only)
  trace_dump.py steps   <trace-PID.bin> [--last N] [--gap-us G]
        Split the recorded calls of the busiest thread into "bursts": a burst ends when a blocking
        wait (synchronize, or a synchronous device-to-host copy) returns. Prints per-burst call
        counts and the idle gap before the next submitting call, i.e. what one engine step looks
        like from below.
  trace_dump.py raw     <trace-PID.bin> [--last N]
"""
import glob
import os
import struct
import sys

HDR = struct.Struct("<QIIQQQIIQQ")
EV = struct.Struct("<QIHH")
CLS = {1: "SUBMIT", 2: "SYNC", 3: "EVENT", 4: "CTX", 5: "OTHER"}


def load(path):
    with open(path, "rb") as f:
        buf = f.read()
    magic, nfunc, ring_n, head, t0, t0_real, pid, _, coff, roff = HDR.unpack_from(buf, 0)
    names = {}
    with open(path[:-4] + ".names") as f:
        for line in f:
            i, c, n = line.split()
            names[int(i)] = (n, int(c))
    counts = struct.unpack_from(f"<{nfunc}Q", buf, coff)
    n = min(head, ring_n)
    start = head - n
    evs = []
    for k in range(start, head):
        evs.append(EV.unpack_from(buf, roff + (k % ring_n) * EV.size))
    return dict(pid=pid, head=head, ring_n=ring_n, t0=t0, counts=counts, names=names, evs=evs)


def cmd_counts(d):
    for path in sorted(glob.glob(os.path.join(d, "trace-*.bin"))):
        t = load(path)
        tot = sum(t["counts"])
        print(f"== pid {t['pid']}  calls {tot}  records {t['head']}")
        rows = sorted(((c, t["names"][i]) for i, c in enumerate(t["counts"]) if c), reverse=True)
        for c, (n, cl) in rows:
            print(f"  {c:>10}  {CLS[cl]:<6} {n}")
        lk = path[:-4] + ".lookups"
        if os.path.exists(lk):
            rows = [l.split() for l in open(lk) if l.strip()]      # via asked version -> sym+off state
            by = {}
            for r in rows:
                k = (r[0], "plain" if r[-1] == "-" else "wrapped")
                by[k] = by.get(k, 0) + 1
            print(f"  lookups: {dict(sorted(by.items()))}")
            plain = sorted({r[4].split("+")[0] for r in rows if r[-1] == "-"})
            print(f"  functions handed out without a wrapper ({len(plain)}): {' '.join(plain[:80])}")
            if "--lookups" in sys.argv:
                for r in rows:
                    print("   ", " ".join(r))


def cmd_raw(path, last):
    t = load(path)
    evs = t["evs"][-last:]
    base = evs[0][0] if evs else 0
    for ts, tid, idx, ph in evs:
        print(f"{(ts - base) / 1e3:12.1f} us  tid {tid}  {'>' if ph == 0 else '<'} {t['names'][idx][0]}")


def cmd_steps(path, last, gap_us):
    t = load(path)
    names = t["names"]
    by_tid = {}
    for e in t["evs"]:
        by_tid.setdefault(e[1], []).append(e)
    print("threads:", {tid: len(v) for tid, v in by_tid.items()})
    tid = max(by_tid, key=lambda k: len(by_tid[k]))
    evs = by_tid[tid]
    bursts, cur, t_start, wait = [], {}, None, 0
    t_enter = {}
    for ts, _, idx, ph in evs:
        n, cl = names[idx]
        if ph == 0:
            t_enter[idx] = ts
            if t_start is None:
                t_start = ts
            cur[n] = cur.get(n, 0) + 1
            continue
        blocking = cl == 2 or n.startswith("cuMemcpyDtoH_v2")
        if blocking and idx in t_enter:
            wait += ts - t_enter[idx]
            bursts.append(dict(start=t_start, end=ts, calls=cur, wait=wait))
            cur, t_start, wait = {}, None, 0
    out = []
    for a, b in zip(bursts, bursts[1:]):
        a["gap"] = b["start"] - a["end"]
        out.append(a)
    out = out[-last:]
    if not out:
        print("no complete bursts")
        return
    big = [b for b in out if (b["end"] - b["start"]) / 1e3 >= gap_us]
    print(f"bursts on tid {tid}: {len(out)} (last {last}); with duration >= {gap_us} us: {len(big)}")
    for b in out[-40:]:
        dur = (b["end"] - b["start"]) / 1e3
        calls = " ".join(f"{k.replace('cu', '', 1)}={v}" for k, v in sorted(b["calls"].items()))
        print(f"  dur {dur:9.1f} us  blocked {b['wait'] / 1e3:9.1f} us  gap-after {b['gap'] / 1e3:9.1f} us  {calls}")

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0

    for label, sel in (("all bursts", out), (f"bursts >= {gap_us} us", big)):
        if not sel:
            continue
        durs = [(b["end"] - b["start"]) / 1e3 for b in sel]
        gaps = [b["gap"] / 1e3 for b in sel]
        print(f"{label}: n={len(sel)} dur us p50={pct(durs, .5):.0f} p90={pct(durs, .9):.0f} p99={pct(durs, .99):.0f}"
              f" | gap-after us p50={pct(gaps, .5):.0f} p90={pct(gaps, .9):.0f} p99={pct(gaps, .99):.0f}")


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "counts":
        cmd_counts(sys.argv[2])
    elif c == "raw":
        cmd_raw(sys.argv[2], opt("--last", 200))
    elif c == "steps":
        cmd_steps(sys.argv[2], opt("--last", 2000), opt("--gap-us", 2000.0))
