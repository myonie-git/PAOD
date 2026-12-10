#!/usr/bin/env python3
"""Summarize an arbiter window log: win_csv.py windows-GPU-....csv [--since-seq N] [--until-seq M]"""
import sys


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def opt(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


rows = []
for line in open(sys.argv[1]):
    if line.startswith("#") or not line.strip():
        continue
    f = line.strip().split(",")
    rows.append(dict(seq=int(f[0]), pid=int(f[1]), flags=int(f[2]), nh=int(f[3]), t_req=int(f[4]), t_close=int(f[5]),
                     t_ack=int(f[6]), t_grant=int(f[7]), t_rel=int(f[8]), t_open=int(f[9]), want=int(f[10]), granted=int(f[11]),
                     delta=int(f[12]), dwait=int(f[13]), dsync=int(f[14]), hold=int(f[15]), parked=int(f[16]), t_first=int(f[17])))
lo, hi = opt("--since-seq", 0), opt("--until-seq", 1 << 62)
rows = [r for r in rows if lo <= r["seq"] <= hi]
ok = [r for r in rows if r["t_grant"]]
print(f"attempts {len(rows)} granted {len(ok)} clean {sum(1 for r in ok if (r['flags'] & 0x103F) == 0)} foreign {sum(1 for r in ok if r['flags'] & 0x1000)} revoked {sum(1 for r in ok if r['flags'] & 1)} "
      f"host-activity {sum(1 for r in ok if r['flags'] & 2)} clock-event-after {sum(1 for r in ok if r['flags'] & 0x100)} "
      f"| not granted: ack-timeout {sum(1 for r in rows if r['flags'] & 0x20)} "
      f"no-slack {sum(1 for r in rows if r['flags'] & 0x40)} cancelled {sum(1 for r in rows if r['flags'] & 0x80)}")
if not ok:
    sys.exit(0)


def line(name, xs, unit="ms", k=1e6):
    xs = [x / k for x in xs]
    print(f"  {name:<34} p50 {pct(xs, .5):8.3f} p90 {pct(xs, .9):8.3f} p99 {pct(xs, .99):8.3f} max {max(xs):8.3f} mean {sum(xs) / len(xs):8.3f} {unit}")


line("request -> grant", [r["t_grant"] - r["t_req"] for r in ok])
line("close -> all hosts quiet", [r["t_ack"] - r["t_close"] for r in ok])
line("  of which waiting for a call", [r["dwait"] for r in ok], k=1e3)
line("  of which context synchronize", [r["dsync"] for r in ok], k=1e3)
line("quiet -> grant", [r["t_grant"] - r["t_ack"] for r in ok])
line("granted length", [r["granted"] for r in ok], k=1e3)
line("grant -> release (used)", [r["t_rel"] - r["t_grant"] for r in ok])
line("release -> gate open", [r["t_open"] - r["t_rel"] for r in ok])
line("gate closed (close -> open)", [r["t_open"] - r["t_close"] for r in ok])
span = (ok[-1]["t_open"] - ok[0]["t_req"]) / 1e9
used = sum(r["t_rel"] - r["t_grant"] for r in ok) / 1e9
print(f"  span {span:.1f} s, windows/s {len(ok) / span:.2f}, card time given to guests {used:.2f} s = {100 * used / span:.1f}% of the span")
if any(r["hold"] for r in rows):
    line("slack seen when quiet", [r["hold"] for r in rows], k=1e3)
