#!/usr/bin/env python3
"""One line per load-generator row: lg_sum.py NAME req-NAME.jsonl.summary.json"""
import json
import sys

name, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
s = d.get("summary", d)


def ms(k):
    v = s.get(k)
    return "   n/a" if v is None else f"{1e3 * v:7.1f}"


print(f"{name:<16} n {s.get('n_completed', 0):4d} fail {s.get('n_failed', 0) + s.get('n_timeout', 0):2d} "
      f"tok/s {s.get('tok_per_s', 0):7.1f} | TTFT ms p50 {ms('ttft_p50')} p90 {ms('ttft_p90')} p99 {ms('ttft_p99')} "
      f"| TPOT ms p50 {ms('tpot_p50')} p90 {ms('tpot_p90')} p99 {ms('tpot_p99')} | max gap p99 {ms('max_gap_p99')}")
