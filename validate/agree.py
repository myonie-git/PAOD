#!/usr/bin/env python3
"""Forwarder accounting vs the load generator's own measurements, for one forwarder row.

  agree.py ROWDIR --data DIR      (ROWDIR has lg.jsonl from loadgen and requests.jsonl from the forwarder)

Requests are matched by prompt hash + max_tokens + nearest arrival time. Reports the distribution of
TTFT(loadgen) - TTFT(forwarder), TPOT differences, token-count agreement, and the per-token forwarding
delay (time the client saw token k minus time the forwarder saw it)."""
import argparse
import hashlib
import json
import math
import os


def pctl(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(xs, scale=1e3, nd=3):
    if not xs:
        return None
    return {"n": len(xs), "min": round(min(xs) * scale, nd), "p1": round(pctl(xs, 1) * scale, nd),
            "p50": round(pctl(xs, 50) * scale, nd), "p99": round(pctl(xs, 99) * scale, nd),
            "max": round(max(xs) * scale, nd), "mean": round(sum(xs) / len(xs) * scale, nd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rowdir")
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(os.path.join(a.data, "prompts-first.jsonl"))]
    ph = [hashlib.sha1(p["prompt"].encode()).hexdigest()[:12] for p in prompts]
    lg = [json.loads(l) for l in open(os.path.join(a.rowdir, "lg.jsonl"))]
    fw = [json.loads(l) for l in open(os.path.join(a.rowdir, "requests.jsonl"))]
    by_key = {}
    for r in fw:
        by_key.setdefault((r["ph"], r["max_tokens"]), []).append(r)
    used = set()
    d_ttft, d_tpot, d_send, fwd_delay, n_cmp = [], [], [], [], {"eq": 0, "ne": 0, "chunks_ne_usage_lg": 0}
    unmatched = 0
    for r in lg:
        if not r.get("send"):
            continue
        cands = [x for x in by_key.get((ph[r["pidx"]], r["out_len"]), []) if x["rid"] not in used]
        if not cands:
            unmatched += 1
            continue
        m = min(cands, key=lambda x: abs(x["arr"] - r["send"]))
        if abs(m["arr"] - r["send"]) > 1.0:
            unmatched += 1
            continue
        used.add(m["rid"])
        d_send.append(m["arr"] - r["send"])
        if not (r["done"] and r["window"] and m["ttft"] is not None and r["ttft"] is not None):
            continue
        d_ttft.append(r["ttft"] - m["ttft"])
        n_lg = r["n_out"] or 0
        tl = None if n_lg < 2 else (r["tok"][-1] - r["tok"][0]) / (n_lg - 1)
        if tl is not None and m["tpot"] is not None:
            d_tpot.append(tl - m["tpot"])
        n_fw = m["n_usage"] if m["n_usage"] is not None else m["n"]
        n_cmp["eq" if n_fw == n_lg and m["n"] == r["n_chunks"] else "ne"] += 1
        if r["n_chunks"] != n_lg:
            n_cmp["chunks_ne_usage_lg"] += 1
        if len(r["tok"]) == len(m["tok"]):
            for tc, tf in zip(r["tok"], m["tok"]):
                fwd_delay.append((r["send"] + tc) - (m["arr"] + tf))
    out = {"row": a.rowdir, "n_lg": len(lg), "n_fw": len(fw), "unmatched_lg": unmatched,
           "window_compared": len(d_ttft), "token_counts": n_cmp,
           "arrival_minus_send_ms": dist(d_send),
           "ttft_lg_minus_fw_ms": dist(d_ttft), "tpot_lg_minus_fw_ms": dist(d_tpot, nd=4),
           "per_token_client_minus_fw_ms": dist(fwd_delay)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
