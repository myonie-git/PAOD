#!/usr/bin/env python3
"""Offline check of the published hold on a logged forwarder row.

  offline_check.py ROWDIR [--step 0.01] [--variants 99:90,90:90,50:50,99:99]

1) Series statistics of the published hold per tier (series-<tier>.jsonl, one row per 5 ms tick).
2) Counterfactual: at each sampled moment m inside the load window, suppose the engine had been held
   for the published X(m). Every token the forwarder saw at or after m of a request in flight at m
   moves X later; a request arriving at a in (m, m+X] moves m+X-a later (it waits for the hold's
   end); requests arriving after m+X are taken as unaffected (the backlog a hold leaves behind is
   not modelled). A request is a *new*
   violation if its TTFT or TPOT (forwarder accounting: TPOT = (last - first)/(N - 1), N = usage
   count or chunk count) crosses its limit only because of the hold. Per-request limits, as the
   hold promises; requests already over the limit without a hold are counted separately.
3) Replay: recompute the hold from the logged events with the same code (tracker.compute_hold) and
   alternative settings ttft_q:gap_q[:L] (L = prompt-length-aware TTFT reserve), and run the same
   counterfactual on each.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tracker as T  # noqa: E402


def pctl(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_row(d):
    meta = json.load(open(os.path.join(d, "lg.jsonl.summary.json")))["meta"]
    fwinfo = json.loads(open(os.path.join(d, "fw.log")).readline())
    reqs = []
    for l in open(os.path.join(d, "requests.jsonl")):
        r = json.loads(l)
        if not r["stream"] or r["status"] != 200 or r["disc"] or r["err"] or not r["tok"]:
            continue
        r["a"] = r["arr_m"]
        r["T"] = [r["a"] + x for x in r["tok"]]
        r["done_t"] = r["a"] + r["e2e"]
        r["N"] = r["n_usage"] if r["n_usage"] is not None else r["n"]
        reqs.append(r)
    reqs.sort(key=lambda r: r["a"])
    t0 = meta["t0"] - fwinfo["wall0"]                      # loadgen start on the forwarder's clock
    return meta, reqs, (t0 + meta["warmup"], t0 + meta["duration"] - meta["tail"])


def metrics(r, X, m):
    """(ttft, tpot) of r if every token at or after m is delayed by X."""
    T_ = r["T"]
    sh = X if r["a"] <= m else max(0.0, m + X - r["a"])     # an arrival inside the hold waits for its end
    first = T_[0] + (sh if T_[0] >= m else 0.0)
    last = T_[-1] + (sh if T_[-1] >= m else 0.0)
    ttft = first - r["a"]
    tpot = (last - first) / (r["N"] - 1) if r["N"] >= 2 and len(T_) >= 2 else None
    return ttft, tpot


def counterfactual(reqs, moments, holds, Lt, Lp):
    """holds[i] = X (s) at moments[i]. Returns stats on new violations."""
    base_bad = set()
    for r in reqs:
        tt, tp = metrics(r, 0.0, 1e18)
        if tt > Lt or (tp is not None and tp > Lp):
            base_bad.add(r["rid"])
    n_pos = n_bad_moments = 0
    kinds = {"ttft_inflight": 0, "ttft_arrival": 0, "tpot": 0}
    worst = []
    j0 = 0
    for m, X in zip(moments, holds):
        if X <= 0:
            continue
        n_pos += 1
        while j0 < len(reqs) and reqs[j0]["a"] < m - 120:
            j0 += 1
        bad = 0
        for r in reqs[j0:]:
            if r["a"] > m + X:
                break
            if r["done_t"] < m or r["rid"] in base_bad:
                continue
            tt, tp = metrics(r, X, m)
            if tt > Lt:
                bad += 1
                kinds["ttft_arrival" if r["a"] > m else "ttft_inflight"] += 1
                worst.append(tt - Lt)
            elif tp is not None and tp > Lp:
                bad += 1
                kinds["tpot"] += 1
                worst.append((tp - Lp) * (r["N"] - 1))
        if bad:
            n_bad_moments += 1
    return {"moments": len(moments), "moments_hold_pos": n_pos, "moments_with_new_violation": n_bad_moments,
            "frac_of_pos": None if not n_pos else round(n_bad_moments / n_pos, 5), "new_violation_kinds": kinds,
            "overshoot_ms_p50_max": None if not worst else [round(pctl(worst, 50) * 1e3, 2), round(max(worst) * 1e3, 2)],
            "base_violating_requests": len(base_bad), "n_requests": len(reqs)}


def series_stats(xs_ms):
    n = len(xs_ms)
    return {"n": n, "mean": round(sum(xs_ms) / n, 2), "p5": round(pctl(xs_ms, 5), 2), "p50": round(pctl(xs_ms, 50), 2),
            "p95": round(pctl(xs_ms, 95), 2), "max": round(max(xs_ms), 2),
            "frac_zero": round(sum(1 for x in xs_ms if x <= 0) / n, 4),
            "frac_ge_1ms": round(sum(1 for x in xs_ms if x >= 1) / n, 4),
            "frac_ge_5ms": round(sum(1 for x in xs_ms if x >= 5) / n, 4),
            "frac_ge_20ms": round(sum(1 for x in xs_ms if x >= 20) / n, 4)}


def replay(reqs, moments, Lt, Lp, ttft_q, gap_q, lenfit=False, window=30.0, gap_window=2.0, max_hold=1.0):
    """Recompute the hold at each moment from the logged events with tracker.compute_hold."""
    est = T.Estimates(window_s=window, gap_window_s=gap_window, ttft_q=ttft_q, gap_q=gap_q, lenfit=lenfit)
    ev = []                                     # (t, kind, value)
    for r in reqs:
        ev.append((r["T"][0], 0, (r["T"][0] - r["a"], r.get("plen", 0))))
        for a_, b_ in zip(r["T"], r["T"][1:]):
            ev.append((b_, 1, b_ - a_))
    ev.sort()
    k = 0
    out, out_mt = [], []
    j0 = 0
    for m in moments:
        while k < len(ev) and ev[k][0] <= m:
            t, kind, v = ev[k]
            if kind == 0:
                est.ttft.add(t, v[0])
                est.ttftp.add(t, v)
            else:
                est.gap.add(t, v)
            k += 1
        est.refresh(m)
        while j0 < len(reqs) and reqs[j0]["a"] < m - 120:
            j0 += 1
        infl = []
        for r in reqs[j0:]:
            if r["a"] > m:
                break
            if r["done_t"] <= m:
                continue
            q = T.Req(r["rid"], r["a"], 0, r["ep"], True, r["max_tokens"])
            q.plen = r.get("plen", 0)
            seen = [t for t in r["T"] if t <= m]
            if seen:
                q.t_first, q.t_last, q.n = seen[0], seen[-1], len(seen)
            infl.append(q)
        s = T.compute_hold(m, infl, est, Lt, Lp, max_hold)
        out.append(s["hold"])
        out_mt.append(s["hold_maxtok"])
    return out, out_mt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rowdir")
    ap.add_argument("--step", type=float, default=0.01, help="moment spacing for the counterfactual, s")
    ap.add_argument("--variants", default="99:90,99:90:L,90:90:L,99:99:L,100:100")
    ap.add_argument("--data", default="", help="prompt set, to fill 'plen' for logs written before it was logged")
    ap.add_argument("--tiers", default="interactive,server")
    a = ap.parse_args()
    meta, reqs, (w0, w1) = load_row(a.rowdir)
    if a.data and any("plen" not in r for r in reqs):
        import hashlib
        chars = {}
        for l in open(os.path.join(a.data, "prompts-first.jsonl")):
            pr = json.loads(l)["prompt"]
            chars[hashlib.sha1(pr.encode()).hexdigest()[:12]] = len(pr)
        for r in reqs:
            if "plen" not in r:
                r["plen"] = chars.get(r["ph"], 0)
    res = {"row": a.rowdir, "window_fw_clock": [round(w0, 3), round(w1, 3)], "tiers": {}}
    for tier in a.tiers.split(","):
        Lt, Lp = T.TIERS[tier]
        ser = [json.loads(l) for l in open(os.path.join(a.rowdir, f"series-{tier}.jsonl"))]
        ser = [s for s in ser if w0 <= s["t"] <= w1]
        stride = max(1, int(round(a.step / 0.005)))
        samp = ser[::stride]
        moments = [s["t"] for s in samp]
        tr = {"series_hold_ms": series_stats([s["h"] for s in ser]),
              "series_hold_maxtok_ms": series_stats([s["hm"] for s in ser]),
              "bind_frac": {T.BIND_NAMES[b]: round(sum(1 for s in ser if s["b"] == b) / len(ser), 4)
                            for b in sorted({s["b"] for s in ser})},
              "lost_frac": round(sum(1 for s in ser if s["lost"]) / len(ser), 4),
              "live_conservative": counterfactual(reqs, moments, [s["h"] / 1e3 for s in samp], Lt, Lp),
              "live_maxtok": counterfactual(reqs, moments, [s["hm"] / 1e3 for s in samp], Lt, Lp),
              "replay": {}}
        for v in a.variants.split(","):
            parts = v.split(":")
            tq, gq = float(parts[0]), float(parts[1])
            h, hm = replay(reqs, moments, Lt, Lp, tq, gq, lenfit=len(parts) > 2 and parts[2] == "L")
            row = {"hold_ms": series_stats([x * 1e3 for x in h]),
                   "conservative": counterfactual(reqs, moments, h, Lt, Lp),
                   "maxtok_hold_ms_mean": round(sum(hm) / len(hm) * 1e3, 2),
                   "maxtok": counterfactual(reqs, moments, hm, Lt, Lp)}
            if v == "99:90":
                diff = [abs(x * 1e3 - s["h"]) for x, s in zip(h, samp)]
                row["abs_diff_vs_live_ms"] = {"p50": round(pctl(diff, 50), 3), "p99": round(pctl(diff, 99), 3),
                                              "max": round(max(diff), 3)}
            tr["replay"][v] = row
        res["tiers"][tier] = tr
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
