#!/usr/bin/env python3
"""Open-loop load generator for an OpenAI-compatible completions server (vLLM).

Arrivals are Poisson at `rate` req/s. Arrival times and the prompt sequence are drawn up front
from two RNGs seeded with `seed`, so the same seed gives the same load to every policy (and the
prompt sequence does not depend on the rate). Each request is sent at its scheduled time no
matter how backed up the server is.

Window: requests scheduled in [warmup, T - tail] are measured. Arrivals keep coming on schedule
until every window request has finished (so the window's tail sees the same load as its head),
or until T + drain_timeout; window requests still unfinished then count as timeouts (violations).

usage (standalone):
  loadgen.py run   --url http://127.0.0.1:8200 --data DIR --rate 2 --duration 90 --out req.jsonl
  loadgen.py sweep --url ... --rates 1,2,4 --duration 60 --criterion attain90:llama2-70b-server
  loadgen.py summarize req.jsonl
"""
import argparse
import asyncio
import json
import math
import os
import random
import signal
import sys
import time

# MLPerf Inference p99 latency limits (seconds): (TTFT, TPOT). Checked against the official rules:
# mlcommons/inference_policies, inference_rules.adoc (master, fetched 2026-11-22): Llama3.1-8B
# 2000 ms / 100 ms (conversational/server) and 500 ms / 30 ms (interactive); Llama2-70b
# 2000 ms / 200 ms and 450 ms / 40 ms. The rules' Server scenario uses Poisson arrivals, a 600 s
# minimum duration and the 99th percentile. Edit here only.
PRESETS = {
    "llama3.1-8b-server": (2.0, 0.100),
    "llama3.1-8b-interactive": (0.5, 0.030),
    "llama2-70b-server": (2.0, 0.200),
    "llama2-70b-interactive": (0.45, 0.040),
}


# ---------------------------------------------------------------- schedule

def load_prompts(data_dir, name):
    with open(os.path.join(data_dir, f"prompts-{name}.jsonl")) as f:
        return [json.loads(l) for l in f]


def make_schedule(rate, horizon, seed, n_prompts):
    """[(t_sched seconds from start, prompt index)] up to `horizon` seconds."""
    r_arr, r_prm = random.Random(seed), random.Random(seed + 7919)
    out, t = [], 0.0
    while True:
        t += r_arr.expovariate(rate)
        if t > horizon:
            return out
        out.append((t, r_prm.randrange(n_prompts)))


# ---------------------------------------------------------------- client

class OpenLoop:
    def __init__(self, url, prompts, rate, duration, warmup, tail, seed, drain_timeout=180.0, model="host", keepalive=False,
                 open_end=0.0):
        # keepalive=False: a new TCP connection per request. With keep-alive, a request sent on a pooled
        # connection just as the server's idle timer closes it (e.g. right after the host was SIGCONTed)
        # fails with "connection reset by peer" -- seen when the engine was paused.
        self.keepalive = keepalive
        self.url, self.prompts, self.model = url.rstrip("/") + "/v1/completions", prompts, model
        self.rate, self.T, self.warmup, self.tail, self.seed = rate, duration, warmup, tail, seed
        self.drain_timeout = drain_timeout
        self.sched = make_schedule(rate, duration + drain_timeout, seed, len(prompts))
        # open_end: this share of the requests (chosen by the seed) may end early, like ordinary clients' requests: no
        # ignore_eos, and a stop at the first newline; out_len is only their cap
        r_open = random.Random(seed + 104729)
        self.open = [r_open.random() < open_end for _ in self.sched]
        self.recs = {}
        self.t0 = None
        self.stop = False

    def in_window(self, ts):
        return self.warmup <= ts <= self.T - self.tail

    async def _one(self, s, i, ts, pi):
        import aiohttp
        p = self.prompts[pi]
        body = {"model": self.model, "prompt": p["prompt"], "max_tokens": p["out_len"], "ignore_eos": True,
                "stream": True, "temperature": 0.0, "stream_options": {"include_usage": True}}
        if self.open[i]:
            del body["ignore_eos"]
            body["stop"] = ["\n"]
        rec = {"i": i, "sched": round(ts, 6), "pidx": pi, "in_len": p["in_len"], "out_len": p["out_len"], "open": self.open[i],
               "window": self.in_window(ts), "send": None, "ttft": None, "tok": [], "n_chunks": 0,
               "n_out": None, "usage_prompt": None, "err": None, "timeout": False, "done": False}
        self.recs[i] = rec
        tok = rec["tok"]
        rec["send"] = time.time()
        try:
            async with s.post(self.url, json=body) as r:
                if r.status != 200:
                    rec["err"] = f"http {r.status}: {(await r.text())[:200]}"
                    return
                async for raw in r.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    t = time.time()
                    d = json.loads(data)
                    if d.get("usage"):
                        rec["n_out"] = d["usage"].get("completion_tokens")
                        rec["usage_prompt"] = d["usage"].get("prompt_tokens")
                    ch = d.get("choices") or []
                    if ch:              # one chunk per engine step for this request (1 token without spec. decoding)
                        tok.append(round(t - rec["send"], 5))
                        rec["n_chunks"] += 1
            rec["done"] = True
            if rec["n_out"] is None:
                rec["n_out"] = rec["n_chunks"]
        except asyncio.CancelledError:
            rec["timeout"] = True
            raise
        except Exception as e:  # noqa: BLE001  record and move on
            rec["err"] = repr(e)[:200]
        finally:
            if tok:
                rec["ttft"] = tok[0]

    def _window_open(self):
        return [i for i, (ts, _) in enumerate(self.sched) if self.in_window(ts) and not
                (i in self.recs and (self.recs[i]["done"] or self.recs[i]["err"]))]

    async def run(self, on_start=None):
        import aiohttp
        to = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=None)
        tasks = []
        conn = aiohttp.TCPConnector(limit=0, force_close=not self.keepalive)
        async with aiohttp.ClientSession(timeout=to, connector=conn) as s:
            self.t0 = time.time()
            if on_start:
                on_start(self.t0)
            deadline = self.t0 + self.T + self.drain_timeout
            for i, (ts, pi) in enumerate(self.sched):
                now = time.time()
                target = self.t0 + ts
                if target > now:
                    await asyncio.sleep(target - now)
                if self.stop:
                    break
                if ts > self.T - self.tail and not self._window_open():
                    break                   # every window request finished: stop arrivals
                if time.time() > deadline:
                    break
                tasks.append(asyncio.ensure_future(self._one(s, i, ts, pi)))
            # wait for the window requests (arrivals may have stopped at the horizon)
            while not self.stop and self._window_open() and time.time() < deadline:
                await asyncio.sleep(0.2)
            self.t_end = time.time()
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return self.records()

    def records(self):
        out = []
        for i in sorted(self.recs):
            r = dict(self.recs[i])
            if r["window"] and not r["done"] and not r["err"]:
                r["timeout"] = True
            out.append(r)
        return out


# ---------------------------------------------------------------- summary

def pctl(xs, q):
    """Linear-interpolated percentile (numpy's default), q in [0, 100]."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def tpot(r):
    n = r.get("n_out") or 0
    if not r.get("done") or n < 2 or len(r["tok"]) < 2:
        return None
    return (r["tok"][-1] - r["tok"][0]) / (n - 1)


def summarize(recs, meta):
    """meta: t0, duration, warmup, tail. Returns a flat dict."""
    w = [r for r in recs if r["window"]]
    ok = [r for r in w if r["done"] and r["ttft"] is not None]
    bad = len(w) - len(ok)
    ttft = [r["ttft"] for r in ok]
    tp = [x for x in (tpot(r) for r in ok) if x is not None]
    max_gap = [max(b - a for a, b in zip(r["tok"], r["tok"][1:])) for r in ok if len(r["tok"]) >= 2]
    t1, t2 = meta["t0"] + meta["warmup"], meta["t0"] + meta["duration"] - meta["tail"]
    ntok = sum(1 for r in recs if r["send"] for t in r["tok"] if t1 <= r["send"] + t <= t2)
    lag = [r["send"] - (meta["t0"] + r["sched"]) for r in w if r["send"]]
    out = {"n_window": len(w), "n_completed": len(ok), "n_failed": sum(1 for r in w if r["err"]),
           "n_timeout": sum(1 for r in w if r["timeout"]), "n_sent_total": sum(1 for r in recs if r["send"]),
           "tok_per_s": round(ntok / max(1e-9, t2 - t1), 1), "send_lag_max_ms": round(1e3 * max(lag), 2) if lag else None}
    for q in (50, 90, 99):
        v = pctl(ttft, q)
        out[f"ttft_p{q}"] = None if v is None else round(v, 4)
        v = pctl(tp, q)
        out[f"tpot_p{q}"] = None if v is None else round(v, 5)
    out["max_gap_p99"] = None if not max_gap else round(pctl(max_gap, 99), 4)
    out["max_gap_max"] = None if not max_gap else round(max(max_gap), 4)
    for name, (lt, lp) in PRESETS.items():
        good = 0
        for r in ok:
            x = tpot(r)
            if r["ttft"] <= lt and (x is None or x <= lp):
                good += 1
        att = good / len(w) if w else None
        out[f"attain[{name}]"] = None if att is None else round(att, 4)
        out[f"p99ok[{name}]"] = bool(ttft and bad == 0 and pctl(ttft, 99) <= lt and (not tp or pctl(tp, 99) <= lp))
        out[f"attain90[{name}]"] = bool(att is not None and att >= 0.90)
    return out


def passes(summary, criterion):
    """criterion 'p99ok:<preset>' (MLPerf style) or 'attain90:<preset>' (DistServe-style goodput)."""
    kind, preset = criterion.split(":", 1)
    return bool(summary.get(f"{kind}[{preset}]"))


def run_once(url, prompts, rate, duration, warmup, tail, seed, drain_timeout=180.0, on_start=None):
    lg = OpenLoop(url, prompts, rate, duration, warmup, tail, seed, drain_timeout)
    recs = asyncio.run(lg.run(on_start))
    meta = {"t0": lg.t0, "t_end": lg.t_end, "rate": rate, "duration": duration, "warmup": warmup, "tail": tail,
            "seed": seed, "drain_timeout": drain_timeout}
    return recs, meta, summarize(recs, meta)


def sweep(url, prompts, rates, duration, warmup, tail, seed, criterion, between=None, log=print):
    """Run each rate in ascending order; return (highest passing rate or None, [(rate, summary)])."""
    best, rows = None, []
    for rate in sorted(rates):
        _, meta, s = run_once(url, prompts, rate, duration, warmup, tail, seed)
        rows.append((rate, s))
        log(json.dumps({"rate": rate, "pass": passes(s, criterion), **s}))
        if passes(s, criterion):
            best = rate
        if between:
            between()
    return best, rows


# ---------------------------------------------------------------- CLI

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "sweep", "summarize"])
    ap.add_argument("path", nargs="?", help="records file for 'summarize'")
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--set", default="first")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--rates", default="0.5,1,2")
    ap.add_argument("--duration", type=float, default=90)
    ap.add_argument("--warmup", type=float, default=15)
    ap.add_argument("--tail", type=float, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--drain-timeout", type=float, default=180)
    ap.add_argument("--criterion", default="attain90:llama2-70b-server")
    ap.add_argument("--keepalive", action="store_true", help="reuse connections (default: one connection per request)")
    ap.add_argument("--open-end", type=float, default=0.0, help="share of requests that may end early (no ignore_eos, stop "
                    "at the first newline; out_len is their cap), chosen by the seed; default 0: every request runs to out_len")
    ap.add_argument("--out", help="records JSONL (run); its meta+summary go to <out>.summary.json")
    a = ap.parse_args()

    if a.cmd == "summarize":
        with open(a.path) as f:
            recs = [json.loads(l) for l in f]
        with open(a.path + ".summary.json") as f:
            meta = json.load(f)["meta"]
        print(json.dumps(summarize(recs, meta), indent=1))
        return
    prompts = load_prompts(a.data, a.set)
    if a.cmd == "sweep":
        best, _ = sweep(a.url, prompts, [float(x) for x in a.rates.split(",")], a.duration, a.warmup, a.tail, a.seed, a.criterion)
        print(json.dumps({"criterion": a.criterion, "highest_passing_rate": best}))
        return
    # run: also started as a subprocess by test drivers (keeps token timestamps off the orchestrator's GIL)
    stop = []
    lg = OpenLoop(a.url, prompts, a.rate, a.duration, a.warmup, a.tail, a.seed, a.drain_timeout, keepalive=a.keepalive,
                  open_end=a.open_end)

    def on_term(*_):
        lg.stop = True
        stop.append(1)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    recs = asyncio.run(lg.run(lambda t0: print(json.dumps({"t0": t0}), flush=True)))
    meta = {"t0": lg.t0, "t_end": lg.t_end, "rate": a.rate, "duration": a.duration, "warmup": a.warmup, "tail": a.tail,
            "seed": a.seed, "drain_timeout": a.drain_timeout, "set": a.set, "keepalive": a.keepalive, "open_end": a.open_end,
            "interrupted": bool(stop)}
    s = summarize(recs, meta)
    if a.out:
        write_jsonl(a.out, recs)
        with open(a.out + ".summary.json", "w") as f:
            json.dump({"meta": meta, "summary": s}, f)
    print(json.dumps({"done": True, "meta": meta, "summary": s}), flush=True)


if __name__ == "__main__":
    main()
