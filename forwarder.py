#!/usr/bin/env python3
"""PAOD forwarder: a thin reverse proxy in front of an OpenAI-compatible LLM server that tracks
the latency slack of in-flight requests and publishes it to a shared-memory block.

  forwarder.py --listen 127.0.0.1:8262 --upstream 127.0.0.1:8261 --tier interactive \
      --extra-tier server --shm /dev/shm/paod-slack.8261 --log-dir DIR

Every path is passed through. POST /v1/completions and /v1/chat/completions are tracked: arrival
time, first-token time, token count, last-token time (streaming: from the SSE chunks as they pass;
non-streaming: arrival and completion only). Bytes go to the client before they are parsed.
"""
import argparse
import asyncio
import collections
import hashlib
import itertools
import json
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aiohttp                              # noqa: E402
from aiohttp import web                     # noqa: E402
from multidict import CIMultiDict           # noqa: E402
from yarl import URL                        # noqa: E402

import slackshm                             # noqa: E402
import tracker as T                         # noqa: E402

try:
    import orjson
    jloads, jdumps = orjson.loads, lambda o: orjson.dumps(o).decode()
except ImportError:                         # pragma: no cover
    jloads, jdumps = json.loads, json.dumps

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "trailers",
       "transfer-encoding", "upgrade", "proxy-connection"}
TRACKED = {"/v1/completions", "/v1/chat/completions"}
TIER_CODE = {"interactive": 0, "server": 1}
mono = time.monotonic


def us(x):
    return 0 if x is None else max(0, min(int(x * 1e6), 0xFFFFFFFF))


def sus(x):
    return int(x * 1e6)


def prompt_chars(p):
    """Prompt size proxy in characters: str -> len; list of str -> sum; token ids -> 4 per id; chat
    messages -> sum of the text contents."""
    if p is None:
        return 0
    if isinstance(p, str):
        return len(p)
    n = 0
    for x in p:
        if isinstance(x, str):
            n += len(x)
        elif isinstance(x, int):
            n += 4
        elif isinstance(x, list):
            n += prompt_chars(x)
        elif isinstance(x, dict):
            c = x.get("content")
            if isinstance(c, str):
                n += len(c)
            elif isinstance(c, list):
                n += sum(len(e.get("text") or "") for e in c if isinstance(e, dict))
    return n


class SSE:
    """Incremental SSE parser that counts tokens per request. Fed raw bytes after they were forwarded.

    Counting: a chunk with one or more choices is one engine step for this request. Without logprobs
    we count 1 token per chunk (exact without speculative decoding or stream bundling; an undercount
    otherwise, which makes the TPOT slack smaller, i.e. conservative). If the chunk carries logprobs,
    their token list length is used. Chat: the first chunk that only announces the role is not a token.
    A usage block (stream_options.include_usage) gives the exact completion_tokens at the end.
    """

    __slots__ = ("buf", "r", "chat", "on_tok")

    def __init__(self, r, chat, on_tok):
        self.buf, self.r, self.chat, self.on_tok = b"", r, chat, on_tok

    def feed(self, data, t):
        buf = self.buf + data
        while True:
            i = buf.find(b"\n")
            if i < 0:
                break
            line, buf = buf[:i], buf[i + 1:]
            if line[:5] != b"data:":
                continue                        # blank separators, comments (": keep-alive"), event:, id:
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                d = jloads(payload)
            except ValueError:
                continue
            self._chunk(d, t)
        self.buf = buf

    def _chunk(self, d, t):
        u = d.get("usage")
        if u and u.get("completion_tokens") is not None:
            self.r.n_usage = u["completion_tokens"]
        ch = d.get("choices")
        if not ch:
            return
        k_by_idx = {}
        for c in ch:
            if self.chat:
                delta = c.get("delta") or {}
                if "role" in delta and not delta.get("content") and not c.get("logprobs") and not c.get("finish_reason"):
                    continue                    # role announcement, no token
            k = 1
            lp = c.get("logprobs")
            if lp:
                toks = lp.get("content") if self.chat else lp.get("tokens")
                if toks:
                    k = len(toks)
            idx = c.get("index", 0)
            k_by_idx[idx] = k_by_idx.get(idx, 0) + k
        if not k_by_idx:
            return
        self.on_tok(self.r, t, k_by_idx)


class Forwarder:
    def __init__(self, a):
        self.a = a
        self.up_base = f"http://{a.upstream}"
        self.inflight = {}
        self.rid = itertools.count(1)
        self.tee_seq = itertools.count(1)
        self.est = T.Estimates(window_s=a.window, gap_window_s=a.gap_window, ttft_q=a.ttft_q, gap_q=a.gap_q,
                               lenfit=not a.no_lenfit, pub_window_s=a.guard_window or None)
        tiers = [a.tier] + [x for x in a.extra_tier.split(",") if x]
        self.trackers, self.shms, self.series = [], [], []
        own = {}                                  # --tier-limits: this service's limits for the named tiers
        for item in (getattr(a, "tier_limits", "") or "").split(","):
            if item:
                n, v = item.split("=")
                own[n] = tuple(float(x) for x in v.split(":"))
                if len(own[n]) != 2 or n not in T.TIERS:
                    raise SystemExit(f"--tier-limits: {item!r} is not TIER=FIRST_TOKEN_S:PER_TOKEN_S with a known tier")
        bank_mode = bool(getattr(a, "latency_bank", False))
        tpot_share = float(getattr(a, "tpot_share", 0.9333))
        bank_mature = int(getattr(a, "bank_mature", 8))
        credit_horizon = int(getattr(a, "credit_horizon", 8))
        for i, name in enumerate(tiers):
            if name == "custom":
                L = (a.ttft_limit, a.tpot_limit)
            else:
                L = own.get(name, T.TIERS[name])
            self.trackers.append(T.Tracker(name, L[0], L[1], self.est, max_hold=a.max_hold, share=a.limit_share,
                                           bank_mode=bank_mode, tpot_share=tpot_share, bank_mature=bank_mature,
                                           credit_horizon=credit_horizon))
            path = a.shm if i == 0 else f"{a.shm}.{name}"
            self.shms.append(slackshm.Writer(path) if a.shm else None)
            self.series.append(open(os.path.join(a.log_dir, f"series-{name}.jsonl"), "w", buffering=1 << 16)
                               if a.log_dir else None)
        self.reqlog = open(os.path.join(a.log_dir, "requests.jsonl"), "w", buffering=1 << 16) if a.log_dir else None
        self.bg_queue = collections.deque()             # background requests held back: (prompt size, future)
        self.bg_inflight = 0                             # background requests in the engine now
        self.bg_next_ok = 0.0                            # no further background request before this time
        self.bg_admitted = 0
        self.held_file_us = [None] * len(self.shms)      # per slack file: the arbiter's total hold time last read
        self.held_pid = [None] * len(self.shms)          # per slack file: the arbiter that last wrote its gate section
        self.held_acc, self.held_iv = 0.0, (0.0, 0.0)    # what they gained together (s); the last hold's start and end
        self.total_req = 0
        self.total_tok = 0
        self.updates = 0
        # --capacity-guard: the engine's KV-cache usage, read from its /metrics page
        self.kv = collections.deque()                    # (time, usage 0..1) over the last --kv-window seconds
        self.kv_t = None                                 # when the engine's figure was last read
        self.kv_peak = 0.0                               # the largest usage in that window
        self.cap = 1.0                                   # largest share of time the service may be held now
        self.kv_fail = 0
        self.kv_task = None
        self.dirty = False
        self.mono0, self.wall0 = mono(), time.time()     # wall = wall0 + (mono - mono0) in logs

    # ---------------------------------------------------------------- capacity
    def capacity(self, now):
        """(valid, cap, peak usage, age of the figure in s). cap is the largest share of time the service may be held
        as far as the engine's KV cache is concerned. A service held for a share d of the time keeps every request
        about 1/(1-d) as long, so the cache holds about that many times more, and no latency figure moves until it
        is full; then new requests queue and first tokens jump. So the share d is kept small enough for the predicted
        usage u / (1 - d) to stay under a ceiling c: d <= 1 - u / c, with u the peak usage of the last --kv-window
        seconds. In the options c is --kv-high and --kv-low is where that line reaches --kv-duty-max (c / 2 for the
        default 0.5): the cap is --kv-duty-max below --kv-low, falls linearly from there, and is zero from --kv-high
        on. Not valid: the rule is off, the engine publishes no such figure, or the last reading is too old."""
        a = self.a
        if not getattr(a, "capacity_guard", False) or self.kv_t is None or now - self.kv_t > a.kv_stale:
            return False, 1.0, 0.0, 0.0
        return True, self.cap, self.kv_peak, now - self.kv_t

    async def kv_poller(self):
        """Read the engine's KV-cache usage from its /metrics page every --kv-period seconds."""
        a = self.a
        url = self.up_base + "/metrics"
        names = tuple(x for x in a.kv_metric.split(",") if x)
        tmo = aiohttp.ClientTimeout(total=2.0)
        while True:
            t = mono()
            try:
                async with self.sess.get(url, timeout=tmo) as resp:
                    text = (await resp.read()).decode("utf-8", "replace") if resp.status == 200 else ""
                u = None
                for line in text.splitlines():
                    if line.startswith(names):
                        try:
                            v = float(line.rsplit(None, 1)[1])
                        except (ValueError, IndexError):
                            continue
                        u = v if u is None else max(u, v)        # several engines behind one port: the fullest
                if u is None:
                    self.kv_fail += 1
                else:
                    now = mono()
                    self.kv.append((now, u))
                    while len(self.kv) > 1 and self.kv[0][0] < now - a.kv_window:
                        self.kv.popleft()
                    self.kv_peak = max(x for _, x in self.kv)
                    ramp = (a.kv_high - self.kv_peak) / (a.kv_high - a.kv_low)
                    self.cap = a.kv_duty_max * min(1.0, max(0.0, ramp))
                    self.kv_t = now
                    self.kv_fail = 0
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                self.kv_fail += 1
            if self.kv_fail == 20:
                print(json.dumps({"warning": "capacity guard: no KV-cache usage on the engine's /metrics page "
                                             f"({a.kv_metric}); the rule is off until one appears"}), flush=True)
            await asyncio.sleep(max(0.05, a.kv_period - (mono() - t)))

    # ---------------------------------------------------------------- accounting
    def held(self):
        """What the arbiter has published about holding the service (gate section of our slack files): total time
        held so far (s), and the start and end of the last hold on our clock (CLOCK_MONOTONIC). Zeros if nothing."""
        o = slackshm.GATE_OFF // 8
        for i, w in enumerate(self.shms):
            if w is None:
                continue
            q = w.q
            for _ in range(100):
                s1 = q[o]
                tot, he, hs, pid = q[o + 2], q[o + 3], q[o + 4], q[o + 5] & 0xffffffff
                if not (s1 & 1) and q[o] == s1:
                    # A new arbiter on this file (the daemon restarts it when the tier in force changes) starts a new
                    # borrowing regime: what the clients got under the other tier's rules says nothing about this one.
                    if pid and self.held_pid[i] is not None and pid != self.held_pid[i]:
                        self.est.tpot_real.d.clear()
                        self.est.ttft_real.d.clear()
                    self.held_pid[i] = pid
                    # The arbiter writes into the file of the tier in force, and each file carries its own total:
                    # add up what every file gains (the first reading of a file only sets its starting point).
                    last = self.held_file_us[i]
                    if last is not None and tot > last:
                        self.held_acc += (tot - last) * 1e-6
                        if he * 1e-9 >= self.held_iv[1]:
                            self.held_iv = (hs * 1e-9, he * 1e-9)
                    self.held_file_us[i] = tot
                    break
        return self.held_acc, self.held_iv[0], self.held_iv[1]

    @staticmethod
    def held_between(r, p, tot, hs, he):
        """Time the service was held between the request's last event at p and now, given the arbiter's figures."""
        dh = tot - r.held_last
        if dh <= 0:
            return 0.0                            # nothing since, or another arbiter started counting again
        if hs < p < he:
            dh -= p - hs                          # the last hold was already running at p: only its rest lies in between
        return dh if dh > 0 else 0.0

    def on_tok(self, r, t, k_by_idx):
        if r.nchoices > 1 or len(k_by_idx) > 1 or 0 not in k_by_idx:
            if r.counts is None:
                r.counts = {}
            for i, k in k_by_idx.items():
                r.counts[i] = r.counts.get(i, 0) + k
            n_new = min(r.counts.get(i, 0) for i in range(max(r.nchoices, len(r.counts))))
            k = n_new - r.n
            r.n = n_new
        else:
            k = k_by_idx[0]
            r.n += k
        if k > 1:
            r.n_multi += 1
        self.total_tok += max(k, 0)
        first = r.t_first is None
        dh = 0.0
        if self.a.net_gaps:
            # the time the arbiter held the service since this request's previous event is not the engine's time
            tot, hs, he = self.held()
            dh = self.held_between(r, r.t_arr if first else r.t_last, tot, hs, he)
            r.held_last, r.held_since = tot, 0.0
        if first:
            r.t_first = t
            ttft = t - r.t_arr
            net = max(ttft - dh, 0.0)
            self.est.ttft.add(t, net)
            self.est.ttftp.add(t, (net, r.plen))
            if not r.bg:
                self.est.ttft_pub.add(t, net)      # the service's own figure (what the arbiter's p99 guard reads)
                self.est.ttft_real.add(t, ttft)    # what the client got (--backstop)
        elif dh <= 0:
            self.est.gap.add(t, t - r.t_last)
        else:
            r.held_dec += dh
            if self.a.net_gaps == "subtract":
                self.est.gap.add(t, max(t - r.t_last - dh, 0.0))
            # skip: the gap contains a hold; resuming costs up to one more step, so it is no sample of the engine's own step
        r.t_last = t
        r.tok.append(round(t - r.t_arr, 5))
        if first:
            self.recompute(t)

    async def bg_wait(self, endpoint, body):
        """A background request (header X-PAOD-Class: background) waits here until the service has room for it."""
        plen = 0
        try:
            d = jloads(body)
            plen = prompt_chars(d.get("prompt") if endpoint == "/v1/completions" else d.get("messages"))
        except Exception:                       # noqa: BLE001
            pass
        fut = asyncio.get_running_loop().create_future()
        item = (plen, fut)
        self.bg_queue.append(item)
        try:
            await fut
        except asyncio.CancelledError:          # the client went away while it was waiting
            if item in self.bg_queue:
                self.bg_queue.remove(item)
            elif fut.done() and not fut.cancelled():
                self.bg_inflight -= 1           # let through at the very moment it left
            raise

    def bg_release(self, now):
        """Let the next background request through if the service has room. Letting it in makes every request in
        flight wait for its prefill: a hold of that length, checked against the slack the arbiter gets. With nothing
        of the service in flight only a request that may arrive can be hurt (its first-token reserve)."""
        a = self.a
        if not self.bg_queue or self.bg_inflight >= a.background_max or now < self.bg_next_ok:
            return
        cv, cap, _, _ = self.capacity(now)
        if cv and cap <= 0.0:
            return                               # the cache is near full: a background request would take the rest
        tr = self.trackers[0]
        s = tr.state
        if s is None:
            return
        plen, fut = self.bg_queue[0]
        if fut.cancelled():
            self.bg_queue.popleft()
            return
        need = self.est.prefill(plen)
        # every background request in the batch makes each step a little longer for everybody: none is added while a
        # step already takes more than this share of the per-token limit
        if self.est.g is not None and self.bg_inflight > 0 and self.est.g > a.background_step * tr.L_tpot:
            return
        if s["n_inflight"] == 0:
            ok = self.est.ttft_res is None or need <= max(s["arrival_headroom"], 0.0)
        else:
            p = self.est.pub
            near = ((p.get("tpot_p99") is not None and p.get("n_tpot", 0) >= 1
                     and p["tpot_p99"] > a.background_guard * tr.L_tpot)
                    or (p.get("ttft_p99") is not None and p.get("n_ttft", 0) >= 1
                        and p["ttft_p99"] > a.background_guard * tr.L_ttft))
            ok = not near and s["hold"] >= need * a.background_safety + 0.005
        if not ok:
            return
        self.bg_queue.popleft()
        self.bg_inflight += 1
        self.bg_admitted += 1
        self.bg_next_ok = now + max(need, 0.02)          # its prefill first, then the next one is looked at
        fut.set_result(None)

    def arrive(self, endpoint, body, t, bg=False):
        stream, mt, nch, ph, plen, exact = False, None, 1, None, 0, False
        try:
            d = jloads(body)
            stream = bool(d.get("stream"))
            mt = d.get("max_completion_tokens") or d.get("max_tokens")
            nch = int(d.get("n") or 1)
            p = d.get("prompt") if endpoint == "/v1/completions" else d.get("messages")
            plen = prompt_chars(p)
            if isinstance(p, str):
                ph = hashlib.sha1(p.encode()).hexdigest()[:12]
            elif p is not None:
                ph = hashlib.sha1(jdumps(p).encode()).hexdigest()[:12]
            exact = T.known_length(d)            # the client fixed its length: the latency bank may count on it
        except Exception:                       # noqa: BLE001  unparsable body: forward, track as non-streaming
            pass
        r = T.Req(next(self.rid), t, self.wall0 + (t - self.mono0), endpoint, stream,
                  int(mt) if isinstance(mt, (int, float)) else None, ph, nch, exact=exact)
        r.plen = plen
        r.bg = bg
        if bg and not stream:
            r.prefill_until = t + 1.5 * self.est.prefill(plen)      # its first token is not visible to us
        if self.a.net_gaps:
            r.held_last = self.held()[0]
        self.inflight[r.rid] = r
        if not bg:
            self.total_req += 1                  # the arbiter takes a change of this count as an arrival of the service
        self.recompute(t)
        return r

    def finish(self, r, t):
        r.t_done = t
        self.inflight.pop(r.rid, None)
        if r.bg:
            self.bg_inflight -= 1
        if not r.bg and r.stream and r.status == 200 and not r.disconnected and r.err is None:
            tp = T.final_tpot(r)
            if tp is not None:
                n = r.n_usage if r.n_usage is not None else r.n
                # published: the service's own figure, without the time the arbiter held it (= tp unless --net-gaps)
                self.est.tpot.add(t, max(tp - r.held_dec / (n - 1), 0.0) if r.held_dec > 0 else tp)
                self.est.tpot_real.add(t, tp)
        self.recompute(t)
        if self.reqlog:
            self.reqlog.write(jdumps({
                "rid": r.rid, "ep": r.endpoint, "stream": r.stream, "arr": round(r.wall_arr, 6),
                "arr_m": round(r.t_arr - self.mono0, 6), "max_tokens": r.max_tokens, "n": r.n, "n_usage": r.n_usage,
                "n_multi": r.n_multi, "ttft": None if r.t_first is None else round(r.t_first - r.t_arr, 6),
                "tpot": T.final_tpot(r), "e2e": round(t - r.t_arr, 6), "status": r.status,
                "disc": r.disconnected, "err": r.err, "ph": r.phash, "plen": r.plen, "nch": r.nchoices, "tok": r.tok,
                "bg": r.bg, "bg_wait": round(r.bg_wait, 4), "exact": r.exact}) + "\n")

    def recompute(self, now):
        a = self.a
        if a.net_gaps and self.inflight:
            tot, hs, he = self.held()
            for r in self.inflight.values():
                if r.stream:
                    r.held_since = self.held_between(r, r.t_arr if r.t_first is None else r.t_last, tot, hs, he)
        cv, cap, kvu, kva = self.capacity(now)
        for i, tr in enumerate(self.trackers):
            s = tr.compute(now, self.inflight.values())
            if cv and cap <= 0.0:
                s["hold"] = s["hold_maxtok"] = s["credit_hold"] = 0.0
                s["bind"] = T.BIND_CAPACITY
            if a.backstop > 0:
                # the estimates behind the hold have failed if what the clients really got is this close to a limit
                rl = self.est.real
                # (with fewer than 20 requests seen, the p99 figures are the slowest request: tracker.p99_or_max)
                if ((rl.get("tpot_p99") is not None and rl["n_tpot"] >= 1 and rl["tpot_p99"] > a.backstop * tr.L_tpot)
                        or (rl.get("ttft_p99") is not None and rl["n_ttft"] >= 1
                            and rl["ttft_p99"] > a.backstop * tr.L_ttft)):
                    s["hold"] = s["hold_maxtok"] = s["credit_hold"] = 0.0
                    s["bind"] = T.BIND_P99
            p = self.est.pub
            self.updates += 1
            shm = self.shms[i]
            if shm is not None:
                bflags = (1 if tr.bank_mode else 0) | (2 if s.get("step_duty_valid") else 0)
                shm.publish({
                    "publish_mono_ns": int(now * 1e9), "publish_real_ns": int((self.wall0 + now - self.mono0) * 1e9),
                    "hold_us": sus(s["hold"]), "hold_maxtok_us": sus(s["hold_maxtok"]),
                    "arrival_headroom_us": sus(s["arrival_headroom"]),
                    "n_inflight": s["n_inflight"], "n_waiting": s["n_waiting"], "n_decoding": s["n_decoding"],
                    "n_nonstream": s["n_nonstream"], "n_lost": s["n_lost"], "bind_kind": s["bind"],
                    "bind_req_id": s["bind_rid"], "ttft_p50_us": us(p.get("ttft_p50")),
                    "ttft_p99_us": us(p.get("ttft_p99")), "tpot_p50_us": us(p.get("tpot_p50")),
                    "tpot_p99_us": us(p.get("tpot_p99")), "window_s": int(a.guard_window or a.window),
                    "n_ttft_samples": p.get("n_ttft", 0), "n_tpot_samples": p.get("n_tpot", 0),
                    "gap_q_us": us(p.get("gap_q")), "limit_ttft_us": us(tr.L_ttft), "limit_tpot_us": us(tr.L_tpot),
                    "total_requests": self.total_req, "total_tokens": self.total_tok, "updates": self.updates,
                    "ttft_res_us": us(p.get("ttft_res")), "max_hold_us": us(tr.max_hold),
                    "tier": TIER_CODE.get(tr.name, 2),
                    "cap_duty_ppm": int(cap * 1e6) if cv else 0, "kv_usage_ppm": int(kvu * 1e6) if cv else 0,
                    "kv_age_ms": int(kva * 1e3) if cv else 0, "cap_flags": 1 if cv else 0,
                    "credit_hold_us": sus(s["credit_hold"]),
                    "step_duty_ppm": int(s["step_duty"] * 1e6) if s.get("step_duty_valid") else 0,
                    "bank_flags": bflags})

    async def ticker(self):
        """Recompute every --tick seconds (slack shrinks with time) and refresh the estimates."""
        a = self.a
        cap_on = bool(getattr(a, "capacity_guard", False))
        next_est = 0.0
        while True:
            now = mono()
            if now >= next_est:
                self.est.refresh(now)
                next_est = now + a.est_period
            self.recompute(now)
            if a.background:
                self.bg_release(now)
            for i, tr in enumerate(self.trackers):
                f = self.series[i]
                if f is not None:
                    s, p = tr.state, self.est.pub
                    f.write(jdumps({"t": round(now - self.mono0, 5), "h": round(s["hold"] * 1e3, 3),
                                    "ch": round(s["credit_hold"] * 1e3, 3),
                                    "hm": round(s["hold_maxtok"] * 1e3, 3), "b": s["bind"], "inf": s["n_inflight"],
                                    "w": s["n_waiting"], "lost": s["n_lost"],
                                    "tr": None if p.get("ttft_res") is None else round(p["ttft_res"] * 1e3, 2),
                                    "g": None if p.get("gap_q") is None else round(p["gap_q"] * 1e3, 2),
                                    "hd": round(self.held()[0], 4) if a.net_gaps else None,
                                    "p": None if p.get("tpot_p99") is None else round(p["tpot_p99"] * 1e3, 2),
                                    "rp": None if self.est.real.get("tpot_p99") is None
                                    else round(self.est.real["tpot_p99"] * 1e3, 2),
                                    "kv": round(self.kv_peak, 4) if cap_on and self.kv_t is not None else None,
                                    "cap": round(self.cap, 4) if cap_on and self.kv_t is not None else None})
                            + "\n")
            await asyncio.sleep(a.tick)

    # ---------------------------------------------------------------- proxy
    async def handle(self, request):
        t_arr = mono()
        body = await request.read()
        tracked = request.method == "POST" and request.path in TRACKED and not self.a.no_track
        bg = tracked and self.a.background and request.headers.get("X-PAOD-Class", "").lower() == "background"
        hdrs = CIMultiDict((k, v) for k, v in request.headers.items()
                           if k.lower() not in HOP and k.lower() not in ("content-length", "x-paod-class"))
        r = None
        if bg:
            await self.bg_wait(request.path, body)          # held back until the service has room for it
        if tracked:
            r = self.arrive(request.path, body, mono(), bg=bg)
            r.bg_wait = mono() - t_arr if bg else 0.0
        url = URL(self.up_base + request.raw_path, encoded=True)
        up = None
        resp = None
        try:
            up = await self.sess.request(request.method, url, data=body if body else None, headers=hdrs,
                                         allow_redirects=False)
            rh = CIMultiDict((k, v) for k, v in up.headers.items() if k.lower() not in HOP)
            resp = web.StreamResponse(status=up.status, reason=up.reason, headers=rh)
            if "Content-Length" in up.headers:
                resp.content_length = int(up.headers["Content-Length"])
            await resp.prepare(request)
            if r is not None:
                r.status = up.status
            sse = None
            keep = None
            if r is not None and up.status == 200:
                if r.stream or "text/event-stream" in up.headers.get("Content-Type", ""):
                    sse = SSE(r, request.path == "/v1/chat/completions", self.on_tok)
                else:
                    keep = []
            tee = None
            if self.a.tee_dir:                      # debug: raw upstream bytes, to check byte-for-byte forwarding
                k = next(self.tee_seq)
                with open(os.path.join(self.a.tee_dir, f"{k:05d}.json"), "w") as f:
                    json.dump({"method": request.method, "path": request.raw_path, "status": up.status,
                               "headers": list(up.headers.items())}, f)
                tee = open(os.path.join(self.a.tee_dir, f"{k:05d}.bin"), "wb")
            async for data in up.content.iter_any():
                t = mono()
                await resp.write(data)              # forward first, account after
                if tee is not None:
                    tee.write(data)
                if sse is not None:
                    sse.feed(data, t)
                elif keep is not None:
                    keep.append(data)
            await resp.write_eof()
            if tee is not None:
                tee.close()
            if keep is not None:                    # non-streaming: completion time + usage only
                try:
                    d = jloads(b"".join(keep))
                    u = d.get("usage") or {}
                    r.n_usage = u.get("completion_tokens")
                    if r.n_usage:
                        r.n = r.n_usage
                except ValueError:
                    pass
            return resp
        except asyncio.CancelledError:              # client went away (handler_cancellation): drop upstream
            if r is not None:
                r.disconnected = True
            if up is not None:
                up.close()
            raise
        except (ConnectionResetError, aiohttp.ClientConnectionResetError) as e:   # client gone while writing
            if r is not None:
                r.disconnected = True
                r.err = repr(e)[:120]
            if up is not None:
                up.close()
            return resp if resp is not None else web.Response(status=499)
        except aiohttp.ClientError as e:           # upstream failure
            if r is not None:
                r.err = repr(e)[:120]
            if up is not None:
                up.close()
            if resp is not None and resp.prepared:
                raise                               # mid-stream: close the client connection
            return web.Response(status=502, text=f"paod forwarder: upstream error {e!r}\n")
        finally:
            if up is not None:
                up.release()
            if r is not None:
                self.finish(r, mono())

    async def start(self):
        a = self.a
        conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=a.upstream_keepalive,
                                    force_close=a.upstream_keepalive <= 0,
                                    local_addr=(a.upstream_from, 0) if a.upstream_from else None)
        self.sess = aiohttp.ClientSession(connector=conn, auto_decompress=False,
                                          timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None),
                                          skip_auto_headers=("User-Agent", "Accept", "Accept-Encoding", "Content-Type"))
        server = web.Server(self.handle, handler_cancellation=True, access_log=None)
        self.runner = web.ServerRunner(server, handle_signals=False)
        await self.runner.setup()
        host, port = a.listen.rsplit(":", 1)
        await web.TCPSite(self.runner, host, int(port), backlog=1024).start()
        self.tick_task = asyncio.ensure_future(self.ticker() if not a.no_track else asyncio.sleep(1e9))
        if getattr(a, "capacity_guard", False) and not a.no_track:
            self.kv_task = asyncio.ensure_future(self.kv_poller())

    async def stop(self):
        self.tick_task.cancel()
        if self.kv_task is not None:
            self.kv_task.cancel()
        await self.runner.cleanup()
        await self.sess.close()
        for f in self.series + [self.reqlog]:
            if f:
                f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:8262")
    ap.add_argument("--upstream", default="127.0.0.1:8261", help="engine host:port (plain HTTP)")
    ap.add_argument("--upstream-from", default="",
                    help="local address the connections to the engine come from, e.g. 127.0.0.2: with the daemon's port "
                         "redirect (paodd.py --service PORT:PORT:...) the kernel rule leaves connections from it alone")
    ap.add_argument("--tier", default="interactive", choices=["interactive", "server", "custom"])
    ap.add_argument("--extra-tier", default="", help="comma list of more tiers to track (own shm file <shm>.<tier>)")
    ap.add_argument("--ttft-limit", type=float, default=0.5, help="custom tier, seconds")
    ap.add_argument("--tpot-limit", type=float, default=0.030, help="custom tier, seconds")
    ap.add_argument("--tier-limits", default="", help="limits of this service for the named tiers, first token s : per "
                    "token s, e.g. interactive=0.45:0.04,server=2:0.2 (default: the Llama-3.1-8B limits the two tiers "
                    "stand for, 0.5:0.03 and 2:0.1)")
    ap.add_argument("--shm", default="", help="slack block path, e.g. /dev/shm/paod-slack.8261 (empty: none)")
    ap.add_argument("--log-dir", default="", help="requests.jsonl + series-<tier>.jsonl (empty: none)")
    ap.add_argument("--window", type=float, default=30.0, help="rolling percentile window, s")
    ap.add_argument("--background", action="store_true",
                    help="requests with the header 'X-PAOD-Class: background' are held back and let through when "
                         "the service has room for their prefill; they have no limits and do not count in its figures")
    ap.add_argument("--background-max", type=int, default=32, help="background requests in the engine at a time, at most")
    ap.add_argument("--background-step", type=float, default=0.75,
                    help="no further background request while a step of the engine (the gap estimate) takes more than "
                         "this share of the per-token limit")
    ap.add_argument("--background-guard", type=float, default=0.9,
                    help="no background request while the service's own p99 is above this share of a limit")
    ap.add_argument("--background-safety", type=float, default=1.5,
                    help="the slack must cover this many times the predicted prefill of a background request")
    ap.add_argument("--limit-share", type=float, default=1.0,
                    help="compute holds so that every request stays within this share of its limits (1.0 = the limits "
                         "themselves; 0.93 leaves room below them). Published limits, guard and backstop are unchanged")
    ap.add_argument("--backstop", type=float, default=0.0,
                    help="offer no hold while the p99 of what the clients really got (over the guard window) is above "
                         "this share of a limit; 0 = off. With --net-gaps the published p99 is the service's own "
                         "latency (holds taken out), so this is the check on the real one")
    ap.add_argument("--guard-window", type=float, default=0.0,
                    help="window of the published p99 figures (the arbiter's p99 guard), s; 0 = the same as --window")
    ap.add_argument("--gap-window", type=float, default=2.0, help="inter-chunk gap estimate window, s")
    ap.add_argument("--ttft-q", type=float, default=99.0, help="TTFT reserve quantile")
    ap.add_argument("--gap-q", type=float, default=90.0, help="step-gap quantile")
    ap.add_argument("--max-hold", type=float, default=1.0, help="cap on the published hold, s")
    ap.add_argument("--tick", type=float, default=0.005, help="recompute/publish period, s")
    ap.add_argument("--est-period", type=float, default=0.1, help="estimate refresh period, s")
    ap.add_argument("--upstream-keepalive", type=float, default=2.0,
                    help="idle upstream connection lifetime, s (< the engine's 5 s keep-alive); 0 = new connection per request")
    ap.add_argument("--no-lenfit", action="store_true", help="TTFT reserve without the prompt-length fit")
    ap.add_argument("--tee-dir", default="", help="debug: save every upstream response (bytes + headers) here")
    ap.add_argument("--no-track", action="store_true", help="pure proxy (overhead measurements)")
    ap.add_argument("--net-gaps", nargs="?", const="skip", default="", choices=["", "skip", "subtract"],
                    help="the time the arbiter held the service (gate section of the slack file) is not the engine's: "
                         "token gaps that contain a hold are left out of the step estimate (skip, the default when "
                         "given) or corrected by the time held (subtract); first-token times are corrected; and the "
                         "time held is counted per request in flight instead")
    ap.add_argument("--no-net-gaps", action="store_true", help="the same as leaving --net-gaps out (kept for old command lines)")
    ap.add_argument("--latency-bank", dest="latency_bank", action="store_true", default=False,
                    help="per-token target --tpot-share x limit, requests younger than --bank-mature tokens may borrow "
                         "against their next tokens, and a credit figure for borrow-now-pay-later windows (arbiter "
                         "--credit-borrow) is published. Off by default: the hold is the plain rule (the next token may "
                         "be the last). It changes nothing else; --net-gaps is separate")
    ap.add_argument("--no-latency-bank", dest="latency_bank", action="store_false",
                    help="the default (kept for old command lines)")
    ap.add_argument("--tpot-share", type=float, default=0.9333,
                    help="share of TPOT limit targeted by the latency bank (default 0.9333, e.g. 28 ms on 30 ms)")
    ap.add_argument("--bank-mature", type=int, default=8,
                    help="decoding token count from which a request's cumulative TPOT bank is mature (default 8)")
    ap.add_argument("--credit-horizon", type=int, default=8,
                    help="future decoding steps over which single-trial long ops may amortize credit (default 8; 0 = off)")
    ap.add_argument("--capacity-guard", action="store_true",
                    help="limit holds by the engine's KV-cache usage, read from <upstream>/metrics: a held service "
                         "keeps its requests longer, so its cache fills although no latency figure moves until it is "
                         "full. The share of time d it may be held (published for the arbiter) keeps the predicted usage "
                         "u / (1 - d) under the ceiling --kv-high: it is --kv-duty-max below --kv-low, falls linearly above "
                         "it and is zero from --kv-high on, where no hold is offered")
    ap.add_argument("--kv-low", type=float, default=0.35, help="KV-cache usage up to which holds are not limited "
                    "(--kv-high x (1 - --kv-duty-max) puts the two on the line d = 1 - u / --kv-high)")
    ap.add_argument("--kv-high", type=float, default=0.70, help="the ceiling: KV-cache usage from which no hold is offered")
    ap.add_argument("--kv-window", type=float, default=30.0, help="the usage used is its peak over this many seconds")
    ap.add_argument("--kv-period", type=float, default=0.5, help="seconds between two reads of the engine's /metrics")
    ap.add_argument("--kv-duty-max", type=float, default=0.5, help="share of time the service may be held below --kv-low")
    ap.add_argument("--kv-stale", type=float, default=5.0, help="a figure older than this many seconds is not used")
    ap.add_argument("--kv-metric", default="vllm:kv_cache_usage_perc,vllm:gpu_cache_usage_perc,sglang:token_usage",
                    help="names of the usage figure on the /metrics page (1 = full), comma separated")
    a = ap.parse_args()
    if a.no_net_gaps:
        a.net_gaps = ""
    if a.capacity_guard and not a.kv_high > a.kv_low:
        ap.error("--kv-high must be above --kv-low")
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    fw = Forwarder(a)
    loop.run_until_complete(fw.start())
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    print(json.dumps({"listening": a.listen, "upstream": a.upstream, "tiers": [t.name for t in fw.trackers],
                      "shm": a.shm, "pid": os.getpid(), "mono0": fw.mono0, "wall0": fw.wall0,
                      "policy": {"latency_bank": a.latency_bank, "tpot_share": a.tpot_share if a.latency_bank else None,
                                 "bank_mature": a.bank_mature if a.latency_bank else None,
                                 "credit_horizon": a.credit_horizon if a.latency_bank else None,
                                 "bank_future_tokens": "known lengths only" if a.latency_bank else None,
                                 "net_gaps": a.net_gaps or "off", "capacity_guard": a.capacity_guard,
                                 "backstop": a.backstop, "limit_share": a.limit_share}}), flush=True)
    loop.run_until_complete(stop.wait())
    loop.run_until_complete(fw.stop())


if __name__ == "__main__":
    main()
