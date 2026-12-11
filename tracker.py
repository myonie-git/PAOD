"""Per-request latency accounting and slack ("how long can the service be held right now").

Pure logic, no I/O: the forwarder feeds it events, offline replay (validate/offline_check.py) feeds it
the logged events and calls the same `compute_hold`. All times are seconds on one monotonic clock.

Slack model (see DESIGN.md for the reasoning):
  A hold of X seconds that starts now delays every not-yet-emitted token of every in-flight request
  by X (the engine is stopped between two steps). For each in-flight request we compute the largest
  X that keeps it inside the declared limits, under two estimates taken from recent history:
    ttft_res  remaining time to the first token a waiting request may still need: the rolling
              q-quantile (default p99) of TTFT, minus the request's age, but at least one step gap;
    g         time to the next token of a decoding request: rolling q-quantile (default p90) of
              inter-chunk gaps.
    With the prompt-length fit (default), ttft_res for a waiting request is per request:
              a + b*plen + q, from a rolling least-squares fit TTFT ~ a + b*plen (plen = prompt
              characters) and q = the ttft_q quantile of the fit residuals; for requests not yet
              arrived, max(p_q TTFT, a + b*max recent plen + q).
    and the step gap seen by decoding requests is g + b * (sum of plen of the waiting requests): their
              prefill stretches the coming steps.
  Waiting request (no token yet):   X = t_arr + L_ttft - now - max(ttft_res - age, g)
  Decoding request, n chunks seen:  final TPOT = (t_last_final - t_first) / (N - 1) <= L_tpot.
      t_next = max(now, t_last + g) is when the next token is expected; if the request ended after
      N tokens, X <= t_first + L_tpot*(N-1) - t_next - (N-n-1)*g. N is unknown (EOS can come at any
      step), so 'conservative' takes the minimum over N in [n+1, max_tokens] (linear in N, so one of
      the two ends); 'maxtok' assumes N = max_tokens (right when requests run to max_tokens).
  New arrivals during the hold: a request arriving inside the hold waits for its end, so
      X <= L_ttft - ttft_res_new (rolling q-quantile of TTFT).
  Requests that already missed their TTFT limit are counted as 'lost' and excluded; a decoding request
  with negative slack pins the hold to 0 (it may still be saved by fast tokens).
  Service hold = max(0, min over all of the above, max_hold).
  Latency bank (--latency-bank): a young request's bound is amortized over the next bank_mature tokens, and a long trial
      may borrow against the next credit_horizon tokens. Both count on tokens the request has yet to produce, so they
      apply only to requests whose length is known (known_length(): the client fixed it, as benchmarks do); any other
      request may stop at its next token and keeps the conservative bound.
"""
import collections
import math

TIERS = {
    # MLPerf Inference Llama-3.1-8B, p99 limits (TTFT s, TPOT s)
    "interactive": (0.5, 0.030),
    "server": (2.0, 0.100),
}

BIND_NONE, BIND_TTFT, BIND_TPOT, BIND_ARRIVAL, BIND_NONSTREAM, BIND_CAP, BIND_COLD, BIND_P99, BIND_CAPACITY = range(9)
BIND_NAMES = ["none", "ttft", "tpot", "arrival", "nonstream", "cap", "cold", "p99", "capacity"]


FEW = 20                    # below this many samples a "p99" is the slowest sample (p99_or_max)


def p99_or_max(sorted_xs):
    """The p99 of a sorted list, or its largest value while it has fewer than FEW samples: with a handful of requests
    an interpolated p99 says little, and the guards that read it would otherwise have to wait for enough of them."""
    if not sorted_xs:
        return None
    return sorted_xs[-1] if len(sorted_xs) < FEW else pctl(sorted_xs, 99)


def pctl(sorted_xs, q):
    """Linear-interpolated percentile of an already sorted list (numpy default), q in [0, 100]."""
    if not sorted_xs:
        return None
    k = (len(sorted_xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


_STRUCTURED = ("guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs")


def known_length(d):
    """True when a request body fixes how many tokens its answer has: max_tokens (or max_completion_tokens) is set and
    the engine cannot stop earlier -- ignore_eos is true or min_tokens >= max_tokens, there are no stop strings or stop
    token ids, one choice, no structured output. Benchmarks send such requests; ordinary clients do not."""
    try:
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        mt = d.get("max_completion_tokens") or d.get("max_tokens")
        if not num(mt) or mt < 1:
            return False
        if int(d.get("n") or 1) != 1 or int(d.get("best_of") or 1) != 1:
            return False
        mn = d.get("min_tokens")
        if d.get("ignore_eos") is not True and not (num(mn) and mn >= mt):
            return False
        if d.get("stop") or d.get("stop_token_ids"):
            return False
        rf = d.get("response_format")
        if any(d.get(k) is not None for k in _STRUCTURED) or (isinstance(rf, dict) and rf.get("type") not in (None, "text")):
            return False
        return True
    except (TypeError, ValueError, AttributeError):
        return False


class Req:
    __slots__ = ("rid", "t_arr", "wall_arr", "endpoint", "stream", "max_tokens", "n", "n_usage", "t_first",
                 "t_last", "t_done", "tok", "status", "disconnected", "err", "phash", "nchoices", "counts",
                 "lost", "n_multi", "plen", "held_last", "held_since", "held_dec", "bg", "prefill_until", "bg_wait",
                 "exact")

    def __init__(self, rid, t_arr, wall_arr, endpoint, stream, max_tokens, phash=None, nchoices=1, exact=False):
        self.rid, self.t_arr, self.wall_arr, self.endpoint = rid, t_arr, wall_arr, endpoint
        self.stream, self.max_tokens, self.phash, self.nchoices = stream, max_tokens, phash, nchoices
        self.exact = bool(exact) and max_tokens is not None   # its length is max_tokens (known_length of its body)
        self.n = 0                  # tokens counted so far (see forwarder: 1 per chunk unless logprobs say more)
        self.n_usage = None         # completion_tokens from a usage block, if the stream/body carried one
        self.t_first = self.t_last = self.t_done = None
        self.tok = []               # arrival-relative times of token chunks
        self.status = None
        self.disconnected = False
        self.err = None
        self.counts = None          # per-choice counts when n > 1
        self.lost = False
        self.n_multi = 0            # chunks that carried more than one token
        self.plen = 0               # prompt size in characters (token-id prompts: 4 per id)
        self.held_last = 0.0        # the arbiter's total hold time when this request last had an event (forwarder)
        self.held_since = 0.0       # time the service was held since this request's last event (arrival or token)
        self.held_dec = 0.0         # time the service was held between this request's first and last token so far
        self.bg = False             # a background request: no limits of its own, not in the service's latency figures
        self.prefill_until = None   # a request whose first token the forwarder cannot see: it is prefilling until then
        self.bg_wait = 0.0          # how long the forwarder held a background request back


class Rolling:
    """(time, value) samples kept for `window` seconds (and at least the last `min_keep` samples)."""

    def __init__(self, window, min_keep=0):
        self.window, self.min_keep = window, min_keep
        self.d = collections.deque()

    def add(self, t, v):
        self.d.append((t, v))

    def trim(self, now):
        cut = now - self.window
        d = self.d
        while d and d[0][0] < cut and len(d) > self.min_keep:
            d.popleft()

    def sorted_values(self, now, strict_window=False):
        self.trim(now)
        if strict_window:
            cut = now - self.window
            return sorted(v for t, v in self.d if t >= cut)
        return sorted(v for _, v in self.d)


class Estimates:
    """Rolling statistics: the reserves used by the slack model and the published percentiles."""

    def __init__(self, window_s=30.0, gap_window_s=2.0, ttft_q=99.0, gap_q=90.0, min_ttft=5, min_gap=20,
                 lenfit=True, min_fit=10, pub_window_s=None):
        self.window_s, self.ttft_q, self.gap_q = window_s, ttft_q, gap_q
        self.min_ttft, self.min_gap = min_ttft, min_gap
        self.lenfit, self.min_fit = lenfit, min_fit
        self.ttft = Rolling(window_s, min_keep=20)      # (t_first, ttft)
        self.ttftp = Rolling(window_s, min_keep=20)     # (t_first, (ttft, plen)) for the prompt-length fit
        self.fit = None             # (a, b, residual quantile): TTFT reserve = a + b*plen + q
        self.plen_max = 0
        # What the clients got, for the published percentiles (the arbiter's p99 guard), over pub_window_s. A p99 needs
        # a few hundred samples; over the 30 s of the reserves it is nearly the largest value. `ttft` above feeds the
        # reserves and may hold values with the arbiter's holds taken out (forwarder --net-gaps); with `ttft_pub`
        # empty the percentiles come from `ttft`.
        # The long window is for the per-token figures only. First-token times stay on the short one: a queue burst
        # gives a handful of requests several times the p99, and over a long window they would keep the guard and the
        # backstop shut long after the burst is over.
        self.pub_window_s = pub_window_s or window_s
        self.tpot = Rolling(self.pub_window_s, min_keep=0)       # (t_done, tpot)
        self.ttft_pub = Rolling(window_s, min_keep=0)
        # what the clients really got, holds included (the forwarder's --backstop); `real` holds their p99
        self.tpot_real = Rolling(self.pub_window_s, min_keep=0)
        self.ttft_real = Rolling(window_s, min_keep=0)
        self.real = {}
        self.gap = Rolling(gap_window_s, min_keep=min_gap)
        self.ttft_res = None        # seconds; None = cold (not enough history)
        self.g = None
        self.pub = {}               # published percentiles

    def refresh(self, now):
        tt = self.ttft.sorted_values(now)
        self.ttft_res = pctl(tt, self.ttft_q) if len(tt) >= self.min_ttft else None
        self.fit = None
        if self.lenfit:
            self.ttftp.trim(now)
            pts = [v for _, v in self.ttftp.d]
            if len(pts) >= self.min_fit:
                n = len(pts)
                mx = sum(x for _, x in pts) / n
                my = sum(y for y, _ in pts) / n
                vx = sum((x - mx) ** 2 for _, x in pts)
                b = max(0.0, sum((x - mx) * (y - my) for y, x in pts) / vx) if vx > 0 else 0.0
                a = my - b * mx
                res = sorted(y - (a + b * x) for y, x in pts)
                self.fit = (a, b, pctl(res, self.ttft_q))
                self.plen_max = max(x for _, x in pts)
        gg = self.gap.sorted_values(now)
        self.g = pctl(gg, self.gap_q) if len(gg) >= self.min_gap else None
        ttw = (self.ttft_pub if self.ttft_pub.d else self.ttft).sorted_values(now, strict_window=True)
        tpw = self.tpot.sorted_values(now, strict_window=True)
        rt = self.ttft_real.sorted_values(now, strict_window=True)
        rp = self.tpot_real.sorted_values(now, strict_window=True)
        self.real = {"ttft_p99": p99_or_max(rt), "n_ttft": len(rt), "tpot_p99": p99_or_max(rp), "n_tpot": len(rp)}
        self.pub = {"ttft_p50": pctl(ttw, 50), "ttft_p99": p99_or_max(ttw), "n_ttft": len(ttw),
                    "tpot_p50": pctl(tpw, 50), "tpot_p99": p99_or_max(tpw), "n_tpot": len(tpw),
                    "gap_q": self.g, "ttft_res": self.ttft_res}

    def reserve(self, plen):
        """TTFT a request with this prompt size may need from its arrival (s)."""
        if self.fit is None:
            return self.ttft_res
        a, b, q = self.fit
        return max(0.0, a + b * plen + q)

    def prefill(self, plen):
        """What the prefill of a prompt of this size adds to the coming steps of everybody else (s)."""
        if self.fit is not None:
            return max(0.0, self.fit[1] * plen)
        return self.ttft_res if self.ttft_res is not None else 0.2

    def arrival_reserve(self):
        """TTFT reserve for a request that has not arrived yet (prompt size unknown)."""
        if self.fit is None:
            return self.ttft_res
        return max(self.ttft_res, self.reserve(self.plen_max))


def req_slack_ext(r, now, L_ttft, L_tpot, ttft_res, g, est=None, bank_mode=False, bank_mature=8, credit_horizon=8):
    """(hold X, maxtok X, credit X, kind) for one in-flight request, seconds; None X = no constraint."""
    if est is not None and est.fit is not None:
        ttft_res = est.reserve(r.plen)          # prompt-length-aware reserve for this request
    if not r.stream:
        # Non-streaming: the client sees only the end. Treat the limits as an end-to-end budget
        # L_ttft + L_tpot*(N-1) with N = max_tokens and project the finish from the estimates.
        # An estimate, not a bound: progress is invisible to the forwarder.
        mt = r.max_tokens or 1
        budget = r.t_arr + L_ttft + L_tpot * (mt - 1)
        proj = max(now, r.t_arr + ttft_res + g * (mt - 1))
        x = budget - proj
        return x, x, x, BIND_NONSTREAM
    if r.t_first is None:
        # the engine has worked on it for its age minus the time the service was held meanwhile
        x = r.t_arr + L_ttft - now - max(ttft_res - (now - r.t_arr - r.held_since), g)
        return x, x, x, BIND_TTFT
    n = r.n
    mt = r.max_tokens
    if mt is not None and n >= mt:
        return None, None, None, BIND_NONE      # every token is out, only [DONE] / usage is left
    t_next = max(now, r.t_last + g + r.held_since)              # a step of the engine's own time after the last token
    x1 = r.t_first + L_tpot * n - t_next                        # N = n+1: the next token is the last
    xN = r.t_first + L_tpot * (mt - 1) - (t_next + (mt - n - 1) * g) if (mt is not None and mt > n + 1) else x1
    x_cons = x1 if (mt is None or mt <= n + 1) else min(x1, xN)
    if not bank_mode or (L_tpot - g) <= 0.0005:
        return x_cons, xN, x_cons, BIND_TPOT

    # Per-request cumulative TPOT bank + young-request bounded amortization. The amortization and the credit below
    # count on tokens the request has yet to produce: only for a request whose length is known (r.exact, so mt is its
    # length); any other request may stop at its next token and keeps the conservative bound x_cons.
    if n >= bank_mature or x1 < 0.0 or not r.exact:
        x_bank = x1 if x1 < 0.0 else x_cons
    else:
        nm = min(mt, bank_mature)
        if nm <= n + 1:
            x_bank = x_cons
        else:
            x_young = r.t_first + L_tpot * (nm - 1) - (t_next + (nm - n - 1) * g)
            x_bank = min(x_young, xN)

    # Borrow-now-pay-later ceiling for single atomic long trials (never stacks onto existing debt); known lengths only
    if x1 < 0.0 or x_bank < 0.0 or credit_horizon <= 0 or not r.exact:
        x_credit = x_bank
    else:
        nc = min(mt, n + 1 + credit_horizon)
        if nc <= n + 1:
            x_credit = x_bank
        else:
            x_proj = r.t_first + L_tpot * (nc - 1) - (t_next + (nc - n - 1) * g)
            x_credit = max(x_bank, min(x_proj, xN))
    return x_bank, xN, x_credit, BIND_TPOT


def req_slack(r, now, L_ttft, L_tpot, ttft_res, g, est=None):
    """(conservative X, maxtok X, kind) for one in-flight request, seconds; None X = no constraint."""
    x, xm, _, kind = req_slack_ext(r, now, L_ttft, L_tpot, ttft_res, g, est)
    return x, xm, kind


def compute_hold(now, inflight, est, L_ttft, L_tpot, max_hold, bank_mode=False, bank_mature=8, credit_horizon=8):
    """Service-wide hold (seconds) for conservative/bank, maxtok, and credit overdraft assumptions plus counters."""
    out = {"n_inflight": 0, "n_waiting": 0, "n_decoding": 0, "n_nonstream": 0, "n_lost": 0, "n_bg": 0,
           "hold": 0.0, "hold_maxtok": 0.0, "credit_hold": 0.0, "arrival_headroom": 0.0,
           "step_duty": 1.0, "step_duty_valid": False, "bind": BIND_COLD, "bind_rid": 0}
    ttft_res, g = est.ttft_res, est.g
    cold = ttft_res is None
    if g is not None and L_tpot > 0:
        out["step_duty"] = max(0.0, min(1.0, 1.0 - g / L_tpot))
        out["step_duty_valid"] = True
    if g is None:
        g = L_tpot                       # no gap history yet: assume a step takes the whole TPOT budget
    best, best_mt, best_cr, bind, bind_rid = max_hold, max_hold, max_hold, BIND_CAP, 0
    if cold:
        best, best_mt, best_cr, bind = 0.0, 0.0, 0.0, BIND_COLD
        ttft_res = L_ttft
    fit_est = None if cold or est.fit is None else est
    head = L_ttft - max(est.arrival_reserve() if fit_est else ttft_res, g)
    out["arrival_headroom"] = head
    if head < best:
        best, bind = head, BIND_ARRIVAL
    best_mt = min(best_mt, head)
    best_cr = min(best_cr, head)
    # Pending prefill: waiting requests will be prefilled in the next steps, which stretches those
    # steps for every decoding request. Estimate it as fit slope * prompt size (prompt-length fit only).
    g_dec = g
    if fit_est is not None:
        b = est.fit[1]
        g_dec = g + sum(b * r.plen for r in inflight
                        if (r.stream and r.t_first is None and now - r.t_arr <= L_ttft)
                        or (r.prefill_until is not None and now < r.prefill_until))
    for r in inflight:
        if r.bg:
            out["n_bg"] += 1                 # no limits of its own; its prefill is counted in g_dec above
            continue
        out["n_inflight"] += 1
        if not r.stream:
            out["n_nonstream"] += 1
        elif r.t_first is None:
            if now - r.t_arr > L_ttft:
                r.lost = True
                out["n_lost"] += 1
                continue
            out["n_waiting"] += 1
        else:
            out["n_decoding"] += 1
        x, xm, xc, kind = req_slack_ext(
            r, now, L_ttft, L_tpot, ttft_res, g_dec if r.t_first is not None else g, fit_est,
            bank_mode=bank_mode, bank_mature=bank_mature, credit_horizon=credit_horizon)
        if x is not None and x < best:
            best, bind, bind_rid = x, kind, r.rid
        if xm is not None and xm < best_mt:
            best_mt = xm
        if xc is not None and xc < best_cr:
            best_cr = xc
    out["hold"] = max(0.0, best)
    out["hold_maxtok"] = max(0.0, best_mt)
    out["credit_hold"] = max(out["hold"], max(0.0, best_cr)) if bank_mode else out["hold"]
    out["bind"], out["bind_rid"] = bind, bind_rid
    return out


class Tracker:
    """One set of limits (a tier) over the shared request table."""

    def __init__(self, name, L_ttft, L_tpot, est, max_hold=1.0, share=1.0,
                 bank_mode=False, tpot_share=0.9333, bank_mature=8, credit_horizon=8):
        self.name, self.L_ttft, self.L_tpot, self.est, self.max_hold = name, L_ttft, L_tpot, est, max_hold
        self.share = share          # holds keep every request within this share of its limits
        self.bank_mode = bank_mode
        self.tpot_share = tpot_share
        self.bank_mature = bank_mature
        self.credit_horizon = credit_horizon
        self.state = None

    def compute(self, now, inflight):
        eff_ttft = self.L_ttft * self.share
        eff_tpot = self.L_tpot * self.share * (self.tpot_share if self.bank_mode else 1.0)
        self.state = compute_hold(now, inflight, self.est, eff_ttft, eff_tpot, self.max_hold,
                                  bank_mode=self.bank_mode, bank_mature=self.bank_mature,
                                  credit_horizon=self.credit_horizon)
        self.state["t"] = now
        return self.state


def final_tpot(r):
    n = r.n_usage if r.n_usage is not None else r.n
    if r.t_first is None or n < 2 or len(r.tok) < 2:
        return None
    return (r.t_last - r.t_first) / (n - 1)
