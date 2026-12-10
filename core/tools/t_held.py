#!/usr/bin/env python3
"""t_held.py DIR (run in paod/, next to forwarder.py): the forwarder's accounting of the arbiter's holds, without a network: two slack files (two tiers),
holds written into one, then into the other (a tier switch), a request arriving inside a hold."""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.getcwd())
import slackshm  # noqa: E402
import forwarder as F  # noqa: E402

d = sys.argv[1]
a = argparse.Namespace(upstream="x", window=30.0, gap_window=2.0, ttft_q=99.0, gap_q=90.0, no_lenfit=False,
                       guard_window=120.0, tier="interactive", extra_tier="server", ttft_limit=0.5, tpot_limit=0.03,
                       max_hold=1.0, shm=os.path.join(d, "slack"), log_dir="", net_gaps="skip", backstop=0.97,
                       tick=0.005, est_period=0.1, upstream_keepalive=2.0, tee_dir="", no_track=False, listen="x",
                       limit_share=1.0, background=True, background_max=2, background_guard=0.9, background_safety=1.5,
                       background_step=0.75)
cls = [c for c in vars(F).values() if isinstance(c, type) and hasattr(c, "on_tok") and hasattr(c, "held")][0]
fw = cls(a)


def arb_write(i, total_us, hs, he, n):
    w = fw.shms[i]
    seq = w.q[slackshm.GATE_OFF // 8] + 2
    struct.pack_into("<QQQQQII", w.mm, slackshm.GATE_OFF, seq, n, total_us, int(he * 1e9), int(hs * 1e9), 1, 1)


print("start", fw.held())
arb_write(0, 30000, 10.00, 10.03, 1)
print("first hold in file 0 (30 ms):", tuple(round(x, 4) for x in fw.held()))
arb_write(0, 70000, 10.10, 10.14, 2)
print("second hold (40 ms):", tuple(round(x, 4) for x in fw.held()))
arb_write(1, 20000, 11.00, 11.02, 1)      # tier switch: the arbiter goes on in the other file, whose total starts at 0
print("after a tier switch, 20 ms in file 1:", tuple(round(x, 4) for x in fw.held()))
r = fw.arrive("/v1/completions", b'{"stream": true, "max_tokens": 50, "prompt": "hello"}', 12.01)
arb_write(1, 60000, 12.00, 12.04, 2)      # a 40 ms hold that had started 10 ms before the request arrived
tot, hs, he = fw.held()
print("request arrived inside a hold: time held between arrival and now =", round(fw.held_between(r, r.t_arr, tot, hs, he), 4), "(expected 0.03)")
fw.on_tok(r, 12.10, {0: 1})
print("first token at 12.10: TTFT samples (own, real) =", round(fw.est.ttft_pub.d[-1][1], 4), round(fw.est.ttft_real.d[-1][1], 4))
arb_write(1, 90000, 12.11, 12.14, 3)
fw.on_tok(r, 12.16, {0: 1})
fw.on_tok(r, 12.18, {0: 1})
print("gap samples after a gap with a hold and a clean one:", [round(v, 4) for _, v in fw.est.gap.d], "held during decode", round(r.held_dec, 4))

# a new arbiter on file 0 (a tier switch back): the real-latency history starts again, the own-latency one stays
fw.est.tpot_real.add(12.2, 0.040)
fw.est.tpot.add(12.2, 0.021)
w = fw.shms[0]
seq = w.q[slackshm.GATE_OFF // 8] + 2
struct.pack_into("<QQQQQII", w.mm, slackshm.GATE_OFF, seq, 2, 70000, int(10.14e9), int(10.10e9), 4242, 2)
fw.held()
print("after a new arbiter stamped file 0: real-latency samples", len(fw.est.tpot_real.d), "(expected 0), own-latency samples", len(fw.est.tpot.d))

# background requests: held back while a request of the service has little slack, let through when it has room
import asyncio  # noqa: E402


async def bg_case():
    now = 20.0
    fw.inflight.clear()                                   # the requests of the checks above are done with
    for i in range(40):                                   # some history: 70 ms first tokens, 19 ms steps
        fw.est.ttft.add(now - 1 - i * 0.1, 0.07)
        fw.est.ttftp.add(now - 1 - i * 0.1, (0.07 + 0.0001 * i, 100 + 10 * i))
        fw.est.gap.add(now - 0.01 * i, 0.019)
    fw.est.refresh(now)
    body = b'{"stream": true, "max_tokens": 50, "prompt": "' + b"x" * 400 + b'"}'
    task = asyncio.ensure_future(fw.bg_wait("/v1/completions", body))
    await asyncio.sleep(0)
    need = fw.est.prefill(400)
    # 1. a request of the service that has just produced its first token: next to no slack
    q = fw.arrive("/v1/completions", b'{"stream": true, "max_tokens": 200, "prompt": "hello"}', now - 0.08)
    fw.on_tok(q, now - 0.01, {0: 1})
    fw.recompute(now)
    fw.bg_release(now)
    print(f"background request needs {need * 1e3:.1f} ms of prefill; service request with 1 token out: hold "
          f"{fw.trackers[0].state['hold'] * 1e3:.1f} ms -> let through: {task.done()} (expected False)")
    # 2. the same request 40 tokens later
    for k in range(40):
        fw.on_tok(q, now + 0.019 * (k + 1), {0: 1})
    t2 = now + 0.019 * 40 + 0.005
    fw.recompute(t2)
    fw.bg_release(t2)
    await asyncio.sleep(0)
    print(f"with 41 tokens out: hold {fw.trackers[0].state['hold'] * 1e3:.1f} ms -> let through: {task.done()} (expected True), "
          f"in the engine {fw.bg_inflight}, queue {len(fw.bg_queue)}")
    n_before = fw.total_req
    b = fw.arrive("/v1/completions", body, t2, bg=True)
    fw.recompute(t2 + 0.001)
    st = fw.trackers[0].state
    print(f"after it went in: requests of the service {st['n_inflight']}, background {st['n_bg']}, "
          f"counted as an arrival of the service: {fw.total_req != n_before} (expected False)")
    fw.finish(b, t2 + 0.5)
    print(f"after it finished: background in the engine {fw.bg_inflight}")


asyncio.run(bg_case())
