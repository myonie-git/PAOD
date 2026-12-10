#!/usr/bin/env python3
"""Load for looking at how the free KV blocks of a real engine scatter over the block ids (the engine runs with
PAOD_KVLEND_DUMP_FREE): streams of requests with prompts of 256-4096 tokens and 64-512 generated tokens, every
prompt different from its first tokens (no prefix-cache hits), the same as "long" in sim_kv_frag.py; phases of
concurrency one after the other.
   t_frag_load.py PORT OUT.json CONC:SECONDS [CONC:SECONDS ...]"""
import json
import random
import sys
import threading
import time
import urllib.request

port, out = sys.argv[1], sys.argv[2]
phases = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in sys.argv[3:]]
URL = f"http://127.0.0.1:{port}/v1/completions"
SENT = "The quick brown fox jumps over the lazy dog. "          # 10 tokens
lock, recs = threading.Lock(), []


def worker(tid, until):
    rng, k = random.Random(1000 + tid), 0
    while time.time() < until:
        p, o = rng.randint(256, 4096), rng.randint(64, 512)
        body = json.dumps({"model": "host", "prompt": f"Request {tid}-{k}-{rng.random()}. " + SENT * (p // 10) + "\nSummary:",
                           "max_tokens": o, "min_tokens": o, "ignore_eos": True, "temperature": 0, "stream": True}).encode()
        t0, n, ok = time.time(), 0, False
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=900) as resp:
                for line in resp:
                    if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                        n += 1
            ok = True
        except Exception as e:                                  # noqa: BLE001
            err = repr(e)[:120]
        with lock:
            recs.append({"tid": tid, "t0": t0, "t1": time.time(), "prompt": p, "out": o, "chunks": n, "ok": ok})
        k += 1


T = []
for conc, secs in phases:
    t0 = time.time()
    th = [threading.Thread(target=worker, args=(i, t0 + secs)) for i in range(conc)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    T.append({"conc": conc, "t0": t0, "t1": t0 + secs, "t_joined": time.time()})
    done = [r for r in recs if r["t0"] >= t0]
    print(f"phase conc {conc}: {secs:.0f} s, {len(done)} requests, {sum(1 for r in done if not r['ok'])} failed, "
          f"mean {sum(r['t1'] - r['t0'] for r in done) / max(1, len(done)):.1f} s each", flush=True)
json.dump({"phases": T, "recs": recs}, open(out, "w"))
