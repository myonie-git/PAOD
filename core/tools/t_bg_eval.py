#!/usr/bin/env python3
"""t_bg_eval.py: a small end-to-end accuracy test against a served model, as a client of the forwarder.

N arithmetic questions with known answers go to /v1/chat/completions (temperature 0). With CLASS=background every
request carries the header "X-PAOD-Class: background": the forwarder holds it back and lets it through when the
service has room (forwarder.py --background). Without it the questions are ordinary requests of the service.

Prints one JSON line: accuracy, wall time, per-question latency, errors; writes every answer to OUT so that two runs
can be compared answer by answer (COMPARE=other.json).

Environment: URL (http://127.0.0.1:8210), MODEL (host), N (200), CONC (8 questions in the air at a time), CLASS,
MAXTOK (12), SEED (1), OUT, COMPARE, TIMEOUT_S (600 per question).
"""
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request

url = os.environ.get("URL", "http://127.0.0.1:8210").rstrip("/") + "/v1/chat/completions"
model = os.environ.get("MODEL", "host")
n = int(os.environ.get("N", "200"))
conc = int(os.environ.get("CONC", "8"))
cls = os.environ.get("CLASS", "")
maxtok = int(os.environ.get("MAXTOK", "12"))
tmo = float(os.environ.get("TIMEOUT_S", "600"))
rng = random.Random(int(os.environ.get("SEED", "1")))
qs = []
for i in range(n):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    op = rng.choice("+-")
    if os.environ.get("LONG"):          # a longer answer: work it out in words first, the result after ####
        qs.append((f"Work out {a} {op} {b} step by step in a few sentences, then write the result after '####'.",
                   a + b if op == "+" else a - b))
    else:
        qs.append((f"What is {a} {op} {b}? Reply with the number only.", a + b if op == "+" else a - b))


def ask(i):
    q, want = qs[i]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": maxtok,
                       "seed": 0}).encode()
    h = {"Content-Type": "application/json"}
    if cls:
        h["X-PAOD-Class"] = cls
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=h), timeout=tmo) as r:
            d = json.loads(r.read())
        text = d["choices"][0]["message"]["content"]
        tail = text.split("####")[-1] if "####" in text else text
        m = re.search(r"-?\d+", tail.replace(",", ""))
        return {"i": i, "text": text, "ok": bool(m) and int(m.group()) == want, "s": time.monotonic() - t0, "err": None}
    except Exception as e:  # noqa: BLE001
        return {"i": i, "text": None, "ok": False, "s": time.monotonic() - t0, "err": repr(e)[:160]}


t0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(conc) as ex:
    res = sorted(ex.map(ask, range(n)), key=lambda r: r["i"])
wall = time.monotonic() - t0
lat = sorted(r["s"] for r in res)
out = {"class": cls or "ordinary", "n": n, "conc": conc, "accuracy": round(sum(r["ok"] for r in res) / n, 4),
       "errors": sum(r["err"] is not None for r in res), "wall_s": round(wall, 1),
       "per_question_s": {"p50": round(lat[n // 2], 2), "p90": round(lat[int(0.9 * n)], 2), "max": round(lat[-1], 2)}}
cmp = os.environ.get("COMPARE")
if cmp and os.path.exists(cmp):
    other = {r["i"]: r["text"] for r in json.load(open(cmp))["answers"]}
    same = sum(1 for r in res if r["text"] is not None and other.get(r["i"]) == r["text"])
    out["same_answers_as_compare"] = f"{same}/{n}"
if os.environ.get("OUT"):
    json.dump({"summary": out, "answers": res}, open(os.environ["OUT"], "w"))
print(json.dumps(out))
sys.exit(0 if out["errors"] == 0 else 1)
