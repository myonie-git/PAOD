#!/usr/bin/env python3
"""End-to-end test of kvlend with a real engine behind the daemon (standard library only).

  t_kvlend_e2e.py RUN_DIR ENGINE_PORT CARD GUEST_MIB GUEST_S BURST_N OUT [--no-guest]
The daemon and the engine (paod-run --host --kv-lend ...) are running. Background load: 8 clients in a closed
loop on the engine (about 1000 prompt tokens, 150 generated, streamed). At 20 s a guest is started through
paod-run --mem GUEST_MIB --may-borrow; 8 s after it reports its memory, BURST_N requests of 12000 prompt tokens
arrive at once. The run ends when the guest's paod-run has exited (or at 600 s) and 8 s have passed.
--no-guest: the same load and burst without a guest (control).
BURST_AFTER_LEND_START_S=S: the burst S seconds after the adapter has taken the first blocks for the guest (while
their memory is still being unmapped), instead of 8 s after the guest has its memory.
"""
import json, os, subprocess, sys, threading, time, urllib.request

run, port, card, gmib, gsec, burst_n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
no_guest = "--no-guest" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable
URL = f"http://127.0.0.1:{port}/v1/completions"
SENT = "The quick brown fox jumps over the lazy dog. "
recs, mem, stop, T, ev = [], [], threading.Event(), {"start": time.time()}, {}


def stream(kind, prompt, n):
    body = json.dumps({"model": "host", "prompt": prompt, "max_tokens": n, "temperature": 0, "seed": 0, "stream": True}).encode()
    r = {"kind": kind, "t0": time.time(), "ts": [], "ok": False}
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=900) as resp:
            for line in resp:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    r["ts"].append(time.time())
        r["ok"] = True
    except Exception as e:
        r["err"] = repr(e)[:120]
    recs.append(r)


def bg(tid):
    k = 0
    while not stop.is_set():
        stream("bg", f"Session {tid}-{k}. " + SENT * 100 + "\nSummary:", 150)
        k += 1


def sampler():
    while not stop.is_set():
        try:
            u, f = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits", "-i", card],
                                           text=True).strip().split(", ")
            mem.append((round(time.time() - T["start"], 2), int(u), int(f)))
        except Exception:
            pass
        time.sleep(0.5)


def pctl(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def window(a, b):
    g, ttft = [], []
    for r in recs:
        if r["kind"] != "bg" or not r["ts"]:
            continue
        if a <= r["t0"] < b:
            ttft.append(r["ts"][0] - r["t0"])
        for i in range(1, len(r["ts"])):
            if a <= r["ts"][i] < b:
                g.append(r["ts"][i] - r["ts"][i - 1])
    ms = lambda x: None if x is None else round(x * 1e3, 1)
    return {"gap_p50_ms": ms(pctl(g, 0.5)), "gap_p99_ms": ms(pctl(g, 0.99)), "gap_max_ms": ms(max(g) if g else None),
            "started": len(ttft), "ttft_p50_ms": ms(pctl(ttft, 0.5)), "ttft_max_ms": ms(max(ttft) if ttft else None)}


threads = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(8)]
threading.Thread(target=sampler, daemon=True).start()
for t in threads:
    t.start()
time.sleep(20)
gp, glines = None, []
if not no_guest:
    T["guest_submit"] = time.time()
    env = dict(os.environ, PAOD_SOCK=os.path.join(run, "sock"))
    gp = subprocess.Popen([PY, os.path.join(CORE, "paod-run"), "--gpu", card, "--mem", str(gmib), "--may-borrow", "--timeout", "240",
                           "--", PY, os.path.join(HERE, "mem_guest.py"), str(gmib), str(gsec), out + ".done"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)

    def reader():
        for line in gp.stdout:
            glines.append((round(time.time() - T["start"], 2), line.rstrip()))
            if "allocated and filled" in line and "guest_mem" not in T:
                T["guest_mem"] = time.time()
    threading.Thread(target=reader, daemon=True).start()
    t_w = time.time()
    if os.environ.get("BURST_AFTER_LEND_START_S"):         # the burst arrives while memory is still being unmapped
        sp = os.path.join(os.environ.get("KVLEND_DIR") or os.path.join(run, f"kvlend-{port}"), "state.json")
        while time.time() - t_w < 240 and gp.poll() is None:
            try:
                with open(sp) as f:
                    if (json.load(f).get("lent_blocks") or 0) > 0:
                        break
            except (OSError, ValueError):
                pass
            time.sleep(0.01)
        T["lend_seen"] = time.time()
        time.sleep(float(os.environ["BURST_AFTER_LEND_START_S"]))
    else:
        while "guest_mem" not in T and time.time() - t_w < 240 and gp.poll() is None:
            time.sleep(0.1)
        time.sleep(8)
else:
    time.sleep(12)
T["burst"] = time.time()
bt = [threading.Thread(target=stream, args=("burst", f"Burst {k}. " + SENT * 1200 + "\nSummary:", 16)) for k in range(burst_n)]
for t in bt:
    t.start()
for t in bt:
    t.join()
T["burst_end"] = time.time()
if gp is not None:
    t_w = time.time()
    while gp.poll() is None and time.time() - t_w < 600:
        time.sleep(0.2)
    T["guest_end"] = time.time()
    ev["guest_exit"] = gp.poll()
time.sleep(8)
stop.set()
for t in threads:
    t.join(timeout=60)
T["end"] = time.time()


def lines(path):
    try:
        return [json.loads(x) for x in open(path)]
    except OSError:
        return []


res = {"T": {k: round(v - T["start"], 2) for k, v in T.items()}, "guest_output": glines, **ev,
       "adapter": lines(os.path.join(os.environ.get("KVLEND_DIR") or os.path.join(run, f"kvlend-{port}"), "adapter.log")),
       "daemon_reclaims": [x for x in lines(os.path.join(run, "jobs.jsonl")) if "reclaim" in x],
       "daemon_jobs": [{k: x.get(k) for k in ("id", "attempt", "exit", "why", "lent_mib", "t_start", "t_end")} for x in lines(os.path.join(run, "jobs.jsonl"))
                       if x.get("role") == "guest"]}
W = {"before": (T["start"] + 5, T.get("guest_submit", T["burst"]))}
if "guest_submit" in T:
    W["guest lent memory, before the burst"] = (T["guest_submit"], T["burst"])
W["during the burst"] = (T["burst"], T["burst_end"])
W["after the burst"] = (T["burst_end"], T["end"])
res["background"] = {k: window(a, b) for k, (a, b) in W.items()}
b = [r for r in recs if r["kind"] == "burst"]
tt = sorted(r["ts"][0] - r["t0"] for r in b if r["ts"])
res["burst"] = {"n": len(b), "ok": sum(1 for r in b if r["ok"]), "ttft_s": [round(tt[0], 2), round(pctl(tt, 0.5), 2), round(tt[-1], 2)] if tt else None}
res["bg_requests"] = {"n": sum(1 for r in recs if r["kind"] == "bg"), "failed": sum(1 for r in recs if r["kind"] == "bg" and not r["ok"])}
res["memory"] = mem
json.dump(res, open(out, "w"), indent=1)
print("timeline (s):", res["T"])
for k, v in res["background"].items():
    print(f"background, {k}: {v}")
print("burst:", res["burst"], "| background requests:", res["bg_requests"])
if not no_guest:
    print("guest exit:", res.get("guest_exit"))
    for t, l in glines:
        print(f"  guest {t:7.2f}  {l[:200]}")
for e in res["adapter"]:
    e = dict(e)
    if e.get("ev") == "init":
        e.pop("geometry", None)
    print("  adapter:", json.dumps(e)[:300])
for e in res["daemon_reclaims"]:
    print("  daemon:", json.dumps(e)[:300])
for j in res["daemon_jobs"]:
    print("  job:", j)
try:
    print(open(out + ".done").read().strip())
except OSError:
    pass
