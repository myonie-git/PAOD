#!/usr/bin/env python3
"""t_parallel_srv.py CARD LISTEN_PORT ENGINE_PORT RUNDIR [N ...]: several evaluation commands at once on a card that serves.

The long job and several short ones together: the node daemon runs a real engine (tools/host_up.sh: vLLM, by default Llama-3.1-8B-Instruct)
behind the forwarder, with RATE requests per second for the whole test. The same eight commands as in
tools/t_parallel.py (KernelBench level-1 operators, 100 trials each, tools/t_kb.py) are run
  alone      before the engine starts, one after the other on the empty card         (the reference readings)
  service    no evaluation commands, SERVICE_S seconds (default 120)                  (the service by itself)
  windows N  N at a time as PAOD guests, once per tier in TIERS (default "server interactive")
  plain N    N at a time without PAOD: they simply share the card with the engine  (the largest N only)
A row repeats the eight commands until ROW_S seconds (default 150) have passed. Per row: commands finished per minute,
their readings against the references (median, worst), commands that gave no result (what they said goes to
failed-<row>.txt), and what the service's requests sent during the row got: first-token and per-token p99 (per token =
a request's mean time per output token), requests that did not complete, and whether that is inside the two tiers
(Interactive 0.5 s / 30 ms, Server 2 s / 100 ms).
Environment: PAOD_ENV, RATE (default 2.0), TIERS, OPS (default 8), PROBLEMS, CLEAN_CPU ("27,91": the core the
daemon reserves; guests' timing threads move to its first entry), GUEST_TIMEOUT (seconds per command, default 600),
GUEST_ENV ("K=V K=V": extra environment of the guests, e.g. PAOD_PAGEABLE=over), HOST_MEM_ARGS (see host_up.sh).
"""
import json
import os
import signal
import statistics
import subprocess
import sys
import time

card, lport, uport, run = sys.argv[1], sys.argv[2], sys.argv[3], os.path.abspath(sys.argv[4])
ns = [int(x) for x in sys.argv[5:]] or [1, 2, 4]
core = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("PAOD_ENV") or sys.exit("set PAOD_ENV, see core/tools/README.md")
py = os.path.join(B, "venv/bin/python")
kb = os.path.join(B, "ext/KernelBench")
rate = os.environ.get("RATE", "2.0")
tiers = os.environ.get("TIERS", "server interactive").split()
tmo = float(os.environ.get("GUEST_TIMEOUT", "600"))
row_s = float(os.environ.get("ROW_S", "150"))
service_s = float(os.environ.get("SERVICE_S", "120"))
plist = os.environ.get("PROBLEMS") or os.path.join(core, "tools", "kb_level1_ops.txt")
ops = [l.split()[0] for l in open(plist) if l.strip() and not l.startswith("#")][:int(os.environ.get("OPS", "8"))]
ops = [o if os.path.isabs(o) else os.path.join(kb, "KernelBench", "level1", os.path.basename(o) if o.endswith(".py") else o + ".py") for o in ops]
os.makedirs(run, exist_ok=True)
uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", card], stdout=subprocess.PIPE).stdout.decode().strip()
gate = os.environ.get("PAOD_DIR", "/dev/shm/paod-parsrv-test")
os.makedirs(gate, exist_ok=True)
clean = os.environ.get("CLEAN_CPU", "auto")
sock = os.path.join(run, "d", "sock")
base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=card, PAOD_DIR=gate, PAOD_SOCK=sock,
            PAOD_ENV=B)
base.pop("GUEST_ENV", None)
guest = dict(base, PAOD_GPU=uuid, PAOD_HOME=core, LD_PRELOAD=os.path.join(core, "build/libpaod_guest.so"),
             PYTHONPATH=os.path.join(core, "sitecustom"), PAOD_AUTOPATCH="1", PAOD_SPIN_MS="40")
if clean != "auto":
    guest["PAOD_CLEAN_CPU"] = clean.split(",")[0]
for kv in os.environ.get("GUEST_ENV", "").split():
    k, _, v = kv.partition("=")
    guest[k] = v
TIER_LIMITS = {"interactive": (0.5, 0.030), "server": (2.0, 0.100)}
rows = []                                            # (name, tier or None, t0, t1) for the service's side


def batch(env, n, name="ref"):
    """The commands n at a time; returns ({operator: result or None}, wall seconds)."""
    out = {}
    t0 = time.monotonic()
    for i in range(0, len(ops), n):
        ps = [(o, subprocess.Popen([py, os.path.join(core, "tools/t_kb.py"), o, os.path.join(kb, "src")], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)) for o in ops[i:i + n]]
        for o, p in ps:
            err = b""
            try:
                txt, err = p.communicate(timeout=tmo)
                r = json.loads(txt.decode(errors="replace").strip().splitlines()[-1])
                out[o] = r if isinstance(r, dict) and r.get("median_ms") else None
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
                out[o], err = None, b"timed out"
            except (ValueError, IndexError):
                out[o] = None
            if out[o] is None:
                with open(os.path.join(run, f"failed-{name}.txt"), "a") as fh:
                    lines = [l for l in err.decode(errors="replace").splitlines() if "arn" not in l]
                    fh.write(f"== {os.path.basename(o)}\n" + "\n".join(lines[-12:])[-1500:] + "\n")
    return out, time.monotonic() - t0


def row(name, tier, env, n):
    t0 = time.time()
    done, bad, ratios, dirty, wins, allres = 0, 0, [], 0, 0, []
    if env is None:
        time.sleep(service_s)
    while env is not None and time.time() - t0 < row_s:
        res, _ = batch(env, n, name)
        allres.append({os.path.basename(k): v for k, v in res.items()})
        for o in ops:
            r = res.get(o)
            if not r or not ref.get(o):
                bad += 1
                continue
            done += 1
            ratios.append(r["median_ms"] / ref[o]["median_ms"])
            inf = r.get("paod") or {}
            wins += inf.get("windows", 0)
            dirty += inf.get("windows", 0) - inf.get("clean", 0)
    t1 = time.time()
    rows.append((name, tier, t0, t1))
    if env is not None:
        worst = max(ratios, key=lambda x: abs(x - 1)) if ratios else float("nan")
        med = statistics.median(ratios) if ratios else float("nan")
        print(f"{name:22s} | {t1 - t0:6.1f} | {60 * done / (t1 - t0):10.1f} | {med:6.3f}, {worst:6.3f} | {bad:6d} | {dirty:4d} / {wins:<5d}", flush=True)
        json.dump(allres, open(os.path.join(run, f"{name}.json"), "w"), indent=1)
    else:
        print(f"{name:22s} | {t1 - t0:6.1f} | (no evaluation commands)", flush=True)
    time.sleep(5)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def service_table(path):
    recs = []
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except ValueError:
            pass
    print("service during each row | requests | not completed | first-token p50 / p99 ms | per-token p50 / p99 ms | inside Interactive | inside Server")
    for name, tier, t0, t1 in rows:
        mine = [r for r in recs if t0 + 3 <= r.get("send", 0) <= t1]
        ok = [r for r in mine if r.get("done") and r.get("ttft") is not None]
        ttft = [r["ttft"] for r in ok]
        tpot = [(r["tok"][-1] - r["tok"][0]) / (len(r["tok"]) - 1) for r in ok if len(r.get("tok") or []) >= 2]
        a, b = pct(ttft, 0.99), pct(tpot, 0.99)
        flags = ["yes" if a <= TIER_LIMITS[t][0] and b <= TIER_LIMITS[t][1] else "NO" for t in ("interactive", "server")]
        print(f"{name:22s}  | {len(mine):8d} | {len(mine) - len(ok):13d} | {1e3 * pct(ttft, 0.5):7.0f} / {1e3 * a:7.0f} | "
              f"{1e3 * pct(tpot, 0.5):6.1f} / {1e3 * b:6.1f} | {flags[0]:>18s} | {flags[1]:>13s}" + (f"   (tier protected: {tier})" if tier else ""), flush=True)


ref, t_ref = batch(base, 1)
print(f"alone: {len(ops)} commands one after the other on the empty card in {t_ref:.1f} s ({60 * len(ops) / t_ref:.1f} per minute)", flush=True)
json.dump({os.path.basename(k): v for k, v in ref.items()}, open(os.path.join(run, "ref.json"), "w"), indent=1)
daemon = subprocess.Popen([py, os.path.join(core, "paodd.py"), "--gpu", card, "--clean-cpu", f"{card}={clean}",
                           "--service", f"{lport}:{uport}:{tiers[0]}:{card}", "--run-dir", os.path.join(run, "d"),
                           "--python", py, "--forwarder", os.environ.get("PAOD_FORWARDER", os.path.join(core, "..", "forwarder.py")),
                           "--arbiter-arg=--max-window-us", "--arbiter-arg=60000"],
                          stdout=open(os.path.join(run, "paodd.log"), "w"), stderr=subprocess.STDOUT, env=base)
host_up, lg = False, None
try:
    for _ in range(100):
        if os.path.exists(sock):
            break
        time.sleep(0.2)
    r = subprocess.run([os.path.join(core, "tools/host_up.sh"), card, uport, os.path.join(run, "host")],
                       env=dict(base, HOST_LAUNCHER=os.path.join(core, "paod-run") + " --host --"),
                       stdout=open(os.path.join(run, "log.txt"), "a"), stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit("the engine did not start (see log.txt)")
    host_up = True
    free = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader", "-i", card],
                          stdout=subprocess.PIPE).stdout.decode().strip()
    print(f"engine up behind the forwarder, {rate} requests/s; card memory used / total: {free}", flush=True)
    lg = subprocess.Popen([py, os.path.join(core, "tools/loadgen.py"), "run", "--url", f"http://127.0.0.1:{lport}",
                           "--data", os.environ.get("PAOD_DATA", os.path.join(B, "data-llama31")), "--set", "first",
                           "--rate", rate, "--duration", "14400", "--warmup", "0", "--tail", "0", "--seed", "1",
                           "--out", os.path.join(run, "req.jsonl")],
                          stdout=open(os.path.join(run, "loadgen.log"), "w"), stderr=subprocess.STDOUT, env=base)
    time.sleep(20)                                   # the engine's first requests are slow
    print("row                    | seconds | per minute | reading / reference: median, worst | no result | windows not clean / all")
    row("service", None, None, 0)
    for tier in tiers:
        subprocess.run([os.path.join(core, "paod-run"), "--set-tier", tier, "--gpu", card], env=base,
                       stdout=open(os.path.join(run, "log.txt"), "a"), stderr=subprocess.STDOUT)
        time.sleep(2)
        for n in ns:
            row(f"{tier}-windows-{n}", tier, guest, n)
    row(f"plain-{max(ns)}", None, base, max(ns))
    time.sleep(15)                                   # requests sent during the last row finish
finally:
    if lg is not None:
        lg.send_signal(signal.SIGINT)
        try:
            lg.wait(timeout=240)
        except subprocess.TimeoutExpired:
            lg.kill()
    if host_up:
        subprocess.run([os.path.join(core, "tools/host_down.sh"), os.path.join(run, "host")],
                       stdout=open(os.path.join(run, "log.txt"), "a"), stderr=subprocess.STDOUT)
    daemon.terminate()
    try:
        daemon.wait(timeout=30)
    except subprocess.TimeoutExpired:
        daemon.kill()
if os.path.exists(os.path.join(run, "req.jsonl")):
    service_table(os.path.join(run, "req.jsonl"))
