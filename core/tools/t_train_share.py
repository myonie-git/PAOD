#!/usr/bin/env python3
"""t_train_share.py CARD RUNDIR [DUTY ...]: operator evaluations next to a training job (tools/t_train_host.py).

The long job has no latency limit; what it is promised is progress: it is held for at most a share DUTY of the time
(paod-arbiter --duty, no slack file). Rows, each PERIOD seconds (default 60) with evaluation commands coming one
after the other (the first eight operators of tools/kb_level1_ops.txt, 100 trials each):
  the training alone
  evaluations through PAOD with the training held at most 5%, 10%, 25% of the time (or the DUTY values given)
  evaluations simply sharing the card with the training (no PAOD)
Per row: training steps per second and that as a share of training alone; evaluation commands finished per minute;
their readings against the references taken on the empty card (median, worst).
Environment: PAOD_ENV, MODEL (model directory), PERIOD, PROBLEMS, ARB_ARGS.
"""
import json
import os
import statistics
import subprocess
import sys
import time

card, run = sys.argv[1], sys.argv[2]
duties = [float(x) for x in sys.argv[3:]] or [0.05, 0.10, 0.25]
core = os.path.dirname(os.path.abspath(os.path.join(__file__, "..")))
B = os.environ.get("PAOD_ENV") or sys.exit("set PAOD_ENV, see core/tools/README.md")
py = os.path.join(B, "venv/bin/python")
kb = os.path.join(B, "ext/KernelBench")
model = os.environ.get("MODEL", os.path.join(B, "models/Meta-Llama-3.1-8B-Instruct"))
period = float(os.environ.get("PERIOD", "60"))
plist = os.environ.get("PROBLEMS") or os.path.join(core, "tools", "kb_level1_ops.txt")
ops = [l.split()[0] for l in open(plist) if l.strip() and not l.startswith("#")][:8]
ops = [os.path.join(kb, "KernelBench", "level1", o) for o in ops]
os.makedirs(run, exist_ok=True)
uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", card], stdout=subprocess.PIPE).stdout.decode().strip()
gate = os.environ.get("PAOD_DIR", "/dev/shm/paod-train-test")
os.makedirs(gate, exist_ok=True)
base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=card, PAOD_DIR=gate, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
guest = dict(base, PAOD_GPU=uuid, PAOD_HOME=core, LD_PRELOAD=os.path.join(core, "build/libpaod_guest.so"),
             PYTHONPATH=os.path.join(core, "sitecustom"), PAOD_AUTOPATCH="1", PAOD_SEGMENT="1")
prog = os.path.join(run, "progress.txt")


def one(op, env):
    p = subprocess.run([py, os.path.join(core, "tools/t_kb.py"), op, os.path.join(kb, "src")], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    try:
        return json.loads(p.stdout.decode(errors="replace").strip().splitlines()[-1])
    except (ValueError, IndexError):
        with open(os.path.join(run, "failed.txt"), "a") as fh:      # what a command that gave no result said
            fh.write(f"== {os.path.basename(op)}\n" + p.stderr.decode(errors="replace")[-1500:] + "\n")
        return None


def steps_between(t0, t1):
    n = 0
    for line in open(prog):
        t = float(line.split()[0])
        n += t0 <= t <= t1
    return n / (t1 - t0)


ref = {o: one(o, base) for o in ops}
print("references on the empty card (ms):", {os.path.basename(o)[:18]: (r or {}).get("median_ms") for o, r in ref.items()}, flush=True)
host = subprocess.Popen([py, os.path.join(core, "tools/t_train_host.py"), model, "3600", prog],
                        env=dict(base, LD_PRELOAD=os.path.join(core, "build/libpaod_host.so")),
                        stdout=open(os.path.join(run, "host.log"), "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(600):
        if "ready" in open(os.path.join(run, "host.log")).read() or host.poll() is not None:
            break
        time.sleep(1)
    print(open(os.path.join(run, "host.log")).read().strip().splitlines()[-1][:200], flush=True)
    if host.poll() is not None:
        raise SystemExit("the training job did not start")
    time.sleep(5)
    t0 = time.time()
    time.sleep(min(period, 40))
    alone = steps_between(t0, time.time())
    print(f"training alone: {alone:.3f} steps/s", flush=True)
    print("row                         | training steps/s (share of alone) | evaluations per minute | reading / reference: median, worst | failed")
    rows = [("PAOD, held at most %d%%" % round(100 * d), d) for d in duties] + [("sharing the card, no PAOD", None)]
    for name, duty in rows:
        arb = None
        if duty is not None:
            arb = subprocess.Popen([os.path.join(core, "build/paod-arbiter"), "--gpu", uuid, "--log", run, "--duty", str(duty),
                                    "--max-window-us", "60000"] + os.environ.get("ARB_ARGS", "").split(),
                                   stdout=open(os.path.join(run, f"arbiter-{duty}.log"), "w"), stderr=subprocess.STDOUT, env=base)
            time.sleep(1.0)
        t0 = time.time()
        done, ratios, bad, i = 0, [], 0, 0
        while time.time() - t0 < period:
            o = ops[i % len(ops)]
            i += 1
            r = one(o, guest if duty is not None else base)
            if r and ref.get(o):
                done += 1
                ratios.append(r["median_ms"] / ref[o]["median_ms"])
            else:
                bad += 1
        t1 = time.time()
        if arb:
            arb.terminate()
            arb.wait()
        sps = steps_between(t0, t1)
        worst = max(ratios, key=lambda x: abs(x - 1)) if ratios else float("nan")
        print(f"{name:27s} | {sps:8.3f} ({100 * sps / alone:5.1f}%) | {60 * done / (t1 - t0):6.1f} | "
              f"{statistics.median(ratios) if ratios else float('nan'):6.3f}, {worst:6.3f} | {bad}", flush=True)
        time.sleep(3)
        t0 = time.time()                             # the training alone again: a card that has warmed up may be slower by itself
        time.sleep(30)
        again = steps_between(t0, time.time())
        print(f"{'  then alone again':27s} | {again:8.3f} ({100 * again / alone:5.1f}%)", flush=True)
finally:
    host.terminate()
    try:
        host.wait(timeout=20)
    except subprocess.TimeoutExpired:
        host.kill()
