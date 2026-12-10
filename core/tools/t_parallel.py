#!/usr/bin/env python3
"""t_parallel.py CARD RUNDIR [N ...]: several operator-evaluation commands at the same time on one card (no service).

The same eight commands (KernelBench level-1 operators, 100 trials each, through tools/t_kb.py) are run
  alone    one after the other, the card to each in turn, no PAOD                (the reference readings)
  plain    N at a time, no PAOD: they simply share the card
  windows  N at a time as PAOD guests: every timed trial in a window of its own; other GPU work is not held
  strict   the same with PAOD_SEGMENT=1: all other GPU work of a guest runs in automatic windows too
For each: wall time for the eight commands, commands per minute, and each command's reading against its reference
(median and worst over the eight), plus how many windows the guests reported as not clean.
Environment: PAOD_ENV (python, KernelBench), OPS (how many operators, default 8), ARB_ARGS (arbiter options),
PROBLEMS (the list of operators; default tools/kb_level1_ops.txt).
"""
import json
import os
import statistics
import subprocess
import sys
import time

card, run = sys.argv[1], sys.argv[2]
ns = [int(x) for x in sys.argv[3:]] or [1, 2, 4, 8]
here = os.path.dirname(os.path.abspath(os.path.join(__file__, "..")))
core = os.path.join(here)
B = os.environ.get("PAOD_ENV") or sys.exit("set PAOD_ENV, see core/tools/README.md")
py = os.path.join(B, "venv/bin/python")
kb = os.path.join(B, "ext/KernelBench")
nops = int(os.environ.get("OPS", "8"))
plist = os.environ.get("PROBLEMS") or os.path.join(core, "tools", "kb_level1_ops.txt")
ops = [l.split()[0] for l in open(plist) if l.strip() and not l.startswith("#")][:nops]
ops = [o if os.path.isabs(o) else os.path.join(kb, "KernelBench", "level1", os.path.basename(o) if o.endswith(".py") else o + ".py") for o in ops]
os.makedirs(run, exist_ok=True)
uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", card], stdout=subprocess.PIPE).stdout.decode().strip()
gate = os.environ.get("PAOD_DIR", "/dev/shm/paod-par-test")
os.makedirs(gate, exist_ok=True)
base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=card, PAOD_DIR=gate)
# PREP_CPUS: the cores every command runs on ("2-17,54-69"); CLEAN_CPU: the core a guest's timing thread moves to while
# it holds a window (what the node daemon does with its reserved core). Without them eight commands also compete for CPUs.
pre = ["taskset", "-c", os.environ["PREP_CPUS"]] if os.environ.get("PREP_CPUS") else []
guest = dict(base, PAOD_GPU=uuid, PAOD_HOME=core, LD_PRELOAD=os.path.join(core, "build/libpaod_guest.so"),
             PYTHONPATH=os.path.join(core, "sitecustom"), PAOD_AUTOPATCH="1")
if os.environ.get("CLEAN_CPU"):
    guest["PAOD_CLEAN_CPU"] = os.environ["CLEAN_CPU"]


def batch(mode, n):
    env = base if mode in ("alone", "plain") else dict(guest, **({"PAOD_SEGMENT": "1"} if mode == "strict" else {}))
    out = {}
    t0 = time.monotonic()
    for i in range(0, len(ops), n):
        ps = [(o, subprocess.Popen(pre + [py, os.path.join(core, "tools/t_kb.py"), o, os.path.join(kb, "src")], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)) for o in ops[i:i + n]]
        for o, p in ps:
            txt = p.communicate(timeout=600)[0].decode(errors="replace").strip().splitlines()
            try:
                out[o] = json.loads(txt[-1])
            except (ValueError, IndexError):
                out[o] = None
    return out, time.monotonic() - t0


ref, t_ref = batch("alone", 1)
print(f"alone: {len(ops)} commands one after the other in {t_ref:.1f} s ({60 * len(ops) / t_ref:.1f} per minute)", flush=True)
json.dump({os.path.basename(k): v for k, v in ref.items()}, open(os.path.join(run, "ref.json"), "w"), indent=1)
arb = subprocess.Popen([os.path.join(core, "build/paod-arbiter"), "--gpu", uuid, "--log", run] + os.environ.get("ARB_ARGS", "").split(),
                       stdout=open(os.path.join(run, "arbiter.log"), "w"), stderr=subprocess.STDOUT, env=base)
time.sleep(0.5)
print("mode     at once | wall s | per minute | reading / reference: median, worst | failed | windows not clean / all")
try:
    for mode in ("plain", "windows", "strict"):
        for n in ns:
            res, wall = batch(mode, n)
            ratios, bad, dirty, wins = [], 0, 0, 0
            for o in ops:
                r = res.get(o)
                if not r or not ref.get(o):
                    bad += 1
                    continue
                ratios.append(r["median_ms"] / ref[o]["median_ms"])
                inf = r.get("paod") or {}
                wins += inf.get("windows", 0)
                dirty += inf.get("windows", 0) - inf.get("clean", 0)
            worst = max(ratios, key=lambda x: abs(x - 1)) if ratios else float("nan")
            print(f"{mode:8s} {n:7d} | {wall:6.1f} | {60 * len(ops) / wall:10.1f} | {statistics.median(ratios) if ratios else float('nan'):6.3f}, {worst:6.3f} | "
                  f"{bad:6d} | {dirty} / {wins}", flush=True)
            json.dump({os.path.basename(k): v for k, v in res.items()}, open(os.path.join(run, f"{mode}-{n}.json"), "w"), indent=1)
finally:
    arb.terminate()
    arb.wait()
