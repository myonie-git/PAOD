#!/usr/bin/env python3
"""Training-side lending end to end (standard library only; run by t_trainlend_e2e.sh inside the emulated node).
  t_trainlend_e2e.py RUN_DIR CARD OUT GUEST_MIB GUEST_S GUEST_TIMEOUT_S N_GUESTS [--no-guest]
The daemon (--train-lend CARD) runs. The training (train_job.py, its own command, nothing added) starts; once it has
paused once (the daemon then knows its usual pause), N_GUESTS burst tests are submitted one after another through
paod-run --mem GUEST_MIB --may-borrow --timeout GUEST_TIMEOUT_S. Records the training's step times (the first step
after each pause against the steps before it), what each test got and how it ended."""
import json, os, statistics, subprocess, sys, threading, time

run, card, out, gmib, gsec, gto, ng = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
no_guest = "--no-guest" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable
TPY = os.environ.get("TRAIN_PY", PY)
tlog = out + ".train.jsonl"
env = dict(os.environ, CUDA_VISIBLE_DEVICES=card)
cyc, steps, pauses = os.environ.get("TRAIN_CYCLES", "7"), os.environ.get("TRAIN_STEPS", "30"), os.environ.get("TRAIN_PAUSES", "20,20,6")
t0 = time.time()
train = subprocess.Popen([TPY, os.path.join(HERE, "train_job.py"), tlog, cyc, steps, pauses] + os.environ.get("TRAIN_ARGS", "").split(),
                         env=env, stdout=open(out + ".train.out", "w"), stderr=subprocess.STDOUT)


def events():
    try:
        return [json.loads(l) for l in open(tlog)]
    except (OSError, ValueError):
        return []


guests = []


def guest_loop():
    while not any(e["ev"] == "resume" for e in events()):      # the daemon learns the job's pause from the first one
        if train.poll() is not None:
            return
        time.sleep(0.5)
    for k in range(ng):
        if train.poll() is not None:
            break
        g = {"k": k, "submit": round(time.time() - t0, 2)}
        p = subprocess.run([PY, os.path.join(CORE, "paod-run"), "--gpu", card, "--mem", str(gmib), "--may-borrow",
                            "--timeout", str(gto), "--max-restarts", "0", "--", PY, os.path.join(HERE, "mem_guest.py"),
                            str(gmib), str(gsec), out + ".done"], env=dict(os.environ, PAOD_SOCK=os.path.join(run, "sock")),
                           capture_output=True, text=True)
        g.update(end=round(time.time() - t0, 2), rc=p.returncode, msgs=[l for l in (p.stdout + p.stderr).splitlines() if "paod-run" in l][-4:])
        guests.append(g)


th = threading.Thread(target=guest_loop)
if not no_guest:
    th.start()
train.wait()
if not no_guest:
    th.join(timeout=60)
ev = events()
st = [e for e in ev if e["ev"] == "step"]
res = {"training_exit": train.returncode, "wall_s": round(time.time() - t0, 1), "max_reserved_mib": next((e["max_reserved_mib"] for e in ev if e["ev"] == "done"), None)}
cycles = sorted({e["cycle"] for e in st})
rows = []
for c in cycles:
    s = [e["ms"] for e in st if e["cycle"] == c]
    rows.append({"cycle": c, "first_ms": s[0], "median_rest_ms": round(statistics.median(s[1:]), 1) if len(s) > 1 else None,
                 "reserved_first_mib": [e for e in st if e["cycle"] == c][0]["reserved_mib"]})
res["cycles"] = rows
res["pauses"] = [{k: e[k] for k in ("cycle", "len_s", "reserved_mib")} for e in ev if e["ev"] == "pause"]
res["guests"] = guests
res["losses"] = [e["loss"] for e in st][-3:]
json.dump(res, open(out, "w"), indent=1)
print("training:", {k: res[k] for k in ("training_exit", "wall_s", "max_reserved_mib")})
for r in rows:
    print("  cycle", r)
for g in guests:
    print("  guest", g)
try:
    for l in open(os.path.join(run, "jobs.jsonl")):
        x = json.loads(l)
        if "reclaim" in x or x.get("state") in ("done", "refused"):
            print("  job:", {k: x.get(k) for k in ("id", "exit", "why", "lent_mib", "reclaim", "t_start", "t_end") if k in x})
except OSError:
    pass
