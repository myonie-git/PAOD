#!/usr/bin/env python3
"""The guest library's side of training waits, on the mock (no GPU):  run_mock_paod.py OUT_DIR [STEPS]

The guests here are not the bubble library's own test guests: they use the ordinary window interface (core/paod.py,
libpaod_guest.so) with the environment the daemon gives a guest on a card of a --bubble group, and must get the
training's waits as their windows. Three runs of the data-parallel mock with one slow card (mock_pp.py, pattern dpa):

  waits     no arbiter. Every window is a wait of the training (Grant.source == SRC_WAIT), none is revoked, the time
            the library says it lent is the time the guests say they held, and the steps are not longer than in the
            control run (library loaded, no guest). When the training has ended, a request is answered at once with
            "nothing manages this card".
  fallback  an arbiter for four made-up cards; the training runs with the library but lends nothing. A guest finds no
            wait for PAOD_BUBBLE_FALLBACK_MS (300 here) and then gets its window from the arbiter (SRC_GATE).
  both      the arbiter and a lending training. The cards that wait give waits; the slow card has none and its guest
            gets a window from the arbiter every 300 ms; after the training has ended every window is the arbiter's.
  overrun   no arbiter, a lending training, PAOD_KILL_OVERRUN_US=1000000. The guest of slot 0 stays in its 5th wait
            for 3 s (G_OVERRUN_AFTER): it must end itself (SIGKILL) about 1 s after the training took the card back,
            and the training must run to its end.

Prints one line per run and per slot, "rc=0" when the run's checks hold; exit status 1 if any does not.
"""
import json, os, signal, statistics as st, subprocess, sys, time

M = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(os.path.dirname(M)); C = os.path.dirname(S)
if not (os.environ.get("PPB2_LIB") and os.environ.get("PPB2_MOCK_DIR")):
    subprocess.run(["make", "-s", "-C", C, "build/libppb2.so", "build/ppb2-mock/mock_gpu.so", "build/libpaod_guest.so",
                    "build/paod-arbiter"], check=True)
LIB = os.environ.setdefault("PPB2_LIB", os.path.join(C, "build", "libppb2.so"))
MK = os.environ.setdefault("PPB2_MOCK_DIR", os.path.join(C, "build", "ppb2-mock"))
GLIB = os.environ.get("PAOD_GUEST_LIB", os.path.join(C, "build", "libpaod_guest.so"))
ARB = os.path.join(C, "build", "paod-arbiter")
out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
os.makedirs(out, exist_ok=True)
F, B, W = 30, 60, 12
CARDS = [f"GPU-00000000-mock-mock-mock-00000000000{s}" for s in range(4)]
SRC_GATE, SRC_WAIT = 0, 1
bad = []


def train(name, shm, harvest):
    mshm = f"/mki_{os.getpid()}_{name}"
    env = dict(os.environ, LD_LIBRARY_PATH=MK, MOCK_SHM=mshm, MOCK_ASYNC="1", MOCK_PATTERN="dpa", MOCK_DPA="slowcard",
               LD_PRELOAD=LIB, PP_BUBBLE_SHM=shm, PP2_GATE="1", PP2_SLACK="1", PP2_SLACK_WAIT="1", PP2_TRACE_COLL="0",
               PP_BUBBLE_HARVEST="1" if harvest else "0", PP2_MIN_US="3000", PP2_DEBUG=os.path.join(out, "dbg_" + name))
    p = subprocess.Popen([sys.executable, os.path.join(M, "mock_pp.py"), "train", os.path.join(out, name), str(steps), str(F), str(B)],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p, mshm


def guests(name, shm, gate_dir, extra=None):
    ps = []
    for s in range(4):
        env = dict(os.environ, PAOD_GUEST_LIB=GLIB, PAOD_BUBBLE_LIB=LIB, PAOD_BUBBLE_SHM=shm, PAOD_BUBBLE_SLOT=str(s),
                   PAOD_GPU=CARDS[s], PAOD_DIR=gate_dir or os.path.join(out, "no-gate"), **(extra or {}))
        env.pop("PP_BUBBLE_SHM", None)
        ps.append(subprocess.Popen([sys.executable, os.path.join(M, "paod_guest.py"), os.path.join(out, f"{name}_g{s}.json")], env=env))
    return ps


def stop(ps):
    for p in ps: p.send_signal(signal.SIGTERM)
    for p in ps:
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired: p.kill()


def lib_stats(shm):
    r = subprocess.run([sys.executable, os.path.join(S, "ppb2_stats.py"), LIB], env=dict(os.environ, PP_BUBBLE_SHM=shm),
                       capture_output=True, text=True)
    return json.loads(r.stdout or "{}")


def steps_of(name):
    try:
        return json.load(open(os.path.join(out, name, "rank0.json")))["step_ms"]
    except Exception:
        return []


def clean(*names):
    for x in names:
        try: os.unlink("/dev/shm" + x)
        except OSError: pass


def check(name, cond, what):
    if not cond:
        bad.append(f"{name}: {what}")
    return cond


def run(name, harvest, arbiter, with_guests=True, tail_s=0.0, extra=None):
    shm = f"/ppb2i_{os.getpid()}_{name}"
    clean(shm)
    gate_dir, arb = None, None
    if arbiter:
        gate_dir = os.path.join(out, name + "_gate"); os.makedirs(gate_dir, exist_ok=True)
        cmd = [ARB, "--no-hw", "--log", os.path.join(out, name + "_arb")]
        os.makedirs(cmd[-1], exist_ok=True)
        for u in CARDS: cmd += ["--gpu", u]
        arb = subprocess.Popen(cmd, env=dict(os.environ, PAOD_DIR=gate_dir), stdout=open(os.path.join(out, name + "_arb.log"), "w"),
                               stderr=subprocess.STDOUT)
        time.sleep(0.3)
    gs = guests(name, shm, gate_dir, extra) if with_guests else []
    time.sleep(0.3)
    t0 = time.monotonic()
    p, mshm = train(name, shm, harvest)
    o = p.communicate(timeout=600)[0]
    t_train = time.monotonic() - t0 + 0.3            # guest clocks started 0.3 s before the training
    time.sleep(tail_s)
    stop(gs)
    if arb:
        arb.terminate(); arb.wait(timeout=10)
    stats = lib_stats(shm)
    clean(shm, mshm)
    g = []
    for s in range(4):
        try: g.append(json.load(open(os.path.join(out, f"{name}_g{s}.json"))))
        except Exception: g.append(None)
    return {"rc": p.returncode, "deadlock": "DEADLOCK" in o, "steps": steps_of(name), "stats": stats, "guests": g, "t_train": t_train}


def line(name, r, base=None):
    t = r["steps"]
    s = f"== {name:9s} rc={r['rc']}{' DEADLOCK' if r['deadlock'] else ''} steps={len(t)}"
    if len(t) > W:
        s += f" step mean {st.mean(t[W:]):7.2f} ms"
        if base and len(base) == len(t):
            d = [a - b for a, b in zip(t[W:], base[W:])]
            s += f" | vs ctl: {st.mean(d):+.2f} ms ({100 * st.mean(d) / st.mean(base[W:]):+.2f} %)"
    return s


ctl = run("ctl", harvest=False, arbiter=False, with_guests=False)
check("ctl", ctl["rc"] == 0 and not ctl["deadlock"] and len(ctl["steps"]) == steps, "the control run failed")
print(line("ctl", ctl))

# ---- waits: no arbiter
r = run("waits", harvest=True, arbiter=False, tail_s=0.5)
ok = check("waits", r["rc"] == 0 and not r["deadlock"] and len(r["steps"]) == steps, "the training failed")
cost = None
if len(r["steps"]) == len(ctl["steps"]) > W:
    cost = 100 * (st.mean(r["steps"][W:]) - st.mean(ctl["steps"][W:])) / st.mean(ctl["steps"][W:])
    ok &= check("waits", cost < 1.0, f"steps {cost:+.2f} % longer than the control")
rows, n_wait = [], 0
for s in range(4):
    g, v = r["guests"][s], r["stats"].get(f"slot_{s}", {})
    if not check("waits", g is not None, f"guest {s} wrote nothing"):
        ok = False; continue
    w = g["windows"]
    src = sorted({x[1] for x in w}); flags = sorted({x[2] for x in w})
    lent, held = v.get("lent_ms_coll", 0.0), g["bubble"]["held_ms"]
    n_wait += len(w)
    ok &= check("waits", src in ([], [SRC_WAIT]), f"slot {s}: a window did not come from a wait ({src})")
    ok &= check("waits", flags in ([], [0]), f"slot {s}: report flags {flags}")
    ok &= check("waits", g["bubble"]["revoked"] == 0 and v.get("revoked", 0) == 0, f"slot {s}: revoked windows")
    ok &= check("waits", abs(lent - held) <= 0.01 * max(lent, held, 1.0), f"slot {s}: library lent {lent} ms, guest held {held} ms")
    ok &= check("waits", g["bubble"]["windows"] == len(w) == g["stats"]["windows"] == g["stats"]["clean"], f"slot {s}: counters disagree")
    after = [x for x in w if x[0] > r["t_train"]]
    ok &= check("waits", not after and g["not_granted"].get("1", 0) > 0, f"slot {s}: after the training {len(after)} windows, "
                f"{g['not_granted'].get('1', 0)} answers 'unmanaged'")
    rows.append(f"    slot_{s}: holds {v.get('holds_gate')} windows {len(w)} trials {sum(x[3] for x in w)} lent {lent:.1f} ms "
                f"({lent / max(1, steps):.2f}/step) held {held:.1f} ms; waited-for-guest {v.get('v1', {}).get('host_wait_guest_ms', 0):.1f} ms; "
                f"unmanaged after the end {g['not_granted'].get('1', 0)}")
ok &= check("waits", n_wait > steps, f"only {n_wait} windows from waits in {steps} steps")
print(line("waits", r, ctl["steps"]) + f" | windows from waits {n_wait}" + ("" if ok else "  CHECK FAILED"))
print("\n".join(rows))

# ---- fallback: an arbiter, and a training that lends nothing
FB = {"PAOD_BUBBLE_FALLBACK_MS": "300"}
r = run("fallback", harvest=False, arbiter=True, extra=FB)
ok = check("fallback", r["rc"] == 0 and not r["deadlock"], "the training failed")
rows = []
for s in range(4):
    g = r["guests"][s]
    if not check("fallback", g is not None, f"guest {s} wrote nothing"):
        ok = False; continue
    # while the training ran and its ranks were registered (they are a moment after the start; until then a request
    # goes straight to the arbiter, as on a card without a job)
    w = [x for x in g["windows"] if 3.0 < x[0] < r["t_train"] - 1.0]
    gaps = [b[0] - a[0] for a, b in zip(w, w[1:])]
    ok &= check("fallback", w and all(x[1] == SRC_GATE for x in g["windows"]), f"slot {s}: windows {sorted({x[1] for x in g['windows']})}")
    ok &= check("fallback", g["bubble"]["fallbacks"] >= len(w) > 2, f"slot {s}: {len(w)} windows, {g['bubble']['fallbacks']} fallbacks")
    ok &= check("fallback", gaps and 0.28 < st.median(gaps) < 0.40, f"slot {s}: median gap {st.median(gaps) if gaps else None} s")
    ok &= check("fallback", all(x[2] == 0 for x in w), f"slot {s}: report flags")
    rows.append(f"    slot_{s}: gate windows {len(w)} median gap {st.median(gaps) * 1e3 if gaps else 0:.0f} ms fallbacks {g['bubble']['fallbacks']}")
print(line("fallback", r) + ("" if ok else "  CHECK FAILED"))
print("\n".join(rows))

# ---- both: an arbiter and a lending training
r = run("both", harvest=True, arbiter=True, tail_s=1.0, extra=FB)
ok = check("both", r["rc"] == 0 and not r["deadlock"] and len(r["steps"]) == steps, "the training failed")
rows, n_wait, n_gate_run, n_gate_after = [], 0, 0, 0
for s in range(4):
    g, v = r["guests"][s], r["stats"].get(f"slot_{s}", {})
    if not check("both", g is not None, f"guest {s} wrote nothing"):
        ok = False; continue
    w = g["windows"]
    run_w = [x for x in w if x[0] < r["t_train"] - 0.5]; after = [x for x in w if x[0] > r["t_train"] + 0.1]
    nw = sum(1 for x in run_w if x[1] == SRC_WAIT); ng = sum(1 for x in run_w if x[1] == SRC_GATE)
    n_wait += nw; n_gate_run += ng; n_gate_after += sum(1 for x in after if x[1] == SRC_GATE)
    ok &= check("both", all(x[2] == 0 for x in w), f"slot {s}: report flags {sorted({x[2] for x in w})}")
    ok &= check("both", after and all(x[1] == SRC_GATE for x in after), f"slot {s}: after the training {sorted({x[1] for x in after})}")
    ok &= check("both", g["bubble"]["revoked"] == 0, f"slot {s}: revoked")
    rows.append(f"    slot_{s}: while training: from waits {nw}, from the gate {ng}; afterwards from the gate {len(after)}; "
                f"lent {v.get('lent_ms_coll', 0):.1f} ms; fallbacks {g['bubble']['fallbacks']}")
ok &= check("both", n_wait > steps, f"only {n_wait} windows from waits")
ok &= check("both", n_gate_after > 20, f"only {n_gate_after} gate windows after the training")
print(line("both", r, ctl["steps"]) + f" | from waits {n_wait}, from the gate while training {n_gate_run}, after it {n_gate_after}"
      + ("" if ok else "  CHECK FAILED"))
print("\n".join(rows))

# ---- overrun: a guest that stays in a wait after the training took the card back
name = "overrun"
shm = f"/ppb2i_{os.getpid()}_{name}"
clean(shm)
ps = []
for s in range(4):
    env = dict(os.environ, PAOD_GUEST_LIB=GLIB, PAOD_BUBBLE_LIB=LIB, PAOD_BUBBLE_SHM=shm, PAOD_BUBBLE_SLOT=str(s),
               PAOD_GPU=CARDS[s], PAOD_DIR=os.path.join(out, "no-gate"), PAOD_KILL_OVERRUN_US="1000000",
               G_OVERRUN_AFTER="5" if s == 0 else "0")
    env.pop("PP_BUBBLE_SHM", None)
    ps.append(subprocess.Popen([sys.executable, os.path.join(M, "paod_guest.py"), os.path.join(out, f"{name}_g{s}.json")],
                               env=env, stderr=open(os.path.join(out, f"{name}_g{s}.err"), "w")))
time.sleep(0.3)
p, mshm = train(name, shm, True)
t_dead = None
while p.poll() is None:
    if t_dead is None and ps[0].poll() is not None:
        t_dead = time.monotonic()
    time.sleep(0.005)
o = p.communicate()[0]
if t_dead is None and ps[0].poll() is not None:
    t_dead = time.monotonic()
stop(ps[1:])
rc0 = ps[0].wait(timeout=10)
clean(shm, mshm)
err = open(os.path.join(out, f"{name}_g0.err")).read()
t_over = next((float(x.split()[1]) for x in err.splitlines() if x.startswith("overrun ")), None)
delay = (t_dead - t_over) if (t_dead and t_over) else None
ok = check(name, p.returncode == 0 and "DEADLOCK" not in o and len(steps_of(name)) == steps, "the training failed")
ok &= check(name, t_over is not None, "the guest never stayed in a wait")
ok &= check(name, rc0 == -9 and "overrun survived" not in err, f"the guest was not killed (exit {rc0})")
ok &= check(name, delay is not None and 0.95 < delay < 1.6, f"killed {delay} s after it began to stay")
ok &= check(name, "ending this process" in err, "no line from the watchdog")
print(f"== {name:9s} rc={p.returncode} steps={len(steps_of(name))} | slot 0 guest exit {rc0}, killed "
      f"{delay if delay is None else round(delay, 3)} s after it began to stay" + ("" if ok else "  CHECK FAILED"))

for b in bad:
    print("FAILED " + b)
sys.exit(1 if bad else 0)
