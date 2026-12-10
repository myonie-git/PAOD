#!/usr/bin/env python3
"""Data-parallel scenarios on the asynchronous mock (no GPU):  run_mock_dpa.py OUT_DIR [STEPS] [SCENARIOS] [MODES]

Scenarios: slowcard, slowfwd, var, slowmode (see mock_pp.py, pattern dpa).  Modes: ctl (library measuring, no guests' holds),
gate (hold at the first collective until the last rank arrives), slack (PP2_SLACK=1).  Every mode sees the same
per-rank sequences, so the step times compare step by step.  Prints step mean/median and, per slot, holds and lent time.
"""
import json, os, statistics as st, subprocess, sys, time
M = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(os.path.dirname(M)); C = os.path.dirname(S)
# The library and the mock driver come from core/build and are built here if needed; PPB2_LIB and PPB2_MOCK_DIR
# together name another build.
if not (os.environ.get("PPB2_LIB") and os.environ.get("PPB2_MOCK_DIR")):
    subprocess.run(["make", "-s", "-C", C, "build/libppb2.so", "build/ppb2-mock/mock_gpu.so"], check=True)
LIB = os.environ.setdefault("PPB2_LIB", os.path.join(C, "build", "libppb2.so"))
MK = os.environ.setdefault("PPB2_MOCK_DIR", os.path.join(C, "build", "ppb2-mock"))
out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
scens = sys.argv[3].split(",") if len(sys.argv) > 3 else ["slowcard", "slowfwd", "var", "slowmode"]
modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ctl", "gate", "slack"]
os.makedirs(out, exist_ok=True)
F, B = 30, 60
res = {}
for scen in scens:
    for mode in modes:
        name = f"{scen}_{mode}"
        shm, mshm = f"/ppb2a_{os.getpid()}_{name}", f"/mka_{os.getpid()}_{name}"
        for x in (shm, mshm):
            try: os.unlink("/dev/shm" + x)
            except OSError: pass
        env = dict(os.environ, LD_LIBRARY_PATH=MK, MOCK_SHM=mshm, MOCK_ASYNC="1", MOCK_PATTERN="dpa", MOCK_DPA=scen,
                   LD_PRELOAD=LIB, PP_BUBBLE_SHM=shm, PP2_GATE="1", PP2_SLACK="0" if mode == "gate" else "1",
                   PP_BUBBLE_HARVEST="0" if mode == "ctl" else "1", PP2_DEBUG=os.path.join(out, "dbg_" + name),
                   PP2_TRACE=os.path.join(out, "tr_" + name), PP2_MIN_US=os.environ.get("PP2_MIN_US", "3000"))
        genv = dict(os.environ, PP_BUBBLE_SHM=shm)
        gs = [subprocess.Popen([sys.executable, os.path.join(M, "mock_pp.py"), "guest", str(s), "600", os.path.join(out, f"{name}_g{s}.json")], env=genv)
              for s in range(4)]
        time.sleep(0.3)
        r = subprocess.run([sys.executable, os.path.join(M, "mock_pp.py"), "train", os.path.join(out, name), str(steps), str(F), str(B)],
                           env=env, capture_output=True, text=True, timeout=600)
        for g in gs: g.terminate()
        for g in gs: g.wait()
        stats = json.loads(subprocess.run([sys.executable, os.path.join(S, "ppb2_stats.py"), LIB],
                                          env=dict(os.environ, PP_BUBBLE_SHM=shm), capture_output=True, text=True).stdout or "{}")
        json.dump(stats, open(os.path.join(out, name + "_stats.json"), "w"))
        for x in (shm, mshm):
            try: os.unlink("/dev/shm" + x)
            except OSError: pass
        try:
            t = json.load(open(os.path.join(out, name, "rank0.json")))["step_ms"]
        except Exception:
            t = []
        res[name] = t
        dl = " DEADLOCK" if "DEADLOCK" in (r.stderr + r.stdout) else ""
        w = 12
        line = f"== {name:16s} rc={r.returncode}{dl} steps={len(t)} step mean {st.mean(t[w:]):7.2f} median {st.median(t[w:]):7.2f} ms" if len(t) > w else f"== {name} rc={r.returncode}{dl} NO DATA {r.stderr[-300:]}"
        base = res.get(f"{scen}_ctl")
        if base and mode != "ctl" and len(t) == len(base) and len(t) > w:
            d = [a - b for a, b in zip(t[w:], base[w:])]
            line += f" | vs ctl per step: mean {st.mean(d):+6.2f} median {st.median(d):+6.2f} ms ({100 * st.mean(d) / st.mean(base[w:]):+.2f} %)"
        print(line)
        for s, v in sorted(stats.items()):
            if not s.startswith("slot_"): continue
            n = max(1, len(t) - w)
            print(f"    {s}: holds {v.get('holds_gate')} lent {v.get('lent_ms_coll', 0):7.1f} ms ({v.get('lent_ms_coll', 0) / max(1, len(t)):5.2f}/step) waited-for-guest {v['v1']['host_wait_guest_ms']:.1f} ms"
                  f" late {v.get('late_after_sync')} to {v.get('timeouts_gate')} | sl: steps {v.get('sl_steps')} samples {v.get('sl_samples')} skip class/last {v.get('sl_skip_class')}/{v.get('sl_skip_last')}"
                  f" nohold {v.get('sl_nohold')} probes {v.get('sl_probes')} ({v.get('sl_probe_ms', v.get('sl_probe_ns', 0)):.1f}) holds {v.get('sl_holds')} over {v.get('sl_over_n')}/{v.get('sl_over_ms', v.get('sl_over_ns', 0)):.1f} left {v.get('sl_left_ms', v.get('sl_left_ns', 0)):.0f} adj {v.get('sl_adj_ms', v.get('sl_adj_ns', 0)):.2f} dp {v.get('dp_locks')}/{v.get('dp_breaks')}")
