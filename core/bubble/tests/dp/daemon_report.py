#!/usr/bin/env python3
"""What a run of run_dp_daemon.sh shows:  daemon_report.py RUN_DIR [REF_DIR] [--json]

  steps     rank 0's step time (start to end, steps_rank0.csv). With guests switched on and off by the trainer: the mean
            of the on phases against the off phases of the same run (the first SKIP steps of every phase left out), and
            the standard error from the phase means.
  windows   per card, where the burst test's windows came from: waits of the training job (source 1) or the arbiter's
            gate (source 0), how many reports were not clean, time held, readings.
  readings  with REF_DIR (a `ref` run: the same tests alone on the idle cards): per card and operation, the median in
            windows against the reference median, and the share of readings within 2 % of it.
  library   what the job's library counted per card (the daemon's status: holds, time lent, time it waited for guests).
"""
import csv, json, os, statistics as st, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
run = args[0]; ref = args[1] if len(args) > 1 else None
SKIP = int(os.environ.get("SKIP", "3"))
out = {}


def load(d, i):
    try:
        return json.load(open(os.path.join(d, f"g{i}.json")))
    except (OSError, ValueError):
        return None


p = os.path.join(run, "steps_rank0.csv")
if os.path.exists(p):
    rows = list(csv.DictReader(open(p)))
    dur = [(float(r["t_end"]) - float(r["t_start"])) / 1e6 for r in rows]     # the trainer writes nanoseconds
    duty = [int(r["duty"]) for r in rows]
    s = {"steps": len(rows), "median_ms": round(st.median(dur), 3), "mean_ms": round(st.mean(dur), 3)}
    ph, cur = [], None                                  # phases: [duty, [durations]]
    for d, x in zip(duty, dur):
        if cur is None or cur[0] != d:
            cur = [d, []]; ph.append(cur)
        cur[1].append(x)
    on = [st.mean(q[1][SKIP:]) for q in ph if q[0] == 1 and len(q[1]) > SKIP + 5]
    off = [st.mean(q[1][SKIP:]) for q in ph[1:] if q[0] == 0 and len(q[1]) > SKIP + 5]     # ph[0]: the warm-up
    if on and off:
        m_on, m_off = st.mean(on), st.mean(off)
        se = ((st.pstdev(on) ** 2 / len(on) + st.pstdev(off) ** 2 / len(off)) ** 0.5) if len(on) > 1 and len(off) > 1 else 0.0
        s.update(phases_on=len(on), phases_off=len(off), on_ms=round(m_on, 3), off_ms=round(m_off, 3),
                 cost_pct=round(100 * (m_on - m_off) / m_off, 2), se_pct=round(100 * se / m_off, 2),
                 steps_on=sum(len(q[1]) for q in ph if q[0] == 1))
    out["steps"] = s

cards = {}
for i in range(8):
    g = load(run, i)
    if g is None:
        continue
    w = g["windows"]
    c = {"windows_wait": sum(1 for x in w if x[2] == 1), "windows_gate": sum(1 for x in w if x[2] == 0),
         "not_clean": sum(1 for x in w if x[3] & 0x43F), "flags": sorted({x[3] for x in w}),
         "trials": sum(x[4] for x in w), "held_ms_wait": round(sum(x[7] for x in w if x[2] == 1), 1),
         "held_ms_gate": round(sum(x[7] for x in w if x[2] == 0), 1),
         "median_len_ms_wait": round(st.median([x[5] for x in w if x[2] == 1]), 2) if any(x[2] == 1 for x in w) else None,
         "bubble": g.get("bubble"), "errs": g.get("errs"), "hint_ms": {k: round(v, 3) for k, v in g.get("hint_ms", {}).items()}}
    c["ops"] = {}
    r = load(ref, i) if ref else None
    for name, vals in g["ops"].items():
        v = [x[1] for x in vals]
        o = {"n": len(v), "median_ms": round(st.median(v), 4) if v else None}
        if r and r["ops"].get(name) and v:
            m = st.median([x[1] for x in r["ops"][name]])
            o.update(ref_ms=round(m, 4), ratio=round(st.median(v) / m, 4),
                     within2=round(100 * sum(1 for x in v if abs(x / m - 1) <= 0.02) / len(v), 1))
        c["ops"][name] = o
    cards[i] = c
if cards:
    out["cards"] = cards
p = os.path.join(run, "status.json")
if os.path.exists(p):
    try:
        b = json.load(open(p)).get("bubble")
        if b:
            out["library"] = b[0]
    except ValueError:
        pass

if "--json" in sys.argv:
    print(json.dumps(out, indent=1)); sys.exit(0)
s = out.get("steps")
if s:
    print(f"steps {s['steps']}: median {s['median_ms']} ms, mean {s['mean_ms']} ms" + (
        f"; guests on {s['on_ms']} ms / off {s['off_ms']} ms = {s['cost_pct']:+.2f} % (se {s['se_pct']:.2f}), "
        f"{s['phases_on']} on phases, {s['steps_on']} on steps" if "cost_pct" in s else ""))
n_on = (s or {}).get("steps_on") or 0
for i, c in cards.items():
    per = f", {c['held_ms_wait'] / n_on:.2f} ms per on-step" if n_on else ""
    print(f"card {i}: windows from waits {c['windows_wait']} (held {c['held_ms_wait']} ms{per}, median first lease "
          f"{c['median_len_ms_wait']} ms), from the gate {c['windows_gate']} (held {c['held_ms_gate']} ms); not clean "
          f"{c['not_clean']} flags {c['flags']}; trials {c['trials']}; fallbacks {(c['bubble'] or {}).get('fallbacks')}; "
          f"revoked {(c['bubble'] or {}).get('revoked')}; host activity {(c['bubble'] or {}).get('host_activity')}; errs {c['errs']}")
    for name, o in c["ops"].items():
        print(f"    {name:12s} n={o['n']:5d} median {o['median_ms']} ms" + (
            f" | reference {o['ref_ms']} ms, ratio {o['ratio']}, within 2 %: {o['within2']} %" if "ratio" in o else ""))
lib = out.get("library")
if lib:
    print(f"library ({lib['rule']} rule, cards {lib['cards']}, fallback {lib['fallback_ms']:g} ms):")
    for k, v in lib["by_card"].items():
        print(f"    card {k}: holds {v['holds']}, held {v['held_ms']} ms, lent {v['lent_ms']} ms, waited for guests "
              f"{v['waited_for_guest_ms']} ms, revoked {v['revoked']}, timeouts {v['timeouts']}, stopped holding {v['stopped_holding']}")
