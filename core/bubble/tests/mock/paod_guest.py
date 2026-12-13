#!/usr/bin/env python3
"""A guest that uses the ordinary window interface (core/paod.py), for the mock runs:  paod_guest.py OUT.json

It asks for windows the way a measurement program does (Window.begin, trials while remaining_ms allows, Window.end) and
writes down where each window came from: a wait of the training job (Grant.source == SRC_WAIT) or the arbiter's gate.
A trial is 1 ms of sleep. Ends on SIGTERM.
G_OVERRUN_AFTER=N: in its N-th window that is a wait of the training, the guest stays G_OVERRUN_S seconds (3) without
giving the window back, as a kernel that does not end would; it prints "overrun <monotonic time>" first.
"""
import json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
import paod  # noqa: E402

out = sys.argv[1]
want_ms = float(os.environ.get("G_WANT_MS", "20")); min_ms = float(os.environ.get("G_MIN_MS", "3.2"))
need_ms = float(os.environ.get("G_NEED_MS", "1.35")); trial_s = float(os.environ.get("G_TRIAL_MS", "1")) / 1e3
over_after = int(os.environ.get("G_OVERRUN_AFTER", "0")); over_s = float(os.environ.get("G_OVERRUN_S", "3"))
n_wait = 0
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
wins, rcs = [], {}
t_start = time.monotonic()
while not stop:
    w = paod.Window(want_ms, min_ms, timeout_s=1.0)
    rc = w.begin()
    if rc != 0:
        rcs[str(rc)] = rcs.get(str(rc), 0) + 1
        if rc == paod.UNMANAGED:
            time.sleep(0.005)
        continue
    if w.grant.source == paod.SRC_WAIT:
        n_wait += 1
        if over_after and n_wait == over_after:
            print(f"overrun {time.monotonic():.4f}", file=sys.stderr, flush=True)
            time.sleep(over_s)
            print("overrun survived", file=sys.stderr, flush=True)
    k = 0
    while w.remaining_ms() > need_ms:
        time.sleep(trial_s); k += 1
    w.end()
    wins.append([round(time.monotonic() - t_start, 4), int(w.grant.source), int(w.report.flags), k,
                 round(w.report.used_ns / 1e6, 3), round(w.grant.length_ns / 1e6, 3)])
json.dump({"windows": wins, "not_granted": rcs, "stats": paod.stats(), "bubble": paod.bubble_info()}, open(out, "w"))
