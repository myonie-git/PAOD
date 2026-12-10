#!/usr/bin/env python3
"""Every second, one line of what a lending adapter says in its state.json: time, lendable MiB, free and lent blocks,
phase, running and waiting requests. Ends when the control directory is gone.   t_state_watch.py CONTROL_DIR OUT"""
import json, os, sys, time
d, out = sys.argv[1], sys.argv[2]
t0 = time.time()
while os.path.isdir(d) or time.time() - t0 < 30:
    try:
        with open(os.path.join(d, "state.json")) as f:
            x = json.load(f)
        with open(out, "a") as f:
            f.write(f"{time.time():.2f} {(x.get('lendable_bytes') or 0) >> 20} {x.get('free_blocks')} {x.get('lent_blocks')} "
                    f"{x.get('phase')} {x.get('running')} {x.get('waiting')}\n")
    except (OSError, ValueError):
        pass
    time.sleep(1)
