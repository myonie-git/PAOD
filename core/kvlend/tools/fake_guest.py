#!/usr/bin/env python3
"""A test command that uses no GPU: prints its attempt number, works for SECONDS, writes DONE_FILE at the end.
  fake_guest.py SECONDS DONE_FILE"""
import os, sys, time
sec, done = float(sys.argv[1]), sys.argv[2]
att = os.environ.get("PAOD_ATTEMPT")
print(f"fake guest pid {os.getpid()} attempt {att} start", flush=True)
t0 = time.time()
while time.time() - t0 < sec:
    time.sleep(0.25)
with open(done, "a") as f:
    f.write(f"attempt {att} done after {time.time() - t0:.2f} s\n")
print(f"fake guest attempt {att} done", flush=True)
