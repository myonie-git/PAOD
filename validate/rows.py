#!/usr/bin/env python3
"""Load rows against a running engine, straight or through a fresh forwarder per row.

  rows.py --engine 127.0.0.1:8261 --fwd-listen 127.0.0.1:8262 --data DIR --out DIR \
      --rows direct:2.0,fwd:2.0,direct:3.6,fwd:3.6 --duration 120 --seed 1

Per row: out/<i>-<mode>-<rate>/ with loadgen records (lg.jsonl + .summary.json), forwarder logs
(requests.jsonl, series-*.jsonl), cpu.json (forwarder and loadgen CPU, 1 s samples) and shm.json
(snapshots of the slack block taken during the row).
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def engine_idle(base):
    with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
        run = wait = 0.0
        for line in r.read().decode().splitlines():
            if line.startswith("vllm:num_requests_running"):
                run += float(line.split()[-1])
            elif line.startswith("vllm:num_requests_waiting"):
                wait += float(line.split()[-1])
    return run == 0 and wait == 0


def wait_port(hostport, timeout=20):
    h, p = hostport.rsplit(":", 1)
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            socket.create_connection((h, int(p)), timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(hostport)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="127.0.0.1:8261")
    ap.add_argument("--fwd-listen", default="127.0.0.1:8262")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", required=True, help="mode:rate,...  mode = direct | fwd | fwdnotrack")
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--warmup", type=float, default=15)
    ap.add_argument("--tail", type=float, default=5)
    ap.add_argument("--drain", type=float, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shm", default="/dev/shm/paod-slack.8261")
    ap.add_argument("--fwd-args", default="--tier interactive --extra-tier server")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = "http://" + a.engine
    for i, spec in enumerate(a.rows.split(",")):
        mode, rate = spec.split(":")
        d = os.path.join(a.out, f"{i}-{mode}-{rate}")
        os.makedirs(d, exist_ok=True)
        t_wait = time.time()
        while not engine_idle(base):
            if time.time() - t_wait > 300:
                raise RuntimeError("engine not idle")
            time.sleep(1)
        time.sleep(3)
        fw = None
        url = base
        if mode.startswith("fwd"):
            cmd = [PY, os.path.join(ROOT, "forwarder.py"), "--listen", a.fwd_listen, "--upstream", a.engine,
                   "--shm", a.shm, "--log-dir", d] + a.fwd_args.split()
            if mode == "fwdnotrack":
                cmd.append("--no-track")
            fw = subprocess.Popen(cmd, stdout=open(os.path.join(d, "fw.log"), "w"), stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
            wait_port(a.fwd_listen)
            url = "http://" + a.fwd_listen
        lg = subprocess.Popen([PY, os.path.join(ROOT, "core", "tools", "loadgen.py"), "run", "--url", url, "--data", a.data,
                               "--rate", rate, "--duration", str(a.duration), "--warmup", str(a.warmup), "--tail",
                               str(a.tail), "--drain-timeout", str(a.drain), "--seed", str(a.seed),
                               "--out", os.path.join(d, "lg.jsonl")],
                              stdout=open(os.path.join(d, "lg.log"), "w"), stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, start_new_session=True)
        stress = None
        if fw and os.path.exists(os.path.join(HERE, "shmstress")):
            stress = subprocess.Popen([os.path.join(HERE, "shmstress"), a.shm, str(a.duration)],
                                      stdout=open(os.path.join(d, "shmstress.json"), "w"),
                                      stderr=open(os.path.join(d, "shmstress.err"), "w"), stdin=subprocess.DEVNULL)
        procs = {"loadgen": psutil.Process(lg.pid)}
        if fw:
            procs["forwarder"] = psutil.Process(fw.pid)
        c0 = {k: p.cpu_times() for k, p in procs.items()}
        t0 = time.time()
        samples, snaps = [], []
        last = dict(c0)
        last_t = t0
        while lg.poll() is None:
            time.sleep(1.0)
            now = time.time()
            row = {"t": round(now - t0, 2)}
            for k, p in procs.items():
                try:
                    ct = p.cpu_times()
                except psutil.Error:
                    continue
                row[k] = round(100 * ((ct.user + ct.system) - (last[k].user + last[k].system)) / (now - last_t), 1)
                last[k] = ct
            last_t = now
            samples.append(row)
            if fw and int(now - t0) % 20 == 0:
                r = subprocess.run([PY, os.path.join(ROOT, "shmread.py"), a.shm, "--json"], capture_output=True, text=True)
                if r.returncode == 0:
                    snaps.append(json.loads(r.stdout))
        t1 = time.time()
        cpu = {"wall_s": round(t1 - t0, 2)}
        for k, p in procs.items():
            ct = last[k]
            cpu[k + "_cpu_s"] = round((ct.user + ct.system) - (c0[k].user + c0[k].system), 3)
            cpu[k + "_avg_pct"] = round(100 * cpu[k + "_cpu_s"] / (t1 - t0), 2)
            vals = [s[k] for s in samples if k in s]
            cpu[k + "_max_pct"] = max(vals) if vals else None
        if stress:
            stress.wait()
        if fw:
            fw.send_signal(signal.SIGTERM)
            try:
                fw.wait(20)
            except subprocess.TimeoutExpired:
                fw.kill()
                fw.wait()
        json.dump({"summary": cpu, "samples": samples}, open(os.path.join(d, "cpu.json"), "w"))
        json.dump(snaps, open(os.path.join(d, "shm.json"), "w"))
        s = json.load(open(os.path.join(d, "lg.jsonl.summary.json")))["summary"]
        print(json.dumps({"row": spec, "dir": d, **{k: s[k] for k in ("n_window", "n_completed", "n_failed", "n_timeout",
              "tok_per_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99")}, **cpu}), flush=True)


if __name__ == "__main__":
    main()
