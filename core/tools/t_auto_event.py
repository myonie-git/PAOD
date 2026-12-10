#!/usr/bin/env python3
"""t_auto_event.py [GPU_INDEX]: verify automatic windowing from CUDA events (PAOD_AUTO=1, no change to the test's code)
against standalone reference and contended GPU load across micro, medium, and ~35 ms long ops,
checking both KernelBench (per-trial sync + L2 flush) and Triton do_bench (batched event pairs).
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.dirname(HERE)
ROOT = os.path.dirname(CORE)

# The rules these tests exercise are off in the arbiter's built-in defaults;
# this is what `paodd.py --policy experimental` passes to the arbiter.
EXPERIMENTAL_ARBITER_FLAGS = ["--slack-fraction", "1.0", "--credit-borrow", "--step-duty", "--max-window-us", "60000"]
# a 60 ms window cap, for arbiters run without a slack file
WINDOW_CAP_60MS = ["--max-window-us", "60000"]
sys.path.insert(0, ROOT)
sys.path.insert(0, CORE)

import slackshm  # noqa: E402

WORKER_SCRIPT = r"""
import json, os, sys, time
import torch

kind = sys.argv[1]
style = sys.argv[2]   # "kb" (per-trial L2 flush + sync) or "triton" (queued event array, end sync)
trials = int(sys.argv[3])

torch.cuda.init()
device = "cuda"
dummy = torch.empty((64, 1024, 1024), dtype=torch.int8, device=device)  # 64 MiB L2 flush (~0.18 ms)

if kind == "gelu_micro":
    x = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    fn = lambda: torch.nn.functional.gelu(x)
    ref = torch.nn.functional.gelu(x.float()).half()
elif kind == "matmul_med":
    a = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    b = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    fn = lambda: torch.matmul(a, b)
    ref = torch.matmul(a, b)
elif kind == "long_35ms":
    # ~36 ms single ConvTranspose1d kernel on RTX 3090 (KernelBench Level-1 Problem #80 shape)
    x = torch.randn(8, 256, 16384, dtype=torch.float32, device=device)
    conv = torch.nn.ConvTranspose1d(256, 256, kernel_size=64, stride=2, padding=31).to(device).eval()
    fn = lambda: conv(x)
    with torch.no_grad():
        ref = conv(x)
else:
    raise ValueError(kind)

# 1. Correctness + warmup (unmodified user code: must ALSO stay inside windows under PAOD_AUTO=1)
with torch.no_grad():
    out = fn()
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
    for _ in range(4):
        fn()
torch.cuda.synchronize()

# 2. Unmodified CUevent timing loop (NO paod import, NO sitecustomize)
times = []
with torch.no_grad():
    if style == "kb":
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for _ in range(trials):
            dummy.fill_(42)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    elif style == "triton":
        ss = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        for i in range(trials):
            dummy.zero_()
            ss[i].record()
            fn()
            ee[i].record()
        torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(ss, ee)]

times_s = sorted(times)
res = {
    "p50_ms": times_s[len(times_s) // 2],
    "p90_ms": times_s[int(len(times_s) * 0.90)],
    "p10_ms": times_s[int(len(times_s) * 0.10)],
    "max_ms": times_s[-1],
}
if os.environ.get("LD_PRELOAD"):
    sys.path.insert(0, os.environ["PAOD_HOME"])
    import paod
    res["stats"] = paod.stats()
    res["seg"] = paod.segment_info()
    res["auto"] = paod.auto_info()
print(json.dumps(res))
"""

HOST_LOOP = r"""
import time, torch
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
c = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
while True:
    with torch.cuda.stream(s1):
        for _ in range(6):
            x = torch.matmul(a, b)
    with torch.cuda.stream(s2):
        for _ in range(6):
            y = torch.matmul(b, c)
    torch.cuda.synchronize()
"""


def get_clean_cpu(card):
    out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader", "-i", str(card)],
                         capture_output=True, text=True, check=True).stdout.strip()
    uuid, bus = [x.strip() for x in out.split(",")]
    dom = bus[-12:].lower()
    try:
        node = int(open(f"/sys/bus/pci/devices/{dom}/numa_node").read())
    except OSError:
        node = 0
    if node < 0:
        node = 0
    cpulist = open(f"/sys/devices/system/node/node{node}/cpulist").read().strip()
    cpus = []
    for p in cpulist.split(","):
        if "-" in p:
            lo, hi = p.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif p.strip():
            cpus.append(int(p))
    return uuid, sorted(cpus)[-1], sorted(cpus)[:-2]


def run_worker(script_path, kind, style, trials, env):
    out = subprocess.run([sys.executable, script_path, kind, style, str(trials)],
                         env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def main():
    card = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    out_json = sys.argv[2] if len(sys.argv) > 2 else ""
    uuid, clean_cpu, prep_cpus = get_clean_cpu(card)
    tmp = f"/dev/shm/paod-autoev-{os.getpid()}"
    gate_dir = os.path.join(tmp, "gate")
    os.makedirs(gate_dir, exist_ok=True)
    worker_py = os.path.join(tmp, "worker.py")
    host_py = os.path.join(tmp, "host.py")
    open(worker_py, "w").write(WORKER_SCRIPT)
    open(host_py, "w").write(HOST_LOOP)

    base_env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(card))
    cases = [
        ("gelu_micro", "kb", 80),
        ("gelu_micro", "triton", 80),
        ("matmul_med", "kb", 50),
        ("long_35ms", "kb", 12),
    ]

    arb = host = keeper = slack_thr = None
    stop_slack = False
    try:
        print(f"Testing on GPU {card} ({uuid}), clean_cpu={clean_cpu}")
        # Warm GPU boost clocks for 0.8s so standalone and contended runs share steady thermal/clock state
        subprocess.run([sys.executable, "-c",
                        "import time, torch; a=torch.randn(4096,4096,dtype=torch.float16,device='cuda'); "
                        "t0=time.time()\nwhile time.time()-t0<0.8: torch.matmul(a,a); torch.cuda.synchronize()"],
                       env=base_env, check=True)
        ref = {}
        alone_env = dict(base_env)
        for kind, style, n in cases:
            # Pin standalone to clean_cpu too for apples-to-apples CPU dispatch speed
            r = subprocess.run(["taskset", "-c", str(clean_cpu), sys.executable, worker_py, kind, style, str(n)],
                               env=alone_env, capture_output=True, text=True, check=True)
            ref[(kind, style)] = json.loads(r.stdout.strip().splitlines()[-1])
            print(f"  [standalone] {kind:12s} ({style:6s}): p50={ref[(kind, style)]['p50_ms']:.3f} ms, p90={ref[(kind, style)]['p90_ms']:.3f} ms")

        # Start live slack publisher (medium load: normal hold=16ms, credit_hold=95ms for long_35ms!)
        shm_path = os.path.join(tmp, "slack")
        sw = slackshm.Writer(shm_path)

        import threading
        def pub_loop():
            while not stop_slack:
                sw.publish({
                    "publish_mono_ns": time.monotonic_ns(),
                    "publish_real_ns": time.time_ns(),
                    "hold_us": 18000,
                    "hold_maxtok_us": 120000,
                    "arrival_headroom_us": 400000,
                    "n_inflight": 2, "n_waiting": 0, "n_decoding": 2,
                    "bind_kind": 2, "bind_req_id": 1,
                    "limit_ttft_us": 500000, "limit_tpot_us": 30000, "max_hold_us": 1000000,
                    "credit_hold_us": 95000, "step_duty_ppm": 392857, "bank_flags": 3,
                })
                time.sleep(0.004)

        slack_thr = threading.Thread(target=pub_loop, daemon=True)
        slack_thr.start()
        time.sleep(0.02)

        arb = subprocess.Popen(
            [os.path.join(CORE, "build/paod-arbiter"), "--dir", gate_dir,
             "--gpu", f"{uuid}={shm_path}"] + EXPERIMENTAL_ARBITER_FLAGS,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(0.1)
        keeper = subprocess.Popen(
            [os.path.join(CORE, "build/paod-awake"), str(clean_cpu), "", os.path.join(gate_dir, f"gate-{uuid}")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # Start busy GPU host under libpaod_host.so on prep_cpus
        prep_str = ",".join(str(c) for c in prep_cpus[:8]) if prep_cpus else "0"
        host_env = dict(base_env, PAOD_DIR=gate_dir, LD_PRELOAD=os.path.join(CORE, "build/libpaod_host.so"))
        host = subprocess.Popen(["taskset", "-c", prep_str, sys.executable, host_py], env=host_env)
        time.sleep(1.0)

        # 1) Contended WITHOUT PAOD on guest (demonstrates interference)
        c_raw = run_worker(worker_py, "matmul_med", "kb", 30, base_env)
        raw_ratio = c_raw["p50_ms"] / ref[("matmul_med", "kb")]["p50_ms"]
        print(f"  [unmanaged+host] matmul_med (kb): p50={c_raw['p50_ms']:.3f} ms ({raw_ratio:.3f}x vs standalone)")

        # 2) Contended, with PAOD_AUTO=1 (no change to the test's code)
        guest_env = dict(
            base_env,
            PAOD_DIR=gate_dir,
            PAOD_GPU=uuid,
            PAOD_HOME=CORE,
            PAOD_CLEAN_CPU=str(clean_cpu),
            PAOD_AUTO="1",
            LD_PRELOAD=os.path.join(CORE, "build/libpaod_guest.so"),
        )
        bad = 0
        auto_rows = {}
        for kind, style, n in cases:
            p = subprocess.run(["taskset", "-c", prep_str, sys.executable, worker_py, kind, style, str(n)],
                               env=guest_env, capture_output=True, text=True, check=True)
            g = json.loads(p.stdout.strip().splitlines()[-1])
            r0 = ref[(kind, style)]
            r_p50 = g["p50_ms"] / r0["p50_ms"]
            r_p90 = g["p90_ms"] / r0["p90_ms"]
            out_sub = g["stats"]["submits_outside"]
            timed_bad = g["auto"]["timed_bad_windows"]
            tot_bad = g["seg"]["bad_windows"]
            ok = (out_sub == 0 and timed_bad == 0 and 0.93 <= r_p50 <= 1.06 and 0.92 <= r_p90 <= 1.08
                  and g["auto"]["armed"] and g["auto"]["trials"] == n)
            bad += not ok
            auto_rows[f"{kind}_{style}"] = {"ref": r0, "paod": g, "p50_ratio": round(r_p50, 4), "p90_ratio": round(r_p90, 4)}
            print(f"  [{'ok  ' if ok else 'FAIL'}] [paod AUTO] {kind:12s} ({style:6s}): "
                  f"p50={g['p50_ms']:.3f} ms ({r_p50:.3f}x), p90={g['p90_ms']:.3f} ms ({r_p90:.3f}x), "
                  f"wins={g['stats']['windows']} (timed_bad={timed_bad}, warmup_bad={tot_bad - timed_bad}), "
                  f"outside_submits={out_sub}, est={g['auto']['trial_est_ms']:.2f} ms")
        if out_json:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            json.dump({"gpu": card, "uuid": uuid, "unmanaged_matmul_ratio": round(raw_ratio, 4), "cases": auto_rows},
                      open(out_json, "w"), indent=2)
        if bad:
            sys.exit(1)
        print("ALL ZERO-MODIFICATION CUEVENT AUTO-WINDOW TESTS PASSED")
    finally:
        stop_slack = True
        for proc in (host, keeper, arb):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
