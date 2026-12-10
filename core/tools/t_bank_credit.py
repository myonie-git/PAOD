#!/usr/bin/env python3
"""t_bank_credit.py: verify slack layout v1.2, Latency Bank, Borrow-Now-Pay-Later credit,
step-pacing cooldown, and high-load / KV-capacity clamps (including live paod-arbiter).
"""
import ctypes
import mmap
import os
import shutil
import struct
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

import slackshm          # noqa: E402
import tracker as T      # noqa: E402
import paod           # noqa: E402


def check_layout(tmp):
    shm = os.path.join(tmp, "slack-layout")
    w = slackshm.Writer(shm)
    now_ns = time.monotonic_ns()
    w.publish({
        "publish_mono_ns": now_ns,
        "publish_real_ns": time.time_ns(),
        "hold_us": 14500,
        "hold_maxtok_us": 120000,
        "arrival_headroom_us": 410000,
        "n_inflight": 3, "n_waiting": 1, "n_decoding": 2, "n_nonstream": 0, "n_lost": 0,
        "bind_kind": 2, "bind_req_id": 7,
        "limit_ttft_us": 500000, "limit_tpot_us": 30000, "max_hold_us": 1000000,
        "cap_duty_ppm": 420000, "kv_usage_ppm": 410000, "kv_age_ms": 120, "cap_flags": 1,
        "credit_hold_us": 88500, "step_duty_ppm": 392857, "bank_flags": 3,
    })
    b = slackshm.read_block(shm)
    f = b["forwarder"]
    assert b["header"]["ver_minor"] == 2, b["header"]
    assert f["cap_flags"] == 1 and f["cap_duty_ppm"] == 420000
    assert f["credit_hold_us"] == 88500 and f["step_duty_ppm"] == 392857 and f["bank_flags"] == 3
    # Verify C reader sees identical fields
    exe = os.path.join(tmp, "shmread_c")
    subprocess.run(["gcc", "-O2", "-I" + os.path.join(ROOT, "core"), "-o", exe, os.path.join(ROOT, "shmread.c")], check=True)
    out = subprocess.run([exe, shm], capture_output=True, text=True, check=True).stdout.strip()
    assert "hold 14.500 ms" in out and "credit 88.500 ms" in out and "step_duty 39.3%" in out and "bank 3" in out, out
    w.close()
    print(f"[ok] layout v1.2 C/Python binary match: {out}")


def check_tracker_math():
    est = T.Estimates()
    t0 = 100.0
    for i in range(30):
        est.ttft.add(t0 - 1.0 + i * 0.02, 0.070)
        est.ttftp.add(t0 - 1.0 + i * 0.02, (0.070, 200))
        est.gap.add(t0 - 0.5 + i * 0.015, 0.017)      # 17 ms step on 30 ms interactive limit
    est.refresh(t0)

    # Case 1: One mature request (n=25) + one brand-new decoding request (n=1, 5ms after its first token)
    r_mat = T.Req(1, t0 - 0.50, 0, "/v1/completions", True, 128, exact=True)
    r_mat.t_first, r_mat.t_last, r_mat.n = t0 - 0.425, t0 - 0.017, 25
    r_new = T.Req(2, t0 - 0.080, 0, "/v1/completions", True, 128, exact=True)
    r_new.t_first, r_new.t_last, r_new.n = t0 - 0.005, t0 - 0.005, 1

    tr_cons = T.Tracker("interactive", 0.5, 0.030, est, bank_mode=False)
    tr_bank = T.Tracker("interactive", 0.5, 0.030, est, bank_mode=True, tpot_share=0.9333, bank_mature=8, credit_horizon=8)
    s_cons = tr_cons.compute(t0, [r_mat, r_new])
    s_bank = tr_bank.compute(t0, [r_mat, r_new])
    # Conservative clamps hold to (30 - 17 - 0) = 13 ms (times 0.7 in arbiter = 9.1 ms!) because of r_new at n=1
    # Bank mode amortizes r_new across N_m=8 under 28ms target -> ~77ms!
    assert 0.012 <= s_cons["hold"] <= 0.014, s_cons
    assert s_bank["hold"] >= 0.060 and s_bank["credit_hold"] >= s_bank["hold"], s_bank
    assert abs(s_bank["step_duty"] - (1.0 - 0.017 / (0.030 * 0.9333))) < 1e-4, s_bank
    print(f"[ok] medium-load young+mature mix: conservative hold={s_cons['hold']*1e3:.1f} ms vs bank hold={s_bank['hold']*1e3:.1f} ms "
          f"(credit={s_bank['credit_hold']*1e3:.1f} ms, step_duty={s_bank['step_duty']*100:.1f}%)")

    # Case 2: Mature request whose bank was spent down to +14 ms (< 38 ms long op), but not in debt
    r_low = T.Req(3, t0 - 0.40, 0, "/v1/completions", True, 128, exact=True)
    # 10 tokens out; t_next = r_low.t_last + 0.017; want x1 = t_first + 0.028 * 10 - t_next = 0.014
    r_low.n = 10
    r_low.t_first = t0 - 0.266
    r_low.t_last = t0 - 0.017
    s_credit = tr_bank.compute(t0, [r_low])
    assert 0.013 <= s_credit["hold"] <= 0.015, s_credit
    assert s_credit["credit_hold"] >= 0.095, s_credit
    print(f"[ok] borrow-now-pay-later ceiling: normal hold={s_credit['hold']*1e3:.1f} ms, credit_hold={s_credit['credit_hold']*1e3:.1f} ms")

    # Case 3: Request already in debt (x1 < 0) -> both hold and credit_hold MUST clamp to 0!
    r_debt = T.Req(4, t0 - 0.40, 0, "/v1/completions", True, 128, exact=True)
    r_debt.n = 10
    r_debt.t_first = t0 - 0.300
    r_debt.t_last = t0 - 0.017
    s_debt = tr_bank.compute(t0, [r_debt])
    assert s_debt["hold"] == 0.0 and s_debt["credit_hold"] == 0.0, s_debt
    print("[ok] debt protection: x1 < 0 clamps both hold=0 and credit_hold=0 (no debt stacking)")

    # Case 4: High load (step gap g = 28.5 ms >= L_tpot_eff) -> both hold and credit_hold clamp to 0!
    est_hi = T.Estimates()
    for i in range(30):
        est_hi.ttft.add(t0 - 1.0 + i * 0.02, 0.120)
        est_hi.gap.add(t0 - 0.5 + i * 0.0285, 0.0285)
    est_hi.refresh(t0)
    tr_hi = T.Tracker("interactive", 0.5, 0.030, est_hi, bank_mode=True)
    s_hi = tr_hi.compute(t0, [r_new])
    assert s_hi["hold"] == 0.0 and s_hi["credit_hold"] == 0.0 and s_hi["step_duty"] == 0.0, s_hi
    print("[ok] high-load saturation (g=28.5 ms): hold=0, credit_hold=0, step_duty=0.0%")


def check_live_arbiter_credit(tmp):
    """Run real paod-arbiter + attached dummy host + real libpaod_guest.so window requests."""
    gate_dir = os.path.join(tmp, "gate")
    os.makedirs(gate_dir, exist_ok=True)
    uuid = "GPU-00000000-0000-0000-0000-000000000099"
    shm_path = os.path.join(tmp, "slack")
    w = slackshm.Writer(shm_path)

    def pub(hold_us, credit_us, step_ppm=392857):
        w.publish({
            "publish_mono_ns": time.monotonic_ns(),
            "publish_real_ns": time.time_ns(),
            "hold_us": hold_us,
            "hold_maxtok_us": 120000,
            "arrival_headroom_us": 400000,
            "n_inflight": 2, "n_waiting": 0, "n_decoding": 2,
            "bind_kind": 2, "bind_req_id": 1,
            "limit_ttft_us": 500000, "limit_tpot_us": 30000, "max_hold_us": 1000000,
            "credit_hold_us": credit_us, "step_duty_ppm": step_ppm, "bank_flags": 3,
        })

    pub(14000, 90000)
    arb = subprocess.Popen(
        [os.path.join(CORE, "build/paod-arbiter"), "--dir", gate_dir, "--no-hw",
         "--gpu", f"{uuid}={shm_path}"] + EXPERIMENTAL_ARBITER_FLAGS,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        gate_file = os.path.join(gate_dir, f"gate-{uuid}")
        for _ in range(50):
            if os.path.exists(gate_file) and os.path.getsize(gate_file) >= 4096:
                break
            time.sleep(0.02)

        # Simulate a live host process answering gate closures immediately in shared memory
        fd = os.open(gate_file, os.O_RDWR)
        mm = mmap.mmap(fd, os.path.getsize(gate_file), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        # Claim host slot 0 at offset 4096 (pid, start_ticks, start_real_ns, inflight, ack, ...)
        stat_fields = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
        start_ticks = int(stat_fields[19]) & 0xFFFFFFFF
        HOST_OFF = 4096
        struct.pack_into("<IIQ", mm, HOST_OFF, os.getpid(), start_ticks, time.time_ns())
        stop_host = False

        import threading
        libc = ctypes.CDLL("libc.so.6")
        FUTEX_WAKE = 1

        def host_responder():
            q_ctl = memoryview(mm).cast("I")
            while not stop_host:
                gv = q_ctl[128 // 4]  # ctl->gate
                if gv != 0:
                    cur_ack = q_ctl[(HOST_OFF + 20) // 4]
                    if cur_ack != gv and cur_ack != (~gv & 0xFFFFFFFF):
                        q_ctl[(HOST_OFF + 20) // 4] = gv
                        q_ctl[196 // 4] = (q_ctl[196 // 4] + 1) & 0xFFFFFFFF  # ackbell
                        libc.syscall(202, ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm, 196))),
                                     FUTEX_WAKE, 0x7FFFFFFF, 0, 0, 0)
                pub(14000, 90000)
                time.sleep(0.001)
            q_ctl.release()

        th = threading.Thread(target=host_responder, daemon=True)
        th.start()

        # Run a child guest requesting want=45ms, min=38ms while normal hold=14ms < 38ms, credit=90ms!
        child_code = (
            "import os, time, sys; sys.path.insert(0, %r); import paod; "
            "w1 = paod.Window(45.0, min_ms=38.0, timeout_s=2.0); "
            "t0 = time.monotonic(); rc1 = w1.begin(); t_g1 = time.monotonic(); "
            "assert rc1 == 0, rc1; time.sleep(0.035); w1.end(); t_e1 = time.monotonic(); "
            "w2 = paod.Window(45.0, min_ms=38.0, timeout_s=2.0); "
            "rc2 = w2.begin(); t_g2 = time.monotonic(); assert rc2 == 0; w2.end(); "
            "print(f'{w1.grant.length_ns/1e6:.2f} {w1.clean} {(t_g2 - t_e1)*1e3:.2f}')"
        ) % CORE
        env = dict(os.environ, PAOD_DIR=gate_dir, PAOD_GPU=uuid,
                   LD_PRELOAD=os.path.join(CORE, "build/libpaod_guest.so"))
        res = subprocess.run([sys.executable, "-c", child_code], env=env, capture_output=True, text=True, check=True)
        stop_line = res.stdout.strip().splitlines()[-1]
    except Exception:
        raise
    finally:
        stop_host = True
        arb.terminate()
        _, err = arb.communicate(timeout=5)
        w.close()
        mm.close()

    granted_ms, clean_str, gap_ms = stop_line.split()
    granted_ms, gap_ms = float(granted_ms), float(gap_ms)
    assert 37.5 <= granted_ms <= 38.5, f"expected exact gmin=38ms credit grant, got {granted_ms} ms"
    assert clean_str == "True", f"expected clean=True on credit window, got {clean_str}"
    # Held ~35ms, step_duty = 0.392857 -> pause = 35 * (1 - 0.392857) / 0.392857 ~= 54 ms!
    assert gap_ms >= 45.0, f"expected step_duty recovery pause >= 45ms after 35ms credit window, got {gap_ms} ms"
    assert "via borrow-now-pay-later credit" in err and "duty allowed by step-pacing" in err, err
    print(f"[ok] live arbiter credit window: granted={granted_ms:.2f} ms (exact gmin), clean={clean_str}, "
          f"recovery cooldown={gap_ms:.1f} ms")


def main():
    tmp = f"/dev/shm/paod-bank-test-{os.getpid()}"
    os.makedirs(tmp, exist_ok=True)
    try:
        check_layout(tmp)
        check_tracker_math()
        check_live_arbiter_credit(tmp)
        print("ALL BANK + CREDIT CHECKS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
