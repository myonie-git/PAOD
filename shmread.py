#!/usr/bin/env python3
"""Print an PAOD slack block.  shmread.py /dev/shm/paod-slack.8261 [--watch 0.5] [--json]

'hold_now_ms' = hold_us minus the time since publication (the published value only shrinks with time
between updates, so this extrapolation is conservative)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slackshm  # noqa: E402
from tracker import BIND_NAMES  # noqa: E402


def show(path, as_json):
    b = slackshm.read_block(path)
    f = b["forwarder"]
    age_ms = (time.monotonic_ns() - f["publish_mono_ns"]) / 1e6
    f["age_ms"] = round(age_ms, 3)
    f["hold_now_ms"] = round(max(0.0, f["hold_us"] / 1e3 - age_ms), 3)
    f["credit_now_ms"] = round(max(0.0, f["credit_hold_us"] / 1e3 - age_ms), 3)
    f["bind"] = BIND_NAMES[f["bind_kind"]] if f["bind_kind"] < len(BIND_NAMES) else "?"
    if as_json:
        print(json.dumps(b))
        return
    h = b["header"]
    print(f"{path}  v{h['ver_major']}.{h['ver_minor']}  creator pid {h['creator_pid']}")
    print(f"  forwarder (pid {f['writer_pid']}, seq {f['seq']}, age {f['age_ms']} ms, tier {f['tier']}, "
          f"limits TTFT {f['limit_ttft_us']/1e3:g} ms / TPOT {f['limit_tpot_us']/1e3:g} ms)")
    print(f"    hold {f['hold_us']/1e3:.3f} ms (now {f['hold_now_ms']:.3f})  credit {f['credit_hold_us']/1e3:.3f} ms "
          f"(now {f['credit_now_ms']:.3f})  maxtok {f['hold_maxtok_us']/1e3:.3f} ms  "
          f"arrival headroom {f['arrival_headroom_us']/1e3:.3f} ms  bound by {f['bind']} (req {f['bind_req_id']})")
    if f["bank_flags"] or f["cap_flags"]:
        print(f"    bank_flags {f['bank_flags']}  step_duty {f['step_duty_ppm']/1e4:.1f}%  "
              f"cap_flags {f['cap_flags']}  cap_duty {f['cap_duty_ppm']/1e4:.1f}% (kv {f['kv_usage_ppm']/1e4:.1f}%)")
    print(f"    in flight {f['n_inflight']} (waiting {f['n_waiting']}, decoding {f['n_decoding']}, "
          f"non-stream {f['n_nonstream']}, lost {f['n_lost']})")
    print(f"    last {f['window_s']} s: TTFT p50 {f['ttft_p50_us']/1e3:.1f} p99 {f['ttft_p99_us']/1e3:.1f} ms "
          f"(n={f['n_ttft_samples']}), TPOT p50 {f['tpot_p50_us']/1e3:.2f} p99 {f['tpot_p99_us']/1e3:.2f} ms "
          f"(n={f['n_tpot_samples']}); step gap q {f['gap_q_us']/1e3:.2f} ms; TTFT reserve {f['ttft_res_us']/1e3:.1f} ms")
    print(f"    totals: {f['total_requests']} requests, {f['total_tokens']} tokens, {f['updates']} updates")
    e, g = b["engine"], b["gate"]
    print(f"  engine (pid {e['writer_pid']}, seq {e['seq']}): steps {e['step_counter']}, "
          f"last boundary {e['last_step_boundary_mono_ns']}, step ewma {e['step_dur_ewma_ns']/1e3:.1f} us, "
          f"grant {e['grant_seq']}")
    print(f"  gate (pid {g['writer_pid']}, seq {g['seq']}): req {g['req_seq']}, window {g['window_us']} us, "
          f"deadline {g['deadline_mono_ns']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--watch", type=float, default=0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    while True:
        show(a.path, a.json)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
