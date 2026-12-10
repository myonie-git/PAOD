/* PAOD slack block, layout v1.1 (see DESIGN.md; keep in sync with slackshm.py).
 * A 512-byte file under /dev/shm, little-endian, three single-writer sections each guarded by a
 * seqlock (odd seq = update in progress). Times: *_mono_ns = CLOCK_MONOTONIC, *_real_ns = CLOCK_REALTIME.
 * File: /dev/shm/paod-slack.<engine port> (extra tiers: /dev/shm/paod-slack.<port>.<tier>).
 * This header is the single source of truth for the layout; any change bumps the version.
 *
 * hold_us guarantee (forwarder section): computed at publish_mono_ns. If the engine produces no token
 * during [publish_mono_ns, publish_mono_ns + hold_us] and then resumes at normal speed, no request in
 * flight at publish_mono_ns, and no request arriving inside that interval, ends over the declared
 * per-request limits (TTFT <= limit_ttft_us, TPOT <= limit_tpot_us), PROVIDED the forwarder's
 * estimates hold: one more step takes <= gap_q_us (rolling p90 of inter-chunk gaps) plus the predicted
 * prefill time of the requests still waiting, and a waiting request needs no more than its TTFT
 * reserve (rolling fit TTFT ~ a + b*prompt_chars plus the p99 residual; ttft_res_us = plain p99 TTFT
 * is used until the fit has 10 samples), counted from its arrival. A request arriving inside the hold
 * is assumed to need max(p99 TTFT, reserve of the longest recent prompt) counted from the hold's end.
 * Margins included: those reserves, and "the next token may be the request's last" (EOS unknown).
 * NOT included: the
 * remainder of a step already running when the hold starts (that step's tokens come out normally, so
 * this is not a delay), the reader's own reaction time, and backlog that a hold leaves behind for
 * requests arriving after it ends. Decay: between publishes the reader MUST use
 * hold_us - (now - publish_mono_ns); every term shrinks at most 1:1 with time, so that is conservative.
 * The forwarder republishes every 5 ms and on every arrival, first token and completion; a
 * publish_mono_ns older than ~50 ms means the forwarder is stalled or gone: treat the hold as 0.
 * hold_us = 0 also while the tracker is cold (fewer than 5 TTFT samples) and when any streaming
 * request's slack is negative. Requests already past their TTFT limit are excluded (n_lost).
 * The engine and gate sections below are layout reservations from v1.0; the arbiter keeps its
 * gate state in /dev/shm/paod-gate/ and leaves the engine section unused.
 * Gate section, as the arbiter writes it (same fields, no layout change): after every
 * time it held the service (every host quiet -> gate open again) req_seq = number of holds so far, window_us = their
 * total length, request_mono_ns / deadline_mono_ns = start / end of the last one. forwarder.py --net-gaps reads it:
 * a hold is not the engine's time. Token gaps that contain a hold are left out of gap_q_us, first-token times are
 * corrected, the time held is counted per request in flight, and ttft_p99_us / tpot_p99_us then describe the
 * service's OWN latency (time held taken out). bind_kind 7 ("p99"): no hold is offered because the p99 of what the
 * clients really got is too close to a limit (forwarder.py --backstop).
 * v1.1, capacity (forwarder.py --capacity-guard): four fields appended to the forwarder section. Holding
 * the service for a share d of the time makes every request stay about 1/(1-d) as long, so the engine's KV cache fills
 * by about that factor although no latency figure moves until it is full. cap_duty_ppm is the largest share of time
 * the cache's headroom allows (the arbiter takes the smaller of it and its own --duty); at or above the ceiling
 * hold_us is 0 and bind_kind is 8 ("capacity"). A file written by an older forwarder has zeros there: cap_flags 0. */
#ifndef PAOD_SLACK_H
#define PAOD_SLACK_H
#include <stdint.h>
#include <string.h>

#define PAOD_SLACK_MAGIC 0x4C534F49u /* "IOSL" */
#define PAOD_SLACK_VER_MAJOR 1
#define PAOD_SLACK_SIZE 512

enum paod_bind { PD_BIND_NONE, PD_BIND_TTFT, PD_BIND_TPOT, PD_BIND_ARRIVAL, PD_BIND_NONSTREAM,
                    PD_BIND_CAP, PD_BIND_COLD, PD_BIND_P99, PD_BIND_CAPACITY };

#pragma pack(push, 1)
struct paod_hdr {                 /* offset 0, written once by the creator */
  uint32_t magic; uint16_t ver_major, ver_minor; uint32_t size, creator_pid;
  uint64_t created_real_ns, reserved;
};
struct paod_fwd {                 /* offset 64, writer: forwarder */
  uint64_t seq, publish_mono_ns, publish_real_ns;
  int64_t hold_us, hold_maxtok_us, arrival_headroom_us;
  uint32_t n_inflight, n_waiting, n_decoding, n_nonstream, n_lost, bind_kind;
  uint64_t bind_req_id;
  uint32_t ttft_p50_us, ttft_p99_us, tpot_p50_us, tpot_p99_us;
  uint32_t window_s, n_ttft_samples, n_tpot_samples, gap_q_us;
  uint32_t limit_ttft_us, limit_tpot_us;
  uint64_t total_requests, total_tokens, updates;
  uint32_t ttft_res_us, max_hold_us, writer_pid, tier;
  uint32_t cap_duty_ppm;             /* v1.1: largest share of time the service may be held (cache headroom) */
  uint32_t kv_usage_ppm;             /* v1.1: KV-cache usage the cap was computed from (peak of the last seconds) */
  uint32_t kv_age_ms;                /* v1.1: age of the engine's figure at publish time */
  uint32_t cap_flags;                /* v1.1: bit 0 = cap_duty_ppm is valid */
  int64_t  credit_hold_us;           /* v1.2: borrow-now-pay-later ceiling for single atomic trials (0 = none) */
  uint32_t step_duty_ppm;            /* v1.2: step-pacing duty ceiling max(0, 1 - g / L_tpot_eff) in ppm */
  uint32_t bank_flags;               /* v1.2: bit 0 = latency bank active, bit 1 = step_duty_ppm valid */
};
struct paod_eng {                 /* offset 256, writer: engine-side preload library (reserved) */
  uint64_t seq, step_counter, last_step_boundary_mono_ns, step_dur_ewma_ns, step_dur_last_ns;
  uint64_t grant_seq, grant_mono_ns;  /* grant_seq := gate.req_seq once the engine is parked */
  uint32_t writer_pid, state;         /* state: 0 running, 1 parked */
};
struct paod_gate {                /* offset 320, writer: daemon (reserved) */
  uint64_t seq, req_seq, window_us, deadline_mono_ns, request_mono_ns;
  uint32_t writer_pid, flags;
};
#pragma pack(pop)

#define PAOD_OFF_FWD 64
#define PAOD_OFF_ENG 256
#define PAOD_OFF_GATE 320

_Static_assert(sizeof(struct paod_hdr) == 32, "hdr");
_Static_assert(sizeof(struct paod_fwd) == 192, "fwd");
_Static_assert(sizeof(struct paod_eng) == 64, "eng");
_Static_assert(sizeof(struct paod_gate) == 48, "gate");

/* Copy one section consistently. Returns 0 on success, -1 if the writer kept it busy. */
static inline int paod_read(const void *base, size_t off, void *out, size_t len) {
  const volatile uint64_t *seqp = (const volatile uint64_t *)((const char *)base + off);
  for (int i = 0; i < 100000; i++) {
    uint64_t s1 = __atomic_load_n(seqp, __ATOMIC_ACQUIRE);
    if (s1 & 1) continue;
    memcpy(out, (const char *)base + off, len);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t s2 = __atomic_load_n(seqp, __ATOMIC_RELAXED);
    if (s1 == s2) return 0;
  }
  return -1;
}
#endif
