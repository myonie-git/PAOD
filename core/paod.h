/* Public interface of libpaod_guest.so: ask for the card, use it alone, give it back.
 *
 *     struct paod_grant g;
 *     struct paod_report r;
 *     if (paod_window_begin(18000000, 6000000, -1, &g) == 0) {    // up to 18 ms, at least 6 ms
 *         ... timed work; everything submitted must have finished before the deadline ...
 *         paod_window_end(&r);
 *         if (r.flags == 0) ... the card was ours alone: keep the measurements ...
 *     }
 *
 * Between a grant and the release every other managed process on the card is held with nothing
 * queued or running (see pd_gate.h). The report says whether that held for the whole window.
 * One window at a time per process. All times are CLOCK_MONOTONIC nanoseconds.
 */
#ifndef PAOD_H
#define PAOD_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct paod_grant {
    uint64_t win_seq;                /* window number on this card */
    uint64_t request_mono_ns;
    uint64_t grant_mono_ns;
    uint64_t deadline_mono_ns;       /* the card is taken back at this time */
    uint64_t length_ns;              /* deadline - grant; may be shorter than asked */
    uint32_t hosts;                  /* host processes being held */
    uint32_t source;                 /* PAOD_SRC_GATE: the arbiter closed the gate for this window.
                                        PAOD_SRC_WAIT: a wait of the training job on the card (see below) */
};

#define PAOD_SRC_GATE 0u
#define PAOD_SRC_WAIT 1u

struct paod_report {
    uint64_t win_seq;
    uint32_t flags;                  /* 0: alone on the card from grant to release. Else PD_WF_* bits */
    uint32_t hosts;
    uint64_t used_ns;                /* grant -> release as the arbiter saw it */
    /* the card's state read right after the window; all 0 if the arbiter could not read it */
    uint32_t clock_mhz;              /* SM clock */
    uint32_t power_w;
    uint32_t temp_c;
    uint32_t pad;
    uint64_t hw_reasons;             /* NVML clock event reasons: 0 none, 0x4 clocks limited by the power cap,
                                        0x20/0x40 thermal, ... A sample taken under a clock event was measured
                                        on a slower card than usual; it is still free of other processes' work. */
};

struct paod_stats {
    uint64_t windows, clean, revoked, not_granted;
    uint64_t submits_in_window;      /* driver calls that put work on the card, inside / outside windows */
    uint64_t submits_outside;        /* (counted only when the library is preloaded) */
    uint64_t wait_ns_total;          /* request -> grant */
    uint64_t held_ns_total;          /* grant -> release */
};

/* report flags, same values as PD_WF_* in pd_gate.h */
#define PAOD_WF_REVOKED   0x01u   /* released after the deadline: the card had already been taken back */
#define PAOD_WF_HOSTACT   0x02u   /* a host put work on the card during the window */
#define PAOD_WF_HOSTSET   0x04u   /* host processes came or went during the window */
#define PAOD_WF_ACKERR    0x08u   /* a host's drain reported a driver error */
#define PAOD_WF_CLOCKEVT  0x100u  /* informative, not a breach: the card reported a clock event (hw_reasons) */
#define PAOD_WF_ARRIVAL   0x200u  /* comes with REVOKED: the card was taken back before the deadline because the
                                      * idle service got a request; it does not mean the work overran the window */
#define PAOD_WF_PAGED     0x400u  /* set by this library, not by the arbiter, and only with PAOD_PAGEABLE=1: during
                                      * the window the driver moved pageable memory of this process between the card
                                      * and host memory, or took page faults for it on the card. The window was still
                                      * exclusive, but times measured in it include that page handling: measure again */
#define PAOD_WF_FOREIGN   0x1000u /* right after the window, a process that did not come through the gate (another
                                      * user's job, a tool) held a context on the card: it may have run during the window */
#define PAOD_WF_BREACH    (0x3fu | PAOD_WF_FOREIGN)   /* any of these bits: the window was not exclusive */

#define PAOD_UNMANAGED 1          /* return value: the card has no arbiter; nothing was reserved */

/* Bind this process to a card: "GPU-xxxxxxxx-...." as nvidia-smi prints it. NULL: $PAOD_GPU, or,
 * if the library is preloaded, the card of the first CUDA context of the process.
 * Returns 0, PAOD_UNMANAGED, or -errno. Optional: paod_window_begin attaches on first use. */
int paod_attach(const char *gpu_uuid);

/* Ask for the card for want_ns (the arbiter may give less, never less than min_ns) and wait for it,
 * at most timeout_ns (negative: no limit). Returns 0 with *g filled; PAOD_UNMANAGED if the card has
 * no arbiter (the caller may run unprotected); -ETIMEDOUT; -ECANCELED; other -errno. */
int paod_window_begin(uint64_t want_ns, uint64_t min_ns, int64_t timeout_ns, struct paod_grant *g);

/* Give the card back and fetch the report. If the library is preloaded, the calling thread's CUDA
 * context is synchronized first, so nothing of this process is left running. Returns 0 or -errno. */
int paod_window_end(struct paod_report *r);

/* While waiting for a grant, poll for this long before sleeping (default 0). A benchmark thread on
 * its own core sets this so that it is running, with warm caches, the moment the grant arrives. */
void paod_set_wait_spin_ns(uint64_t ns);

uint64_t paod_now_ns(void);

/* Windows from the waits of a training job (guest_bubble.h; the daemon's --bubble). On a card of a multi-card training
 * job that runs with the bubble library, paod_window_begin first takes a wait of the job as the window: the job's
 * process on this card is waiting for its peers anyway, so the window costs the job nothing. Such a grant has
 * source == PAOD_SRC_WAIT. Its length is not known in advance: deadline_mono_ns is the end of the first lease,
 * paod_window_remaining_ns follows the leases and drops to zero when the last peer arrives and the job wants its
 * card back. Start a trial only if it fits into what remains, as with any window. When no wait comes for a while the
 * request goes to the arbiter and the job is held at the gate, as on any other card.
 * out: [0] 1 if waits are taken on this card, [1] windows that were waits, [2] of them revoked, [3] of them with host
 * activity, [4] requests that went to the arbiter because no wait came, [5] ns held in waits, [6] ns spent looking
 * for the waits that were taken, [7] the place of this card among the job's cards. How long the job waited for
 * guests to leave is in the job's own statistics (bubble/ppb2_stats.py, host_wait_guest_ms). */
void paod_bubble_info(uint64_t out[8]);
uint64_t paod_max_window_ns(void);  /* longest window the arbiter of this card grants; 0 if not attached */
uint64_t paod_window_remaining_ns(void);  /* time left in the window held now; 0 if none or taken back early */
void paod_get_stats(struct paod_stats *s);

/* Segmented mode (PAOD_SEGMENT=1 in the environment of a preloaded process): everything the process puts on
 * the card runs inside windows without the program asking for them. When a window is about to end the process is
 * held between two of its own submissions, gives the card back, and goes on in the next window. For work that
 * does not fit one window (a long operator, an end-to-end run). The time it waits for windows is not its own:
 *   paod_paused_ns()   total time spent waiting for windows so far; a timed section took (wall time) minus the
 *                         growth of this value. CUDA event intervals (cuEventElapsedTime) are corrected by the
 *                         library itself; with PAOD_SEGMENT_CLOCK=1 so is clock_gettime(CLOCK_MONOTONIC*)
 *   paod_segment_info  out[0] windows used, [1] windows that ended dirty or late, [2] chunks, [3] submissions
 *                         per chunk now, [4] last chunk duration ns, [5] 1 if the mode is on, [6] windows given
 *                         back because the program had stopped using the card, [7] windows in which pageable
 *                         memory of the process was moved (PAOD_WF_PAGED): the time measured is not clean
 * PAOD_SEGMENT_WANT_MS: window length to ask for (default: the longest the arbiter grants).
 * PAOD_SEGMENT_CHUNK_MS: the process's queued work is drained about this often, which bounds what is on the card
 * when a window ends (default 4). One submission that runs longer than a window cannot be split.
 * PAOD_SEGMENT_IDLE_MS: a window is given back after this long without a submission (default 2; 0 = never). */
uint64_t paod_paused_ns(void);
void paod_segment_info(uint64_t out[8]);
/* Automatic whole-trial CUevent windowing (PAOD_AUTO=1, or PAOD_SEGMENT=1 unless PAOD_AUTO_EVENT=0):
 * out[0] 1 if enabled, [1] 1 once a timed [start, work, end] CUevent pair was detected, [2] timed trials completed,
 * [3] current estimated trial duration ns, [4] timing-enabled CUevents live, [5] proactive trial-end releases. */
void paod_auto_info(uint64_t out[8]);
/* Per-trial records of automatic windowing. Every timed trial found from CUDA events is tied to the window it ran in;
 * a reading the program takes on its two events (cuEventElapsedTime) is numbered and tied to it. The readings are not
 * changed. PAOD_TRIAL_LOG=FILE: one JSON line per trial; at exit one line on stderr when a trial was not clean.
 *   paod_trial_counts: [0] trials, [1] with their window's report, [2] clean, [3] not clean, [4] across two windows,
 *                         [5] readings, [6] readings of trials that were not clean, [7] trials waiting for a report
 *   paod_reading_mark: readings taken so far (the numbers of a call's readings lie between two marks)
 *   paod_reading_flags: out[k] for reading from+k: 1 clean, 0 not clean, -1 not known yet, -2 too old / not taken
 *   paod_auto_settle: give back the automatic window held now (no trial open) so its trials get their verdict */
void paod_trial_counts(uint64_t out[8]);
uint64_t paod_reading_mark(void);
int paod_reading_flags(uint64_t from, uint64_t n, int8_t *out);
int paod_auto_settle(void);

/* PAOD_PAGEABLE=1 in a guest's environment: its device memory is pageable ("managed") memory; cuMemAlloc is answered
 * with cuMemAllocManaged. The service's ordinary memory stays on the card: an allocation of the service cannot fail
 * because of the guest (the driver pushes the guest's pages to host memory). An allocation of the guest that does not
 * fit what is free on the card (less PAOD_PAGEABLE_RESERVE_MB, default 256, kept for the service) is refused with
 * CUDA_ERROR_OUT_OF_MEMORY, as an ordinary one would be. PAOD_PAGEABLE=over allows it: the guest then runs by
 * paging, slowly, and the page traffic stalls the service (measured), so only where the
 * service has no latency to keep. out[0] allocations answered with pageable memory, out[1] their bytes (0, 0: off). */
void paod_pageable_info(uint64_t out[2]);

/* Page movement of this process's pageable memory, from the driver's own per-process counters (read without
 * privileges; see guest.c). out[0] 1 if the counters are available (0: every other entry is 0 and windows are not
 * checked), [1] windows checked, [2] windows in which pages moved (reported with PAOD_WF_PAGED), [3] bytes brought
 * host -> card inside windows, [4] bytes pushed card -> host inside windows, [5] page faults on the card inside windows,
 * [6] / [7] bytes host -> card / card -> host since the first pageable allocation, inside and outside windows,
 * [8] the mode (0 off, 1 pageable and must fit, 2 pageable and may exceed), [9] allocations refused because they did
 * not fit, [10] bytes kept free for the service, [11] bytes of pageable memory this process holds now. [8] to [11]
 * are filled even when the counters are not available. */
void paod_paging_info(uint64_t out[12]);
/* Multi-agent VRAM admission ledger (PAOD_VRAM_ADMIT=1 or PAOD_VRAM_NEED_MB>0):
 * out[0] 1 if enabled, [1] 1 once admitted, [2] time waited for VRAM admission (ns),
 * [3] requested need_bytes, [4] service reserve_bytes, [5] live guests admitted on card at entry. */
void paod_vram_info(uint64_t out[6]);
const char *paod_gpu(void);       /* UUID attached to, or "" */

#ifdef __cplusplus
}
#endif
#endif
