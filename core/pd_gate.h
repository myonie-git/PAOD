/* PAOD gate block: one file per managed GPU, <dir>/gate-<GPU-UUID>, dir = $PAOD_DIR or
 * /dev/shm/paod-gate. This header is the single definition of the layout (version 2).
 *
 * Who writes what
 *   pd_ctl      the arbiter (daemon), except doorbell (guests) and ackbell (hosts)
 *   pd_host[i]  the host process that owns the slot (claimed by CAS on pid)
 *   pd_guest[i] the guest process that owns the slot: req, rel, want_ns, req_mono_ns;
 *                the arbiter: grant, done and the grant/report fields
 *   pd_wlog[]   the arbiter
 *
 * One window, in order
 *   guest    req = n, doorbell++            "I want the card for want_ns"
 *   arbiter  gate = seq                     close: no host thread may put new work on the card
 *   host     ack = seq, ackbell++           all its threads are outside submitting calls and every
 *                                           context on this card has been synchronized
 *   arbiter  grant = n, deadline            the guest owns the card until the deadline
 *   guest    rel = n, doorbell++            done (or the deadline passes: revoked)
 *   arbiter  gate = 0, done = n             open, report written
 *
 * All times are CLOCK_MONOTONIC nanoseconds. Futex words are 32-bit and shared (not private).
 */
#ifndef PD_GATE_H
#define PD_GATE_H
#include <stdint.h>

#define PD_DIR_DEFAULT   "/dev/shm/paod-gate"
#define PD_GATE_MAGIC    0x3145544147534f49ULL      /* "IOSGATE1" */
#define PD_GATE_VERSION  3u
#define PD_MAX_HOSTS     32
#define PD_MAX_CARDS     8       /* cards that can share one block (a service that spans cards) */
#define PD_MAX_GUESTS    32
#define PD_WLOG_N        1024

/* window report flags */
#define PD_WF_REVOKED    0x01u   /* deadline passed before the guest released: gate reopened under it */
#define PD_WF_HOSTACT    0x02u   /* a host submitted work during the window (fail-open or late attach) */
#define PD_WF_HOSTSET    0x04u   /* the set of host processes changed during the window */
#define PD_WF_ACKERR     0x08u   /* a host's synchronize returned a driver error before its ack */
#define PD_WF_GUESTDEAD  0x10u   /* the guest died while holding the window */
#define PD_WF_ABORTED    0x20u   /* never granted: a host did not acknowledge in time */
#define PD_WF_NOSLACK    0x40u   /* never granted: once the card was drained, the slack left was too short */
#define PD_WF_CANCELLED  0x80u   /* never granted: the guest withdrew the request */
#define PD_WF_CLOCKEVT   0x100u  /* the card reported a clock event right after the window (see hw_reasons) */
#define PD_WF_FOREIGN    0x1000u /* right after the window, a process that is in no host or guest slot of the block held a
                                  * context on one of the window's cards: it may have run during the window */
/* 0x400 is not used here: the guest library adds it to the report it hands out (PAOD_WF_PAGED in paod.h) */
#define PD_WF_ARRIVAL    0x200u  /* with REVOKED: taken back before the deadline. The service had no request when the
                                   * window was granted and one arrived (the window was not cut to the slack) */
#define PD_WF_UNCONFIRMED 0x800u /* with ABORTED: every worker had acknowledged and the acknowledgements were locked, but
                                   * a worker could not confirm that its card was empty (it had submitted work while it
                                   * drained, and that work does not end while its peers are held) */

/* The acknowledgement word of a host (pd_host.ack) for the closing with gate value g:
 *   g                 quiet; a worker of a service that spans cards may still take it back (host.c)
 *   ~g                locked by the arbiter: no thread of the process passes the gate any more
 *   PD_ACK_CONF(g)   confirmed: a synchronize that the keeper began after the lock has returned (rv_mode only)
 * Gate values stay far below 2^30, so the three never collide. */
#define PD_ACK_CONF(g)   ((~(uint32_t)(g)) ^ 0x40000000u)

/* pd_ctl.policy */
#define PD_POLICY_STATIC 0u      /* fixed max window and gap */
#define PD_POLICY_SLACK  1u      /* window length from the service's live slack */

struct pd_ctl {                               /* 4096 bytes */
    /* 0: identity */
    uint64_t magic;
    uint32_t version;
    uint32_t block_size;
    uint32_t daemon_pid;
    uint32_t n_hosts;                          /* slots in the arrays below */
    uint32_t n_guests;
    uint32_t wlog_n;
    uint64_t created_real_ns;
    uint64_t daemon_gen;                       /* +1 at every arbiter start on this block */
    uint8_t  pad0[16];
    char     gpu_uuid[64];                     /* 64: "GPU-xxxxxxxx-..." */

    /* 128: the gate; read by every host thread before every submitting call */
    uint32_t gate;                             /* futex. 0 open, else the window's seq (never 0) */
    uint32_t gate_guest;                       /* guest slot the window is for */
    uint64_t close_mono_ns;                    /* when the gate was closed */
    uint64_t hard_open_mono_ns;                /* hosts pass after this time whatever the gate says */
    uint64_t deadline_mono_ns;                 /* end of the granted window; 0 until granted */
    uint64_t hb_mono_ns;                       /* arbiter heartbeat */
    uint64_t host_spin_ns;                     /* parked host threads spin this long before the deadline */
    uint64_t win_seq;                          /* full 64-bit sequence number */
    uint8_t  pad1[8];

    /* 192: bells */
    uint32_t doorbell;                         /* futex, guests: request or release pending */
    uint32_t ackbell;                          /* futex, hosts: an ack was written */
    uint8_t  pad2[56];

    /* 256: configuration (arbiter) */
    uint64_t max_window_ns;
    uint64_t min_window_ns;
    uint64_t min_gap_ns;                       /* open time between two windows */
    uint64_t ack_timeout_ns;                   /* give up closing if a host has not acked by then */
    uint64_t hard_cap_ns;                      /* longest a host may be held from close */
    uint64_t margin_ns;                        /* slack kept back for close/open overhead */
    uint32_t policy;
    uint32_t duty_ppm;                         /* cap on closed time / wall time, parts per million */
    uint8_t  pad3[72];

    /* 384: counters (arbiter) */
    uint64_t n_requests;
    uint64_t n_granted;
    uint64_t n_clean;                          /* granted and report flags == 0 */
    uint64_t n_revoked;
    uint64_t n_hostact;
    uint64_t n_ack_timeouts;
    uint64_t n_deferred;                       /* admission said "not now" (counted once per request) */
    uint64_t total_granted_ns;                 /* sum of grant -> release/deadline */
    uint64_t total_closed_ns;                  /* sum of close -> open */
    uint64_t total_ackwait_ns;                 /* sum of close -> last ack */
    uint64_t last_open_mono_ns;
    uint64_t wlog_count;                       /* entries written; index = count % wlog_n */
    uint64_t started_mono_ns;

    /* 488: the cards of this block (arbiter). Usually one. A service that spans cards has one block for all of
     * them: card 0 is the block's own card, the gate files of the others are symbolic links to this file. */
    uint32_t n_cards;
    uint32_t rv_mode;                          /* workers of the service keep step at a closed gate (host.c):
                                                * 0 no, 1 by their count of kernel and graph launches, 2 graph launches */
    char     card_uuid[PD_MAX_CARDS][48];
    uint8_t  pad4[4096 - 384 - 13 * 8 - 8 - PD_MAX_CARDS * 48];
};

struct pd_host {                              /* 128 bytes, written by the host process */
    uint32_t pid;                              /* 0 free; claimed by compare-and-swap */
    uint32_t start_ticks;                      /* low 32 bits of the process start time (/proc/PID/stat field 22) */
    uint64_t start_real_ns;
    uint32_t inflight;                         /* threads inside submitting calls */
    uint32_t ack;                              /* gate seq this process is quiescent for; ~seq once the arbiter has
                                                * locked it for a grant (rv_mode: it can be taken back until then) */
    uint32_t parked;                           /* threads waiting at the gate now */
    uint32_t n_ctx;                            /* contexts on this card */
    uint64_t submits;                          /* submitting calls that went through */
    uint64_t ack_mono_ns;
    uint64_t drain_wait_ns;                    /* last close: until no thread was in a submitting call */
    uint64_t drain_sync_ns;                    /* last close: context synchronize */
    /* 64 */
    uint64_t parks;                            /* times a thread waited at the gate */
    uint64_t park_ns_total;
    uint64_t failopens;                        /* passed a closed gate after hard_open */
    uint64_t syncs;                            /* blocking synchronize calls by the application */
    uint64_t last_sync_mono_ns;                /* return time of the last one */
    uint64_t hb_mono_ns;                       /* keeper heartbeat */
    uint64_t rv_count;                         /* launches this process has made (counted when ctl->rv_mode != 0) */
    uint64_t sync_errors;
};

struct pd_guest {                             /* 128 bytes */
    uint32_t pid;                              /* 0 free; claimed by compare-and-swap */
    uint32_t start_ticks;                      /* as in pd_host */
    uint64_t start_real_ns;
    uint32_t req;                              /* guest: request number, +1 per request */
    uint32_t grant;                            /* futex, arbiter: = req when granted */
    uint32_t rel;                              /* guest: = req when it gives the card back */
    uint32_t done;                             /* futex, arbiter: = req when the window is closed out */
    uint64_t want_ns;                          /* guest */
    uint64_t req_mono_ns;                      /* guest */
    uint64_t win_seq;                          /* arbiter, valid when grant == req */
    uint64_t grant_mono_ns;
    uint64_t deadline_mono_ns;
    uint32_t report_flags;                     /* arbiter, valid when done == req */
    uint32_t report_hosts;                     /* host processes that were held */
    uint64_t used_ns;                          /* grant -> release (or deadline) */
    uint32_t n_windows;
    uint32_t n_clean;
    uint32_t n_revoked;
    uint32_t n_aborted;
    /* state of the card read right after the window (arbiter, valid when done == req; 0 = not read) */
    uint16_t hw_clock_mhz;                     /* SM clock */
    uint16_t hw_power_w;
    uint16_t hw_temp_c;
    uint16_t card_mask;                        /* guest: the cards of the block it works on, bit i = card_uuid[i]
                                                * (one bit almost always; several: it needs them in the same window) */
    uint64_t hw_reasons;                       /* NVML clock event reasons; 0 = none (0x4 = power cap) */
    uint64_t min_ns;                           /* guest: shortest window worth having (0 = any) */
};

struct pd_wlog {                              /* 128 bytes, one per window attempt */
    uint32_t seq;
    uint16_t guest_slot;
    uint16_t flags;
    uint32_t guest_pid;
    uint32_t n_hosts;
    uint64_t t_req;                            /* guest asked */
    uint64_t t_close;                          /* gate closed */
    uint64_t t_ack;                            /* last host ack */
    uint64_t t_grant;                          /* guest told (0 if aborted) */
    uint64_t t_rel;                            /* guest released, or deadline */
    uint64_t t_open;                           /* gate opened */
    /* 64 */
    uint32_t want_us;
    uint32_t granted_us;
    uint64_t submit_delta;                     /* host submissions between ack and open */
    uint32_t drain_wait_us;                    /* max over hosts */
    uint32_t drain_sync_us;                    /* max over hosts */
    int32_t  hold_us;                          /* service slack seen at close (slack policy), else 0 */
    uint32_t parked;                           /* host threads waiting at the gate when it opened */
    uint64_t t_first_wait;                     /* first time this request was deferred, 0 if never */
    uint16_t hw_clock_mhz;                     /* card state right after the window, as in pd_guest */
    uint16_t hw_power_w;
    uint16_t hw_temp_c;
    uint16_t card_mask;                        /* the guest's cards (see pd_guest) */
    uint64_t hw_reasons;
    uint8_t  pad[8];
};

/* A service that spans several cards (tensor parallel: one worker process per card) has ONE gate block, the one of
 * its first card; the gate files of its other cards are symbolic links to it. All its workers are hosts of that
 * block and stop at the same gate word. The guests of each of its cards are guests of that block; one window can
 * be granted to several of them at once as long as their cards do not overlap, and a guest that works on several
 * cards (a multi-card operator) names them all and gets them in the same window.
 * The bit of the card with this UUID in a block (0: not a card of the block). */
static inline uint16_t pd_card_bit(const struct pd_ctl *c, const char *uuid)
{
    uint32_t n = c->n_cards <= PD_MAX_CARDS ? c->n_cards : PD_MAX_CARDS;
    for (uint32_t i = 0; uuid && i < n; i++) {
        const char *a = c->card_uuid[i], *b = uuid;
        int k = 0;
        while (k < 47 && a[k] && a[k] == b[k])
            k++;
        if (k > 0 && a[k] == 0 && (b[k] == 0 || b[k] == ','))
            return (uint16_t)(1u << i);
    }
    return 0;
}

#define PD_OFF_HOSTS   4096u
#define PD_OFF_GUESTS  (PD_OFF_HOSTS + PD_MAX_HOSTS * 128u)
#define PD_OFF_WLOG    (PD_OFF_GUESTS + PD_MAX_GUESTS * 128u)
#define PD_BLOCK_SIZE  (PD_OFF_WLOG + PD_WLOG_N * 128u)

_Static_assert(sizeof(struct pd_ctl) == 4096, "pd_ctl size");
_Static_assert(__builtin_offsetof(struct pd_ctl, gate) == 128, "gate offset");
_Static_assert(__builtin_offsetof(struct pd_ctl, doorbell) == 192, "bell offset");
_Static_assert(__builtin_offsetof(struct pd_ctl, max_window_ns) == 256, "config offset");
_Static_assert(__builtin_offsetof(struct pd_ctl, n_requests) == 384, "counter offset");
_Static_assert(sizeof(struct pd_host) == 128, "pd_host size");
_Static_assert(sizeof(struct pd_guest) == 128, "pd_guest size");
_Static_assert(sizeof(struct pd_wlog) == 128, "pd_wlog size");

struct pd_block {                             /* a mapped gate block */
    struct pd_ctl   *ctl;
    struct pd_host  *hosts;
    struct pd_guest *guests;
    struct pd_wlog  *wlog;
    uint64_t          ino;                     /* inode of the mapped file */
    char              path[256];
};

#endif
