/* t_auto_unit.c: unit tests of automatic windowing's state machine (guest_auto.h), without a card.
 *
 *   make -C core build/t_auto_unit && core/build/t_auto_unit
 *
 * guest_auto.h is compiled into this program with a fake clock and a fake window: the segmented mode is played by a
 * few lines below that carry out its answers the way guest_seg.h does (open, give back, roll over), and the program by
 * calls in the order the interposer makes them (submission, timing event recorded, synchronize, reading). GPU work is
 * modelled by a busy-until time that a synchronize waits for. Each scenario runs in a child process of its own, so it
 * starts from the state a new process has.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "paod.h"
#include "pd_plan.h"

/* ---- what guest.c provides before including guest_auto.h -------------------------------------------------------- */
static uint64_t T;                               /* the fake clock (ns) */
static int held;                                 /* an automatic window is held */
static uint64_t serial, deadline, granted;       /* the window held (or last held) */
static uint64_t pd_now(void)
{
    return T;
}
uint64_t paod_window_remaining_ns(void)
{
    return held && deadline > T ? deadline - T : 0;
}
static pthread_mutex_t g_seg_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_auto_ev = 1;
#define API

#include "../guest_auto.h"

/* ---- the segmented mode, as guest_seg.h carries out the answers ------------------------------------------------- */
static uint64_t grant_ns = 30000000ull;          /* length of every window granted */
static uint32_t next_flags;                      /* report flags of the next window given back */
static int opened, closed;
static uint64_t gpu_until;                       /* the card is busy with our work until then */

static uint64_t fake_window(void)
{
    return held ? serial : 0;
}

static void w_open(void)
{
    held = 1;
    serial++;
    granted = grant_ns;
    deadline = T + grant_ns;
    auto_window_opened(T);
    opened++;
}

static void w_close(void)
{
    if (!held)
        return;
    T = T > gpu_until ? T : gpu_until;           /* seg_close is called with the card drained */
    held = 0;                                    /* (the serial of a window held no more is 0, as seg_window_serial) */
    /* given back after its deadline: the arbiter had taken the card back then (REVOKED), as a real report says */
    auto_window_closed(serial, next_flags | (T > deadline ? PAOD_WF_REVOKED : 0u), granted, T, deadline);
    next_flags = 0;
    closed++;
}

static void w_roll(int batch)
{
    T = T > gpu_until ? T : gpu_until;           /* seg_sync_current */
    if (batch)
        auto_batch_done(T);
    w_close();
    w_open();
    auto_batch_restart();
}

/* ---- the program, as the interposer reports it ------------------------------------------------------------------ */
static void submit(double ms)                    /* one kernel of `ms` */
{
    if (!held) {
        w_open();
        auto_submit_opened();
    } else {
        const int act = auto_submit(T, deadline);
        if (act == AUTO_ROLL || act == AUTO_ROLL_BATCH)
            w_roll(act == AUTO_ROLL_BATCH);
    }
    T += 5000;                                   /* the launch call */
    gpu_until = (gpu_until > T ? gpu_until : T) + (uint64_t)(ms * 1e6);
}

static void record(uintptr_t ev, uintptr_t stream)   /* cuEventRecord of a timing event */
{
    const int act = auto_before_record(ev, stream, held);
    if (act == AUTO_OPEN) {
        w_open();
        auto_batch_restart();
    } else if (act == AUTO_ROLL_BATCH) {
        w_roll(1);
    }
    auto_record_start(ev, stream);
    T += 2000;
    auto_record_end(ev, stream);
}

static void sync_ctx(void)
{
    T = T > gpu_until ? T : gpu_until;
    T += 3000;
    if (auto_after_sync(AUTO_SYNC_CTX, 0, held, 0) == AUTO_RELEASE)
        w_close();
}

static void reading(uintptr_t a, uintptr_t b, float ms)
{
    auto_reading(a, b, ms);
}

static uintptr_t new_event(void)
{
    static uintptr_t next = 0x1000;
    next += 0x40;
    tev_add(next);
    return next;
}

/* KernelBench's loop: new events every trial, an L2 flush, the kernel, a synchronize, the reading. */
static void kb_trial(double flush_ms, double kernel_ms, uintptr_t stream)
{
    const uintptr_t s = new_event(), e = new_event();
    sync_ctx();
    submit(flush_ms);
    record(s, stream);
    submit(kernel_ms);
    record(e, stream);
    sync_ctx();
    reading(s, e, (float)kernel_ms);
}

static void counts(uint64_t c[8])
{
    paod_trial_counts(c);
}

/* ---- checks ----------------------------------------------------------------------------------------------------- */
static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("    FAIL %s:%d: ", __func__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void setup(void)
{
    g_aenv.window = fake_window;
    auto_init(30.0);
    T = 1000000000ull;
}

/* Warm-up, then 100 trials of 2 ms: every trial found, none split, all clean once their windows are back, every reading
 * tied to its trial, several trials per window, the planner's estimate near the trial. */
static void s_kb_loop(void)
{
    setup();
    for (int i = 0; i < 5; i++) {                /* warm-up: no timing events yet */
        submit(2.0);
        sync_ctx();
    }
    CHECK(!g_ev_armed, "armed during the warm-up");
    const uint64_t m0 = paod_reading_mark();
    for (int i = 0; i < 100; i++)
        kb_trial(0.5, 2.0, 7);
    w_close();                                   /* (what paod_auto_settle does at the end) */
    uint64_t c[8];
    counts(c);
    CHECK(c[0] == 100 && c[1] == 100 && c[2] == 100 && c[3] == 0 && c[4] == 0 && c[5] == 100 && c[6] == 0 && c[7] == 0,
          "counts %llu %llu %llu %llu %llu %llu %llu %llu", (unsigned long long)c[0], (unsigned long long)c[1],
          (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
          (unsigned long long)c[6], (unsigned long long)c[7]);
    int8_t f[100];
    paod_reading_flags(m0, 100, f);
    int ones = 0;
    for (int i = 0; i < 100; i++)
        ones += f[i] == 1;
    CHECK(ones == 100, "%d of 100 readings flagged clean", ones);
    CHECK(opened >= 5 && opened <= 25, "%d windows for 100 trials of about 2.5 ms in 30 ms windows", opened);
    const double est = pd_plan_est(&g_ap);
    CHECK(est > 2.0 && est < 3.5, "planner estimate %.3f ms for trials of 2 ms (+ flush and calls)", est);
    printf("    100 trials, %d windows, estimate %.3f ms\n", opened, est);
}

/* A window taken back only at its deadline (REVOKED alone): a trial whose work was seen finished before the deadline is
 * clean, one that finished after it is not. */
static void s_revoked_deadline(void)
{
    setup();
    grant_ns = 10000000ull;                      /* 10 ms windows */
    kb_trial(0.2, 2.0, 7);                       /* arms timing; its window stays held */
    w_close();
    const uint64_t m0 = paod_reading_mark();
    kb_trial(0.2, 2.0, 7);                       /* opens a window and finishes well inside it */
    kb_trial(0.2, 9.0, 7);                       /* starts inside the same window, its work ends past the deadline: the
                                                  * window goes back at its synchronize, after the deadline (REVOKED) */
    w_close();
    int8_t f[2];
    paod_reading_flags(m0, 2, f);
    CHECK(f[0] == 1 && f[1] == 0, "flags %d %d (want 1 0)", f[0], f[1]);
}

/* Any breach of exclusivity, or pages moved: every trial of the window counts as not clean. */
static void s_breach_and_paged(void)
{
    setup();
    kb_trial(0.2, 1.0, 7);
    w_close();
    uint64_t m0 = paod_reading_mark();
    kb_trial(0.2, 1.0, 7);
    kb_trial(0.2, 1.0, 7);
    next_flags = PAOD_WF_HOSTACT;
    w_close();
    int8_t f[2];
    paod_reading_flags(m0, 2, f);
    CHECK(f[0] == 0 && f[1] == 0, "host work in the window: flags %d %d (want 0 0)", f[0], f[1]);
    m0 = paod_reading_mark();
    kb_trial(0.2, 1.0, 7);
    next_flags = PAOD_WF_PAGED;
    w_close();
    paod_reading_flags(m0, 1, f);
    CHECK(f[0] == 0, "pages moved: flag %d (want 0)", f[0]);
    m0 = paod_reading_mark();
    kb_trial(0.2, 1.0, 7);
    next_flags = PAOD_WF_CLOCKEVT;            /* informative only */
    w_close();
    paod_reading_flags(m0, 1, f);
    CHECK(f[0] == 1, "clock event only: flag %d (want 1)", f[0]);
}

/* A trial that outlasts its whole window is kept whole: the window is rolled over under it, and the trial is marked as
 * having run across two windows. */
static void s_split(void)
{
    setup();
    grant_ns = 10000000ull;
    kb_trial(0.2, 1.0, 7);
    w_close();
    const uint64_t m0 = paod_reading_mark();
    const uintptr_t s = new_event(), e = new_event();
    sync_ctx();
    record(s, 7);                                /* opens a window */
    const int before = opened;
    submit(4.0);
    T += 12000000ull;                            /* the program works on the CPU past the window's deadline */
    submit(4.0);                                 /* a submission of the open trial after the deadline: rolled over */
    CHECK(opened == before + 1, "window rolled over under the open trial (%d -> %d)", before, opened);
    record(e, 7);
    sync_ctx();
    reading(s, e, 8.0f);
    w_close();
    int8_t f[1];
    paod_reading_flags(m0, 1, f);
    uint64_t c[8];
    counts(c);
    CHECK(f[0] == 0 && c[4] >= 1, "split trial: flag %d (want 0), across two windows %llu", f[0], (unsigned long long)c[4]);
}

/* Two streams timing at once: both trials found and tied to their readings, no window change while either is open,
 * the overlap counted. */
static void s_overlap(void)
{
    setup();
    kb_trial(0.2, 1.0, 7);
    w_close();
    const uint64_t m0 = paod_reading_mark();
    const uintptr_t sa = new_event(), ea = new_event(), sb = new_event(), eb = new_event();
    sync_ctx();
    record(sa, 1);
    const int before = opened + closed;
    submit(1.0);
    record(sb, 2);
    submit(1.0);
    record(ea, 1);
    submit(0.0);                                 /* trial B still open */
    record(eb, 2);
    CHECK(opened + closed == before, "window changed while trials were open");
    sync_ctx();
    reading(sa, ea, 1.0f);
    reading(sb, eb, 1.0f);
    w_close();
    int8_t f[2];
    paod_reading_flags(m0, 2, f);
    CHECK(f[0] == 1 && f[1] == 1 && g_eo_overlaps == 1, "flags %d %d, overlaps %llu (want 1 1, 1)", f[0], f[1],
          (unsigned long long)g_eo_overlaps);
}

/* Two events with nothing between them are not a trial; a start whose end never comes on its stream is dropped after
 * two seconds; a reading on two events that were not a trial is "not known". */
static void s_not_trials(void)
{
    setup();
    kb_trial(0.2, 1.0, 7);
    w_close();
    uint64_t c0[8], c1[8];
    counts(c0);
    const uintptr_t s = new_event(), e = new_event();
    record(s, 7);
    record(e, 7);                                /* nothing submitted between: not a trial */
    const uint64_t m0 = paod_reading_mark();
    reading(s, e, 0.01f);
    counts(c1);
    CHECK(c1[0] == c0[0], "an empty pair was counted as a trial");
    int8_t f[1];
    paod_reading_flags(m0, 1, f);
    CHECK(f[0] == -1, "reading of an empty pair: flag %d (want -1)", f[0]);
    const uintptr_t lone = new_event();
    record(lone, 9);
    submit(1.0);
    CHECK(g_eo_n == 1, "the lone start is open");
    T += 2500000000ull;                          /* 2.5 s later */
    sync_ctx();                                  /* (ev_expire runs at synchronize and at the next start) */
    CHECK(g_eo_n == 0 && g_eo_stale == 1, "stale trial not dropped (open %d, stale %llu)", g_eo_n, (unsigned long long)g_eo_stale);
}

/* The end of the warm-up: a synchronize with little left of the window gives it back, so that the first trial gets a
 * fresh window before its preparation; with enough left it stays. */
static void s_warmup_release(void)
{
    setup();
    grant_ns = 10000000ull;
    submit(1.0);                                 /* opens a window */
    sync_ctx();
    CHECK(held, "window given back with 9 ms left");
    submit(4.0);
    sync_ctx();
    CHECK(!held && g_ev_sync_rel == 1, "with about 5 ms left the window should go back at the synchronize (held %d)", held);
}

/* After trials of 6 ms the planner asks for windows that fit them, and a window that cannot take one more trial is
 * given back at the synchronize instead of being kept. */
static void s_planner(void)
{
    setup();
    for (int i = 0; i < 20; i++)
        kb_trial(0.2, 6.0, 7);
    uint64_t want = 0, need = 0;
    int64_t tmo = 0;
    const int too_long = auto_request(60000000ull, &want, &need, &tmo);
    CHECK(!too_long && need >= 7000000ull && want >= need, "request want %.2f ms need %.2f ms for trials of 6 ms",
          (double)want / 1e6, (double)need / 1e6);
    CHECK(g_ev_sync_rel > 0, "no window was given back at a synchronize in 20 trials of 6 ms in 30 ms windows");
    printf("    request want %.2f ms, need %.2f ms; %llu windows given back at a synchronize\n", (double)want / 1e6,
           (double)need / 1e6, (unsigned long long)g_ev_sync_rel);
}

static const struct {
    const char *name;
    void (*fn)(void);
} SCEN[] = {
    { "KernelBench loop: trials found, clean, tied to readings", s_kb_loop },
    { "taken back at the deadline: finished before is clean", s_revoked_deadline },
    { "breach or pages moved: not clean; clock event: clean", s_breach_and_paged },
    { "trial outlasting its window: rolled over, not clean", s_split },
    { "two streams timing together: one window", s_overlap },
    { "empty pairs, lone starts, unknown readings", s_not_trials },
    { "end of the warm-up: window given back if little is left", s_warmup_release },
    { "planner: windows sized for the trials", s_planner },
};

int main(void)
{
    int bad = 0;
    for (size_t i = 0; i < sizeof SCEN / sizeof SCEN[0]; i++) {
        fflush(stdout);
        const pid_t p = fork();
        if (p == 0) {
            SCEN[i].fn();
            fflush(stdout);
            _exit(fails ? 1 : 0);
        }
        int st = 0;
        waitpid(p, &st, 0);
        const int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        printf("[%s] %s\n", ok ? "ok  " : "FAIL", SCEN[i].name);
        bad += !ok;
    }
    printf(bad ? "%d scenario(s) failed\n" : "ALL AUTO-WINDOWING UNIT CHECKS PASSED\n", bad);
    return bad ? 1 : 0;
}
