/* guest_auto.h: automatic windowing's view of a program's timed trials (PAOD_AUTO=1). Part of libpaod_guest.so,
 * included once by guest.c; tools/t_auto_unit.c includes it too and drives it without a card.
 *
 * It is told about the CUDA calls that matter for timing: timing events created and destroyed, events recorded on
 * streams, submissions, synchronize calls, readings of the time between two events. From them it finds the program's
 * timed trials (a trial runs from the record of a timing event on a stream to the record of another timing event on the
 * same stream), keeps a record per trial with the verdict of the window it ran in, and plans windows with the trial
 * runner's rules (pd_plan.h).
 *
 * It never opens or gives back a window. The segmented mode (guest_seg.h) asks it at each of those points what should
 * happen to the window and gets one of the AUTO_* answers below; it carries that out and says when a window was opened
 * (auto_window_opened) and given back, with its report (auto_window_closed). Everything here is called with g_seg_mu
 * held (the set of timing events has its own lock) and reads the clock, the time left in the window held now and that
 * window's serial through g_aenv, which is all it knows of the window.
 *
 * The includer provides, before including it: pd_now() and paod_window_remaining_ns() (the defaults of g_aenv),
 * g_seg_mu, g_auto_ev, the API macro, paod.h (report flags) and pd_plan.h.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* What the segmented mode is to do with the window. */
enum {
    AUTO_NONE = 0,       /* nothing */
    AUTO_OPEN,           /* no window is held: open one */
    AUTO_ROLL,           /* give the window back and open the next one (a trial that outlasted its window runs on) */
    AUTO_ROLL_BATCH,     /* the same, after auto_batch_done(): the trials since the last synchronize are accounted */
    AUTO_RELEASE,        /* give the window back */
    AUTO_NOT_MINE,       /* no timed trials are known: the segmented mode's own rules apply */
};

/* Kinds of synchronize calls. */
enum { AUTO_SYNC_CTX = 1, AUTO_SYNC_STREAM, AUTO_SYNC_EVENT };

struct auto_env {
    uint64_t (*now)(void);           /* the clock (pd_now) */
    uint64_t (*remaining)(void);     /* time left in the window held now, 0 if none (paod_window_remaining_ns) */
    uint64_t (*window)(void);        /* serial of the automatic window held now, 0 if none (guest_seg.h) */
};
static uint64_t auto_no_window(void)
{
    return 0;
}
static struct auto_env g_aenv = { pd_now, paod_window_remaining_ns, auto_no_window };

/* ---- timing events ---------------------------------------------------------------------------------------------- *
 * Events created with timing (cuEventCreate without CU_EVENT_DISABLE_TIMING): an open-addressing set. */
#define TEV_N 4096
static uintptr_t g_tev[TEV_N];                   /* 0 empty, 1 tombstone, else live timing-enabled CUevent */
static pthread_mutex_t g_tev_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_tev_live;

static void tev_add(uintptr_t ev)
{
    if (ev <= 1)
        return;
    pthread_mutex_lock(&g_tev_mu);
    unsigned h = (unsigned)((ev >> 4) * 2654435761u) % TEV_N, first_tomb = TEV_N;
    for (unsigned n = 0; n < TEV_N; n++) {
        unsigned i = (h + n) % TEV_N;
        if (g_tev[i] == ev) {
            pthread_mutex_unlock(&g_tev_mu);
            return;
        }
        if (g_tev[i] == 1 && first_tomb == TEV_N)
            first_tomb = i;
        if (g_tev[i] == 0) {
            g_tev[first_tomb != TEV_N ? first_tomb : i] = ev;
            g_tev_live++;
            pthread_mutex_unlock(&g_tev_mu);
            return;
        }
    }
    if (first_tomb != TEV_N) {
        g_tev[first_tomb] = ev;
        g_tev_live++;
    }
    pthread_mutex_unlock(&g_tev_mu);
}

static void tev_del(uintptr_t ev)
{
    if (ev <= 1)
        return;
    pthread_mutex_lock(&g_tev_mu);
    unsigned h = (unsigned)((ev >> 4) * 2654435761u) % TEV_N;
    for (unsigned n = 0; n < TEV_N; n++) {
        unsigned i = (h + n) % TEV_N;
        if (g_tev[i] == 0)
            break;
        if (g_tev[i] == ev) {
            g_tev[i] = 1;
            if (g_tev_live)
                g_tev_live--;
            break;
        }
    }
    pthread_mutex_unlock(&g_tev_mu);
}

static int tev_has(uintptr_t ev)
{
    if (ev <= 1)
        return 0;
    pthread_mutex_lock(&g_tev_mu);
    unsigned h = (unsigned)((ev >> 4) * 2654435761u) % TEV_N;
    int found = 0;
    for (unsigned n = 0; n < TEV_N; n++) {
        unsigned i = (h + n) % TEV_N;
        if (g_tev[i] == 0)
            break;
        if (g_tev[i] == ev) {
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_tev_mu);
    return found;
}

/* ---- trials open now and the planner -------------------------------------------------------------------------- *
 * Before timing starts (warm-up, checks), the program's GPU work stays inside automatic windows. Once a [s.record(), GPU
 * work, e.record()] pair has been seen, trials are never split mid-pair; a window is opened or rolled over before the
 * work that prepares a trial (an L2 flush such as dummy.fill_(42)), so that s.record() never waits on an empty stream.
 * Trials open now, at most one per stream: a trial runs from the record of a timing event on a stream to the next record
 * of a different timing event on the same stream (PyTorch records both events of a pair on the current stream). Several
 * open at once means timed sections overlap (threads or streams timing together): they are kept in one window together
 * - no window is rolled over, given back or opened while any trial is open. */
static int g_ev_armed;                           /* 1 once a timed [s, work, e] pair has completed */
#define EV_OPEN_N 32
struct ev_open {
    uintptr_t stream, start;
    uint64_t t0, submits;                        /* when it started; submissions while it was open */
    int64_t tr;                                  /* its record (-1: none) */
};
static struct ev_open g_eo[EV_OPEN_N];
static int g_eo_n;                               /* trials open now */
static uint64_t g_eo_overlaps, g_eo_stale;       /* starts while another trial was open; trials never closed */
static int g_eo_overlap_warned, g_eo_stale_warned;
static uint64_t g_ev_pre_submits;                /* submissions since the last end event or synchronize (e.g. L2 flush) */
static uint64_t g_ev_batch_t0;                   /* start of the GPU work since the last synchronize or window */
static uint64_t g_ev_batch_n;                    /* timed pairs completed since g_ev_batch_t0 */
static uint64_t g_ev_trial_ns;                   /* the planner's estimate of one trial (ns), for paod_auto_info */
static struct pd_plan g_ap;                     /* window planning of automatic windowing: the trial runner's rules */
static uint64_t g_ev_trials_total, g_ev_sync_rel;
static uint64_t g_ev_windows, g_ev_bad;          /* windows used and breached/revoked once timing is armed */
static int g_ev_last_clean = 1;                  /* 1 if the window of the most recent trial was clean */

/* ---- per-trial records ---------------------------------------------------------------------------------------- *
 * Every timed trial found from CUDA events gets a record: its two events, the automatic window(s) it ran in and, once
 * that window's report is in, whether it was clean: the window was exclusive (no breach flag), nothing of the process
 * was paged in it, and the trial did not run across two windows. A reading the program takes with cuEventElapsedTime
 * on a trial's two events is tied to the record, so it can be told afterwards which readings came from windows that
 * were not clean. The readings the program gets are not changed. It can ask (paod_reading_flags; a harness wrapper
 * such as paod_kb's re-runs those trials), PAOD_TRIAL_LOG=FILE appends one JSON line per trial, and a line on
 * stderr at exit says how many were not clean. */
#define TR_N 65536u
#define RD_N 65536u
struct trial_rec {
    uint64_t idx;                                /* trial number + 1 (0: slot unused or not a trial) */
    uintptr_t start_ev, end_ev, stream;
    uint64_t t_open, t_close;                    /* when its start and end events were recorded */
    uint64_t win_open, win_close;                /* serial of the automatic window held then (0: none) */
    uint64_t win_t0, win_t1;                     /* grant and release of the window it ended in */
    uint64_t t_done;                             /* a synchronize covering its work returned (0: not seen) */
    int64_t reading;                             /* number of the reading taken on its two events, -1 none yet */
    float ms;                                    /* that reading, as the program got it */
    uint32_t flags;                              /* report flags of the window it ended in */
    uint8_t state;                               /* 1 open, 2 ended (waiting for its window's report), 3 final */
    uint8_t clean, split, logged;
};
static struct trial_rec *g_tr;
static int64_t *g_rd;                            /* reading number -> trial number (-1: not a trial seen here) */
static uint64_t g_tr_n, g_rd_n, g_tr_lo;         /* trials opened, readings taken, first trial not final yet */
static uint64_t g_tr_final, g_tr_unclean, g_tr_split, g_tr_empty, g_rd_unclean;
static uint64_t g_win_t0;                        /* grant of the automatic window held now */
static FILE *g_tr_log;
static int g_tr_log_tried;

static int tr_alloc(void)
{
    if (g_tr)
        return 0;
    g_tr = calloc(TR_N, sizeof *g_tr);
    g_rd = malloc(RD_N * sizeof *g_rd);
    if (!g_tr || !g_rd) {
        free(g_tr);
        free(g_rd);
        g_tr = NULL;
        g_rd = NULL;
        return -1;
    }
    return 0;
}

static void tr_log_rec(struct trial_rec *t)
{
    if (t->logged)
        return;
    if (!g_tr_log_tried) {
        g_tr_log_tried = 1;
        const char *p = getenv("PAOD_TRIAL_LOG");
        if (p && *p && (g_tr_log = fopen(p, "a")) != NULL)
            setvbuf(g_tr_log, NULL, _IOLBF, 0);
    }
    if (!g_tr_log)
        return;
    t->logged = 1;
    fprintf(g_tr_log, "{\"pid\": %d, \"trial\": %llu, \"reading\": %lld, \"ms\": %.5f, \"clean\": %d, \"split\": %d, "
            "\"flags\": %u, \"window\": %llu, \"t_open\": %llu, \"t_close\": %llu, \"t_done\": %llu, "
            "\"win_t0\": %llu, \"win_t1\": %llu}\n",
            (int)getpid(), (unsigned long long)(t->idx - 1), (long long)t->reading, t->reading >= 0 ? (double)t->ms : -1.0,
            t->clean, t->split, t->flags, (unsigned long long)t->win_close, (unsigned long long)t->t_open,
            (unsigned long long)t->t_close, (unsigned long long)t->t_done, (unsigned long long)t->win_t0,
            (unsigned long long)t->win_t1);
}

static void tr_finalize(struct trial_rec *t, uint32_t flags, uint64_t t1, uint64_t deadline)
{
    t->flags = flags;
    t->win_t1 = t1;
    if ((flags & (PAOD_WF_BREACH | PAOD_WF_PAGED | PAOD_WF_ARRIVAL)) == PAOD_WF_REVOKED && deadline)
        /* Only taken back at the deadline (the guest released late): the gate reopened then, so a trial whose work was
         * seen finished before it ran alone. A breach by a host, a host joining or leaving, paging, or an early take-back
         * for the service have no time the guest knows: every trial of such a window counts as not clean. */
        t->clean = !t->split && t->t_done && t->t_done <= deadline;
    else
        t->clean = !(flags & (PAOD_WF_BREACH | PAOD_WF_PAGED)) && !t->split;
    t->state = 3;
    g_tr_final++;
    if (!t->clean)
        g_tr_unclean++;
    if (t->split)
        g_tr_split++;
    if (t->reading >= 0) {
        if (!t->clean)
            g_rd_unclean++;
        tr_log_rec(t);
    }
}

/* The automatic window `win` (granted at g_win_t0) has been given back with report flags `flags`. */
static void tr_window_closed(uint64_t win, uint32_t flags, uint64_t t1, uint64_t deadline)
{
    if (!g_tr || !win)
        return;
    if (g_tr_n - g_tr_lo > TR_N)
        g_tr_lo = g_tr_n - TR_N;                 /* records overwritten before they were final */
    for (uint64_t i = g_tr_lo; i < g_tr_n; i++) {
        struct trial_rec *t = &g_tr[i % TR_N];
        if (t->idx != i + 1)
            continue;
        if (t->state == 1 && t->win_open == win)
            t->split = 1;                        /* still running when its window ended */
        else if (t->state == 2 && t->win_close == win)
            tr_finalize(t, flags, t1, deadline);
    }
    while (g_tr_lo < g_tr_n) {
        const struct trial_rec *t = &g_tr[g_tr_lo % TR_N];
        if (t->idx == g_tr_lo + 1 && t->state != 3)
            break;
        g_tr_lo++;
    }
}

static int64_t tr_open(uintptr_t ev, uintptr_t stream, uint64_t now)
{
    if (tr_alloc() != 0)
        return -1;
    const uint64_t i = g_tr_n++;
    struct trial_rec *t = &g_tr[i % TR_N];
    memset(t, 0, sizeof *t);
    t->idx = i + 1;
    t->start_ev = ev;
    t->stream = stream;
    t->t_open = now;
    t->win_open = g_aenv.window();
    t->win_t0 = g_win_t0;
    t->reading = -1;
    t->state = 1;
    return (int64_t)i;
}

/* A trial whose end was never seen on its stream: it is not counted as a trial. */
static void tr_drop(int64_t tr)
{
    if (!g_tr || tr < 0)
        return;
    struct trial_rec *t = &g_tr[(uint64_t)tr % TR_N];
    if (t->idx == (uint64_t)tr + 1 && t->state == 1) {
        t->idx = 0;
        t->state = 0;
        g_tr_empty++;
    }
}

/* Trial `tr` ended (its end event was recorded). `real`: GPU work was submitted between its two events. */
static void tr_close(int64_t tr, uintptr_t ev, uint64_t now, int real)
{
    if (!g_tr || tr < 0)
        return;
    struct trial_rec *t = &g_tr[(uint64_t)tr % TR_N];
    if (t->idx != (uint64_t)tr + 1 || t->state != 1)
        return;
    if (!real) {                                 /* two events with nothing between them: not a trial */
        t->idx = 0;
        t->state = 0;
        g_tr_empty++;
        return;
    }
    t->end_ev = ev;
    t->t_close = now;
    t->win_close = g_aenv.window();
    if (t->win_close != t->win_open)
        t->split = 1;
    t->state = 2;
    if (!t->win_close) {                         /* ended with no window held: it did not run alone */
        t->split = 1;
        tr_finalize(t, 0, now, 0);
    }
}

static int ev_find(uintptr_t stream)
{
    for (int i = 0; i < g_eo_n; i++)
        if (g_eo[i].stream == stream)
            return i;
    return -1;
}

static void ev_remove(int i)
{
    g_eo[i] = g_eo[--g_eo_n];
}

static void ev_count_submit(void)                /* a submission while trials are open belongs to them */
{
    for (int i = 0; i < g_eo_n; i++)
        g_eo[i].submits++;
}

/* Trials open for over two seconds: their end event was never recorded on their stream (a pair recorded on two
 * streams, or a start without an end). They would keep every window from being changed; drop them. */
static void ev_expire(uint64_t now)
{
    for (int i = 0; i < g_eo_n;) {
        if (now - g_eo[i].t0 > 2000000000ull) {
            tr_drop(g_eo[i].tr);
            ev_remove(i);
            g_eo_stale++;
            if (!g_eo_stale_warned) {
                g_eo_stale_warned = 1;
                fprintf(stderr, "paod: a timed section started on a stream was not ended on it within 2 s (two "
                        "events of a pair recorded on different streams?); it is not counted as a trial\n");
            }
        } else {
            i++;
        }
    }
}

/* A synchronize returned (kind AUTO_SYNC_*, on stream or event `a0`): trials that had ended and are covered by it have
 * finished their work by now. */
static void tr_synced(int kind, uintptr_t a0, uint64_t now)
{
    if (!g_tr)
        return;
    for (uint64_t i = g_tr_lo; i < g_tr_n; i++) {
        struct trial_rec *t = &g_tr[i % TR_N];
        if (t->idx != i + 1 || t->state != 2 || t->t_done)
            continue;
        if (kind == AUTO_SYNC_CTX || (kind == AUTO_SYNC_STREAM && t->stream == a0)
            || (kind == AUTO_SYNC_EVENT && t->end_ev == a0))
            t->t_done = now;
    }
}

/* The program read the time between two timing events (`ms`, as it got it). */
static void tr_reading(uintptr_t a, uintptr_t b, float ms)
{
    if (tr_alloc() != 0)
        return;
    int64_t found = -1;
    for (uint64_t k = 0; k < 4096 && k < g_tr_n; k++) {
        const uint64_t i = g_tr_n - 1 - k;
        const struct trial_rec *t = &g_tr[i % TR_N];
        if (t->idx == i + 1 && t->state >= 2 && t->start_ev == a && t->end_ev == b && t->reading < 0) {
            found = (int64_t)i;
            break;
        }
    }
    const uint64_t r = g_rd_n++;
    g_rd[r % RD_N] = found;
    if (found < 0)
        return;
    struct trial_rec *t = &g_tr[(uint64_t)found % TR_N];
    t->reading = (int64_t)r;
    t->ms = ms;
    if (t->state == 3) {
        if (!t->clean)
            g_rd_unclean++;
        tr_log_rec(t);
    }
}

/* Automatic windowing sizes its windows and decides whether one more trial fits with the same rules as the trial
 * runner (pd_plan.h): one copy of them. A trial's wall time runs from the first submission of a batch of trials to
 * the synchronize that ends it (a loop that synchronizes after every trial gives one trial per batch). */
static int ap_may_start(void)
{
    return pd_plan_may_start(&g_ap, (double)g_aenv.remaining() / 1e6);
}

static void ap_trials(uint64_t t0, uint64_t n, uint64_t now)   /* n trials finished between t0 and now */
{
    if (!n || !t0 || now <= t0)
        return;
    const double each = (double)(now - t0) / 1e6 / (double)n;
    for (uint64_t i = 0; i < n; i++)
        pd_plan_trial(&g_ap, each);
    g_ev_trial_ns = (uint64_t)(pd_plan_est(&g_ap) * 1e6);
}

/* ---- the interface to the segmented mode ---------------------------------------------------------------------- */

static void auto_init(double want_ms)
{
    pd_plan_init(&g_ap, want_ms, 0.0, 1.25, 0.5, 2.0, 1 << 30, 0.0);
}

/* Timed trials are known (or one is open): windows are sized by the planner, see auto_request. */
static int auto_timing(void)
{
    return g_ev_armed || g_eo_n > 0;
}

/* The window to ask for next, for timed trials (mw: the longest window the arbiter grants): want, shortest acceptable,
 * how long to wait. Returns 1 if one trial does not fit even the longest window (take the longest one that comes). */
static int auto_request(uint64_t mw, uint64_t *want, uint64_t *need, int64_t *timeout_ns)
{
    double ask = 0.0, fl = 0.0, tmo = 0.0;      /* (set by the planner whenever it returns 0 or TOO_LONG) */
    g_ap.max_win = (double)mw / 1e6;
    const int e = pd_plan_request(&g_ap, &ask, &fl, &tmo);
    g_ap.err = 0;                                  /* the program goes on whatever happens: never give up */
    if (e == PD_PLAN_ERR_TOO_LONG) {
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "paod: automatic windowing: one trial needs about %.1f ms alone, the longest window "
                    "is %.1f ms; trials like that run past the end of their window\n", g_ap.err_a, g_ap.err_b);
        }
        return 1;
    }
    uint64_t w = (uint64_t)(ask * 1e6), n = (uint64_t)(fl * 1e6);
    if (mw && w > mw)
        w = mw;
    if (n > w)
        n = w;
    *want = w;
    *need = n;
    *timeout_ns = (int64_t)(tmo * 1e9);
    return 0;
}

/* The window asked for with auto_request did not come within its wait (rc): the next request is smaller. */
static void auto_not_granted(int rc)
{
    pd_plan_not_granted(&g_ap, rc);
    g_ap.err = 0;
}

/* An automatic window was granted (at grant_ns). */
static void auto_window_opened(uint64_t grant_ns)
{
    g_win_t0 = grant_ns;
    if (auto_timing())
        g_ev_windows++;
    g_ev_last_clean = 1;
}

/* The automatic window `win` (granted_ns long, deadline at `deadline`) was given back at `now` with report flags
 * `flags`: the trials that ended in it get its verdict; what it says about them goes to the planner as for the trial
 * runner (clean ones join the estimate, an overrun bounds it, an empty window asks for more next time). */
static void auto_window_closed(uint64_t win, uint32_t flags, uint64_t granted_ns, uint64_t now, uint64_t deadline)
{
    tr_window_closed(win, flags, now, deadline);
    if (flags & ~(uint32_t)(PAOD_WF_CLOCKEVT | PAOD_WF_PAGED)) {
        if (auto_timing())
            g_ev_bad++;
        g_ev_last_clean = 0;
    }
    if (flags & PAOD_WF_PAGED)
        g_ev_last_clean = 0;
    if (__atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE) && g_ev_armed) {
        pd_plan_window_done(&g_ap, flags, (double)granted_ns / 1e6, 1);
        g_ap.err = 0;
        g_ev_trial_ns = (uint64_t)(pd_plan_est(&g_ap) * 1e6);
    }
}

/* May the window be given back because the program is idle? Not while a trial is open, nor between the work that
 * prepares a trial and its start event. */
static int auto_may_release(void)
{
    return g_eo_n == 0 && (!g_ev_armed || g_ev_pre_submits == 0);
}

static int auto_trials_open(void)
{
    return g_eo_n > 0;
}

/* The trials since the last synchronize or window are over (`now`: the card has just been drained). */
static void auto_batch_done(uint64_t now)
{
    ap_trials(g_ev_batch_t0, g_ev_batch_n, now);
}

/* A new window was opened for the trials: their batch starts now. */
static void auto_batch_restart(void)
{
    g_ev_batch_t0 = g_aenv.now();
    g_ev_batch_n = 0;
}

/* The program submits work and the segmented mode has just opened a window for it (none was held). */
static void auto_submit_opened(void)
{
    g_ev_batch_n = 0;
    if (g_eo_n > 0) {
        g_ev_batch_t0 = g_aenv.now();
        ev_count_submit();
    } else if (g_ev_armed) {
        g_ev_batch_t0 = g_aenv.now();
        g_ev_pre_submits = 1;
    } else {
        g_ev_batch_t0 = 0;
        g_ev_pre_submits = 0;
    }
}

/* The program submits work inside the automatic window it holds (t_enter: when the call came in; deadline: the
 * window's). AUTO_ROLL: a trial is open and the window is over (the trial is kept whole unless it outlasts a whole
 * window: it runs on into the next one); AUTO_ROLL_BATCH: work that prepares a trial that would not fit what is left;
 * AUTO_NONE: go on; AUTO_NOT_MINE: no timed trials are known. */
static int auto_submit(uint64_t t_enter, uint64_t deadline)
{
    if (g_eo_n > 0) {
        ev_count_submit();
        return t_enter >= deadline ? AUTO_ROLL : AUTO_NONE;
    }
    if (!g_ev_armed)
        return AUTO_NOT_MINE;
    int act = AUTO_NONE;
    if (g_ev_pre_submits == 0) {
        if (!ap_may_start())                     /* the next trial does not fit what is left: a new window first */
            act = AUTO_ROLL_BATCH;
        else if (g_ev_batch_t0 == 0)
            g_ev_batch_t0 = t_enter;
    }
    g_ev_pre_submits++;
    return act;
}

/* The program is about to record timing event `ev` on `stream` (held: an automatic window is held). If that starts a
 * trial while no other is open and nothing prepared it, the window may have to change first: AUTO_OPEN (none is held),
 * AUTO_ROLL_BATCH (the trial would not fit what is left). Call auto_record_start() once that is done. */
static int auto_before_record(uintptr_t ev, uintptr_t stream, int held)
{
    (void)ev;
    ev_expire(g_aenv.now());
    if (ev_find(stream) >= 0 || g_eo_n >= EV_OPEN_N || g_eo_n > 0 || g_ev_pre_submits != 0)
        return AUTO_NONE;
    if (!held)
        return AUTO_OPEN;
    if (g_ev_armed && !ap_may_start())
        return AUTO_ROLL_BATCH;
    if (g_ev_batch_t0 == 0)
        g_ev_batch_t0 = g_aenv.now();
    return AUTO_NONE;
}

/* Timing event `ev` is being recorded on `stream`: a trial starts there, or the open one starts again. */
static void auto_record_start(uintptr_t ev, uintptr_t stream)
{
    const int k = ev_find(stream);
    if (k < 0 && g_eo_n < EV_OPEN_N) {
        if (g_eo_n > 0) {
            g_eo_overlaps++;
            if (!g_eo_overlap_warned) {
                g_eo_overlap_warned = 1;
                fprintf(stderr, "paod: timed sections overlap on several streams; they are kept in one window "
                        "together, and each one's time includes the others' work\n");
            }
        }
        struct ev_open *o = &g_eo[g_eo_n++];
        o->stream = stream;
        o->start = ev;
        o->t0 = g_aenv.now();
        o->submits = 0;
        o->tr = tr_open(ev, stream, o->t0);
    } else if (k >= 0 && ev == g_eo[k].start) {
        g_eo[k].submits = 0;                     /* the start event recorded again: the trial starts now */
        g_eo[k].t0 = g_aenv.now();
        if (g_tr && g_eo[k].tr >= 0)
            g_tr[(uint64_t)g_eo[k].tr % TR_N].t_open = g_eo[k].t0;
    }
}

/* Timing event `ev` was recorded on `stream`: a trial open there with another start event ends. */
static void auto_record_end(uintptr_t ev, uintptr_t stream)
{
    const int k = ev_find(stream);
    if (k < 0 || ev == g_eo[k].start)
        return;
    const uint64_t submits = g_eo[k].submits;
    tr_close(g_eo[k].tr, ev, g_aenv.now(), submits >= 1);
    ev_remove(k);
    if (g_eo_n == 0)
        g_ev_pre_submits = 0;
    if (submits >= 1) {
        if (!g_ev_armed)
            g_ev_armed = 1;                      /* the first trial's own measurement sets the estimate (not the warm-up) */
        g_ev_batch_n++;
        g_ev_trials_total++;
    }
}

/* A synchronize call returned (kind AUTO_SYNC_*, on stream or event `a0`; held: an automatic window is held; chunk_ns:
 * the longest recent chunk of the segmented mode). AUTO_RELEASE: give the window back now - the caller's synchronize
 * has drained the card - so that the next trial opens its window before the work that prepares it. */
static int auto_after_sync(int kind, uintptr_t a0, int held, uint64_t chunk_ns)
{
    tr_synced(kind, a0, g_aenv.now());
    ev_expire(g_aenv.now());
    g_ev_pre_submits = 0;
    if (g_ev_armed && held) {
        /* the trials of the batch that just finished, also one that overran (the planner treats it as the trial runner
         * does: it bounds the estimate, it does not join it) */
        ap_trials(g_ev_batch_t0, g_ev_batch_n, g_aenv.now());
        g_ev_batch_n = 0;
        g_ev_batch_t0 = 0;
        if (g_eo_n == 0 && !ap_may_start()) {    /* not while another thread's or stream's trial is open */
            g_ev_sync_rel++;
            return AUTO_RELEASE;
        }
    } else if (!g_ev_armed && g_eo_n == 0 && held) {
        /* the end of the warm-up: if little is left of its window, the first trial gets a fresh one before its
         * preparation */
        uint64_t floor = chunk_ns + chunk_ns / 4 + 600000ull;
        if (floor < 6000000ull)
            floor = 6000000ull;
        if (g_aenv.remaining() < floor) {
            g_ev_sync_rel++;
            return AUTO_RELEASE;
        }
    }
    return AUTO_NONE;
}

/* The program read the time between timing events a and b. */
static void auto_reading(uintptr_t a, uintptr_t b, float ms)
{
    tr_reading(a, b, ms);
}

/* ---- the program's view (paod.h) ----------------------------------------------------------------------------- */

/* Per-trial records of automatic windowing: out[0] trials found, [1] of them with their window's report, [2] clean,
 * [3] not clean, [4] run across two windows, [5] readings taken on two timing events, [6] of those, readings of trials
 * that were not clean, [7] trials still waiting for their window's report. */
API void paod_trial_counts(uint64_t out[8])
{
    memset(out, 0, 8 * sizeof out[0]);
    pthread_mutex_lock(&g_seg_mu);
    out[0] = g_tr_n - g_tr_empty;
    out[1] = g_tr_final;
    out[2] = g_tr_final - g_tr_unclean;
    out[3] = g_tr_unclean;
    out[4] = g_tr_split;
    out[5] = g_rd_n;
    out[6] = g_rd_unclean;
    out[7] = g_tr_n - g_tr_empty - g_tr_final;
    pthread_mutex_unlock(&g_seg_mu);
}

/* Number of readings taken so far: readings are numbered in the order the program takes them. */
API uint64_t paod_reading_mark(void)
{
    pthread_mutex_lock(&g_seg_mu);
    const uint64_t v = g_rd_n;
    pthread_mutex_unlock(&g_seg_mu);
    return v;
}

/* For readings from .. from+n-1: out[k] = 1 its trial ran in a clean window, 0 it did not, -1 not known yet (the
 * window has not been given back, or the two events were not a trial found here), -2 too old or not taken yet. */
API int paod_reading_flags(uint64_t from, uint64_t n, int8_t *out)
{
    pthread_mutex_lock(&g_seg_mu);
    for (uint64_t k = 0; k < n; k++) {
        const uint64_t r = from + k;
        int8_t v = -2;
        if (g_rd && r < g_rd_n && g_rd_n - r <= RD_N) {
            const int64_t ti = g_rd[r % RD_N];
            if (ti < 0) {
                v = -1;
            } else {
                const struct trial_rec *t = &g_tr[(uint64_t)ti % TR_N];
                v = t->idx != (uint64_t)ti + 1 ? -2 : t->state != 3 ? -1 : (int8_t)t->clean;
            }
        }
        out[k] = v;
    }
    pthread_mutex_unlock(&g_seg_mu);
    return (int)n;
}

API void paod_auto_info(uint64_t out[8])
{
    memset(out, 0, 8 * sizeof out[0]);
    pthread_mutex_lock(&g_seg_mu);
    out[0] = (uint64_t)__atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE);
    out[1] = (uint64_t)g_ev_armed;
    out[2] = g_ev_trials_total;
    out[3] = g_ev_trial_ns;
    out[5] = g_ev_sync_rel;
    out[6] = g_ev_windows;
    out[7] = g_ev_bad;
    pthread_mutex_unlock(&g_seg_mu);
    pthread_mutex_lock(&g_tev_mu);
    out[4] = g_tev_live;
    pthread_mutex_unlock(&g_tev_mu);
}

/* At exit: the trials whose reading was never taken still go to the log, and one line on stderr if any trial was not
 * clean, is still waiting for its report, or a log was asked for. (No lock if another thread holds it at exit.) */
static void tr_exit_summary(void)
{
    if (!g_tr || g_tr_n == g_tr_empty)
        return;
    const int locked = pthread_mutex_trylock(&g_seg_mu) == 0;
    for (uint64_t i = g_tr_n > TR_N ? g_tr_n - TR_N : 0; i < g_tr_n; i++) {
        struct trial_rec *t = &g_tr[i % TR_N];
        if (t->idx == i + 1 && t->state == 3 && !t->logged)
            tr_log_rec(t);
    }
    const uint64_t found = g_tr_n - g_tr_empty, waiting = found - g_tr_final;
    if (g_tr_unclean || waiting || g_tr_log)
        fprintf(stderr, "paod: %llu timed trials found from CUDA events; %llu ran in windows that were not clean "
                "(%llu of the %llu readings taken), %llu ran across two windows, %llu had no window report at exit%s%s\n",
                (unsigned long long)found, (unsigned long long)g_tr_unclean, (unsigned long long)g_rd_unclean,
                (unsigned long long)g_rd_n, (unsigned long long)g_tr_split, (unsigned long long)waiting,
                g_tr_log ? "; one line per trial in " : "", g_tr_log ? getenv("PAOD_TRIAL_LOG") : "");
    if (g_tr_log)
        fflush(g_tr_log);
    if (locked)
        pthread_mutex_unlock(&g_seg_mu);
}
