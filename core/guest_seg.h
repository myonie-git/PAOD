/* guest_seg.h: segmented mode (PAOD_SEGMENT=1, and PAOD_AUTO=1 with automatic windowing). Part of
 * libpaod_guest.so, included once by guest.c after guest_auto.h.
 *
 * The program does not ask for windows. Every call that puts work on the card first makes sure the process holds
 * a window; when the window is about to end, the caller waits here, between two submissions of its own, until the
 * next window. Two things make that safe:
 *   - what is queued on the card is bounded: after every `k` submissions the context is synchronized (a chunk); k
 *     follows the measured chunk time towards PAOD_SEGMENT_CHUNK_MS, so a window never ends with more than about
 *     one chunk of our work still to run;
 *   - before a new chunk starts, the time left in the window must cover a chunk; otherwise the window is given back
 *     (the card is empty then) and the next one awaited.
 * The time spent waiting for a window is added to g_seg_paused: the program's GPU clock stood still.
 *
 * With automatic windowing, the program's timed trials decide instead of chunks: at each submission, timing event,
 * synchronize and reading this file asks guest_auto.h what to do with the window and carries it out, and windows for
 * timed trials are sized by its planner. Windows are opened and given back only here (seg_open, seg_close); the state
 * of both files is under g_seg_mu. */
static uint64_t g_seg_paused;                    /* ns waited for windows */
static uint64_t g_seg_want_ns, g_seg_chunk_ns = 4000000ull;
static unsigned g_seg_k = 4, g_seg_cnt;
static uint64_t g_seg_t0, g_seg_d;               /* start of the chunk; the longest of the recent chunks */
static uint64_t g_seg_ds[8];                     /* the last eight chunk durations */
static unsigned g_seg_nd;
static uint64_t g_seg_ds_o[8], g_seg_d_o;        /* the same three as they were when the window held now was granted */
static unsigned g_seg_nd_o;
static uint64_t g_seg_tlim;                      /* a chunk also ends after this long (follows the queue depth) */
static uint64_t g_seg_windows, g_seg_bad, g_seg_chunks, g_seg_idle_rel, g_seg_paged;
static int g_seg_clock;                          /* also correct clock_gettime */
static uint64_t g_seg_last;                      /* when the last submitting call of the process returned */
static int g_seg_in;                             /* threads inside submitting calls */
static uint64_t g_seg_idle_ns = 2000000ull;      /* a window is given back after this long without a submission */
static void *seg_idle_thread(void *arg);
static int g_explicit;                           /* segmented mode: the window held now was asked for by the program itself */

/* Serial of the automatic window held now (0: none), for guest_auto.h's records. */
static uint64_t seg_window_serial(void)
{
    return __atomic_load_n(&g_held, __ATOMIC_ACQUIRE) ? g_seg_windows : 0;
}

/* Wait for what the calling thread's context has queued. */
static void seg_sync_current(void)
{
    void *cur = NULL;
    if (pd_cuCtxGetCurrent && pd_cuCtxSynchronize && pd_cuCtxGetCurrent(&cur) == 0 && cur)
        pd_cuCtxSynchronize();
}

/* Wait for what every context of the process has queued; the calling thread keeps its current context. */
static void seg_sync_all(void)
{
    void *cur = NULL;
    const int have = pd_cuCtxGetCurrent && pd_cuCtxGetCurrent(&cur) == 0 && cur;
    if (pd_ready > 0 && pd_cuCtxSetCurrent && pd_cuCtxSynchronize) {
        pthread_mutex_lock(&pd_ctx_mu);
        for (int i = 0; i < pd_nctx; i++)
            if (!pd_ctx[i].dead && pd_cuCtxSetCurrent(pd_ctx[i].ctx) == 0)
                pd_cuCtxSynchronize();
        pthread_mutex_unlock(&pd_ctx_mu);
        pd_cuCtxSetCurrent(have ? cur : NULL);
    }
}

static void seg_init(void)
{
    const char *a = getenv("PAOD_AUTO");
    const char *e = getenv("PAOD_SEGMENT");
    const int auto_req = a && a[0] == '1';
    const int seg_req = e && e[0] == '1';
    if (!auto_req && !seg_req)
        return;
    const char *ae = getenv("PAOD_AUTO_EVENT");
    const int ev_on = auto_req || !(ae && ae[0] == '0');
    if ((e = getenv("PAOD_SEGMENT_WANT_MS")) && atof(e) > 0)
        g_seg_want_ns = (uint64_t)(atof(e) * 1e6);
    if ((e = getenv("PAOD_SEGMENT_CHUNK_MS")) && atof(e) > 0)
        g_seg_chunk_ns = (uint64_t)(atof(e) * 1e6);
    if ((e = getenv("PAOD_SEGMENT_CLOCK")) && e[0] == '1')
        g_seg_clock = 1;
    if ((e = getenv("PAOD_SEGMENT_IDLE_MS")))
        g_seg_idle_ns = (uint64_t)(atof(e) * 1e6);   /* 0: keep the window until its deadline */
    if (ev_on && g_spin_ns == 0)
        g_spin_ns = 150000ull;                       /* keep timing thread warm across short window waits */
    g_aenv.window = seg_window_serial;
    if (ev_on) {
        const char *w = getenv("PAOD_WANT_MS");          /* the trial runner's setting too (default 30) */
        auto_init(w && atof(w) > 0 ? atof(w) : 30.0);
        __atomic_store_n(&g_auto_ev, 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_seg, 1, __ATOMIC_RELEASE);
    if (g_seg_idle_ns) {
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, 256 * 1024);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, seg_idle_thread, NULL) != 0)
            g_seg_idle_ns = 0;
        pthread_attr_destroy(&at);
    }
    pd_log("segmented mode: GPU work only inside windows (auto_event=%d), chunks of about %.1f ms",
            ev_on, (double)g_seg_chunk_ns / 1e6);
}

/* g_seg_mu held, no window held. Blocks until the next window. `since`: when the process's work on the card was
 * finished (0: now). From then until the grant the program's GPU clock stands still; that covers giving the old
 * window back, which includes waiting for the arbiter's report. */
static void seg_open(uint64_t since)
{
    uint64_t t0 = since ? since : pd_now();
    struct paod_grant gr;
    const uint64_t mw = paod_max_window_ns();
    int rc;
    if (g_auto_ev && auto_timing()) {
        /* timed trials: the window the trial runner would ask for (pd_plan.h); while only a stand-in is known, a short
         * wait and then a smaller request, as there */
        for (;;) {
            uint64_t want, need;
            int64_t tmo;
            if (auto_request(mw, &want, &need, &tmo)) {      /* one trial does not fit the longest window */
                rc = window_begin_impl(mw, mw - mw / 8, 2000000000ll, &gr);
                if (rc == -ETIMEDOUT)
                    rc = window_begin_impl(mw, g_seg_chunk_ns + 500000ull, -1, &gr);
                break;
            }
            rc = window_begin_impl(want, need, tmo, &gr);
            if (rc != -ETIMEDOUT)
                break;
            auto_not_granted(rc);
        }
    } else {
        const uint64_t def_want = (mw && mw < 20000000ull) ? mw : 20000000ull;
        const uint64_t need = g_seg_d + g_seg_d / 4 + 500000ull;
        uint64_t want = g_seg_want_ns ? g_seg_want_ns : (need + 2000000ull > def_want ? need + 2000000ull : def_want);
        if (mw && want > mw)
            want = mw;
        if (mw && need > mw) {
            /* The longest recent chunk does not fit the longest window the arbiter grants: one submission that long
             * cannot be split, and a window of that length will never come. Take the longest window if one comes within
             * two seconds, then make do with shorter and shorter ones. The chunk runs past the end of its window; the
             * report shows that (a late window), and it is the same thing a trial that overruns its window does. */
            static int warned;
            if (!warned) {
                warned = 1;
                fprintf(stderr, "paod: segmented mode: a chunk took %.1f ms, the longest window is %.1f ms; work like that "
                        "runs past the end of its window\n", (double)g_seg_d / 1e6, (double)mw / 1e6);
            }
            uint64_t floor = mw - mw / 8;
            for (;;) {
                rc = window_begin_impl(mw, floor, 2000000000ll, &gr);
                if (rc != -ETIMEDOUT)
                    break;
                floor /= 2;
                if (floor < 2 * g_seg_chunk_ns) {
                    rc = window_begin_impl(mw, g_seg_chunk_ns + 500000ull, -1, &gr);
                    break;
                }
            }
        } else {
            rc = window_begin_impl(want, need, -1, &gr);
        }
    }
    if (rc != 0) {
        /* no arbiter for this card (or it went away): nothing to wait for, the program runs as it would alone */
        pd_log("segmented mode off: no window (%d)", rc);
        __atomic_store_n(&g_seg, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_auto_ev, 0, __ATOMIC_RELEASE);
        return;
    }
    uint64_t t1 = pd_now();
    __atomic_fetch_add(&g_seg_paused, t1 - t0, __ATOMIC_RELEASE);
    g_seg_windows++;
    auto_window_opened(g_cur.grant_mono_ns);
    g_seg_cnt = 0;
    g_seg_t0 = t1;
    memcpy(g_seg_ds_o, g_seg_ds, sizeof g_seg_ds);   /* see seg_close */
    g_seg_nd_o = g_seg_nd;
    g_seg_d_o = g_seg_d;
}

/* g_seg_mu held, window held, the caller's queued work already synchronized. */
static void seg_close(void)
{
    const uint64_t granted_ns = g_cur.length_ns;
    const uint64_t win = g_seg_windows;               /* serial of the window given back now */
    const uint64_t deadline = g_cur.deadline_mono_ns;
    struct paod_report rep;
    if (window_end_impl(&rep) != 0)
        return;
    auto_window_closed(win, rep.flags, granted_ns, pd_now(), deadline);   /* the trials in it get its verdict */
    if (rep.flags & ~(uint32_t)(PAOD_WF_CLOCKEVT | PAOD_WF_PAGED))
        g_seg_bad++;
    if (rep.flags & PAOD_WF_PAGED) {
        g_seg_paged++;                               /* the program's time in this window includes page handling */
        memcpy(g_seg_ds, g_seg_ds_o, sizeof g_seg_ds);
        g_seg_nd = g_seg_nd_o;
        g_seg_d = g_seg_d_o;
    } else if ((rep.flags & PD_WF_REVOKED) && !(rep.flags & PAOD_WF_ARRIVAL)) {
        /* A chunk or trial overran its window: the wall time measured past the deadline includes contention with
         * the resumed host (and possibly one-time JIT/library init). Step the estimate up cleanly from the window
         * length that proved too short, capped inside max_window_ns, instead of storing contended wall time. */
        const uint64_t mw = paod_max_window_ns();
        uint64_t step = granted_ns ? granted_ns * 2 : 30000000ull;
        if (mw > 6000000ull && step > mw - 6000000ull)
            step = mw - 6000000ull;
        memcpy(g_seg_ds, g_seg_ds_o, sizeof g_seg_ds);
        g_seg_nd = g_seg_nd_o;
        g_seg_ds[g_seg_nd++ % 8] = step;             /* persist in sliding window so next chunk keeps it */
        g_seg_d = step > g_seg_d_o ? step : g_seg_d_o;
        if (g_seg_k > 1)
            g_seg_k = 1;                             /* measure one submission at a time after an overrun */
    }
}

/* g_seg_mu held, automatic window held: give it back after what this thread queued, and wait for the next one.
 * batch: the trials since the last synchronize are accounted first (guest_auto.h's AUTO_ROLL_BATCH). */
static void seg_roll(int batch)
{
    seg_sync_current();
    const uint64_t now = pd_now();
    if (batch)
        auto_batch_done(now);
    seg_close();
    if (__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE))
        seg_open(now);
    auto_batch_restart();
}

/* g_seg_mu held, window held, no timed trials: the end of a chunk. Wait for what was queued, so that it is known how
 * long a chunk takes and the card is empty at this point; give the window back if a chunk like the longest recent one
 * would not fit what is left. */
static void seg_chunk_end(uint64_t t_enter)
{
    seg_sync_current();
    uint64_t now = pd_now(), d = now - g_seg_t0;
    const uint64_t depth = now - t_enter;            /* how long the synchronize waited: what was still queued */
    g_seg_chunks++;
    if (!g_seg_tlim)
        g_seg_tlim = g_seg_chunk_ns;
    if (depth < g_seg_chunk_ns / 4) {                /* little queued: the card keeps up, synchronize less often */
        if (g_seg_k < 8192)
            g_seg_k *= 2;
        if (g_seg_tlim < 4 * g_seg_chunk_ns)
            g_seg_tlim += g_seg_tlim / 2;
    } else if (depth > g_seg_chunk_ns) {             /* a lot queued: shorter chunks */
        if (g_seg_k > 1)
            g_seg_k /= 2;
        if (g_seg_tlim > g_seg_chunk_ns / 2)
            g_seg_tlim /= 2;
    }
    g_seg_ds[g_seg_nd++ % 8] = d;
    g_seg_d = 0;
    for (unsigned i = 0; i < 8; i++)
        if (g_seg_ds[i] > g_seg_d)
            g_seg_d = g_seg_ds[i];
    /* room for a chunk like the longest recent one, and a quarter more */
    if (now + g_seg_d + g_seg_d / 4 + 300000ull >= g_cur.deadline_mono_ns) {
        seg_close();
        if (__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE))
            seg_open(now);
    } else {
        g_seg_cnt = 0;
        g_seg_t0 = now;
    }
}

/* The program has not put anything on the card for a while (CPU work between batches, the end of a run): the
 * service should not wait for that. Drain what is queued, give the window back; the next submission asks again. */
static void *seg_idle_thread(void *arg)
{
    (void)arg;
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);
    const struct timespec nap = { 0, 500 * 1000 };
    for (;;) {
        nanosleep(&nap, NULL);
        if (!__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE) || __atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE))
            continue;
        /* a thread waiting in a synchronize call means our own work is still on the card: not idle */
        if (!__atomic_load_n(&g_held, __ATOMIC_ACQUIRE) || __atomic_load_n(&g_seg_in, __ATOMIC_ACQUIRE) != 0
            || __atomic_load_n(&g_sync_in, __ATOMIC_ACQUIRE) != 0
            || pd_now() - __atomic_load_n(&g_seg_last, __ATOMIC_ACQUIRE) < g_seg_idle_ns)
            continue;
        pthread_mutex_lock(&g_seg_mu);
        /* never close mid-trial or between the work that prepares a trial and its start event */
        if (__atomic_load_n(&g_held, __ATOMIC_ACQUIRE) && __atomic_load_n(&g_seg_in, __ATOMIC_ACQUIRE) == 0
            && __atomic_load_n(&g_sync_in, __ATOMIC_ACQUIRE) == 0
            && !__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE)
            && auto_may_release()
            && pd_now() - __atomic_load_n(&g_seg_last, __ATOMIC_ACQUIRE) >= g_seg_idle_ns) {
            seg_sync_all();
            seg_close();
            g_seg_idle_rel++;
        }
        pthread_mutex_unlock(&g_seg_mu);
    }
    return NULL;
}

static __attribute__((noinline)) void seg_pre(void)
{
    if (g_seg_depth++ > 0)
        return;
    const uint64_t t_enter = pd_now();
    pthread_mutex_lock(&g_seg_mu);
    if (__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE)) {
        /* the program holds a window it asked for itself (a timed trial): its work goes straight to the card */
        __atomic_fetch_add(&g_seg_in, 1, __ATOMIC_ACQ_REL);
        pthread_mutex_unlock(&g_seg_mu);
        return;
    }
    __atomic_store_n(&g_seg_last, t_enter, __ATOMIC_RELEASE);
    if (!__atomic_load_n(&g_held, __ATOMIC_ACQUIRE)) {
        seg_open(t_enter);                           /* (the wait may have begun behind the idle thread giving the window back) */
        if (g_auto_ev)
            auto_submit_opened();
    } else {
        const int act = g_auto_ev ? auto_submit(t_enter, g_cur.deadline_mono_ns) : AUTO_NOT_MINE;
        if (act == AUTO_ROLL || act == AUTO_ROLL_BATCH)
            seg_roll(act == AUTO_ROLL_BATCH);
        else if (act == AUTO_NOT_MINE
                 && (g_seg_cnt >= g_seg_k || ((g_seg_cnt & 3) == 0 && t_enter - g_seg_t0 >= (g_seg_tlim ? g_seg_tlim : g_seg_chunk_ns))
                     || t_enter >= g_cur.deadline_mono_ns))
            seg_chunk_end(t_enter);
    }
    g_seg_cnt++;
    __atomic_fetch_add(&g_seg_in, 1, __ATOMIC_ACQ_REL);
    pthread_mutex_unlock(&g_seg_mu);
}

static void seg_post(void)
{
    if (--g_seg_depth > 0)
        return;
    __atomic_store_n(&g_seg_last, pd_now(), __ATOMIC_RELEASE);
    __atomic_fetch_sub(&g_seg_in, 1, __ATOMIC_ACQ_REL);
}

/* A synchronize call returned. If it really waited, the work it waited for has just finished and the idle time counts
 * from now (stored before the count drops, so the idle thread never sees the wait over with the old time). A call that
 * returned at once found nothing of ours on the card and does not count as activity: a program that only polls with
 * synchronize while it works on the CPU still gives the window back after the idle time. */
static void seg_sync_exit(void)
{
    g_sync_mine = 0;
    const uint64_t now = pd_now();
    if (now - g_sync_t0 > 50000ull)
        __atomic_store_n(&g_seg_last, now, __ATOMIC_RELEASE);
    __atomic_fetch_sub(&g_sync_in, 1, __ATOMIC_ACQ_REL);
}

/* Segmented mode and windows the program asks for itself, together. With PAOD_SEGMENT=1 every piece of GPU work of
 * the process runs inside a window: work the program does not put into a window of its own (preparing data, warm-up)
 * goes into automatic ones. So while one guest holds a window, no other guest has anything on the card, and several
 * guests can share a card with each timed trial exclusive. A program that then asks for a window itself (the trial
 * runner does) first gets its automatic window drained and given back, and holds the segment lock until its own window
 * is granted, so that no other thread of it slips work in between. */
static void seg_wait_idle_locked(void)               /* g_seg_mu held; returns with it held and no submitting call running */
{
    const struct timespec nap = { 0, 50 * 1000 };
    while (__atomic_load_n(&g_seg_in, __ATOMIC_ACQUIRE) != 0) {
        pthread_mutex_unlock(&g_seg_mu);
        nanosleep(&nap, NULL);
        pthread_mutex_lock(&g_seg_mu);
    }
}

API int paod_window_begin(uint64_t want_ns, uint64_t min_ns, int64_t timeout_ns, struct paod_grant *g)
{
    if (!__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE))
        return window_begin_impl(want_ns, min_ns, timeout_ns, g);
    pthread_mutex_lock(&g_seg_mu);
    seg_wait_idle_locked();
    if (__atomic_load_n(&g_held, __ATOMIC_ACQUIRE) && !__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE)) {
        seg_sync_all();
        seg_close();
    }
    int rc = window_begin_impl(want_ns, min_ns, timeout_ns, g);
    if (rc == 0)
        __atomic_store_n(&g_explicit, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_seg_mu);
    return rc;
}

API int paod_window_end(struct paod_report *r)
{
    if (!__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE))
        return window_end_impl(r);
    pthread_mutex_lock(&g_seg_mu);
    seg_wait_idle_locked();
    int rc = window_end_impl(r);
    __atomic_store_n(&g_explicit, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_seg_last, pd_now(), __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_seg_mu);
    return rc;
}

/* CUDA events: an interval between two events contains the waits for windows that fell between their recordings.
 * At every such wait the card was empty of our work, so an event recorded before it had completed before it. */
#define SEG_EV_N 2048
static struct {
    uintptr_t ev;
    uint64_t paused;
} g_seg_ev[SEG_EV_N];

/* Before cuEventRecord of a timing event: the start of a trial may need the window opened or rolled over first. */
static void seg_pre_event(const struct pd_slot *s, uintptr_t a0, uintptr_t a1)
{
    if (s->kind != PD_K_EVENT_RECORD || g_seg_depth > 0 || __atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE))
        return;
    if (!tev_has(a0))
        return;
    g_seg_depth++;
    pthread_mutex_lock(&g_seg_mu);
    if (!__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE) && __atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE)) {
        const int act = auto_before_record(a0, a1, __atomic_load_n(&g_held, __ATOMIC_ACQUIRE));
        if (act == AUTO_OPEN) {
            seg_open(pd_now());
            auto_batch_restart();
        } else if (act == AUTO_ROLL_BATCH) {
            seg_roll(1);
        }
        auto_record_start(a0, a1);
        __atomic_store_n(&g_seg_last, pd_now(), __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_seg_mu);
    g_seg_depth--;
}

/* After a synchronize call: the window may go back now, while the card is empty. */
static void seg_post_sync(const struct pd_slot *s, uintptr_t a0, int r)
{
    if (r != 0 || g_seg_depth > 0 || __atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE))
        return;
    g_seg_depth++;
    pthread_mutex_lock(&g_seg_mu);
    if (!__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE) && __atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE)) {
        const int kind = s->kind == PD_K_CTX_SYNC ? AUTO_SYNC_CTX : s->kind == PD_K_STREAM_SYNC ? AUTO_SYNC_STREAM
                         : s->kind == PD_K_EVENT_SYNC ? AUTO_SYNC_EVENT : 0;
        if (auto_after_sync(kind, a0, __atomic_load_n(&g_held, __ATOMIC_ACQUIRE), g_seg_d) == AUTO_RELEASE)
            seg_close();
    }
    pthread_mutex_unlock(&g_seg_mu);
    g_seg_depth--;
}

/* After event calls: timing events created and destroyed, the end of a trial, readings (corrected for the waits for
 * windows between the two events, and tied to their trial). */
static void seg_event(const struct pd_slot *s, uintptr_t a0, uintptr_t a1, uintptr_t a2, int r)
{
    if (r != 0)
        return;
    if (s->kind == PD_K_EVENT_CREATE) {
        if (a0 && (((unsigned)a1 & 2u) == 0))
            tev_add(*(const uintptr_t *)a0);
        return;
    }
    if (s->kind == PD_K_EVENT_DESTROY) {
        tev_del(a0);
        return;
    }
    if (s->kind == PD_K_EVENT_RECORD) {
        unsigned h = (unsigned)((a0 >> 4) * 2654435761u) % SEG_EV_N, i = h;
        for (unsigned n = 0; n < 16; n++, i = (i + 1) % SEG_EV_N)
            if (g_seg_ev[i].ev == a0 || g_seg_ev[i].ev == 0)
                break;
        if (g_seg_ev[i].ev != a0 && g_seg_ev[i].ev != 0)
            i = h;                                   /* crowded: the entry at the start of the probe gives way */
        g_seg_ev[i].ev = a0;
        g_seg_ev[i].paused = __atomic_load_n(&g_seg_paused, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE) && !__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE)
            && tev_has(a0)) {
            pthread_mutex_lock(&g_seg_mu);
            auto_record_end(a0, a1);
            __atomic_store_n(&g_seg_last, pd_now(), __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_seg_mu);
        }
    } else if (s->kind == PD_K_EVENT_ELAPSED && a0) {
        uint64_t p[2] = {0, 0};
        int found = 0;
        const uintptr_t ev[2] = {a1, a2};
        for (int k = 0; k < 2; k++) {
            unsigned i = (unsigned)((ev[k] >> 4) * 2654435761u) % SEG_EV_N;
            for (unsigned n = 0; n < 16; n++, i = (i + 1) % SEG_EV_N)
                if (g_seg_ev[i].ev == ev[k]) {
                    p[k] = g_seg_ev[i].paused;
                    found++;
                    break;
                }
        }
        if (found == 2 && p[1] > p[0])
            *(float *)a0 -= (float)((double)(p[1] - p[0]) / 1e6);
        if (__atomic_load_n(&g_auto_ev, __ATOMIC_ACQUIRE) && !__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE)) {
            const float ms = *(const float *)a0;
            const int timing_pair = tev_has(a1) && tev_has(a2);   /* (taken before g_seg_mu) */
            pthread_mutex_lock(&g_seg_mu);
            if (timing_pair)
                auto_reading(a1, a2, ms);
            pthread_mutex_unlock(&g_seg_mu);
        }
    }
}

/* Give back the automatic window held now (if no trial is open), so that the trials in it get its report. For a
 * harness wrapper, right after a timing call: otherwise the window goes back by itself after the idle time. */
API int paod_auto_settle(void)
{
    if (!__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE))
        return 0;
    pthread_mutex_lock(&g_seg_mu);
    int done = 0;
    if (__atomic_load_n(&g_held, __ATOMIC_ACQUIRE) && !__atomic_load_n(&g_explicit, __ATOMIC_ACQUIRE) && !auto_trials_open()
        && __atomic_load_n(&g_seg_in, __ATOMIC_ACQUIRE) == 0) {
        seg_sync_all();
        seg_close();
        done = 1;
    }
    pthread_mutex_unlock(&g_seg_mu);
    return done;
}

API uint64_t paod_paused_ns(void)
{
    return __atomic_load_n(&g_seg_paused, __ATOMIC_ACQUIRE);
}

API void paod_segment_info(uint64_t out[8])
{
    memset(out, 0, 8 * sizeof out[0]);
    out[0] = g_seg_windows;
    out[1] = g_seg_bad;
    out[2] = g_seg_chunks;
    out[3] = g_seg_k;
    out[4] = g_seg_d;
    out[5] = (uint64_t)__atomic_load_n(&g_seg, __ATOMIC_ACQUIRE);
    out[6] = g_seg_idle_rel;
    out[7] = g_seg_paged;
}

/* With PAOD_SEGMENT_CLOCK=1 the monotonic clocks of the process leave out the waits for windows, so that a
 * program that times itself with them (time.perf_counter, std::chrono::steady_clock) needs no change. */
API int clock_gettime(clockid_t id, struct timespec *ts)
{
    int r = (int)syscall(SYS_clock_gettime, id, ts);
    if (r == 0 && g_seg_clock && (id == CLOCK_MONOTONIC || id == CLOCK_MONOTONIC_RAW)) {
        uint64_t p = __atomic_load_n(&g_seg_paused, __ATOMIC_ACQUIRE);
        uint64_t v = (uint64_t)ts->tv_sec * 1000000000ull + (uint64_t)ts->tv_nsec - p;
        ts->tv_sec = (time_t)(v / 1000000000ull);
        ts->tv_nsec = (long)(v % 1000000000ull);
    }
    return r;
}
