/* guest_bubble.h: windows from the waits of a training job. Included by guest.c.
 *
 * A training job on several cards waits: in data parallelism a rank that reaches the step's first gradient all-reduce
 * before the slowest rank has nothing to do until that rank arrives; in pipeline parallelism a stage waits for its
 * neighbours. The bubble library preloaded into the job (bubble/ppb2.c) holds the rank in front of the NCCL call it
 * would wait in anyway, drains its card, and offers the card to a guest for as long as the wait lasts. Such a window
 * costs the job nothing: nobody is stopped for it.
 *
 * This file is the guest's side. paod_window_begin first looks for a wait of the training on its card and takes it
 * as its window; the caller sees an ordinary grant, runs its trials while paod_window_remaining_ns says there is
 * time, and gives the window back with paod_window_end. Nothing in a measurement program changes.
 *
 * The training's processes are hosts of the card's gate as well (the daemon preloads both libraries). So when no wait
 * comes for PAOD_BUBBLE_FALLBACK_MS (2000; 0 = wait for as long as the caller allows), the request goes to the
 * arbiter like any other and the job is stopped at the gate for that window. A job that lends nothing (equal cards
 * and equal data, a phase without collectives, a window longer than its waits) therefore still lets burst tests
 * through, at the price the gate has always had, and at most once per that many milliseconds of waiting.
 *
 * How long a window from a wait lasts is not known when it opens: the library renews a lease (4 ms by default) while a
 * rank is still missing, and takes the card back the moment the last one arrives. paod_window_remaining_ns follows
 * the lease, and drops to zero at the take-back. The training then waits for the trial that is running (so a trial
 * should be short against the wait: every millisecond it runs past the take-back is a millisecond of the step), and
 * for at most PP2_GUEST_GRACE_MS (50); a guest that is still not out by then loses the window (REVOKED).
 *
 * What the report says. The window was exclusive if the library did not revoke it, and if no host of the card's gate
 * block submitted anything between the grant and the release: the submission counters of the gate block are read at
 * both ends, while the rank is still held (HOSTACT, HOSTSET as for the arbiter's windows). The card's clock, power
 * and temperature are not read for these windows (zeros in the report).
 *
 * Environment, set by the daemon for a guest on a card of a --bubble group:
 *   PAOD_BUBBLE_LIB   path of libppb2.so (the window calls are the library's own)
 *   PAOD_BUBBLE_SHM   name of the job's shared memory (the job's PP_BUBBLE_SHM)
 *   PAOD_BUBBLE_SLOT  place of this card among the job's cards (the job's PP_BUBBLE_CARDS)
 *   PAOD_BUBBLE_FALLBACK_MS, PAOD_BUBBLE_MIN_US (shortest wait worth taking when the caller names none, 300)
 *   PAOD_KILL_OVERRUN_US   a guest still inside a wait this long after the training took the card back ends itself
 *                          (SIGKILL; the daemon passes the arbiter's --kill-overrun-us). A kernel that does not end
 *                          would otherwise share the card with the training until the guest's time limit. It is the
 *                          guest that ends itself: the training may run as another user, and may not signal it.
 */
#ifndef GUEST_BUBBLE_H
#define GUEST_BUBBLE_H

static int b_state;                                  /* 0 not looked at yet, 1 on, -1 off */
static int b_slot = -1;
static uint64_t b_fallback_ns = 2000000000ull;       /* 0: never go to the arbiter while the job is there */
static uint64_t b_min_ns = 300000ull;
static int (*b_wait)(int, uint64_t, uint64_t, uint64_t *);     /* pp_guest_wait_window(slot, need, timeout ms, &left) */
static uint64_t (*b_remaining)(int);                 /* pp_guest_remaining_ns */
static void (*b_end)(int, uint64_t);                 /* pp_guest_end_window(slot, used) */
static int (*b_stats)(int, uint64_t *, int);         /* pp2_get_stats: the first value is the pid of the slot's process */
static uint32_t (*b_busy)(int);                      /* pp2_guest_busy: token of the guest inside the slot's window */
static int b_held;                                   /* the window held now is a wait of the training */
static uint32_t b_tok;                               /* its token */
static uint64_t b_cap;                               /* never later than this: grant + what was asked for */
static uint64_t b_wait_since;                        /* looking for a wait since then without getting one; 0: not looking */
static uint64_t b_kill_ns;                           /* PAOD_KILL_OVERRUN_US; 0: never */
static uint64_t b_seq;
static uint64_t b_windows, b_revoked, b_hostact, b_fallbacks, b_held_ns, b_wait_ns;
static struct {
    uint32_t pid;
    uint64_t submits;
} b_h0[PD_MAX_HOSTS];
static int b_nh0;

/* The watchdog of PAOD_KILL_OVERRUN_US. It reads only the shared window (no lock of this library), so a thread that is
 * stuck in the driver with g_mu held cannot keep it from acting. */
static void *bubble_watchdog(void *arg)
{
    (void)arg;
    uint64_t over_since = 0;
    for (;;) {
        struct timespec ts = {0, 10 * 1000 * 1000};
        nanosleep(&ts, NULL);
        if (!__atomic_load_n(&b_held, __ATOMIC_ACQUIRE) || b_remaining(b_slot) > 0) {
            over_since = 0;                          /* not inside a wait, or the wait is still ours */
            continue;
        }
        const uint64_t now = pd_now();
        if (!over_since) {
            over_since = now;
            continue;
        }
        if (now - over_since >= b_kill_ns) {
            fprintf(stderr, "paod: still on the card %.0f ms after the training job took it back: ending this process "
                    "(PAOD_KILL_OVERRUN_US)\n", (double)(now - over_since) / 1e6);
            kill(getpid(), SIGKILL);
        }
    }
    return NULL;
}

static void bubble_init(void)
{
    b_state = -1;
    const char *lib = getenv("PAOD_BUBBLE_LIB"), *shm = getenv("PAOD_BUBBLE_SHM"), *sl = getenv("PAOD_BUBBLE_SLOT");
    if (!lib || !*lib || !shm || !*shm || !sl || !*sl)
        return;
    const char *p = getenv("PAOD_BUBBLE_FALLBACK_MS");
    if (p && *p)
        b_fallback_ns = (uint64_t)(atof(p) * 1e6);
    if ((p = getenv("PAOD_BUBBLE_MIN_US")) && *p)
        b_min_ns = (uint64_t)(atof(p) * 1e3);
    setenv("PP_BUBBLE_SHM", shm, 1);                 /* the library finds the job's shared memory by this name */
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);    /* local: its NCCL symbols stay out of this process's lookups */
    if (!h) {
        fprintf(stderr, "paod: cannot load %s (%s): windows come from the arbiter only\n", lib, dlerror());
        return;
    }
    b_wait = (int (*)(int, uint64_t, uint64_t, uint64_t *))dlsym(h, "pp_guest_wait_window");
    b_remaining = (uint64_t (*)(int))dlsym(h, "pp_guest_remaining_ns");
    b_end = (void (*)(int, uint64_t))dlsym(h, "pp_guest_end_window");
    b_stats = (int (*)(int, uint64_t *, int))dlsym(h, "pp2_get_stats");
    b_busy = (uint32_t (*)(int))dlsym(h, "pp2_guest_busy");
    if (!b_wait || !b_remaining || !b_end || !b_stats || !b_busy) {
        fprintf(stderr, "paod: %s has no window calls: windows come from the arbiter only\n", lib);
        return;
    }
    b_slot = atoi(sl);
    if ((p = getenv("PAOD_KILL_OVERRUN_US")) && *p)
        b_kill_ns = (uint64_t)(atof(p) * 1e3);
    if (b_kill_ns) {
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, bubble_watchdog, NULL) != 0)
            b_kill_ns = 0;
        pthread_attr_destroy(&at);
    }
    b_state = 1;
    pd_log("waits of the training job are taken as windows: slot %d of %s, arbiter after %.0f ms without one", b_slot,
            shm, (double)b_fallback_ns / 1e6);
}

/* Is a process of the training registered for this card, and alive? */
static int bubble_host(void)
{
    uint64_t pid = 0;
    if (b_stats(b_slot, &pid, 1) < 1)
        return 0;
    return pd_pid_alive((uint32_t)pid);
}

static void bubble_hosts_snap(void)
{
    b_nh0 = 0;
    if (!g_me)
        return;
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        const uint32_t pid = pd_load(&g_blk.hosts[i].pid);
        if (pid) {
            b_h0[b_nh0].pid = pid;
            b_h0[b_nh0].submits = pd_load(&g_blk.hosts[i].submits);
            b_nh0++;
        }
    }
}

/* What the hosts of the gate block did since the snapshot: PD_WF_HOSTACT, PD_WF_HOSTSET or 0. */
static uint32_t bubble_hosts_check(void)
{
    uint32_t f = 0;
    int n = 0;
    if (!g_me)
        return 0;
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        const uint32_t pid = pd_load(&g_blk.hosts[i].pid);
        if (!pid)
            continue;
        int k = 0;
        while (k < b_nh0 && b_h0[k].pid != pid)
            k++;
        if (k == b_nh0)
            f |= PD_WF_HOSTSET;                     /* a process attached during the window */
        else if (pd_load(&g_blk.hosts[i].submits) != b_h0[k].submits)
            f |= PD_WF_HOSTACT;
        n++;
    }
    if (n < b_nh0)
        f |= PD_WF_HOSTSET;                         /* one left */
    return f;
}

/* g_mu held. Look for a wait of the training until t_end.
 *   1  taken: g_cur is filled in, the caller finishes the grant
 *   0  not for a wait: no job on the card, or none came for the fallback time. The caller asks the arbiter
 *  <0  the caller's time is up (-ETIMEDOUT) */
static int bubble_begin(uint64_t want_ns, uint64_t min_ns, uint64_t t0, uint64_t t_end)
{
    if (b_state == 0)
        bubble_init();
    if (b_state != 1)
        return 0;
    const uint64_t need = min_ns > b_min_ns ? min_ns : b_min_ns;
    for (;;) {
        if (!bubble_host()) {
            b_wait_since = 0;
            return 0;
        }
        uint64_t now = pd_now();
        if (!b_wait_since)
            b_wait_since = now;
        if (now >= t_end)
            return -ETIMEDOUT;
        uint64_t lim = t_end;
        if (b_fallback_ns && b_wait_since + b_fallback_ns < lim)
            lim = b_wait_since + b_fallback_ns;
        if (now >= lim) {                            /* no wait for that long: this request goes to the gate */
            b_wait_since = 0;
            b_fallbacks++;
            return 0;
        }
        uint64_t ms = (lim - now + 999999ull) / 1000000ull;
        if (ms > 50)
            ms = 50;                                 /* look at the job and at the limits again that often */
        uint64_t left = 0;
        if (b_wait(b_slot, need, ms, &left) != 0)
            continue;
        now = pd_now();
        b_tok = b_busy(b_slot);
        bubble_hosts_snap();
        b_cap = want_ns ? now + want_ns : UINT64_MAX;
        const uint64_t len = want_ns && want_ns < left ? want_ns : left;
        memset(&g_cur, 0, sizeof g_cur);
        g_cur.win_seq = ++b_seq;
        g_cur.request_mono_ns = t0;
        g_cur.grant_mono_ns = now;
        g_cur.deadline_mono_ns = now + len;
        g_cur.length_ns = len;
        g_cur.hosts = (uint32_t)(b_nh0 ? b_nh0 : 1);
        g_cur.source = PAOD_SRC_WAIT;
        b_wait_ns += now - b_wait_since;
        b_wait_since = 0;
        __atomic_store_n(&b_held, 1, __ATOMIC_RELEASE);
        return 1;
    }
}

/* g_mu held, the process's own work on the card has finished. Give the wait back and write the report. */
static void bubble_end(struct paod_report *r, int paged)
{
    const uint64_t now = pd_now(), used = now - g_cur.grant_mono_ns;
    uint32_t f = bubble_hosts_check();               /* before the release: the rank is still held */
    if (b_busy(b_slot) != b_tok)
        f |= PD_WF_REVOKED;                         /* the job did not wait any longer for us */
    b_end(b_slot, used);
    __atomic_store_n(&b_held, 0, __ATOMIC_RELEASE);
    b_windows++;
    b_held_ns += used;
    if (f & PD_WF_REVOKED)
        b_revoked++;
    if (f & (PD_WF_HOSTACT | PD_WF_HOSTSET))
        b_hostact++;
    if (r) {
        r->win_seq = g_cur.win_seq;
        r->flags = f | (paged ? PAOD_WF_PAGED : 0);
        r->hosts = g_cur.hosts;
        r->used_ns = used;
    }
    g_stats.windows++;
    if (!(f & PAOD_WF_BREACH))
        g_stats.clean++;
    if (f & PD_WF_REVOKED)
        g_stats.revoked++;
    g_stats.held_ns_total += used;
}

static uint64_t bubble_remaining(void)
{
    const uint64_t now = pd_now();
    uint64_t left = b_remaining(b_slot);
    if (b_cap <= now)
        return 0;
    return left < b_cap - now ? left : b_cap - now;
}

__attribute__((visibility("default"))) void paod_bubble_info(uint64_t out[8])
{
    out[0] = b_state == 1;                           /* waits of a training job are taken as windows */
    out[1] = b_windows;                              /* windows that were waits */
    out[2] = b_revoked;                              /* of them: the job took the card back while we were on it */
    out[3] = b_hostact;                              /* of them: a host of the gate block submitted, or the set changed */
    out[4] = b_fallbacks;                            /* requests that went to the arbiter because no wait came */
    out[5] = b_held_ns;                              /* time held in waits */
    out[6] = b_wait_ns;                              /* time spent looking for the waits that were taken */
    out[7] = b_state == 1 ? (uint64_t)b_slot : 0;    /* place of this card among the job's cards */
}

#endif
