/* libpaod_host.so: preloaded into a serving engine (vLLM, SGLang, any CUDA program). No change
 * to the engine.
 *
 * What it does. When the process first uses a card that has a gate block (see pd_gate.h), the
 * library registers the process there. From then on:
 *   - every call that puts work on the card (kernel and graph launches, copies, fills) first looks
 *     at the gate word. Open: the call goes through; the cost is two atomic operations.
 *     Closed: the calling thread waits in front of the call until the gate opens.
 *   - a small thread of the library (the keeper) answers each closing of the gate: it waits until no
 *     thread of the process is inside a submitting call, synchronizes every context the process has
 *     on the card, and then acknowledges. After the acknowledgement the process has nothing queued
 *     or running on the card, and cannot add anything until the gate opens.
 * The engine is therefore held between two submissions, in practice at a step boundary: the step that
 * was running when the gate closed completes normally and its tokens are delivered.
 *
 * Why a thread cannot slip through. A submitting thread first raises `inflight`, then reads the gate.
 * The arbiter first closes the gate, then the keeper reads `inflight`. Both sides use sequentially
 * consistent accesses, so either the thread sees the closed gate and steps aside, or the keeper sees
 * the thread and waits for its call to return before synchronizing.
 *
 * What cannot happen to the engine. A thread never waits past ctl->hard_open_mono_ns, whatever the
 * arbiter does or fails to do (crash included); it then proceeds and counts a fail-open. If no gate
 * block exists for the card, or PAOD_DISABLE=1, nothing is held and nothing is counted.
 *
 * Lending (PAOD_LEND=1, off by default). The library also notes which parts of the process's device memory hold
 * bytes that came straight from a file (model weights: the loader copies them from a mapping of the model file), and
 * exports the allocations that hold them, so that another process on the same card can map that memory instead of
 * loading its own copy of the same file (see the "lending" section below and paod.py). Nothing is copied and the
 * engine is not changed; the engine's own work is not touched in any way.
 *
 * Making room (PAOD_SWAP=1, off by default, single-card engines only). The library then answers the engine's
 * large allocations with memory it can take away and put back under the same addresses. While the gate is closed
 * and the engine is drained, a guest that does not fit may ask for room: the library frees physical memory that
 * holds file-backed weights (and saves what little else lies in those allocations), and puts everything back, from
 * the files, before any thread of the engine may submit again. The engine waits for the copy back: about 0.1 s per
 * GiB taken. See the "making room" section below.
 *
 * Environment: PAOD_DIR (gate directory), PAOD_DISABLE=1, PAOD_DEBUG=1, PAOD_LEND=1, PAOD_SWAP=1.
 */
#include "pd_common.h"

#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>

struct pd_slot;
static inline void host_pre(const struct pd_slot *s);
static inline void host_post(void);
static inline void host_sync_done(void);

static int h_lend;                   /* PAOD_LEND=1: note file-backed copies to the card and export their allocations */
static int h_vmm_lend;               /* PAOD_LEND=1 (default VMM mode): share via POSIX_FD so guests map PROT_READ */
static int h_swap;                   /* PAOD_SWAP=1: large allocations can be taken away and put back */
static int h_note;                   /* either of the two: file-backed copies to the card are written down */
static uint32_t h_away;              /* futex word: 1 while memory of this process is away; nothing may be submitted */
static void lend_copy(uint64_t dst, uintptr_t src, uint64_t n);
static void host_wait_back(void);

#define PD_ALLOC_HOOK
#define PD_PRE_SUBMIT(s)  host_pre(s)
#define PD_POST_SUBMIT(s) do { \
        host_post(); \
        if (pd_unlikely(h_note) && (s)->kind == PD_K_HTOD && r == 0 && a2 >= LEND_MIN) \
            lend_copy((uint64_t)a0, (uintptr_t)a1, (uint64_t)a2); \
        if ((s)->kind == PD_K_DTOH) \
            host_sync_done();        /* a blocking copy to the host has returned: what was queued before it is done */ \
    } while (0)
#define LEND_MIN (1u << 20)          /* copies and allocations smaller than this are not looked at */
#define PD_PRE_SYNC(s)    (void)0
#define PD_POST_SYNC(s)   host_sync_done()
#define PD_PRE_EVENT(s)   (void)0
#define PD_POST_EVENT(s)  (void)0
#define PD_PRE_CTX(s)     (void)0
#define PD_POST_CTX(s)    pd_ctx_hook(s, a0, r)
#define PD_PRE_OTHER(s)   (void)0
#define PD_POST_OTHER(s)  (void)0

#include "pd_interpose.h"

/* One attachment per managed card the process uses (almost always exactly one). */
#define HOST_MAX_ATT 8
struct host_att {
    struct pd_block blk;
    struct pd_ctl *ctl;
    struct pd_host *me;
    char uuid[48];
    uint32_t acked;                  /* keeper: last gate value acknowledged */
};
static struct host_att h_att[HOST_MAX_ATT];
static int h_natt;                   /* published with a release store; only ever grows */
static pthread_t h_keeper;
static int h_keeper_started;
static volatile int h_stop;
static pid_t h_pid;

static PD_TLS int h_depth;          /* nesting of wrapped calls on this thread */
static PD_TLS int h_in;             /* attachments this thread has raised inflight on */
static PD_TLS int h_unm;            /* this thread's current call began while the process was unmanaged */
static PD_TLS int h_launcher;       /* this thread has launched kernels or graphs (rv_mode: see host_gate_slow) */
static uint32_t h_unmanaged;         /* threads inside submitting calls that began unmanaged */

/* ---- the gate, application threads -------------------------------------------------------- */

/* ---- keeping step with the other workers of a service that spans cards (ctl->rv_mode != 0) ---------------------
 * The block is shared by the cards of one service with one worker process per card. The workers run the same
 * sequence of launches, and some launches wait on the card for the peer's matching one (collectives). If the gate
 * closes between a worker's launch and its peer's, the first can never drain: the closing fails, and so does the
 * next. So each worker counts its launches (pd_host.rv_count) and does not wait at a closed gate while a peer has
 * launched more: it goes on until it has caught up, and only then waits. An acknowledgement the process has already
 * given is taken back first. The arbiter locks all acknowledgements before it grants; a locked one cannot be taken
 * back, and need not be: then every worker was quiet, so no worker was waiting for this one. */
static int host_peer_ahead(const struct host_att *a)
{
    const uint64_t mine = pd_load(&a->me->rv_count);
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        struct pd_host *h = &a->blk.hosts[i];
        if (h == a->me || !pd_load(&h->pid) || !pd_load(&h->start_real_ns))
            continue;
        if (pd_load(&h->rv_count) > mine)
            return 1;
    }
    return 0;
}

/* The gate is closed with value g and a peer is ahead; inflight is raised. May this thread go on? */
static int host_take_back(struct host_att *a, uint32_t g)
{
    uint32_t v = pd_load(&a->me->ack);
    if (v == ~g || v == PD_ACK_CONF(g))
        return 0;                                     /* locked: the window is being granted */
    if (v == g) {
        uint32_t e = g;
        if (!pd_cas(&a->me->ack, &e, 0))
            return 0;                                 /* locked in between */
        a->acked = 0;                                 /* the keeper answers this closing again */
        pd_futex_wake(&a->ctl->gate, INT_MAX);
    }
    return 1;
}

/* Wait while the gate word equals g. Returns when it changed or the hard cap passed; with `rv` also after a short
 * while as long as no window has been granted, so that the caller looks at its peers again. */
static void host_wait_gate(struct host_att *a, uint32_t g, uint64_t hard, int rv)
{
    for (;;) {
        if (pd_load(&a->ctl->gate) != g)
            return;
        uint64_t now = pd_now();
        if (now >= hard)
            return;
        int64_t to = (int64_t)(hard - now);
        if (rv && pd_load(&a->ctl->deadline_mono_ns) == 0) {
            pd_futex_wait(&a->ctl->gate, g, to < 200000 ? to : 200000);
            return;
        }
        uint64_t spin = a->ctl->host_spin_ns, dl = pd_load(&a->ctl->deadline_mono_ns);
        if (spin && dl) {
            if (now + spin >= dl && now < dl + spin) {
                /* the window is about to end: poll instead of sleeping, to resume without a wake-up delay */
                while (pd_load(&a->ctl->gate) == g && pd_now() < dl + spin)
                    pd_relax();
                continue;
            }
            if (now + spin < dl && (int64_t)(dl - spin - now) < to)
                to = (int64_t)(dl - spin - now);
        }
        pd_futex_wait(&a->ctl->gate, g, to);
    }
}

/* Called with inflight raised on h_in attachments and at least one gate closed. Returns with
 * inflight raised again and every gate open (or past its hard cap). */
static __attribute__((noinline)) void host_gate_slow(void)
{
    const int n = h_in;
    for (;;) {
        int k = -1;
        uint32_t g = 0;
        uint64_t now = pd_now();
        for (int i = 0; i < n; i++) {
            g = pd_load(&h_att[i].ctl->gate);
            if (g && now < pd_load(&h_att[i].ctl->hard_open_mono_ns)) {
                k = i;
                break;
            }
            if (g)                                   /* closed for longer than allowed: go, and say so */
                pd_add(&h_att[i].me->failopens, 1);
        }
        if (k < 0)
            return;
        struct host_att *a = &h_att[k];
        const int rv = n == 1 && a->ctl->rv_mode != 0;
        if (rv && host_peer_ahead(a) && host_take_back(a, g))
            return;                                   /* behind a peer: go on, the gate stays closed */
        /* A thread that never launches (a helper thread of the communication library) submits copies for collectives
         * that are already on the cards. Held here, it would keep them from finishing and nobody would get quiet
         * (measured with NCCL over PCIe: 57% of the closings that failed looked like this). It goes on until the
         * acknowledgements are locked; by then every worker has drained, so no collective is waiting for it. */
        if (rv && !h_launcher && host_take_back(a, g))
            return;
        for (int i = 0; i < n; i++)
            pd_sub(&h_att[i].me->inflight, 1);       /* step aside: the keeper may now see the process idle */
        pd_add(&a->me->parked, 1);
        host_wait_gate(a, g, pd_load(&a->ctl->hard_open_mono_ns), rv);
        uint64_t t1 = pd_now();
        pd_sub(&a->me->parked, 1);
        pd_add(&a->me->parks, 1);
        pd_add(&a->me->park_ns_total, t1 - now);
        for (int i = 0; i < n; i++)
            pd_add(&h_att[i].me->inflight, 1);
    }
}

static __attribute__((noinline)) void host_pre_multi(int n)
{
    int closed = 0;
    for (int i = 0; i < n; i++)
        pd_add(&h_att[i].me->inflight, 1);
    for (int i = 0; i < n; i++)
        if (pd_load(&h_att[i].ctl->gate))
            closed = 1;
    if (closed)
        host_gate_slow();
}

/* The process has no attachment (yet). A call that starts now is not held, but it must be visible:
 * if the process attaches while the call is running (the arbiter came up later), the keeper may not
 * acknowledge before the call has returned. Same order as at the gate: announce, then look. */
static __attribute__((noinline)) int host_pre_unmanaged(void)
{
    pd_add(&h_unmanaged, 1);
    int n = pd_load(&h_natt);
    if (n == 0) {
        h_unm = 1;
        return 0;
    }
    pd_sub(&h_unmanaged, 1);        /* attached in between: take the managed path */
    return n;
}

/* rv_mode: this call is a launch that counts. Counted once the call is on its way through the gate; a peer waiting
 * at the closed gate looks again. */
static __attribute__((noinline)) void host_count_launch(const struct pd_slot *s)
{
    struct host_att *a = &h_att[0];
    if (s->kind == PD_K_GRAPH_LAUNCH || s->kind == PD_K_KERNEL_LAUNCH)
        h_launcher = 1;
    if (s->kind != PD_K_GRAPH_LAUNCH && !(s->kind == PD_K_KERNEL_LAUNCH && a->ctl->rv_mode == 1))
        return;
    pd_add(&a->me->rv_count, 1);
    if (pd_load(&a->ctl->gate) != 0)
        pd_futex_wake(&a->ctl->gate, INT_MAX);
}

static inline __attribute__((always_inline)) void host_pre(const struct pd_slot *s)
{
    if (h_depth++ > 0)
        return;
    pd_thread_check();
    int n = __atomic_load_n(&h_natt, __ATOMIC_ACQUIRE);
    if (pd_unlikely(n == 0))
        n = host_pre_unmanaged();
    h_in = n;
    if (pd_likely(n == 1)) {
        pd_add(&h_att[0].me->inflight, 1);
        if (pd_unlikely(pd_load(&h_att[0].ctl->gate) != 0))
            host_gate_slow();
        if (pd_unlikely(h_att[0].ctl->rv_mode != 0))
            host_count_launch(s);
    } else if (n > 1) {
        host_pre_multi(n);
    }
    if (pd_unlikely(__atomic_load_n(&h_away, __ATOMIC_SEQ_CST)))
        host_wait_back();            /* part of the process's memory is away: nothing goes to the card before it is back */
}

static inline __attribute__((always_inline)) void host_post(void)
{
    if (--h_depth > 0)
        return;
    const int n = h_in;
    for (int i = 0; i < n; i++) {
        pd_add(&h_att[i].me->submits, 1);
        pd_sub(&h_att[i].me->inflight, 1);
    }
    if (pd_unlikely(h_unm)) {
        h_unm = 0;
        pd_sub(&h_unmanaged, 1);
    }
}

static inline void host_sync_done(void)
{
    const int n = __atomic_load_n(&h_natt, __ATOMIC_ACQUIRE);
    if (n == 0)
        return;
    uint64_t now = pd_now();
    for (int i = 0; i < n; i++) {
        __atomic_fetch_add(&h_att[i].me->syncs, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&h_att[i].me->last_sync_mono_ns, now, __ATOMIC_RELAXED);
    }
}

/* ---- the keeper ----------------------------------------------------------------------------- */

static void host_sleep_ns(long ns)
{
    struct timespec ts = {0, ns};
    nanosleep(&ts, NULL);
}

/* The gate of attachment `ai` closed with value g: make the process quiet on that card and say so. */
static void swap_request(void);
static void swap_in(int ai);

static void host_quiesce(int ai, uint32_t g)
{
    struct host_att *a = &h_att[ai];
    struct pd_host *me = a->me;
    uint64_t t0 = pd_now();
    uint64_t give_up = t0 + a->ctl->hard_cap_ns;
    unsigned spins = 0;
    while (pd_load(&me->inflight) != 0 || pd_load(&h_unmanaged) != 0) {   /* a thread is inside a submitting call */
        if (pd_load(&a->ctl->gate) != g)
            return;
        if (++spins < 4000) {
            pd_relax();
        } else {
            host_sleep_ns(20000);
            if (pd_now() > give_up)
                return;
        }
    }
    uint64_t t1 = pd_now();
    int err = 0;
    if (h_stop)                                       /* the process is exiting: leave the driver alone */
        return;
    /* A context synchronize waits for what was submitted before it began, not for what another thread submits while
     * it is blocked (measured: a synchronize called 50 ms into 0.27 s of queued work returned when that work ended,
     * with 1 s of work submitted after the call still running). With rv_mode a thread may pass the closed gate to
     * catch up with a peer (host_gate_slow), so remember how many submitting calls had returned before we start. */
    const uint64_t sub0 = pd_load(&me->submits);
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++) {
        if (pd_ctx[i].att != ai || pd_ctx[i].dead)
            continue;
        if (pd_cuCtxSetCurrent(pd_ctx[i].ctx) != 0 || pd_cuCtxSynchronize() != 0)
            err++;
    }
    pthread_mutex_unlock(&pd_ctx_mu);
    uint64_t t2 = pd_now();
    if (pd_load(&a->ctl->gate) != g)                 /* given up on while we drained */
        return;
    if (pd_unlikely(h_swap) && a->ctl->rv_mode == 0 && !err)
        swap_request();                               /* drained and held: a guest may have asked for room */
    if (a->ctl->rv_mode != 0 && pd_load(&me->submits) != sub0)
        return;                                       /* a thread submitted while we drained: that work is not covered.
                                                       * Not acknowledged; the keeper loop drains again at once. */
    me->drain_wait_ns = t1 - t0;
    me->drain_sync_ns = t2 - t1;
    me->ack_mono_ns = t2;
    if (err)
        pd_add(&me->sync_errors, (uint64_t)err);
    a->acked = g;
    pd_store(&me->ack, g);
    if (a->ctl->rv_mode != 0 && (pd_load(&me->inflight) != 0 || pd_load(&h_unmanaged) != 0)) {
        /* a thread went on while we drained, to catch up with a peer (see host_gate_slow): what it submitted since
         * is not drained. Same order as at the gate: we wrote the acknowledgement first, the thread raised inflight
         * first; one of the two sees the other. */
        uint32_t e = g;
        if (pd_cas(&me->ack, &e, 0)) {
            a->acked = 0;                             /* the keeper loop answers this closing again */
            return;
        }
    }
    pd_add(&a->ctl->ackbell, 1);
    pd_futex_wake(&a->ctl->ackbell, INT_MAX);
}

/* The arbiter has locked this process's acknowledgement for the closing g (pd_gate.h): from now on no thread of the
 * process passes the gate (host_take_back). Drain once more and confirm. The first drain cannot vouch for the card on
 * its own: a worker that keeps step with its peers may have submitted work after that synchronize began. This one
 * begins after the lock, so it covers everything the process has ever submitted. If what is left cannot finish while
 * the peers are held (a collective waiting on the card for its counterpart), it does not return in time, and the
 * arbiter gives the closing up instead of granting a window on a card that is still busy. */
static void host_confirm(int ai, uint32_t g)
{
    struct host_att *a = &h_att[ai];
    struct pd_host *me = a->me;
    const uint64_t give_up = pd_now() + a->ctl->hard_cap_ns;
    unsigned spins = 0;
    while (pd_load(&me->inflight) != 0 || pd_load(&h_unmanaged) != 0) {   /* a call on its way to the gate */
        if (pd_load(&a->ctl->gate) != g || pd_load(&me->ack) != ~g)
            return;
        if (++spins < 4000) {
            pd_relax();
        } else {
            host_sleep_ns(20000);
            if (pd_now() > give_up)
                return;
        }
    }
    if (h_stop)
        return;
    int err = 0;
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++) {
        if (pd_ctx[i].att != ai || pd_ctx[i].dead)
            continue;
        if (pd_cuCtxSetCurrent(pd_ctx[i].ctx) != 0 || pd_cuCtxSynchronize() != 0)
            err++;
    }
    pthread_mutex_unlock(&pd_ctx_mu);
    if (err)
        pd_add(&me->sync_errors, (uint64_t)err);
    if (pd_load(&a->ctl->gate) != g || pd_load(&me->inflight) != 0 || pd_load(&h_unmanaged) != 0)
        return;                                       /* given up on meanwhile, or a call is at the gate: look again */
    uint32_t e = ~g;
    if (pd_cas(&me->ack, &e, PD_ACK_CONF(g))) {
        pd_add(&a->ctl->ackbell, 1);
        pd_futex_wake(&a->ctl->ackbell, INT_MAX);
    }
}

static int host_attach_locked(int ctx_index);

static void host_housekeeping(void)
{
    uint64_t now = pd_now();
    int n = __atomic_load_n(&h_natt, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        __atomic_store_n(&h_att[i].me->hb_mono_ns, now, __ATOMIC_RELAXED);
        struct stat st;
        if (stat(h_att[i].blk.path, &st) != 0 || (uint64_t)st.st_ino != h_att[i].blk.ino) {
            static int warned;
            if (!warned) {
                warned = 1;
                pd_log("gate file %s was removed or replaced; this process keeps using the old one. "
                        "Restart the process to attach to the new file.", h_att[i].blk.path);
            }
        }
    }
    /* cards that had no gate block when the context appeared: try again (the arbiter may start later) */
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++)
        if (pd_ctx[i].att < 0 && !pd_ctx[i].dead && pd_ctx[i].uuid[0])
            host_attach_locked(i);
    pthread_mutex_unlock(&pd_ctx_mu);
}

static void *host_keeper(void *arg)
{
    (void)arg;
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);           /* the application's signal handlers stay off this thread */
    prctl(PR_SET_NAME, "paod-keeper", 0, 0, 0);
    uint64_t last_house = 0;
    while (!h_stop) {
        int n = __atomic_load_n(&h_natt, __ATOMIC_ACQUIRE);
        int did = 0;
        if (pd_unlikely(pd_load(&h_away)) && n > 0) {
            /* memory is away: back it goes as soon as the gate is open, or the arbiter has let the hard cap pass */
            uint32_t g = pd_load(&h_att[0].ctl->gate);
            if (g == 0 || pd_now() >= pd_load(&h_att[0].ctl->hard_open_mono_ns))
                swap_in(0);
            else {
                pd_futex_wait(&h_att[0].ctl->gate, g, 2000000ll);
                continue;
            }
        }
        for (int i = 0; i < n; i++) {
            uint32_t g = pd_load(&h_att[i].ctl->gate);
            if (g && g != h_att[i].acked) {
                host_quiesce(i, g);
                did = 1;
            } else if (g && h_att[i].ctl->rv_mode != 0 && pd_load(&h_att[i].me->ack) == ~g) {
                host_confirm(i, g);                   /* locked by the arbiter: drain again and confirm */
                did = 1;
            }
        }
        uint64_t now = pd_now();
        if (now - last_house > 200000000ull) {
            host_housekeeping();
            last_house = now;
        }
        if (did)
            continue;
        if (n == 1) {
            uint32_t g = pd_load(&h_att[0].ctl->gate);
            if (g == 0 || g == h_att[0].acked) {
                /* Acknowledged, not yet locked (rv_mode): the lock changes our acknowledgement word, not the gate, so
                 * look again soon (the arbiter also wakes the gate when it locks). */
                const uint32_t av = pd_load(&h_att[0].me->ack);
                if (g != 0 && h_att[0].ctl->rv_mode != 0 && av == ~g)
                    continue;                         /* locked since the check above: confirm now, do not sleep */
                const int waiting_lock = g != 0 && h_att[0].ctl->rv_mode != 0 && av == g;
                pd_futex_wait(&h_att[0].ctl->gate, g, waiting_lock ? 100000ll : 200000000ll);
            }
        } else if (n == 0) {
            host_sleep_ns(50000000);
        } else {
            host_sleep_ns(100000);                    /* several cards: poll their gates */
        }
    }
    return NULL;
}

static void host_start_keeper(void)
{
    if (h_keeper_started)
        return;
    h_keeper_started = 1;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 256 * 1024);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&h_keeper, &at, host_keeper, NULL) != 0) {
        h_keeper_started = 0;
        pd_log("cannot start the keeper thread: %s", strerror(errno));
    }
    pthread_attr_destroy(&at);
}

/* ---- attaching ------------------------------------------------------------------------------ */

/* Registry locked. Attach the process to the gate block of the card of context `ci`, if there is one.
 * Returns 1 if the context now belongs to an attachment. */
static int host_attach_locked(int ci)
{
    struct pd_ctxent *e = &pd_ctx[ci];
    if (!e->uuid[0])
        return 0;
    /* installed for the whole node (/etc/ld.so.preload), this library is in the burst tests the daemon starts as well:
     * those are guests (PAOD_ROLE=guest, or PAOD_GPU set), never hosts */
    static int guest = -1;
    if (guest < 0) {
        const char *r = getenv("PAOD_ROLE"), *g = getenv("PAOD_GPU");
        guest = (r && !strcmp(r, "guest")) || (g && *g);
    }
    if (guest)
        return 0;
    int n = h_natt;
    for (int i = 0; i < n; i++)
        if (!strcmp(h_att[i].uuid, e->uuid)) {
            e->att = i;
            pd_add(&h_att[i].me->n_ctx, 1);
            return 1;
        }
    if (n >= HOST_MAX_ATT)
        return 0;
    struct host_att *a = &h_att[n];
    char path[256];
    pd_block_path(path, sizeof path, e->uuid);
    if (pd_block_open(&a->blk, path) != 0)
        return 0;                                    /* card not managed (yet) */
    struct pd_host *me = NULL;
    uint32_t pid = (uint32_t)getpid();
    for (int i = 0; i < PD_MAX_HOSTS && !me; i++) {
        uint32_t z = 0;
        if (pd_cas(&a->blk.hosts[i].pid, &z, pid))
            me = &a->blk.hosts[i];
    }
    if (!me) {
        pd_log("no free host slot in %s; this process is not managed", path);
        pd_block_close(&a->blk);
        return 0;
    }
    /* the slot counts as live only once start_real_ns is set: clear what a previous owner left first */
    memset((char *)me + sizeof me->pid, 0, sizeof *me - sizeof me->pid);
    me->n_ctx = 1;
    me->hb_mono_ns = pd_now();
    me->start_ticks = pd_proc_start(pid);
    pd_store(&me->start_real_ns, pd_realtime());
    a->ctl = a->blk.ctl;
    a->me = me;
    a->acked = 0;
    snprintf(a->uuid, sizeof a->uuid, "%s", e->uuid);
    e->att = n;
    h_pid = (pid_t)pid;
    pd_store(&h_natt, n + 1);                       /* sequentially consistent: see host_pre_unmanaged */
    pd_log("managed: card %s, gate block %s, host slot %d", e->uuid, path, (int)(me - a->blk.hosts));
    return 1;
}

static void pd_role_ctx_added(int idx)
{
    host_attach_locked(idx);
    host_start_keeper();           /* also when unmanaged: it attaches later if a gate block appears */
}

/* ---- lending: which device memory holds bytes of which file ------------------------------------------------------
 * A loader brings weights to the card with host-to-device copies whose source lies in a mapping of the model file
 * (safetensors hands PyTorch tensors that are views of such a mapping). For every such copy of at least LEND_MIN
 * bytes we write down: the file (device, inode, size, modification time, path), the offset in the file, the length,
 * and where the bytes went (allocation, offset). The allocation is exported once (CUDA IPC), and its handle is
 * written down too. All of it goes to <dir>/lend-<pid>.tbl, one text line per fact, appended with one write() each:
 *   P pid start_ticks realtime_ns                                    this process
 *   A base size uuid handle(128 hex digits)                          an exported allocation on that card
 *   W base offset n major:minor inode file_offset file_size mtime_ns key path   n bytes of the file are at base+offset
 *   D base offset n                                                  that range was overwritten: no longer the file's
 *   F base                                                           the allocation was freed
 *   X                                                                the process ended normally
 * key = FNV-1a over the first and the last 4096 bytes of the range, for the reader to check its own arithmetic.
 * What this cannot know: a kernel of the engine writing into such a range later. Weights of a serving engine are not
 * written after loading; a reader that wants more than that checks samples against the file (paod.py does).
 * The reader maps the engine's memory itself: nothing stops it from writing there. Lending is for cooperating guests. */
#define LEND_MAX_ALLOC 8192
#define LEND_MAX_RANGE 65536
#define LEND_MAX_FILE 64
struct s_gap {
    uint64_t off, n;
    void *buf;
};
struct lend_alloc {
    uint64_t base, size;
    int exported;                    /* 0 not yet, 1 exported, -1 the driver refused */
    int vmm;                         /* answered by us with remappable memory (PAOD_SWAP) */
    int away;                        /* its physical memory is released at the moment */
    int dev;
    uint64_t size_r, handle;         /* remappable: size rounded to the granularity, the physical memory's handle */
    struct s_gap *gaps;              /* while away: what was in it that is not from a file */
    int ngap;
};
struct lend_range {
    uint64_t base, off, n;           /* n == 0: dropped */
    uint64_t file_off;
    int file;
};
static struct lend_alloc l_alloc[LEND_MAX_ALLOC];
static struct lend_range l_range[LEND_MAX_RANGE];
static struct {
    char path[512];
    uint64_t ino, fsize, mtime_ns;
    int fd;
} l_file[LEND_MAX_FILE];
static int l_nalloc, l_nrange, l_nfile;
static pthread_mutex_t l_mu = PTHREAD_MUTEX_INITIALIZER;
static int l_fd = -1, l_fd_tried;
static int (*l_ipc_get)(void *handle, uint64_t dptr);
static struct {                      /* the mapping the last source lay in */
    uintptr_t a, b;
    uint64_t off, ino, fsize, mtime_ns;
    unsigned maj, min;
    int ok;
    char path[512];
} l_map;

static void lend_line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void lend_line(const char *fmt, ...)
{
    if (l_fd < 0) {
        if (l_fd_tried)
            return;
        l_fd_tried = 1;
        char path[320];
        snprintf(path, sizeof path, "%s/lend-%d.tbl", pd_dir(), (int)getpid());
        l_fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND | O_CLOEXEC, 0600);
        if (l_fd < 0) {
            pd_log("lending: cannot create %s: %s", path, strerror(errno));
            return;
        }
        char first[96];
        int k = snprintf(first, sizeof first, "P %d %u %llu\n", (int)getpid(), pd_proc_start((uint32_t)getpid()),
                         (unsigned long long)pd_realtime());
        if (write(l_fd, first, (size_t)k) < 0) {
        }
    }
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf - 1, fmt, ap);
    va_end(ap);
    if (n <= 0 || n >= (int)sizeof buf - 1)
        return;
    buf[n++] = '\n';
    if (write(l_fd, buf, (size_t)n) < 0) {
    }
}

/* Is [src, src+n) inside one mapping of a regular file? Fills l_map. */
static int lend_source(uintptr_t src, uint64_t n)
{
    if (l_map.ok && src >= l_map.a && src + n <= l_map.b)
        return 1;
    l_map.ok = 0;
    FILE *f = fopen("/proc/self/maps", "re");
    if (!f)
        return 0;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        unsigned long a, b, off, ino;
        unsigned maj, min;
        char perm[8], path[512];
        path[0] = 0;
        if (sscanf(line, "%lx-%lx %7s %lx %x:%x %lu %511[^\n]", &a, &b, perm, &off, &maj, &min, &ino, path) < 7)
            continue;
        if (src < a || src >= b)
            continue;
        size_t pl = strlen(path);
        struct stat st;
        if (src + n <= b && ino != 0 && path[0] == '/' && !(pl > 10 && !strcmp(path + pl - 10, " (deleted)"))
            && stat(path, &st) == 0 && S_ISREG(st.st_mode) && (unsigned long)st.st_ino == ino) {
            l_map.a = a;
            l_map.b = b;
            l_map.off = off;
            l_map.ino = ino;
            l_map.maj = maj;
            l_map.min = min;
            l_map.fsize = (uint64_t)st.st_size;
            l_map.mtime_ns = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
            snprintf(l_map.path, sizeof l_map.path, "%s", path);
            l_map.ok = 1;
        }
        break;
    }
    fclose(f);
    return l_map.ok;
}

static int lend_file(void)                           /* index of l_map's file in l_file, -1 if the table is full */
{
    for (int i = 0; i < l_nfile; i++)
        if (l_file[i].ino == l_map.ino && !strcmp(l_file[i].path, l_map.path))
            return i;
    if (l_nfile >= LEND_MAX_FILE)
        return -1;
    snprintf(l_file[l_nfile].path, sizeof l_file[0].path, "%s", l_map.path);
    l_file[l_nfile].ino = l_map.ino;
    l_file[l_nfile].fsize = l_map.fsize;
    l_file[l_nfile].mtime_ns = l_map.mtime_ns;
    l_file[l_nfile].fd = -1;
    return l_nfile++;
}

static uint64_t lend_key(const unsigned char *p, uint64_t n)
{
    uint64_t h = 1469598103934665603ull;
    const uint64_t k = n < 4096 ? n : 4096;
    for (uint64_t i = 0; i < k; i++)
        h = (h ^ p[i]) * 1099511628211ull;
    for (uint64_t i = n - k; i < n; i++)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static int lend_sock_start(void);

/* A copy of n bytes from host address src to device address dst has returned without error. */
static __attribute__((noinline)) void lend_copy(uint64_t dst, uintptr_t src, uint64_t n)
{
    pthread_mutex_lock(&l_mu);
    struct lend_alloc *al = NULL;
    for (int i = 0; i < l_nalloc; i++)
        if (l_alloc[i].size && dst >= l_alloc[i].base && dst + n <= l_alloc[i].base + l_alloc[i].size) {
            al = &l_alloc[i];
            break;
        }
    if (!al) {                                        /* not into device memory we know (or a copy to the host) */
        pthread_mutex_unlock(&l_mu);
        return;
    }
    const uint64_t off = dst - al->base;
    for (int i = 0; i < l_nrange; i++) {             /* what was there before is no longer what its file says */
        struct lend_range *r = &l_range[i];
        if (r->n && r->base == al->base && off < r->off + r->n && r->off < off + n) {
            if (al->exported > 0)
                lend_line("D %llx %llu %llu", (unsigned long long)r->base, (unsigned long long)r->off, (unsigned long long)r->n);
            r->n = 0;
        }
    }
    int fi;
    if (!lend_source(src, n) || l_nrange >= LEND_MAX_RANGE || (fi = lend_file()) < 0) {
        pthread_mutex_unlock(&l_mu);
        return;
    }
    if (h_lend && al->vmm && h_vmm_lend && !al->exported) {
        if (lend_sock_start() == 0) {
            al->exported = 1;
            char uuid[48] = "?";
            void *c = NULL;
            if (pd_cuCtxGetCurrent && pd_cuCtxGetCurrent(&c) == 0 && c) {
                pthread_mutex_lock(&pd_ctx_mu);
                for (int i = 0; i < pd_nctx; i++)
                    if (pd_ctx[i].ctx == c && pd_ctx[i].uuid[0])
                        snprintf(uuid, sizeof uuid, "%s", pd_ctx[i].uuid);
                pthread_mutex_unlock(&pd_ctx_mu);
            }
            lend_line("V %llx %llu %s %d", (unsigned long long)al->base, (unsigned long long)al->size_r,
                      uuid, (int)getpid());
        } else {
            al->exported = -1;
        }
    }
    if (h_lend && !al->vmm && !al->exported) {       /* fallback: CUDA IPC handle for non-VMM allocations */
        unsigned char h[64];
        memset(h, 0, sizeof h);
        int e = l_ipc_get ? l_ipc_get(h, al->base) : -1;
        if (e != 0) {
            al->exported = -1;
            pd_log("lending: the driver does not export the allocation at %llx (error %d)", (unsigned long long)al->base, e);
        } else {
            al->exported = 1;
            char hex[129], uuid[48] = "?";
            for (int i = 0; i < 64; i++)
                snprintf(hex + 2 * i, 3, "%02x", h[i]);
            void *c = NULL;
            if (pd_cuCtxGetCurrent && pd_cuCtxGetCurrent(&c) == 0 && c) {
                pthread_mutex_lock(&pd_ctx_mu);
                for (int i = 0; i < pd_nctx; i++)
                    if (pd_ctx[i].ctx == c && pd_ctx[i].uuid[0])
                        snprintf(uuid, sizeof uuid, "%s", pd_ctx[i].uuid);
                pthread_mutex_unlock(&pd_ctx_mu);
            }
            lend_line("A %llx %llu %s %s", (unsigned long long)al->base, (unsigned long long)al->size, uuid, hex);
        }
    }
    struct lend_range *r = &l_range[l_nrange++];
    r->base = al->base;
    r->off = off;
    r->n = n;
    r->file = fi;
    r->file_off = l_map.off + (src - l_map.a);
    /* W: lent (the allocation is exported). S: only known to this process, for making room. Same fields. */
    lend_line("%c %llx %llu %llu %x:%x %llu %llu %llu %llu %016llx %s", al->exported > 0 ? 'W' : 'S',
              (unsigned long long)al->base, (unsigned long long)off, (unsigned long long)n, l_map.maj, l_map.min,
              (unsigned long long)l_map.ino, (unsigned long long)r->file_off, (unsigned long long)l_map.fsize,
              (unsigned long long)l_map.mtime_ns, (unsigned long long)lend_key((const unsigned char *)src, n), l_map.path);
    pthread_mutex_unlock(&l_mu);
}

/* ---- making room: the engine's memory can be taken away and put back (PAOD_SWAP=1) -----------------------------
 * Large allocations are answered with an address range and separately created physical memory mapped into it (the
 * driver's virtual-memory calls). Computing on such memory costs the same as on ordinary memory. Releasing the
 * physical memory and mapping new memory at the same addresses takes a few milliseconds whatever the size; what costs
 * time is bringing the contents back (measured on a 3090: 9 to 12 GiB/s).
 *
 * When. Only while the gate is closed and the process is drained, i.e. inside host_quiesce(): a guest asks for room
 * by writing the number of MiB it needs into <dir>/swap-<pid>.req. The keeper then releases allocations that hold
 * file-backed bytes (largest first) until that much is free; the few bytes in them that are not from a file are
 * copied to the host first. h_away is set before, and every submitting thread waits while it is set (host_pre).
 * When the gate opens (or the hard cap passes) the keeper creates the memory again, maps it at the old addresses,
 * copies the file ranges back from the files (kept open since the release) and the saved bytes from the host, and
 * only then lets the threads go.
 *
 * What this costs and risks. The engine resumes later than the gate opens, by the copy back. Putting back needs the
 * guest to have returned the memory: the keeper retries until the driver gives it, so a guest that keeps the memory
 * keeps the engine waiting (its time limit, enforced by the daemon, ends that). Table lines: O = taken away,
 * I = put back.  The idea of remapping an unmodified program's memory under fixed addresses is Nixie's (OSDI '26). */
#define SWAP_MIN (8u << 20)          /* smaller allocations stay ordinary */
struct s_prop {
    int type, handle_types, loc_type, loc_id;
    void *win32;
    unsigned char flags[8];
};
struct s_acc {
    int loc_type, loc_id, flags;
};
static int (*s_reserve)(uint64_t *, size_t, size_t, uint64_t, unsigned long long);
static int (*s_create)(uint64_t *, size_t, const void *, unsigned long long);
static int (*s_map)(uint64_t, size_t, size_t, uint64_t, unsigned long long);
static int (*s_access)(uint64_t, size_t, const void *, size_t);
static int (*s_unmap)(uint64_t, size_t);
static int (*s_release)(uint64_t);
static int (*s_addr_free)(uint64_t, size_t);
static int (*s_gran_fn)(size_t *, const void *, int);
static int (*s_export)(void *, uint64_t, int, unsigned long long);
static int (*s_devcount)(int *);
static pthread_once_t h_dev_once = PTHREAD_ONCE_INIT;
static int (*s_dtoh)(void *, uint64_t, size_t);
static int (*s_htod)(uint64_t, const void *, size_t);
static uint64_t s_gran;
static uint64_t s_away_bytes;
static int l_sock_started;
static int l_sock_fd = -1;
static char l_sock_path[108];

static void *lend_sock_main(void *arg)
{
    (void)arg;
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);
    prctl(PR_SET_NAME, "paod-lend", 0, 0, 0);
    int ctx_bound = 0;
    while (!h_stop && l_sock_fd >= 0) {
        int cfd = accept(l_sock_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if (!ctx_bound && pd_cuCtxSetCurrent) {
            pthread_mutex_lock(&pd_ctx_mu);
            for (int i = 0; i < pd_nctx; i++)
                if (!pd_ctx[i].dead && pd_ctx[i].ctx) {
                    if (pd_cuCtxSetCurrent(pd_ctx[i].ctx) == 0)
                        ctx_bound = 1;
                    break;
                }
            pthread_mutex_unlock(&pd_ctx_mu);
        }
        uint64_t base = 0;
        ssize_t nr = recv(cfd, &base, sizeof base, MSG_WAITALL);
        if (nr != (ssize_t)sizeof base) {
            close(cfd);
            continue;
        }
        struct {
            uint64_t size_r;
            int32_t status;
            int32_t pad;
        } hdr = {0, -1, 0};
        int efd = -1;
        pthread_mutex_lock(&l_mu);
        for (int i = 0; i < l_nalloc; i++) {
            struct lend_alloc *al = &l_alloc[i];
            if (al->size && al->base == base && al->vmm == 1 && !al->away && s_export) {
                int rc = s_export(&efd, al->handle, 1 /* CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR */, 0);
                if (rc == 0 && efd >= 0) {
                    hdr.size_r = al->size_r;
                    hdr.status = 0;
                } else {
                    hdr.status = rc ? rc : -2;
                    efd = -1;
                }
                break;
            }
        }
        pthread_mutex_unlock(&l_mu);

        struct iovec iov = { &hdr, sizeof hdr };
        struct msghdr msg;
        memset(&msg, 0, sizeof msg);
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        union {
            char buf[CMSG_SPACE(sizeof(int))];
            struct cmsghdr align;
        } cbuf;
        if (hdr.status == 0 && efd >= 0) {
            memset(&cbuf, 0, sizeof cbuf);
            msg.msg_control = cbuf.buf;
            msg.msg_controllen = sizeof cbuf.buf;
            struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
            cm->cmsg_level = SOL_SOCKET;
            cm->cmsg_type = SCM_RIGHTS;
            cm->cmsg_len = CMSG_LEN(sizeof(int));
            memcpy(CMSG_DATA(cm), &efd, sizeof(int));
        }
        if (sendmsg(cfd, &msg, MSG_NOSIGNAL) < 0) {
        }
        if (efd >= 0)
            close(efd);
        close(cfd);
    }
    return NULL;
}

/* Messages about a feature that was asked for (PAOD_LEND, PAOD_SWAP) and cannot work as asked: printed even without
 * PAOD_DEBUG. Each is printed at most once per process. */
static void host_warn(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void host_warn(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = snprintf(buf, sizeof buf, "[paod %d] ", (int)getpid());
    n += vsnprintf(buf + n, sizeof buf - (size_t)n - 2, fmt, ap);
    va_end(ap);
    if (n > (int)sizeof buf - 2)
        n = (int)sizeof buf - 2;
    buf[n++] = '\n';
    if (write(2, buf, (size_t)n) < 0) {
    }
}

/* l_mu held. */
static int lend_sock_start(void)
{
    if (l_sock_started)
        return l_sock_fd >= 0 ? 0 : -1;
    l_sock_started = 1;
    struct sockaddr_un addr;
    int n = snprintf(l_sock_path, sizeof l_sock_path, "%s/lend-%d.sock", pd_dir(), (int)getpid());
    if (n <= 0 || n >= (int)sizeof l_sock_path || n >= (int)sizeof addr.sun_path) {
        host_warn("lending: the socket path %s is %d bytes, longer than a Unix socket allows (%d): nothing is lent; use a "
                "shorter PAOD_DIR", l_sock_path, n, (int)sizeof addr.sun_path - 1);
        l_sock_path[0] = 0;
        return -1;
    }
    unlink(l_sock_path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return -1;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", l_sock_path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0 || chmod(l_sock_path, 0600) != 0 || listen(fd, 32) != 0) {
        host_warn("lending: cannot listen on %s (%s): nothing is lent", l_sock_path, strerror(errno));
        close(fd);
        unlink(l_sock_path);
        l_sock_path[0] = 0;
        return -1;
    }
    l_sock_fd = fd;
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 256 * 1024);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &at, lend_sock_main, NULL) != 0) {
        close(fd);
        l_sock_fd = -1;
        unlink(l_sock_path);
        l_sock_path[0] = 0;
        pthread_attr_destroy(&at);
        return -1;
    }
    pthread_attr_destroy(&at);
    return 0;
}

static int swap_map(struct lend_alloc *al)           /* physical memory for al, mapped at al->base; 0 = done */
{
    const int htype = (h_vmm_lend && !h_swap) ? 1 /* CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR */ : 0;
    struct s_prop p = {1, htype, 1, al->dev, NULL, {0}};
    struct s_acc ac = {1, al->dev, 3};
    uint64_t h = 0;
    int e = s_create(&h, al->size_r, &p, 0);
    if (e != 0)
        return e;
    e = s_map(al->base, al->size_r, 0, h, 0);
    if (e == 0)
        e = s_access(al->base, al->size_r, &ac, 1);
    if (e != 0) {
        s_release(h);
        return e;
    }
    al->handle = h;
    return 0;
}

/* The engine asks for `size` bytes of device memory: answer with remappable memory. 0 = done, *out is the address. */
static int swap_alloc(uint64_t *out, uint64_t size)
{
    int dev = 0;
    if (!pd_cuCtxGetDevice || pd_cuCtxGetDevice(&dev) != 0)
        return -1;
    pthread_mutex_lock(&l_mu);
    if (!s_gran) {
        const int htype = (h_vmm_lend && !h_swap) ? 1 : 0;
        struct s_prop p = {1, htype, 1, dev, NULL, {0}};
        size_t g = 0;
        s_gran = (s_gran_fn && s_gran_fn(&g, &p, 0) == 0 && g) ? g : (2u << 20);
    }
    int k = -1;
    for (int i = 0; i < l_nalloc && k < 0; i++)
        if (!l_alloc[i].size)
            k = i;
    if (k < 0 && l_nalloc < LEND_MAX_ALLOC)
        k = l_nalloc++;
    if (k < 0) {
        pthread_mutex_unlock(&l_mu);
        return -1;
    }
    struct lend_alloc *al = &l_alloc[k];
    memset(al, 0, sizeof *al);
    al->size_r = (size + s_gran - 1) / s_gran * s_gran;
    al->dev = dev;
    uint64_t va = 0;
    if (s_reserve(&va, al->size_r, 0, 0, 0) != 0) {
        pthread_mutex_unlock(&l_mu);
        return -1;
    }
    al->base = va;
    if (swap_map(al) != 0) {
        s_addr_free(va, al->size_r);
        pthread_mutex_unlock(&l_mu);
        return -1;                                    /* e.g. out of memory: the ordinary call reports it properly */
    }
    al->vmm = 1;
    al->size = size;
    *out = va;
    pthread_mutex_unlock(&l_mu);
    return 0;
}

/* Called by the keeper with the gate closed, the process drained and its context current. */
static void swap_request(void)
{
    char path[320], txt[32];
    snprintf(path, sizeof path, "%s/swap-%d.req", pd_dir(), (int)getpid());
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return;
    ssize_t k = read(fd, txt, sizeof txt - 1);
    close(fd);
    unlink(path);
    if (k <= 0)
        return;
    txt[k] = 0;
    const uint64_t want = strtoull(txt, NULL, 10) << 20;
    if (!want)
        return;
    const uint64_t t0 = pd_now();
    uint64_t got = 0, saved = 0;
    int n = 0;
    pthread_mutex_lock(&l_mu);
    pd_store(&h_away, 1);                            /* from here on nothing of the process may reach the card */
    while (got < want) {
        struct lend_alloc *al = NULL;                 /* the largest allocation that holds file-backed bytes */
        for (int i = 0; i < l_nalloc; i++) {
            struct lend_alloc *c = &l_alloc[i];
            if (!c->size || !c->vmm || c->away || (al && c->size_r <= al->size_r))
                continue;
            int has = 0;
            for (int j = 0; j < l_nrange && !has; j++)
                has = l_range[j].n && l_range[j].base == c->base;
            if (has)
                al = c;
        }
        if (!al)
            break;
        /* its file ranges in address order; what lies between them is saved on the host */
        struct lend_range *rs[16];
        int nr = 0, ok = 1;
        for (int j = 0; j < l_nrange && ok; j++)
            if (l_range[j].n && l_range[j].base == al->base) {
                if (nr == 16)
                    ok = 0;
                else
                    rs[nr++] = &l_range[j];
            }
        for (int a = 1; a < nr; a++)
            for (int b = a; b > 0 && rs[b]->off < rs[b - 1]->off; b--) {
                struct lend_range *t = rs[b];
                rs[b] = rs[b - 1];
                rs[b - 1] = t;
            }
        struct s_gap gaps[17];
        int ng = 0;
        uint64_t pos = 0;
        for (int j = 0; j < nr && ok; j++) {
            struct stat st;
            int f = rs[j]->file;
            if (rs[j]->off < pos)
                ok = 0;                               /* overlapping ranges: leave this one alone */
            if (ok && l_file[f].fd < 0) {            /* the file must still be the one that was loaded */
                int ffd = open(l_file[f].path, O_RDONLY | O_CLOEXEC);
                if (ffd < 0 || fstat(ffd, &st) != 0 || (uint64_t)st.st_ino != l_file[f].ino
                    || (uint64_t)st.st_size != l_file[f].fsize
                    || (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec != l_file[f].mtime_ns) {
                    if (ffd >= 0)
                        close(ffd);
                    ok = 0;
                } else {
                    l_file[f].fd = ffd;
                }
            }
            if (ok && rs[j]->off > pos) {
                gaps[ng].off = pos;
                gaps[ng].n = rs[j]->off - pos;
                ng++;
            }
            pos = rs[j]->off + rs[j]->n;
        }
        if (ok && pos < al->size) {
            gaps[ng].off = pos;
            gaps[ng].n = al->size - pos;
            ng++;
        }
        for (int j = 0; j < ng && ok; j++) {
            gaps[j].buf = malloc(gaps[j].n);
            if (!gaps[j].buf || s_dtoh(gaps[j].buf, al->base + gaps[j].off, gaps[j].n) != 0)
                ok = 0;
            else
                saved += gaps[j].n;
        }
        if (ok && s_unmap(al->base, al->size_r) != 0)
            ok = 0;
        if (!ok) {
            al->vmm = 2;                              /* not a candidate again */
            continue;
        }
        s_release(al->handle);
        al->gaps = malloc(sizeof(struct s_gap) * (size_t)(ng ? ng : 1));
        memcpy(al->gaps, gaps, sizeof(struct s_gap) * (size_t)ng);
        al->ngap = ng;
        al->away = 1;
        got += al->size_r;
        n++;
    }
    s_away_bytes = got;
    if (!got)
        pd_store(&h_away, 0);
    lend_line("O %llu %d %.1f %llu %llu", (unsigned long long)got, n, (double)(pd_now() - t0) / 1e6,
              (unsigned long long)saved, (unsigned long long)want);
    pthread_mutex_unlock(&l_mu);
}

/* Put back everything that is away, then let the threads go. Keeper thread. */
static void swap_in(int ai)
{
    const uint64_t t0 = pd_now();
    uint64_t back = 0, tries = 0;
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++)
        if (pd_ctx[i].att == ai && !pd_ctx[i].dead) {
            pd_cuCtxSetCurrent(pd_ctx[i].ctx);
            break;
        }
    pthread_mutex_unlock(&pd_ctx_mu);
    pthread_mutex_lock(&l_mu);
    for (int i = 0; i < l_nalloc; i++) {
        struct lend_alloc *al = &l_alloc[i];
        if (!al->size || !al->away)
            continue;
        while (swap_map(al) != 0) {                   /* no room yet: the guest still holds it */
            pthread_mutex_unlock(&l_mu);
            if (tries++ % 200 == 0)
                lend_line("I waiting for memory to put %llu bytes back", (unsigned long long)al->size_r);
            host_sleep_ns(5000000);
            pthread_mutex_lock(&l_mu);
        }
        for (int j = 0; j < l_nrange; j++) {
            struct lend_range *r = &l_range[j];
            if (!r->n || r->base != al->base)
                continue;
            const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE), lo = r->file_off / pg * pg;
            void *m = mmap(NULL, r->file_off - lo + r->n, PROT_READ, MAP_PRIVATE, l_file[r->file].fd, (off_t)lo);
            if (m == MAP_FAILED || s_htod(al->base + r->off, (char *)m + (r->file_off - lo), r->n) != 0)
                lend_line("I FAILED to bring back %llu bytes of %s", (unsigned long long)r->n, l_file[r->file].path);
            if (m != MAP_FAILED)
                munmap(m, r->file_off - lo + r->n);
        }
        for (int j = 0; j < al->ngap; j++) {
            if (s_htod(al->base + al->gaps[j].off, al->gaps[j].buf, al->gaps[j].n) != 0)
                lend_line("I FAILED to bring back %llu saved bytes", (unsigned long long)al->gaps[j].n);
            free(al->gaps[j].buf);
        }
        free(al->gaps);
        al->gaps = NULL;
        al->ngap = 0;
        al->away = 0;
        back += al->size_r;
    }
    s_away_bytes = 0;
    lend_line("I %llu %.1f %llu", (unsigned long long)back, (double)(pd_now() - t0) / 1e6, (unsigned long long)tries);
    pd_store(&h_away, 0);
    pd_futex_wake(&h_away, INT_MAX);
    pthread_mutex_unlock(&l_mu);
}

static __attribute__((noinline)) void host_wait_back(void)
{
    while (pd_load(&h_away))
        pd_futex_wait(&h_away, 1, 50000000ll);
}

/* Lending in VMM mode and making room answer the service's large allocations with virtual-memory allocations. Legacy
 * CUDA IPC (cuIpcGetMemHandle) does not work on such memory, and a service on several GPUs uses it between its workers
 * (vLLM's custom all-reduce, NCCL's P2P transport). So both are for a process that sees one GPU. Decided once, at the
 * first large allocation, when the process has initialized CUDA: with more than one GPU, lending exports the allocations
 * as they are (CUDA IPC, which guests map writable, as before the VMM mode) and making room is off. */
static void vmm_check_devices(void)
{
    int n = 0;
    if (!s_devcount || s_devcount(&n) != 0 || n <= 1)
        return;
    if (h_vmm_lend) {
        if (!l_ipc_get)
            h_lend = 0;
        __atomic_store_n(&h_vmm_lend, 0, __ATOMIC_RELEASE);
        host_warn(l_ipc_get ? "lending: this process sees %d GPUs; CUDA IPC between the workers of a multi-GPU service does not "
                            "work on VMM memory, so lending exports the allocations as they are (CUDA IPC; guests can write them)"
                          : "lending: this process sees %d GPUs and the driver lacks cuIpcGetMemHandle: lending is off", n);
    }
    if (h_swap) {
        __atomic_store_n(&h_swap, 0, __ATOMIC_RELEASE);
        host_warn("making room: this process sees %d GPUs; it would break CUDA IPC between the workers, so it is off", n);
    }
    h_note = h_lend || h_swap;
}

static int pd_role_alloc(pd_fn real, PD_ARGS_DECL)          /* cuMemAlloc(CUdeviceptr *, size_t) */
{
    if (pd_unlikely(h_swap || h_vmm_lend) && a0 && a1 >= (h_swap ? SWAP_MIN : (2u << 20))) {
        pthread_once(&h_dev_once, vmm_check_devices);
        const uint64_t vmin = h_swap ? SWAP_MIN : (2u << 20);
        if ((h_swap || h_vmm_lend) && a1 >= vmin && swap_alloc((uint64_t *)a0, (uint64_t)a1) == 0)
            return 0;
    }
    int r = real(PD_ARGS);
    if (pd_unlikely(h_note) && r == 0 && a0 && a1 >= LEND_MIN) {
        pthread_mutex_lock(&l_mu);
        int k = -1;
        for (int i = 0; i < l_nalloc && k < 0; i++)
            if (!l_alloc[i].size)
                k = i;
        if (k < 0 && l_nalloc < LEND_MAX_ALLOC)
            k = l_nalloc++;
        if (k >= 0) {
            memset(&l_alloc[k], 0, sizeof l_alloc[k]);
            l_alloc[k].base = *(uint64_t *)a0;
            l_alloc[k].size = (uint64_t)a1;
        }
        pthread_mutex_unlock(&l_mu);
    }
    return r;
}

static int pd_role_free(pd_fn real, PD_ARGS_DECL)           /* cuMemFree(CUdeviceptr) */
{
    if (pd_unlikely(h_note)) {
        pthread_mutex_lock(&l_mu);
        for (int i = 0; i < l_nalloc; i++)
            if (l_alloc[i].size && l_alloc[i].base == (uint64_t)a0) {
                struct lend_alloc *al = &l_alloc[i];
                if (al->exported > 0)
                    lend_line("F %llx", (unsigned long long)al->base);    /* before the memory goes */
                for (int j = 0; j < l_nrange; j++)
                    if (l_range[j].base == al->base)
                        l_range[j].n = 0;
                const int vmm = al->vmm;
                if (vmm) {                            /* ours: unmap, release, give the address range back */
                    if (!al->away) {
                        s_unmap(al->base, al->size_r);
                        s_release(al->handle);
                    } else {
                        for (int j = 0; j < al->ngap; j++)
                            free(al->gaps[j].buf);
                        free(al->gaps);
                    }
                    s_addr_free(al->base, al->size_r);
                }
                al->size = 0;
                pthread_mutex_unlock(&l_mu);
                return vmm ? 0 : real(PD_ARGS);
            }
        pthread_mutex_unlock(&l_mu);
    }
    return real(PD_ARGS);
}

static void host_atfork_child(void)
{
    h_lend = h_vmm_lend = h_swap = h_note = 0;    /* the child does not own the parent's memory or its table */
    __atomic_store_n(&h_away, 0, __ATOMIC_RELEASE);
    l_fd = -1;
    l_fd_tried = 1;
    l_sock_started = 0;
    l_sock_fd = -1;
    l_sock_path[0] = 0;
    /* the child has no keeper and does not own the parent's slot: it starts unmanaged */
    __atomic_store_n(&h_natt, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&h_unmanaged, 0, __ATOMIC_RELEASE);
    h_unm = 0;
    h_keeper_started = 0;
    pd_nctx = 0;
    h_depth = 0;
    h_in = 0;
}

static void pd_role_ready(void)
{
    pthread_atfork(NULL, NULL, host_atfork_child);
    const char *el = getenv("PAOD_LEND");
    if (el && *el && *el != '0') {
        l_ipc_get = pd_own("cuIpcGetMemHandle");
        h_lend = 1;
    }
    const char *es = getenv("PAOD_SWAP");
    const int want_swap = es && *es && *es != '0';
    if (want_swap || h_lend) {
        s_reserve = pd_own("cuMemAddressReserve");
        s_create = pd_own("cuMemCreate");
        s_map = pd_own("cuMemMap");
        s_access = pd_own("cuMemSetAccess");
        s_unmap = pd_own("cuMemUnmap");
        s_release = pd_own("cuMemRelease");
        s_addr_free = pd_own("cuMemAddressFree");
        s_gran_fn = pd_own("cuMemGetAllocationGranularity");
        s_export = pd_own("cuMemExportToShareableHandle");
        s_devcount = pd_own("cuDeviceGetCount");
        s_dtoh = pd_own("cuMemcpyDtoH_v2");
        s_htod = pd_own("cuMemcpyHtoD_v2");
        const int vmm_ok = s_reserve && s_create && s_map && s_access && s_unmap && s_release && s_addr_free;
        if (want_swap) {
            if (vmm_ok && s_dtoh && s_htod)
                h_swap = 1;
            else
                pd_log("making room: this driver lacks the virtual-memory calls");
        } else if (h_lend && strcmp(el, "ipc") != 0 && vmm_ok && s_export) {
            h_vmm_lend = 1;
            pd_log("lending: VMM POSIX_FD export active (guests import with hardware PROT_READ)");
        }
    }
    if (h_lend && !h_vmm_lend && !l_ipc_get) {
        h_lend = 0;
        pd_log("lending: driver has neither VMM POSIX_FD nor cuIpcGetMemHandle");
    }
    h_note = h_lend || h_swap;
}

__attribute__((destructor)) static void host_fini(void)
{
    h_stop = 1;
    if (l_sock_fd >= 0) {
        close(l_sock_fd);
        l_sock_fd = -1;
    }
    if (l_sock_path[0]) {
        unlink(l_sock_path);
        l_sock_path[0] = 0;
    }
    if (h_note && l_fd >= 0)
        lend_line("X");
    if (h_pid != getpid())
        return;
    int n = __atomic_load_n(&h_natt, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        struct pd_host *me = h_att[i].me;
        pd_store(&me->start_real_ns, 0);             /* not live any more */
        pd_store(&me->pid, 0);
    }
}
