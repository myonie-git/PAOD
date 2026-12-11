/* paod-arbiter: owns the gate block of each managed card and hands out exclusive windows.
 *
 *   paod-arbiter --gpu GPU-UUID[=SLACKFILE] [--also GPU-UUID ...] [--gpu ...] [options]
 *
 * One thread per card. For each request of a guest (see pd_gate.h for the protocol):
 *   1. admission    not before the pacing time; with a slack file, only if the service can be held now
 *   2. close        gate = seq; every host process answers when its work on the card has drained
 *   3. length       decided when the card is quiet: min(asked, max window, slack left - margin)
 *   4. grant        the guest owns the card until the deadline
 *   5. open         at the guest's release or at the deadline, whichever comes first; report written
 * A host that does not answer within the acknowledge timeout aborts the attempt (the gate reopens, the
 * request stays queued). Hosts protect themselves too: none waits past the hard cap (see host.c).
 *
 * Options (times in microseconds)
 *   --max-window-us N   longest window (20000)       --min-window-us N  shortest worth granting (1000)
 *   --min-gap-us N      open time between windows (2000)
 *   --default-window-us N  length given to a request that names none, and to a window for an idle service (default:
 *                       the longest window)
 *   --credit-borrow     with a slack file: a single trial longer than the slack left now (a guest asking for at least
 *                       --credit-min-us, 12000) may get its window from the forwarder's credit figure (forwarder.py
 *                       --latency-bank); the service is paid back by the pause that follows (--step-duty). Off by default
 *   --step-duty         with a slack file: the duty cap is also bounded by the step-pacing share the forwarder
 *                       publishes, 1 - step / per-token target, so that a long window is followed by proportionally long
 *                       unpaused time. Off by default
 *   --duty-headroom     with a slack file: the share of time the service may be held follows its headroom,
 *                       1 - p99 / (guard x limit) for the per-token latency the forwarder publishes (its own latency,
 *                       holds taken out, with forwarder.py --net-gaps), never above --duty. Held evenly for a share
 *                       d of the time, every request slows down by 1/(1-d); this keeps the p99 at guard x limit
 *   --duty F            cap on held time / wall time (0.5): after a window in which the service was held for h,
 *                       the card is not taken from it again before max(min gap, h * (1 - F) / F) has passed.
 *                       With a slack file whose forwarder runs --capacity-guard the cap is also bounded by what the
 *                       service's KV cache allows (the forwarder publishes that share; the smaller one counts).
 *                       "Held" runs from the moment the card is quiet to the reopening of the gate. The time the
 *                       service needs to finish what it has on the card (the drain, 20 to 30 ms with a busy LLM
 *                       engine) is its own work, so the gate is closed that much earlier (median of the last
 *                       drains) and the drain overlaps the pause; a grant that then comes too early is paid back
 *                       in the next pause. --no-pace-lead: close only when the pause is over, as before
 *   --no-idle           with a slack file, by default a service with no request in flight is treated differently:
 *                       the window is not cut to the slack and there is no pause after it, and it is taken back
 *                       the moment a request arrives (flag ARRIVAL). The slack then only has to cover the guest's
 *                       shortest useful window, since that is the most an arriving request can be made to wait,
 *                       and the forwarder's figure is used in full: with nothing in flight it is the first-token
 *                       reserve of the longest recent prompt, not an estimate of running requests. --no-idle: an
 *                       idle service is handled like a busy one
 *   --settle-us N       with a slack file: when the slack read at the moment the card is quiet is too short for
 *                       the request, look again for up to this long before giving up (0 = off, the default). Tried
 *                       with 3000 on an RTX 4090, Interactive tier, 2.0 and 3.6 requests/s: it turned 9 of 156 and 7 of
 *                       114 such closures into windows and kept the service waiting about 2 ms longer in the others
 *   --ack-timeout-us N  (100000)                     --hard-cap-us N    (250000)
 *   --margin-us N       slack kept back for the close/open overhead (1000)
 *   --slack-fraction F  with a slack file: use at most this share of the slack the forwarder reports (0.7).
 *                       The forwarder's figure rests on estimates; using all of it leaves requests exactly at
 *                       their limit, and the p99 then lands on either side of it
 *   --catchup-after-us N  with a slack file: after a window that held the service longer than N (default 100000),
 *                       no new window until the service has caught up: every request that arrived meanwhile has
 *                       its first token, and the service has produced a token since the gate opened (0 = off)
 *   --p99-guard F       with a slack file: no window while the service's p99 over the forwarder's rolling
 *                       period (30 s) is above F times its limit, for either latency (0.9; 0 = off). The slack
 *                       figure looks ahead from one moment; this looks at what actually happened
 *   --stale-us N        a slack file not republished for this long counts as "no slack" (50000)
 *   --host-spin-us N    parked host threads poll this long before the deadline instead of sleeping (0)
 *   --no-hw             do not read the card's state (clock, power, temperature, clock events) after windows
 *   --no-foreign-check  do not compare the driver's list of processes on the card with the slots after windows
 *                       (PD_WF_FOREIGN; see foreign_on below)
 *   --duty-from-close   the --duty cap counts the whole closing (from closing the gate, not from the moment the
 *                       host is quiet), and closings that were given up count too. For a host whose promise is
 *                       progress (a training job): its launching thread is stopped while the card works off what is
 *                       queued, about 60 ms per closing for LoRA fine-tuning, and that costs it steps.
 *   --close-at-sync-us N with a guest waiting, wait up to N us for the host's next blocking call (a synchronize, a
 *                       blocking copy to the host) and close the gate right after it: little is queued then, so the
 *                       card is quiet at once. 0 = close at once (the default).
 *   --kill-overrun-us N a guest whose window ended by the clock and that has still not left the card N us later is
 *                       killed (0 = never, the default). A kernel that does not end would otherwise share the card
 *                       with the service until the guest's time limit: measured next to vLLM, the service then runs
 *                       about three times slower per token for as long as the guest stays.
 *   --also GPU-UUID     another card of the service on the --gpu card before it (a service that spans cards, e.g.
 *                       tensor parallel with one worker process per card). The cards then share that card's gate
 *                       block: this card's gate file becomes a symbolic link to it. One closing of the gate stops
 *                       every worker; when they are all quiet, every card of the service is free, and the window is
 *                       granted to the oldest request and, at the same time and until the same deadline, to one
 *                       waiting guest on each of the other cards. The service pays for one window
 *   --rendezvous M      a service that spans cards: how its workers keep step at a closed gate. launches (default):
 *                       a worker does not wait at the gate while another has made more kernel and graph launches; it
 *                       goes on until it has caught up (otherwise the one that is ahead waits on its card for the
 *                       other's part of a collective and never drains). graphs: only graph launches are counted.
 *                       off: every worker stops at its next call (most closings then fail with a real engine)
 *   --confirm-us N      a service that spans cards whose workers keep step: once every worker has acknowledged and
 *                       the acknowledgements are locked (nothing can be submitted any more), each worker drains once
 *                       more and confirms; the window is granted only then. A worker that kept step may have
 *                       submitted work after its first drain began, which that drain does not cover; if this work
 *                       cannot end while the peers are held, the closing is given up (flag 0x800) instead of
 *                       granting a window on a busy card. N is the least time to wait for the confirmations after
 *                       the lock (2000); they are awaited until the acknowledgement limit in any case. 0 = do not
 *                       ask for a confirmation (the behaviour before this option existed)
 *   --log DIR           one CSV per card, a line per attempt: DIR/windows-<UUID>.csv (a group: the first card's
 *                       file, one line per guest of a shared window, same seq)
 *   --cpu N             pin the arbiter threads to this CPU
 *   --dir DIR           gate directory (default $PAOD_DIR or /dev/shm/paod-gate)
 */
#include "pd_common.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <sys/file.h>

#include "paod_slack.h"

#define MS 1000000ull
#define US 1000ull

struct cfg {
    uint64_t max_window, default_window, min_window, min_gap, ack_timeout, hard_cap, margin, stale, host_spin;
    uint64_t credit_min;              /* shortest explicit min_ns eligible for borrow-now-pay-later credit */
    uint64_t confirm;                 /* --confirm-us: least wait for the workers' confirmations after the lock; 0 = none */
    double duty, slack_frac, p99_guard;
    const char *log_dir;
    int cpu;
    int no_hw;
    int no_foreign;                   /* --no-foreign-check */
    int pace_lead;                    /* close the gate ahead of the end of the pause, by the expected drain */
    int duty_headroom;                /* the duty cap follows the service's headroom to its per-token limit */
    int idle;                         /* longer windows, taken back on arrival, while the service has nothing in flight */
    int credit_borrow;                /* --credit-borrow: borrow-now-pay-later windows for long single trials (default off) */
    int step_duty;                    /* --step-duty: also cap the duty by the forwarder's step-pacing share (default off) */
    uint64_t settle;                  /* how long to look again when the first slack reading is too short */
    uint64_t kill_overrun;            /* kill a guest that is still on the card this long after its window was taken back */
    int duty_close;                   /* the duty cap counts from closing the gate, and abandoned closings too */
    uint64_t close_at_sync;           /* wait this long for the host's next blocking call before closing */
    uint64_t catchup_after;           /* --catchup-after-us: a hold longer than this owes the service a catch-up */
    int rv;                           /* a service over several cards: its workers keep step (1 launches, 2 graphs, 0 off) */
};
static struct cfg cfg = {
    .max_window = 20 * MS, .default_window = 0, .min_window = 1 * MS, .min_gap = 2 * MS,
    .ack_timeout = 100 * MS, .hard_cap = 250 * MS, .margin = 1000 * US, .stale = 50 * MS, .host_spin = 0,
    .credit_min = 12 * MS, .duty = 0.5, .slack_frac = 0.7, .p99_guard = 0.9, .log_dir = NULL, .cpu = -1,
    .pace_lead = 1, .idle = 1, .credit_borrow = 0, .step_duty = 0, .settle = 0, .rv = 1, .confirm = 2 * MS,
    .catchup_after = 100 * MS,
};

struct gpu {
    char uuid[64];
    char slack_path[256];
    struct pd_block b;
    int fd;
    void *slack;                      /* mapped slack file, or NULL */
    uint64_t slack_ino, slack_tried;
    int slack_rw;                     /* the mapping is writable: holds are published in its gate section */
    uint64_t n_holds, held_total_us;  /* times the service was held (every host quiet -> gate open), and for how long */
    struct {                          /* guests whose window ended by the clock; they have not reported leaving the card */
        struct pd_guest *u;
        uint32_t req, pid, start_ticks;
        uint64_t t;
    } over[8];
    int n_over;
    uint64_t n_killed;                /* guests killed for staying on the card after their window (--kill-overrun-us) */
    uint64_t next_ok;                 /* pacing: the gate is not closed before this time */
    uint64_t quiet_ok;                /* pacing: the card should not be taken from the service again before this time */
    uint64_t owed;                    /* open time owed to the service: a grant came before quiet_ok */
    uint64_t drains[8];               /* last drain times (close -> every host quiet), ns */
    unsigned n_drains;
    unsigned noslack_run;             /* attempts in a row that ended without a window for lack of slack */
    unsigned abort_run;               /* attempts in a row that ended because a host did not get quiet in time */
    uint64_t n_relocks;               /* acknowledgements taken back while the arbiter was locking them */
    uint64_t n_unconfirmed;           /* closings given up because a locked worker did not confirm (--confirm-us) */
    double duty_sum;                  /* --duty-headroom: the duty used after each window, summed, and how many */
    uint64_t duty_n;
    double cap_sum;                   /* the forwarder's capacity cap as seen after each window, summed, and how many */
    uint64_t cap_n, cap_limited;      /* ... and how often it was the smaller of the two */
    double step_duty_sum;             /* the forwarder's live step-pacing duty ceiling, summed, and how many */
    uint64_t step_duty_n, step_duty_limited;
    uint64_t n_credit_windows;        /* single-trial long windows granted via borrow-now-pay-later credit */
    uint64_t n_settled;               /* windows granted only after looking at the slack again */
    uint64_t idle_ok;                 /* pacing while the service is idle: no gate closure before this time */
    uint64_t n_idle_windows, n_arrivals;   /* windows granted to an idle service; of those, taken back for a request */
    uint32_t deferred_req;            /* request already counted as deferred */
    int deferred_slot;
    uint64_t deferred_since;
    uint64_t guard_blocks;            /* admission checks refused by the p99 guard */
    void *nvh;                        /* NVML handle of the card, or NULL */
    uint64_t hw_read_ns_max, hw_read_ns_sum, hw_reads;
    uint64_t n_foreign;               /* windows reported with PD_WF_FOREIGN */
    int catchup;                      /* a long hold is owed a catch-up (--catchup-after-us) */
    uint64_t catchup_tok0, catchup_since; /* the service's token count when the gate opened; when a guest was first
                                           * kept waiting for the catch-up (0: not yet) */
    uint64_t n_catchups, catchup_ns_sum, catchup_ns_max;   /* catch-ups owed, time spent waiting for them */
    uint32_t foreign_pid;             /* the last process found that was in no slot */
    int foreign_nomatch, foreign_off; /* windows in a row in which no listed process existed here; the check gave up */
    FILE *log;
    pthread_t th;
    /* a service that spans cards: the other cards share this card's gate block (--also). In a guest's card mask
     * bit 0 is this card and bit k + 1 is mem[k]. */
    int nmem;
    struct {
        char uuid[64];
        char link[256];               /* this card's gate file: a symbolic link to the block */
        void *nvh;
    } mem[PD_MAX_CARDS - 1];
    uint64_t n_shared_windows, n_coguests;   /* windows granted to more than one guest; guests beyond the first */
    FILE *ablog;                      /* a service over several cards: one line per closing that was given up */
};
static struct gpu gpus[16];
static int ngpu;
static volatile sig_atomic_t stop_flag;

static void on_signal(int sig)
{
    (void)sig;
    stop_flag = 1;
}

static void msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void msg(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[arbiter] ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

/* ---- the card's state (NVML, loaded at run time; optional) ---------------------------------- */

static struct {
    int ok;
    int (*init)(void);
    int (*by_uuid)(const char *, void **);
    int (*clock)(void *, int, unsigned int *);
    int (*power)(void *, unsigned int *);
    int (*temp)(void *, int, unsigned int *);
    int (*reasons)(void *, unsigned long long *);
    int (*procs)(void *, unsigned int *, void *);   /* compute processes on a card */
    size_t proc_rec;                  /* bytes per record: 24 (_v3, _v2: pid, memory, two instance ids), 16 (v1) */
} nv;

static void nvml_load(void)
{
    void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!h)
        return;
    nv.init = dlsym(h, "nvmlInit_v2");
    nv.by_uuid = dlsym(h, "nvmlDeviceGetHandleByUUID");
    nv.clock = dlsym(h, "nvmlDeviceGetClockInfo");
    nv.power = dlsym(h, "nvmlDeviceGetPowerUsage");
    nv.temp = dlsym(h, "nvmlDeviceGetTemperature");
    nv.reasons = dlsym(h, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!nv.reasons)
        nv.reasons = dlsym(h, "nvmlDeviceGetCurrentClocksThrottleReasons");
    nv.proc_rec = 24;
    nv.procs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
    if (!nv.procs)
        nv.procs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v2");
    if (!nv.procs) {
        nv.procs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses");
        nv.proc_rec = 16;
    }
    if (nv.init && nv.by_uuid && nv.clock && nv.power && nv.temp && nv.reasons && nv.init() == 0)
        nv.ok = 1;
}

/* Read right after a window: SM clock, power, temperature, and why the clocks are not at their
 * maximum, if they are not (0x4: limited by the power cap; 0x20/0x40: thermal). Bit 0x1 only says the
 * card is idle and is dropped. Called after the gate is open, so it costs the host nothing. */
static void hw_read(struct gpu *g, void *nvh, struct pd_wlog *e)
{
    if (!nvh)
        return;
    uint64_t t0 = pd_now();
    unsigned int mhz = 0, mw = 0, tc = 0;
    unsigned long long why = 0;
    if (nv.clock(nvh, 1, &mhz) == 0)
        e->hw_clock_mhz = (uint16_t)mhz;
    if (nv.power(nvh, &mw) == 0)
        e->hw_power_w = (uint16_t)(mw / 1000);
    if (nv.temp(nvh, 0, &tc) == 0)
        e->hw_temp_c = (uint16_t)tc;
    if (nv.reasons(nvh, &why) == 0)
        e->hw_reasons = why & ~1ull;
    if (e->hw_reasons)
        e->flags |= PD_WF_CLOCKEVT;
    uint64_t dt = pd_now() - t0;
    if (dt > g->hw_read_ns_max)
        g->hw_read_ns_max = dt;
    g->hw_read_ns_sum += dt;
    g->hw_reads++;
}

/* The NVML handle of the first card in a guest's card mask (a guest on several cards: the state of one of them is
 * reported). No bit set (the guest did not say): the block's own card. */
static void *card_nvh(const struct gpu *g, uint16_t mask)
{
    for (int i = 0; i < g->nmem; i++)
        if (!(mask & 1u) && (mask & (1u << (i + 1))))
            return g->mem[i].nvh;
    return g->nvh;
}

/* Processes that hold the card without having come through the gate. Right after every window (the gate is open
 * again, so the service waits for nothing), the driver's list of compute processes on each of the window's cards is
 * compared with the host and guest slots of the block. A process in no slot -- another user's job started outside
 * the daemon, a tool that opened the card, a process that kept the card open since before the device nodes were
 * restricted -- may have run on the card during the window, so the window is reported with PD_WF_FOREIGN and the
 * guest's readings from it are not clean. One look per window: a process that came and went inside one window is
 * not seen, and one that holds a context without running anything is counted all the same.
 * The driver gives process ids as the host sees them. In a container with its own pid namespace they are not the
 * ids the processes see themselves, and none of them exists here: after 8 windows in a row in which no listed
 * process exists in this namespace, the check gives up with a line in the log (--no-foreign-check turns it off
 * outright). Returns 1 when a process in no slot was found on a card of the mask. */
static int pid_in_slots(const struct gpu *g, uint32_t pid)
{
    for (int i = 0; i < PD_MAX_HOSTS; i++)
        if (pd_load(&g->b.hosts[i].pid) == pid)
            return 1;
    for (int i = 0; i < PD_MAX_GUESTS; i++)
        if (pd_load(&g->b.guests[i].pid) == pid)
            return 1;
    return 0;
}

static int foreign_on(struct gpu *g, uint16_t mask)
{
    if (cfg.no_foreign || g->foreign_off || !nv.ok || !nv.procs)
        return 0;
    void *cards[PD_MAX_CARDS];
    int nc = 0;
    if (!mask || (mask & 1u))
        cards[nc++] = g->nvh;
    for (int i = 0; i < g->nmem && nc < PD_MAX_CARDS; i++)
        if (mask & (1u << (i + 1)))
            cards[nc++] = g->mem[i].nvh;
    enum { NREC = 128 };
    static unsigned char buf[NREC * 24];
    const uint32_t self = (uint32_t)getpid();
    int found = 0, listed = 0, here = 0;
    for (int k = 0; k < nc; k++) {
        if (!cards[k])
            continue;
        unsigned int n = NREC;
        int rc = nv.procs(cards[k], &n, buf);
        if (rc == 7) {                                /* NVML_ERROR_INSUFFICIENT_SIZE: more than NREC processes */
            found = 1;
            continue;
        }
        if (rc != 0)
            continue;
        for (unsigned int i = 0; i < n && i < NREC; i++) {
            uint32_t pid;
            memcpy(&pid, buf + i * nv.proc_rec, sizeof pid);
            if (pid == self)
                continue;
            listed++;
            if (kill((pid_t)pid, 0) == 0 || errno == EPERM)
                here++;
            if (!pid_in_slots(g, pid)) {
                found = 1;
                g->foreign_pid = pid;
            }
        }
    }
    if (listed && !here) {
        if (++g->foreign_nomatch >= 8) {
            g->foreign_off = 1;
            msg("%s: none of the processes the driver lists on the card exists here, 8 windows in a row (another "
                "pid namespace?): the check for processes that bypass the gate is off", g->uuid);
            return 0;
        }
        return 0;
    }
    if (here)
        g->foreign_nomatch = 0;
    return found;
}

/* A usable card mask: at least one card, and only cards of this block. */
static int card_known(const struct gpu *g, uint16_t mask)
{
    return mask && !(mask & ~((1u << (g->nmem + 1)) - 1u));
}

/* ---- the slack file ---------------------------------------------------------------------- */

static void slack_map(struct gpu *g)
{
    if (!g->slack_path[0])
        return;
    struct stat st;
    if (stat(g->slack_path, &st) != 0 || st.st_size != PAOD_SLACK_SIZE) {
        if (g->slack) {
            munmap(g->slack, PAOD_SLACK_SIZE);
            g->slack = NULL;
        }
        return;
    }
    if (g->slack && g->slack_ino == (uint64_t)st.st_ino)
        return;
    if (g->slack)
        munmap(g->slack, PAOD_SLACK_SIZE);
    g->slack = NULL;
    /* writable when we may: the arbiter tells the forwarder how long it has held the service (gate section) */
    int rw = 1, fd = open(g->slack_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        rw = 0;
        fd = open(g->slack_path, O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0)
        return;
    void *m = mmap(NULL, PAOD_SLACK_SIZE, rw ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return;
    const struct paod_hdr *h = m;
    if (h->magic != PAOD_SLACK_MAGIC || h->ver_major != PAOD_SLACK_VER_MAJOR) {
        munmap(m, PAOD_SLACK_SIZE);
        return;
    }
    g->slack = m;
    g->slack_rw = rw;
    g->slack_ino = (uint64_t)st.st_ino;
    if (rw) {
        /* A (new) arbiter serves this file from now on: stamp the pid into the gate section, the totals stay. The
         * forwarder takes a new pid as the start of a new borrowing regime (see slack_publish_hold). */
        char *base = (char *)m + PAOD_OFF_GATE;
        uint64_t *seqp = (uint64_t *)(void *)base;
        const uint64_t q = __atomic_load_n(seqp, __ATOMIC_RELAXED) | 1;
        const uint32_t pid = (uint32_t)getpid(), fl = 2;
        __atomic_store_n(seqp, q, __ATOMIC_RELEASE);
        memcpy(base + offsetof(struct paod_gate, writer_pid), &pid, sizeof pid);
        memcpy(base + offsetof(struct paod_gate, flags), &fl, sizeof fl);
        __atomic_store_n(seqp, q + 1, __ATOMIC_RELEASE);
    }
}

/* How long, from `now`, we let the service be kept without producing a token (ns): the forwarder's
 * figure times --slack-fraction. 0: not at all, or unknown (no file, not republished recently, tracker cold). */
struct slack_view {
    int ok;                           /* the figures below are fresh and the p99 guard does not object */
    int64_t hold;                     /* the forwarder's figure times --slack-fraction, ns */
    int64_t hold_full;                /* the forwarder's figure in full, ns */
    int64_t credit_hold;              /* borrow-now-pay-later ceiling for single atomic long trials, ns */
    uint32_t bank_flags;              /* bit 0: latency bank active, bit 1: step_duty_ppm valid */
    uint32_t n_inflight;              /* requests the service is working on */
    uint64_t total;                   /* requests it has received so far */
};

/* The forwarder's section as it is now; -1 if there is none or it could not be read consistently. */
static int slack_raw(struct gpu *g, uint64_t now, struct paod_fwd *f)
{
    if (!g->slack || now - g->slack_tried > 1000 * MS) {     /* (re)open: the forwarder may start or restart */
        g->slack_tried = now;
        slack_map(g);
    }
    if (!g->slack)
        return -1;
    return paod_read(g->slack, PAOD_OFF_FWD, f, sizeof *f) != 0 ? -1 : 0;
}

static struct slack_view slack_look(struct gpu *g, uint64_t now)
{
    struct slack_view v;
    memset(&v, 0, sizeof v);
    struct paod_fwd f;
    if (slack_raw(g, now, &f) != 0)
        return v;
    uint64_t age = now > f.publish_mono_ns ? now - f.publish_mono_ns : 0;
    if (age > cfg.stale)
        return v;
    if (g->catchup) {
        /* After a long hold the service first works off what queued up meanwhile: the requests that arrived during
         * the hold have no first token yet, and its next steps are slower than its usual ones. The slack the forwarder
         * publishes is computed for the usual speed, so a window granted now would add to that backlog. Wait until
         * no request is waiting for its first token and the service has produced a token since the gate opened (or
         * has nothing in flight). */
        if (f.n_waiting > 0 || (f.n_inflight > 0 && f.total_tokens == g->catchup_tok0)) {
            if (!g->catchup_since)
                g->catchup_since = now;
            return v;
        }
        g->catchup = 0;
        const uint64_t dt = g->catchup_since ? now - g->catchup_since : 0;    /* how long a guest was kept waiting */
        g->catchup_ns_sum += dt;
        if (dt > g->catchup_ns_max)
            g->catchup_ns_max = dt;
    }
    if (cfg.p99_guard > 0) {
        /* feedback: what the service's requests actually got over the last rolling period. With fewer than 20
         * requests the forwarder publishes the slowest one as the p99 (tracker.p99_or_max), so the guard works from
         * the first request on, also at low request rates. */
        if ((f.limit_tpot_us && f.n_tpot_samples >= 1 && (double)f.tpot_p99_us > cfg.p99_guard * (double)f.limit_tpot_us)
            || (f.limit_ttft_us && f.n_ttft_samples >= 1 && (double)f.ttft_p99_us > cfg.p99_guard * (double)f.limit_ttft_us)) {
            g->guard_blocks++;
            return v;
        }
    }
    int64_t full = f.hold_us * 1000 - (int64_t)age;
    int64_t cfull = f.credit_hold_us * 1000 - (int64_t)age;
    /* Only --slack-fraction decides how much of the slack is used. (It used to switch to 1.0 by itself when the
     * forwarder flagged its latency bank; a policy that wants that passes --slack-fraction 1.0.) */
    const double frac = cfg.slack_frac;
    v.ok = 1;
    v.bank_flags = f.bank_flags;
    v.hold_full = full > 0 ? full : 0;
    v.hold = (int64_t)((double)v.hold_full * frac);
    v.credit_hold = cfull > 0 ? (int64_t)((double)cfull * frac) : 0;
    if (v.credit_hold < v.hold)
        v.credit_hold = v.hold;
    v.n_inflight = f.n_inflight;
    v.total = f.total_requests;
    return v;
}

static int64_t slack_hold(struct gpu *g, uint64_t now)
{
    return slack_look(g, now).hold;
}

/* The service was held from t_start (every host quiet) to t_end (gate open again). The gate section of the slack
 * file carries the number of holds, their total length, and the last one's start and end; the forwarder takes
 * that time out of the token gaps and first-token times it learns from (forwarder.py --net-gaps). Without it a hold
 * looks like a slow step of the engine: the step estimate (p90 of the gaps of the last 2 s) jumps as soon as one gap
 * in ten spans a window, and the forwarder then offers no hold at all. Field use (layout v1.0 names):
 * req_seq = number of holds, window_us = total held, request_mono_ns / deadline_mono_ns = last hold's start / end. */
static void slack_publish_hold(struct gpu *g, uint64_t t_start, uint64_t t_end)
{
    if (t_end <= t_start)
        return;
    const uint64_t d = (t_end - t_start) / 1000;
    g->n_holds++;
    g->held_total_us += d;
    if (!g->slack || !g->slack_rw)
        return;
    char *base = (char *)g->slack + PAOD_OFF_GATE;
    struct paod_gate s;
    memcpy(&s, base, sizeof s);
    if (s.window_us + d > g->held_total_us)          /* a total written by an earlier arbiter: go on from it */
        g->held_total_us = s.window_us + d;
    uint64_t *seqp = (uint64_t *)(void *)base;
    const uint64_t q = __atomic_load_n(seqp, __ATOMIC_RELAXED) | 1;
    __atomic_store_n(seqp, q, __ATOMIC_RELEASE);     /* odd: update in progress */
    s.req_seq = g->n_holds;
    s.window_us = g->held_total_us;
    s.request_mono_ns = t_start;
    s.deadline_mono_ns = t_end;
    s.writer_pid = (uint32_t)getpid();
    s.flags = 1;
    memcpy(base + 8, (char *)&s + 8, sizeof s - 8);
    __atomic_store_n(seqp, q + 1, __ATOMIC_RELEASE);
}

/* ---- the gate block ---------------------------------------------------------------------- */

static int gpu_open(struct gpu *g)
{
    char path[256];
    const char *dir = pd_dir();
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        msg("cannot create %s: %s", dir, strerror(errno));
        return -1;
    }
    pd_block_path(path, sizeof path, g->uuid);
    for (int attempt = 0; attempt < 2; attempt++) {
        int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
        if (fd < 0) {
            msg("cannot open %s: %s", path, strerror(errno));
            return -1;
        }
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            msg("%s is held by another arbiter", path);
            close(fd);
            return -1;
        }
        struct stat st;
        fstat(fd, &st);
        int fresh = st.st_size == 0;
        if (!fresh && (uint64_t)st.st_size != PD_BLOCK_SIZE) {
            /* another layout: processes may still have it mapped, so replace the file, never resize it */
            unlink(path);
            close(fd);
            continue;
        }
        if (fresh && ftruncate(fd, PD_BLOCK_SIZE) != 0) {
            msg("cannot size %s: %s", path, strerror(errno));
            close(fd);
            return -1;
        }
        fchmod(fd, 0666);
        void *m = mmap(NULL, PD_BLOCK_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            msg("cannot map %s: %s", path, strerror(errno));
            close(fd);
            return -1;
        }
        struct pd_ctl *c = m;
        if (!fresh && (c->magic != PD_GATE_MAGIC || c->version != PD_GATE_VERSION)) {
            munmap(m, PD_BLOCK_SIZE);
            unlink(path);
            close(fd);
            continue;
        }
        g->fd = fd;
        g->b.ctl = c;
        g->b.hosts = (struct pd_host *)((char *)m + PD_OFF_HOSTS);
        g->b.guests = (struct pd_guest *)((char *)m + PD_OFF_GUESTS);
        g->b.wlog = (struct pd_wlog *)((char *)m + PD_OFF_WLOG);
        g->b.ino = (uint64_t)st.st_ino;
        snprintf(g->b.path, sizeof g->b.path, "%s", path);
        if (fresh) {
            c->version = PD_GATE_VERSION;
            c->block_size = PD_BLOCK_SIZE;
            c->n_hosts = PD_MAX_HOSTS;
            c->n_guests = PD_MAX_GUESTS;
            c->wlog_n = PD_WLOG_N;
            c->created_real_ns = pd_realtime();
            snprintf(c->gpu_uuid, sizeof c->gpu_uuid, "%s", g->uuid);
        }
        return fresh;
    }
    msg("cannot replace %s", path);
    return -1;
}

static void slot_free_host(struct pd_host *h)
{
    pd_store(&h->start_real_ns, 0);
    memset((char *)h + sizeof h->pid, 0, sizeof *h - sizeof h->pid);
    pd_store(&h->pid, 0);
}

static void slot_free_guest(struct pd_guest *u)
{
    pd_store(&u->start_real_ns, 0);
    memset((char *)u + sizeof u->pid, 0, sizeof *u - sizeof u->pid);
    pd_store(&u->pid, 0);
}

static void reclaim(struct gpu *g)
{
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        struct pd_host *h = &g->b.hosts[i];
        uint32_t pid = pd_load(&h->pid);
        if (pid && pd_load(&h->start_real_ns) && !pd_slot_alive(pid, h->start_ticks)) {
            msg("%s: host %u is gone, slot %d freed", g->uuid, pid, i);
            slot_free_host(h);
        }
    }
    for (int i = 0; i < PD_MAX_GUESTS; i++) {
        struct pd_guest *u = &g->b.guests[i];
        uint32_t pid = pd_load(&u->pid);
        if (pid && pd_load(&u->start_real_ns) && !pd_slot_alive(pid, u->start_ticks))
            slot_free_guest(u);
    }
}

static void gpu_init_ctl(struct gpu *g, int fresh)
{
    struct pd_ctl *c = g->b.ctl;
    uint64_t now = pd_now();
    c->daemon_pid = (uint32_t)getpid();
    c->daemon_gen++;
    c->max_window_ns = cfg.max_window;
    c->min_window_ns = cfg.min_window;
    c->min_gap_ns = cfg.min_gap;
    c->ack_timeout_ns = cfg.ack_timeout;
    c->hard_cap_ns = cfg.hard_cap;
    c->margin_ns = cfg.margin;
    c->host_spin_ns = cfg.host_spin;
    c->policy = g->slack_path[0] ? PD_POLICY_SLACK : PD_POLICY_STATIC;
    c->duty_ppm = (uint32_t)(cfg.duty * 1e6);
    memset(c->card_uuid, 0, sizeof c->card_uuid);      /* the cards of this block: its own first */
    snprintf(c->card_uuid[0], sizeof c->card_uuid[0], "%.47s", g->uuid);
    for (int k = 0; k < g->nmem; k++)
        snprintf(c->card_uuid[k + 1], sizeof c->card_uuid[0], "%.47s", g->mem[k].uuid);
    c->n_cards = (uint32_t)(1 + g->nmem);
    c->rv_mode = g->nmem > 0 ? (uint32_t)cfg.rv : 0;
    /* counters start from zero with every arbiter; the window sequence number keeps counting */
    memset(&c->n_requests, 0, (char *)&c->started_mono_ns - (char *)&c->n_requests);
    c->started_mono_ns = now;
    c->hb_mono_ns = now;
    pd_store(&c->deadline_mono_ns, 0);
    pd_store(&c->gate, 0);                        /* whatever a previous arbiter left: open */
    pd_futex_wake(&c->gate, INT_MAX);
    if (!fresh) {
        reclaim(g);
        /* a guest that was granted a window by a previous arbiter: that window is void */
        for (int i = 0; i < PD_MAX_GUESTS; i++) {
            struct pd_guest *u = &g->b.guests[i];
            if (!pd_load(&u->pid))
                continue;
            uint32_t r = pd_load(&u->req);
            if (pd_load(&u->grant) == r && pd_load(&u->done) != r) {
                u->report_flags = PD_WF_REVOKED;
                pd_store(&u->done, r);
                pd_futex_wake(&u->done, INT_MAX);
            }
        }
    }
    __atomic_store_n(&c->magic, PD_GATE_MAGIC, __ATOMIC_RELEASE);   /* last: now attachable */
}

/* ---- windows -------------------------------------------------------------------------------- */

struct hostref {
    struct pd_host *h;
    uint32_t pid;
    uint64_t sub0;
    int alive;
};

static int live_hosts(struct gpu *g, struct hostref *hs)
{
    int n = 0;
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        struct pd_host *h = &g->b.hosts[i];
        uint32_t pid = pd_load(&h->pid);
        if (pid && pd_load(&h->start_real_ns)) {
            if (hs) {
                hs[n].h = h;
                hs[n].pid = pid;
                hs[n].alive = 1;
            }
            n++;
        }
    }
    return n;
}

static void wlog_write(struct gpu *g, const struct pd_wlog *e)
{
    struct pd_ctl *c = g->b.ctl;
    g->b.wlog[c->wlog_count % PD_WLOG_N] = *e;
    __atomic_store_n(&c->wlog_count, c->wlog_count + 1, __ATOMIC_RELEASE);
    if (g->log)
        fprintf(g->log, "%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%llu,%u,%u,%d,%u,%llu,%u,%u,%u,%llu\n", e->seq,
                e->guest_pid, (unsigned)e->flags, e->n_hosts, (unsigned long long)e->t_req, (unsigned long long)e->t_close,
                (unsigned long long)e->t_ack, (unsigned long long)e->t_grant, (unsigned long long)e->t_rel,
                (unsigned long long)e->t_open, e->want_us, e->granted_us, (unsigned long long)e->submit_delta,
                e->drain_wait_us, e->drain_sync_us, e->hold_us, e->parked, (unsigned long long)e->t_first_wait,
                (unsigned)e->hw_clock_mhz, (unsigned)e->hw_power_w, (unsigned)e->hw_temp_c,
                (unsigned long long)e->hw_reasons);
}

/* How long before the end of the pause the gate may be closed: the median of the recent drains (0 until three
 * are known). The drain is the service finishing its own work, so it may overlap the pause. */
static uint64_t drain_median(const struct gpu *g);

static uint64_t drain_lead(const struct gpu *g)
{
    return cfg.pace_lead ? drain_median(g) : 0;
}

/* The median of the recent drains, 0 until three are known. */
static uint64_t drain_median(const struct gpu *g)
{
    unsigned n = g->n_drains < 8 ? g->n_drains : 8;
    if (n < 3)
        return 0;
    uint64_t v[8];
    memcpy(v, g->drains, n * sizeof v[0]);
    for (unsigned i = 1; i < n; i++)
        for (unsigned j = i; j > 0 && v[j] < v[j - 1]; j--) {
            uint64_t t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return v[n / 2];
}

static void finish(struct pd_guest *u, uint32_t req, uint32_t flags, uint32_t nh, uint64_t used)
{
    u->report_flags = flags;
    u->report_hosts = nh;
    u->used_ns = used;
    pd_store(&u->done, req);
    pd_futex_wake(&u->done, INT_MAX);
}

/* Oldest pending request, or -1. Requests withdrawn before a grant are closed out here. */
static int pick(struct gpu *g)
{
    int best = -1;
    uint64_t best_t = 0;
    for (int i = 0; i < PD_MAX_GUESTS; i++) {
        struct pd_guest *u = &g->b.guests[i];
        if (!pd_load(&u->pid) || !pd_load(&u->start_real_ns))
            continue;
        uint32_t r = pd_load(&u->req);
        if (r == pd_load(&u->done))
            continue;
        if (pd_load(&u->rel) == r) {
            u->n_aborted++;
            finish(u, r, PD_WF_CANCELLED, 0, 0);
            continue;
        }
        if (best < 0 || u->req_mono_ns < best_t) {
            best = i;
            best_t = u->req_mono_ns;
        }
    }
    return best;
}

/* A window ended by the clock (the gate is open again), but the guest has not said that its work is off the card: it
 * says so only after synchronizing (paod_window_end). Remember it; overrun_check() kills it if it stays. */
static void overrun_note(struct gpu *g, struct pd_guest *u, uint32_t req, uint32_t pid, uint64_t t)
{
    if (g->n_over >= (int)(sizeof g->over / sizeof g->over[0]))
        return;
    g->over[g->n_over].u = u;
    g->over[g->n_over].req = req;
    g->over[g->n_over].pid = pid;
    g->over[g->n_over].start_ticks = u->start_ticks;
    g->over[g->n_over].t = t;
    g->n_over++;
}

static void overrun_check(struct gpu *g, uint64_t now)
{
    int k = 0;
    for (int i = 0; i < g->n_over; i++) {
        struct pd_guest *u = g->over[i].u;
        const uint32_t req = g->over[i].req, pid = g->over[i].pid;
        if (pd_load(&u->pid) != pid || pd_load(&u->rel) == req || pd_load(&u->req) != req
            || !pd_slot_alive(pid, g->over[i].start_ticks))
            continue;                                /* it has left the card, or is gone */
        if (now - g->over[i].t >= cfg.kill_overrun) {
            if (kill((pid_t)pid, SIGKILL) == 0) {
                g->n_killed++;
                msg("%s: guest %u killed: still on the card %.0f ms after its window was taken back", g->uuid, pid,
                    (double)(now - g->over[i].t) / 1e6);
            }
            continue;
        }
        g->over[k++] = g->over[i];
    }
    g->n_over = k;
}

/* Wait, at most max_ns, until a host reports a blocking call that has just returned (its syncs counter moves). */
static void wait_host_sync(struct gpu *g, uint64_t max_ns)
{
    uint64_t s0 = 0;
    for (int i = 0; i < PD_MAX_HOSTS; i++)
        s0 += __atomic_load_n(&g->b.hosts[i].syncs, __ATOMIC_RELAXED);
    const uint64_t t0 = pd_now();
    for (unsigned it = 0;; it++) {
        uint64_t s1 = 0;
        for (int i = 0; i < PD_MAX_HOSTS; i++)
            s1 += __atomic_load_n(&g->b.hosts[i].syncs, __ATOMIC_RELAXED);
        if (s1 != s0 || ((it & 63) == 0 && pd_now() - t0 >= max_ns))
            return;
        pd_relax();
    }
}

static void open_gate(struct pd_ctl *c)
{
    pd_store(&c->gate, 0);
    pd_futex_wake(&c->gate, INT_MAX);
    pd_store(&c->deadline_mono_ns, 0);
}

static void run_window(struct gpu *g, int gi)
{
    struct pd_ctl *c = g->b.ctl;
    struct pd_guest *u = &g->b.guests[gi];
    const uint32_t req = pd_load(&u->req);
    /* A request that names no length, and a window for an idle service, get the longest window unless
     * --default-window-us sets a shorter one. */
    const uint64_t def_win = cfg.default_window && cfg.default_window < cfg.max_window ? cfg.default_window
                                                                                      : cfg.max_window;
    uint64_t want = u->want_ns;
    if (want == 0)
        want = def_win;
    if (want > cfg.max_window)
        want = cfg.max_window;
    uint64_t gmin = u->min_ns > cfg.min_window ? u->min_ns : cfg.min_window;
    if (gmin > want)
        gmin = want;

    struct hostref hs[PD_MAX_HOSTS];
    int nh = live_hosts(g, hs);
    uint64_t seq = ++c->win_seq;
    uint32_t gv = (uint32_t)seq;
    while (gv == 0 || gv == 0xffffffffu) {          /* 0 means open; ~gv marks a locked acknowledgement and must not be 0 */
        seq = ++c->win_seq;
        gv = (uint32_t)seq;
    }
    struct pd_wlog e;
    memset(&e, 0, sizeof e);
    e.seq = gv;
    e.guest_slot = (uint16_t)gi;
    e.guest_pid = pd_load(&u->pid);
    e.n_hosts = (uint32_t)nh;
    e.t_req = u->req_mono_ns;
    e.want_us = (uint32_t)(want / 1000);
    e.t_first_wait = (g->deferred_slot == gi && g->deferred_req == req) ? g->deferred_since : 0;

    /* close */
    uint64_t t_close = pd_now();
    c->gate_guest = (uint32_t)gi;
    c->close_mono_ns = t_close;
    pd_store(&c->hard_open_mono_ns, t_close + cfg.hard_cap);
    pd_store(&c->deadline_mono_ns, 0);
    pd_store(&c->gate, gv);
    if (nh)
        pd_futex_wake(&c->gate, INT_MAX);
    e.t_close = t_close;
    c->n_requests++;

    /* wait until every host is quiet */
    uint32_t why = 0;
    uint64_t now = t_close, last_check = t_close;
    if (nh) {
        /* A service that spans cards whose workers do NOT keep in step: when they do not all get quiet, one of them
         * is waiting for another, and waiting longer does not help. Give up after a few typical drains instead of the
         * full timeout: the service loses that much less.
         * With keep-in-step the workers stop at the same place (four workers, NCCL over PCIe: launch counts equal in
         * 742 of 745 closings that were given up), so a long wait is the service finishing a long step of its own.
         * The short limit then only threw away closings that were about to succeed: the drain is 2 ms between steps
         * and 13 to 33 ms inside one, and eight times the median of the last eight was often 20 ms. */
        uint64_t ack_lim = cfg.ack_timeout;
        if (g->nmem > 0 && !c->rv_mode) {
            uint64_t m = drain_median(g), t = 8 * m < 10 * MS ? 10 * MS : 8 * m;
            if (m && t < ack_lim)
                ack_lim = t;
        }
        const uint64_t lim = t_close + ack_lim;
        unsigned it = 0;
        for (;;) {
            uint32_t ab = pd_load(&c->ackbell);
            int all = 1;
            for (int i = 0; i < nh; i++)
                if (hs[i].alive && pd_load(&hs[i].h->ack) != gv)
                    all = 0;
            if (all && c->rv_mode) {
                /* workers that keep step may take an acknowledgement back until it is locked: lock all, or none */
                int nl = 0;
                for (int i = 0; i < nh && all; i++) {
                    uint32_t e2 = gv;
                    if (!hs[i].alive)
                        continue;
                    if (pd_cas(&hs[i].h->ack, &e2, ~gv))
                        nl = i + 1;
                    else
                        all = 0;
                }
                if (!all) {
                    for (int i = 0; i < nl; i++) {
                        uint32_t e2 = ~gv;
                        if (hs[i].alive)
                            pd_cas(&hs[i].h->ack, &e2, gv);
                    }
                    g->n_relocks++;
                }
            }
            if (all && c->rv_mode && cfg.confirm) {
                /* Locked: no worker can add anything now. Each drains once more and confirms (host_confirm in host.c);
                 * its first drain does not cover what it submitted, keeping step, after that drain began. */
                pd_futex_wake(&c->gate, INT_MAX);
                uint64_t clim = pd_now() + cfg.confirm;
                if (clim < lim)
                    clim = lim;
                int conf = 0, gone = 0;
                for (;;) {
                    uint32_t ab2 = pd_load(&c->ackbell);
                    conf = 1;
                    for (int i = 0; i < nh; i++)
                        if (hs[i].alive && pd_load(&hs[i].h->ack) != PD_ACK_CONF(gv))
                            conf = 0;
                    if (conf)
                        break;
                    now = pd_now();
                    if (pd_load(&u->rel) == req) {
                        gone = 1;
                        break;
                    }
                    if (now >= clim)
                        break;
                    uint64_t rem = clim - now;
                    pd_futex_wait(&c->ackbell, ab2, (int64_t)(rem < 200 * US ? rem : 200 * US));
                }
                if (!conf) {
                    if (gone) {
                        why = PD_WF_CANCELLED;
                    } else {
                        why = PD_WF_ABORTED;
                        e.flags |= PD_WF_UNCONFIRMED;
                        g->n_unconfirmed++;
                        if (g->ablog) {
                            fprintf(g->ablog, "%u,%llu,%llu", gv, (unsigned long long)now, (unsigned long long)(now - t_close));
                            for (int i = 0; i < nh; i++) {
                                const uint32_t av = pd_load(&hs[i].h->ack);
                                fprintf(g->ablog, ",%u:%s:%u:%u:%llu:%llu", hs[i].pid,
                                        av == PD_ACK_CONF(gv) ? "conf" : av == ~gv ? "LOCKED" : av == gv ? "acked" : "NOT",
                                        pd_load(&hs[i].h->inflight), pd_load(&hs[i].h->parked),
                                        (unsigned long long)pd_load(&hs[i].h->rv_count),
                                        (unsigned long long)pd_load(&hs[i].h->submits));
                            }
                            fputc('\n', g->ablog);
                        }
                    }
                    break;
                }
            }
            if (all)
                break;
            now = pd_now();
            if (now >= lim) {
                why = PD_WF_ABORTED;
                if (g->ablog) {
                    /* who was not quiet, and where everybody stood */
                    fprintf(g->ablog, "%u,%llu,%llu", gv, (unsigned long long)now, (unsigned long long)(now - t_close));
                    for (int i = 0; i < nh; i++)
                        fprintf(g->ablog, ",%u:%s:%u:%u:%llu:%llu", hs[i].pid,
                                pd_load(&hs[i].h->ack) == gv ? "acked" : "NOT", pd_load(&hs[i].h->inflight),
                                pd_load(&hs[i].h->parked), (unsigned long long)pd_load(&hs[i].h->rv_count),
                                (unsigned long long)pd_load(&hs[i].h->submits));
                    fputc('\n', g->ablog);
                }
                break;
            }
            if (pd_load(&u->rel) == req) {
                why = PD_WF_CANCELLED;
                break;
            }
            if (it++ < 300) {
                pd_relax();
                continue;
            }
            if (now - last_check > 2 * MS) {       /* a host that died cannot answer */
                last_check = now;
                for (int i = 0; i < nh; i++)
                    if (hs[i].alive && pd_load(&hs[i].h->ack) != gv && !pd_slot_alive(hs[i].pid, hs[i].h->start_ticks)) {
                        hs[i].alive = 0;
                        slot_free_host(hs[i].h);
                        e.flags |= PD_WF_HOSTSET;
                    }
                c->hb_mono_ns = now;
            }
            uint64_t rem = lim - now;
            pd_futex_wait(&c->ackbell, ab, (int64_t)(rem < 500 * US ? rem : 500 * US));
        }
    }
    uint64_t t_ack = pd_now();
    e.t_ack = t_ack;
    c->hb_mono_ns = t_ack;
    for (int i = 0; i < nh; i++) {
        if (!hs[i].alive)
            continue;
        uint32_t dw = (uint32_t)(hs[i].h->drain_wait_ns / 1000), ds = (uint32_t)(hs[i].h->drain_sync_ns / 1000);
        if (!why && dw > e.drain_wait_us)
            e.drain_wait_us = dw;
        if (!why && ds > e.drain_sync_us)
            e.drain_sync_us = ds;
        if (!why && hs[i].h->sync_errors)
            e.flags |= PD_WF_ACKERR;
    }

    /* how long: decided now that the card is quiet */
    uint64_t W = want;
    if (!why && nh)
        g->drains[g->n_drains++ % 8] = t_ack - t_close;
    int idle_win = 0;                 /* granted to a service with nothing in flight: taken back when a request arrives */
    int credit_win = 0;               /* granted via borrow-now-pay-later credit to an atomic single-trial long op */
    uint64_t total0 = 0;
    if (!why && nh && c->policy == PD_POLICY_SLACK) {
        struct slack_view sv = slack_look(g, t_ack);
        int64_t hold = sv.hold;
        if (cfg.idle && sv.ok && sv.n_inflight == 0) {
            idle_win = 1;
            total0 = sv.total;
            hold = sv.hold_full;
            W = want > def_win ? want : def_win;   /* ends immediately when a request arrives */
        }
        int64_t room = hold - (int64_t)cfg.margin;
        if (!idle_win && room < (int64_t)gmin && cfg.settle) {
            /* The steps that just drained produced tokens the forwarder has not seen yet: its figure is at its
             * lowest right now. Look again for a short while; the figure it publishes then already counts the time
             * spent here against every request. */
            const struct timespec nap = { 0, 200 * 1000 };
            const uint64_t lim = t_ack + cfg.settle;
            int looked = 0;
            while (room < (int64_t)gmin && pd_now() < lim && pd_load(&u->rel) != req) {
                nanosleep(&nap, NULL);
                sv = slack_look(g, pd_now());
                hold = sv.hold;
                room = hold - (int64_t)cfg.margin;
                looked = 1;
            }
            if (looked && room >= (int64_t)gmin)
                g->n_settled++;
        }
        if (!idle_win && room < (int64_t)gmin && cfg.credit_borrow && u->min_ns >= cfg.credit_min && sv.ok) {
            int64_t croom = sv.credit_hold - (int64_t)cfg.margin;
            if (croom >= (int64_t)gmin) {
                /* Borrow-now-pay-later: grant the exact atomic minimum window needed by this single trial;
                 * step_duty_ppm below enforces the proportional unpaused recovery steps right after it opens. */
                W = gmin;
                room = (int64_t)gmin;
                hold = sv.credit_hold;
                credit_win = 1;
            }
        }
        e.hold_us = (int32_t)(hold / 1000);
        if (room < (int64_t)gmin)
            why = PD_WF_NOSLACK;
        else if (!idle_win && (uint64_t)room < W)
            W = (uint64_t)room;                    /* an idle window keeps its length: it ends when a request arrives */
    }
    if (why) {
        open_gate(c);
        e.t_open = pd_now();
        if (why == PD_WF_NOSLACK && nh)
            slack_publish_hold(g, t_ack, e.t_open);    /* quiet, then let go without a window */
        e.flags |= (uint16_t)why;
        c->total_closed_ns += e.t_open - t_close;
        if (why == PD_WF_ABORTED) {
            /* the service was held for nothing; attempts that fail in a row come later and later (2, 4, ... 128 ms) */
            unsigned r = g->abort_run < 6 ? g->abort_run : 6;
            g->abort_run++;
            c->n_ack_timeouts++;
            g->next_ok = e.t_open + ((2 * MS) << r);
            if (cfg.duty_close && cfg.duty > 0 && cfg.duty < 1) {
                /* held for nothing still held: the same pause as after a window of that length */
                const uint64_t need = (uint64_t)((double)(e.t_open - t_close) * (1.0 - cfg.duty) / cfg.duty);
                if (g->next_ok < e.t_open + need)
                    g->next_ok = e.t_open + need;
            }
        } else if (why == PD_WF_CANCELLED) {
            u->n_aborted++;
            finish(u, req, PD_WF_CANCELLED, (uint32_t)nh, 0);
        } else {
            /* no slack once the card was quiet: every such attempt cost the service a forced synchronize, so the
             * next ones come later and later (0.5, 1, 2, ... at most 32 ms) until a window is granted */
            unsigned r = g->noslack_run < 6 ? g->noslack_run : 6;
            g->noslack_run++;
            g->next_ok = e.t_open + ((500 * US) << r);
        }
        if (g->idle_ok < g->next_ok)
            g->idle_ok = g->next_ok;
        wlog_write(g, &e);
        return;
    }

    /* A service that spans cards: all of its cards are quiet now. Waiting guests whose cards are still free get
     * the same window (same deadline); the service is held once for all of them. A guest that named several
     * cards (an operator that runs on all of them) holds them all. */
    struct {
        struct pd_guest *u;
        int slot;
        uint32_t req, pid, flags, want_us;
        uint16_t mask;
        uint64_t t_req, t_rel;
        int done;
    } co[PD_MAX_CARDS - 1];
    int nco = 0;
    if (g->nmem > 0 && card_known(g, u->card_mask)) {
        uint16_t used = u->card_mask;
        for (int i = 0; i < PD_MAX_GUESTS && nco < g->nmem; i++) {
            struct pd_guest *v = &g->b.guests[i];
            if (i == gi || !pd_load(&v->pid) || !pd_load(&v->start_real_ns))
                continue;
            uint32_t r = pd_load(&v->req);
            if (r == pd_load(&v->done) || pd_load(&v->rel) == r)
                continue;
            uint16_t m = v->card_mask;
            if (!card_known(g, m) || (m & used) || v->min_ns > W)
                continue;
            used |= m;
            memset(&co[nco], 0, sizeof co[nco]);
            co[nco].u = v;
            co[nco].slot = i;
            co[nco].req = r;
            co[nco].pid = pd_load(&v->pid);
            co[nco].mask = m;
            co[nco].t_req = v->req_mono_ns;
            co[nco].want_us = (uint32_t)(v->want_ns / 1000);
            nco++;
        }
    }

    /* grant */
    for (int i = 0; i < nh; i++)
        hs[i].sub0 = pd_load(&hs[i].h->submits);
    uint64_t t_grant = pd_now(), deadline = t_grant + W;
    g->noslack_run = 0;
    g->abort_run = 0;
    if (credit_win)
        g->n_credit_windows++;
    if (idle_win)
        g->n_idle_windows++;
    else if (nh && t_grant < g->quiet_ok)
        g->owed += g->quiet_ok - t_grant;          /* the drain was shorter than expected: paid back after this window */
    u->win_seq = seq;
    u->grant_mono_ns = t_grant;
    u->deadline_mono_ns = deadline;
    u->report_hosts = (uint32_t)nh;
    pd_store(&c->deadline_mono_ns, deadline);
    pd_store(&u->grant, req);
    pd_futex_wake(&u->grant, INT_MAX);
    for (int k = 0; k < nco; k++) {
        struct pd_guest *v = co[k].u;
        v->win_seq = seq;
        v->grant_mono_ns = t_grant;
        v->deadline_mono_ns = deadline;
        v->report_hosts = (uint32_t)nh;
        pd_store(&v->grant, co[k].req);
        pd_futex_wake(&v->grant, INT_MAX);
    }
    if (nco) {
        g->n_shared_windows++;
        g->n_coguests += (uint64_t)nco;
    }
    e.t_grant = t_grant;
    e.granted_us = (uint32_t)(W / 1000);
    e.card_mask = u->card_mask;
    const uint16_t wf_before = e.flags;            /* what is known about the window itself so far (hosts) */

    /* until every guest of the window has given its card back, or the deadline */
    uint64_t t_rel = 0;
    int p_done = 0;                                /* the first guest: released, or dead */
    last_check = t_grant;
    for (;;) {
        uint32_t bell = pd_load(&c->doorbell);
        if (!p_done && pd_load(&u->rel) == req) {
            t_rel = pd_now();
            p_done = 1;
        }
        int waiting = !p_done;
        for (int k = 0; k < nco; k++) {
            if (co[k].done)
                continue;
            if (pd_load(&co[k].u->rel) == co[k].req) {
                co[k].t_rel = pd_now();
                co[k].done = 1;
            } else {
                waiting++;
            }
        }
        if (!waiting)
            break;
        now = pd_now();
        uint32_t end = 0;
        if (now >= deadline) {
            end = PD_WF_REVOKED;
        } else if (idle_win) {
            struct paod_fwd f;
            if (slack_raw(g, now, &f) == 0 && (f.n_inflight > 0 || f.total_requests != total0)) {
                /* the service has work again: the guests see no time left, the gate opens right below */
                end = PD_WF_REVOKED | PD_WF_ARRIVAL;
                g->n_arrivals++;
            }
        }
        if (end) {
            if (!p_done) {
                if (end & PD_WF_ARRIVAL)
                    pd_store(&u->deadline_mono_ns, now);
                e.flags |= (uint16_t)end;
                t_rel = now;
            }
            for (int k = 0; k < nco; k++) {
                if (co[k].done)
                    continue;
                if (end & PD_WF_ARRIVAL)
                    pd_store(&co[k].u->deadline_mono_ns, now);
                co[k].flags |= end;
                co[k].t_rel = now;
                co[k].done = 1;
            }
            break;
        }
        if (now - last_check > 2 * MS) {
            last_check = now;
            c->hb_mono_ns = now;
            if (!p_done && !pd_slot_alive(e.guest_pid, u->start_ticks)) {
                e.flags |= PD_WF_GUESTDEAD;
                t_rel = now;
                p_done = 1;
            }
            for (int k = 0; k < nco; k++)
                if (!co[k].done && !pd_slot_alive(co[k].pid, co[k].u->start_ticks)) {
                    co[k].flags |= PD_WF_GUESTDEAD;
                    co[k].t_rel = now;
                    co[k].done = 1;
                }
            continue;
        }
        uint64_t rem = deadline - now, nap = idle_win ? 300 * US : 1 * MS;
        if (rem > 60 * US)
            pd_futex_wait(&c->doorbell, bell, (int64_t)(rem - 50 * US < nap ? rem - 50 * US : nap));
        else
            pd_relax();
    }

    /* check, then open */
    uint64_t delta = 0;
    uint32_t parked = 0;
    for (int i = 0; i < nh; i++) {
        if (!hs[i].alive)
            continue;
        if (pd_load(&hs[i].h->pid) != hs[i].pid) {
            e.flags |= PD_WF_HOSTSET;
            continue;
        }
        delta += pd_load(&hs[i].h->submits) - hs[i].sub0;
        parked += pd_load(&hs[i].h->parked);
    }
    if (live_hosts(g, NULL) != nh)
        e.flags |= PD_WF_HOSTSET;                 /* a process attached (it was held at the gate) or left */
    if (delta)
        e.flags |= PD_WF_HOSTACT;
    open_gate(c);
    uint64_t t_open = pd_now();
    if (nh)
        slack_publish_hold(g, t_ack, t_open);          /* before the engine's next token can reach the forwarder */
    if (nh && cfg.catchup_after && t_open - t_close > cfg.catchup_after && c->policy == PD_POLICY_SLACK) {
        struct paod_fwd fc;
        if (slack_raw(g, t_open, &fc) == 0) {
            g->catchup = 1;
            g->catchup_tok0 = fc.total_tokens;
            g->catchup_since = 0;
            g->n_catchups++;
        }
    }
    e.t_rel = t_rel;
    e.t_open = t_open;
    e.submit_delta = delta;
    e.parked = parked;
    const uint16_t wf_after = e.flags & (PD_WF_HOSTSET | PD_WF_HOSTACT);
    hw_read(g, card_nvh(g, u->card_mask), &e);
    if (!(e.flags & PD_WF_GUESTDEAD) && foreign_on(g, u->card_mask)) {
        e.flags |= PD_WF_FOREIGN;
        g->n_foreign++;
    }
    u->hw_clock_mhz = e.hw_clock_mhz;
    u->hw_power_w = e.hw_power_w;
    u->hw_temp_c = e.hw_temp_c;
    u->hw_reasons = e.hw_reasons;

    /* report and accounts */
    uint32_t rf = e.flags;
    u->n_windows++;
    if (rf & PD_WF_REVOKED)
        u->n_revoked++;
    if (!(rf & ~PD_WF_CLOCKEVT))
        u->n_clean++;
    if (rf & PD_WF_GUESTDEAD)
        slot_free_guest(u);
    else
        finish(u, req, rf, (uint32_t)nh, t_rel - t_grant);
    c->n_granted++;
    if (!(rf & ~PD_WF_CLOCKEVT))
        c->n_clean++;
    if (rf & PD_WF_REVOKED)
        c->n_revoked++;
    if (rf & PD_WF_HOSTACT)
        c->n_hostact++;
    c->total_granted_ns += t_rel - t_grant;
    c->total_closed_ns += t_open - t_close;
    c->total_ackwait_ns += t_ack - t_close;
    c->last_open_mono_ns = t_open;
    uint64_t held = t_open - (cfg.duty_close ? t_close : t_ack), gap = cfg.min_gap;
    double duty = cfg.duty;
    if (nh && !idle_win && cfg.duty_headroom && cfg.p99_guard > 0 && c->policy == PD_POLICY_SLACK) {
        /* Held evenly for a share d of the time, every request's per-token latency grows by 1/(1-d): the share that
         * brings the service's own p99 to the target, and no more. (No figure yet: the fixed cap.) */
        struct paod_fwd f;
        if (slack_raw(g, t_open, &f) == 0 && f.limit_tpot_us && f.n_tpot_samples >= 1 && f.tpot_p99_us) {
            double d = 1.0 - (double)f.tpot_p99_us / (cfg.p99_guard * (double)f.limit_tpot_us);
            if (d < 0.02)
                d = 0.02;                          /* at the target or over it: the guard refuses anyway */
            if (d < duty)
                duty = d;
        }
        g->duty_sum += duty;
        g->duty_n++;
    }
    if (nh && !idle_win && c->policy == PD_POLICY_SLACK) {
        /* Capacity (forwarder.py --capacity-guard, v1.1) and, with --step-duty, step pacing (v1.2):
         *   - step_duty_ppm: d <= 1 - g / L_tpot_eff, enforcing cooldown = held * g / (L_tpot_eff - g)
         *   - cap_duty_ppm:  d <= 1 - u / c (Little's Law KV-cache occupancy ceiling)
         * The forwarder publishes the step-pacing share whenever it knows the step time; only --step-duty applies it. */
        struct paod_fwd f;
        if (slack_raw(g, t_open, &f) == 0) {
            if (cfg.step_duty && (f.bank_flags & 2u)) {
                double ds = (double)f.step_duty_ppm * 1e-6;
                if (ds < 0.05)
                    ds = 0.05;
                g->step_duty_sum += ds;
                g->step_duty_n++;
                if (ds < duty) {
                    duty = ds;
                    g->step_duty_limited++;
                }
            }
            if (f.cap_flags & 1u) {
                double d = (double)f.cap_duty_ppm * 1e-6;
                if (d < 0.01)
                    d = 0.01;
                g->cap_sum += d;
                g->cap_n++;
                if (d < duty) {
                    duty = d;
                    g->cap_limited++;
                }
            }
        }
    }
    if (nh && !idle_win && duty > 0 && duty < 1) {
        /* (a window that held an idle service took nothing from it: no pause after it) */
        uint64_t need = (uint64_t)((double)held * (1.0 - duty) / duty) + g->owed;
        if (need > gap)
            gap = need;
        g->owed = 0;
    }
    g->idle_ok = t_open + cfg.min_gap;
    /* The card is not to be quiet again before quiet_ok. The gate may close earlier by the time the service is
     * expected to need for draining, which is its own work (never earlier than the minimum gap). */
    uint64_t lead = nh ? drain_lead(g) : 0;
    g->quiet_ok = t_open + (nh ? gap : 0);
    g->next_ok = t_open + (nh ? (gap > lead + cfg.min_gap ? gap - lead : cfg.min_gap) : 0);
    wlog_write(g, &e);
    if (cfg.kill_overrun && (e.flags & PD_WF_REVOKED) && !(e.flags & PD_WF_GUESTDEAD))
        overrun_note(g, u, req, e.guest_pid, t_open);

    /* the other guests of the window: their own report and log line (same seq and times, their own card) */
    for (int k = 0; k < nco; k++) {
        struct pd_guest *v = co[k].u;
        struct pd_wlog ec = e;
        ec.guest_slot = (uint16_t)co[k].slot;
        ec.guest_pid = co[k].pid;
        ec.t_req = co[k].t_req;
        ec.want_us = co[k].want_us;
        ec.t_rel = co[k].t_rel;
        ec.t_first_wait = 0;
        ec.card_mask = co[k].mask;
        ec.flags = (uint16_t)(wf_before | wf_after | co[k].flags);
        ec.hw_clock_mhz = ec.hw_power_w = ec.hw_temp_c = 0;
        ec.hw_reasons = 0;
        hw_read(g, card_nvh(g, co[k].mask), &ec);
        if (!(ec.flags & PD_WF_GUESTDEAD) && foreign_on(g, co[k].mask)) {
            ec.flags |= PD_WF_FOREIGN;
            g->n_foreign++;
        }
        v->hw_clock_mhz = ec.hw_clock_mhz;
        v->hw_power_w = ec.hw_power_w;
        v->hw_temp_c = ec.hw_temp_c;
        v->hw_reasons = ec.hw_reasons;
        uint32_t f2 = ec.flags;
        v->n_windows++;
        if (f2 & PD_WF_REVOKED)
            v->n_revoked++;
        if (!(f2 & ~PD_WF_CLOCKEVT))
            v->n_clean++;
        if (f2 & PD_WF_GUESTDEAD)
            slot_free_guest(v);
        else
            finish(v, co[k].req, f2, (uint32_t)nh, co[k].t_rel - t_grant);
        c->n_granted++;
        if (!(f2 & ~PD_WF_CLOCKEVT))
            c->n_clean++;
        if (f2 & PD_WF_REVOKED)
            c->n_revoked++;
        c->total_granted_ns += co[k].t_rel - t_grant;
        wlog_write(g, &ec);
        if (cfg.kill_overrun && (f2 & PD_WF_REVOKED) && !(f2 & PD_WF_GUESTDEAD))
            overrun_note(g, v, co[k].req, co[k].pid, t_open);
    }
}

static void *gpu_main(void *arg)
{
    struct gpu *g = arg;
    struct pd_ctl *c = g->b.ctl;
    if (cfg.cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cfg.cpu, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) != 0)
            msg("cannot pin to cpu %d", cfg.cpu);
    }
    uint64_t last_house = 0;
    while (!stop_flag) {
        uint64_t now = pd_now();
        c->hb_mono_ns = now;
        if (now - last_house > 500 * MS) {
            reclaim(g);
            if (g->log)
                fflush(g->log);
            last_house = now;
        }
        if (g->n_over)
            overrun_check(g, now);
        uint32_t bell = pd_load(&c->doorbell);
        int gi = pick(g);
        if (gi < 0) {
            pd_futex_wait(&c->doorbell, bell, (g->n_over ? 20 : 100) * (int64_t)MS);
            continue;
        }
        struct pd_guest *u = &g->b.guests[gi];
        uint64_t wait = 0;
        int slackp = c->policy == PD_POLICY_SLACK && live_hosts(g, NULL) > 0;
        struct slack_view sv;
        memset(&sv, 0, sizeof sv);
        if (slackp)
            sv = slack_look(g, now);
        /* a service with nothing in flight: no pause owed to it, and its full first-token reserve counts */
        int idle = cfg.idle && slackp && sv.ok && sv.n_inflight == 0;
        uint64_t ok_at = idle && g->idle_ok < g->next_ok ? g->idle_ok : g->next_ok;
        if (now < ok_at) {
            wait = ok_at - now;
        } else if (slackp) {
            uint64_t gmin = u->min_ns > cfg.min_window ? u->min_ns : cfg.min_window;
            if (gmin > cfg.max_window)
                gmin = cfg.max_window;
            int can_credit = cfg.credit_borrow && u->min_ns >= cfg.credit_min;
            int64_t avail = idle ? sv.hold_full : (can_credit && sv.credit_hold > sv.hold ? sv.credit_hold : sv.hold);
            if (avail < (int64_t)(gmin + cfg.margin))
                wait = 500 * US;                   /* not now: look again when the forwarder has republished */
        }
        if (wait) {
            uint32_t r = pd_load(&u->req);
            if (g->deferred_slot != gi || g->deferred_req != r) {
                g->deferred_slot = gi;
                g->deferred_req = r;
                g->deferred_since = now;
                c->n_deferred++;
            }
            if (wait > 2 * MS)
                wait = 2 * MS;
            pd_futex_wait(&c->doorbell, bell, (int64_t)wait);
            continue;
        }
        if (cfg.close_at_sync && live_hosts(g, NULL) > 0)
            wait_host_sync(g, cfg.close_at_sync);
        run_window(g, gi);
    }
    open_gate(c);
    c->daemon_pid = 0;
    if (g->log)
        fclose(g->log);
    if (g->slack_path[0])
        msg("%s: the p99 guard refused %llu admission checks; %llu windows granted after a second look at the slack; "
            "%llu windows via borrow-now-pay-later credit; %llu windows while the service was idle, %llu of them taken back for a request",
            g->uuid, (unsigned long long)g->guard_blocks, (unsigned long long)g->n_settled,
            (unsigned long long)g->n_credit_windows, (unsigned long long)g->n_idle_windows,
            (unsigned long long)g->n_arrivals);
    if (g->nmem)
        msg("%s: a service over %d cards: %llu windows were shared by more than one guest (%llu guests beyond the first); "
            "%llu times an acknowledgement was taken back while being locked; %llu closings given up because a "
            "locked worker did not confirm that its card was empty", g->uuid, g->nmem + 1,
            (unsigned long long)g->n_shared_windows, (unsigned long long)g->n_coguests, (unsigned long long)g->n_relocks,
            (unsigned long long)g->n_unconfirmed);
    if (g->duty_n)
        msg("%s: duty from the service's headroom: %.1f%% on average over %llu windows (cap %.0f%%)", g->uuid,
            100.0 * g->duty_sum / (double)g->duty_n, (unsigned long long)g->duty_n, 100.0 * cfg.duty);
    if (g->step_duty_n)
        msg("%s: duty allowed by step-pacing: %.1f%% on average over %llu windows; it was the limit after %llu of them",
            g->uuid, 100.0 * g->step_duty_sum / (double)g->step_duty_n, (unsigned long long)g->step_duty_n,
            (unsigned long long)g->step_duty_limited);
    if (g->cap_n)
        msg("%s: duty allowed by the service's cache: %.1f%% on average over %llu windows; it was the limit after %llu "
            "of them", g->uuid, 100.0 * g->cap_sum / (double)g->cap_n, (unsigned long long)g->cap_n,
            (unsigned long long)g->cap_limited);
    for (int i = 0; i < g->nmem; i++)
        unlink(g->mem[i].link);                    /* the links go with the arbiter; the block's file stays */
    if (g->ablog)
        fclose(g->ablog);
    if (g->n_killed)
        msg("%s: %llu guests killed for staying on the card after their window was taken back", g->uuid,
            (unsigned long long)g->n_killed);
    if (g->nvh)
        msg("%s: reading the card state took %.2f ms on average, %.2f ms at most (%llu reads)", g->uuid,
            g->hw_reads ? (double)g->hw_read_ns_sum / 1e6 / (double)g->hw_reads : 0.0, (double)g->hw_read_ns_max / 1e6,
            (unsigned long long)g->hw_reads);
    if (g->n_catchups)
        msg("%s: %llu long holds were followed by a catch-up of the service; guests waited for it %.1f ms on average, "
            "%.1f ms at most", g->uuid, (unsigned long long)g->n_catchups,
            (double)g->catchup_ns_sum / 1e6 / (double)g->n_catchups, (double)g->catchup_ns_max / 1e6);
    if (g->n_foreign)
        msg("%s: %llu windows reported a process that did not come through the gate (the last one: pid %u)", g->uuid,
            (unsigned long long)g->n_foreign, g->foreign_pid);
    return NULL;
}

static uint64_t arg_us(const char *s)
{
    return (uint64_t)strtoull(s, NULL, 10) * US;
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define NEED()                                             \
    do {                                                   \
        if (!v) {                                          \
            fprintf(stderr, "%s needs a value\n", a);      \
            return 2;                                      \
        }                                                  \
        i++;                                               \
    } while (0)
        if (!strcmp(a, "--gpu")) {
            NEED();
            if (ngpu >= 16)
                return 2;
            struct gpu *g = &gpus[ngpu++];
            const char *eq = strchr(v, '=');
            snprintf(g->uuid, sizeof g->uuid, "%.*s", eq ? (int)(eq - v) : (int)strlen(v), v);
            if (eq)
                snprintf(g->slack_path, sizeof g->slack_path, "%s", eq + 1);
            g->deferred_slot = -1;
        } else if (!strcmp(a, "--also")) {
            NEED();
            if (!ngpu || gpus[ngpu - 1].nmem >= PD_MAX_CARDS - 1) {
                fprintf(stderr, "--also needs a --gpu before it (at most %d cards per service)\n", PD_MAX_CARDS);
                return 2;
            }
            struct gpu *g = &gpus[ngpu - 1];
            snprintf(g->mem[g->nmem].uuid, sizeof g->mem[0].uuid, "%s", v);
            g->nmem++;
        } else if (!strcmp(a, "--max-window-us")) {
            NEED();
            cfg.max_window = arg_us(v);
        } else if (!strcmp(a, "--default-window-us")) {
            NEED();
            cfg.default_window = arg_us(v);
        } else if (!strcmp(a, "--credit-min-us")) {
            NEED();
            cfg.credit_min = arg_us(v);
        } else if (!strcmp(a, "--credit-borrow")) {
            cfg.credit_borrow = 1;
        } else if (!strcmp(a, "--no-credit-borrow")) {
            cfg.credit_borrow = 0;
        } else if (!strcmp(a, "--step-duty")) {
            cfg.step_duty = 1;
        } else if (!strcmp(a, "--min-window-us")) {
            NEED();
            cfg.min_window = arg_us(v);
        } else if (!strcmp(a, "--min-gap-us")) {
            NEED();
            cfg.min_gap = arg_us(v);
        } else if (!strcmp(a, "--ack-timeout-us")) {
            NEED();
            cfg.ack_timeout = arg_us(v);
        } else if (!strcmp(a, "--hard-cap-us")) {
            NEED();
            cfg.hard_cap = arg_us(v);
        } else if (!strcmp(a, "--confirm-us")) {
            NEED();
            cfg.confirm = arg_us(v);
        } else if (!strcmp(a, "--margin-us")) {
            NEED();
            cfg.margin = arg_us(v);
        } else if (!strcmp(a, "--stale-us")) {
            NEED();
            cfg.stale = arg_us(v);
        } else if (!strcmp(a, "--host-spin-us")) {
            NEED();
            cfg.host_spin = arg_us(v);
        } else if (!strcmp(a, "--duty")) {
            NEED();
            cfg.duty = atof(v);
        } else if (!strcmp(a, "--duty-headroom")) {
            cfg.duty_headroom = 1;
        } else if (!strcmp(a, "--slack-fraction")) {
            NEED();
            cfg.slack_frac = atof(v);
        } else if (!strcmp(a, "--catchup-after-us")) {
            NEED();
            cfg.catchup_after = strtoull(v, NULL, 10) * US;
        } else if (!strcmp(a, "--p99-guard")) {
            NEED();
            cfg.p99_guard = atof(v);
        } else if (!strcmp(a, "--log")) {
            NEED();
            cfg.log_dir = v;
        } else if (!strcmp(a, "--no-hw")) {
            cfg.no_hw = 1;
        } else if (!strcmp(a, "--no-foreign-check")) {
            cfg.no_foreign = 1;
        } else if (!strcmp(a, "--no-pace-lead")) {
            cfg.pace_lead = 0;
        } else if (!strcmp(a, "--duty-from-close")) {
            cfg.duty_close = 1;
        } else if (!strcmp(a, "--close-at-sync-us")) {
            NEED();
            cfg.close_at_sync = arg_us(v);
        } else if (!strcmp(a, "--kill-overrun-us")) {
            NEED();
            cfg.kill_overrun = arg_us(v);
        } else if (!strcmp(a, "--no-idle")) {
            cfg.idle = 0;
        } else if (!strcmp(a, "--rendezvous")) {
            NEED();
            cfg.rv = !strcmp(v, "off") ? 0 : !strcmp(v, "graphs") ? 2 : 1;
        } else if (!strcmp(a, "--settle-us")) {
            NEED();
            cfg.settle = arg_us(v);
        } else if (!strcmp(a, "--cpu")) {
            NEED();
            cfg.cpu = atoi(v);
        } else if (!strcmp(a, "--dir")) {
            NEED();
            setenv("PAOD_DIR", v, 1);
        } else {
            fprintf(stderr, "unknown option %s\n", a);
            return 2;
        }
    }
    if (!ngpu) {
        fprintf(stderr, "usage: paod-arbiter --gpu GPU-UUID[=SLACKFILE] [--also GPU-UUID ...] [--gpu ...] [options]  (see arbiter.c)\n");
        return 2;
    }
    /* a host passes the gate on its own after the hard cap: it has to cover the longest attempt the arbiter makes
     * (wait for the acks, look at the slack again, the longest window) */
    if (cfg.hard_cap < cfg.ack_timeout + cfg.settle + cfg.max_window + 10 * MS)
        cfg.hard_cap = cfg.ack_timeout + cfg.settle + cfg.max_window + 10 * MS;
    /* the policy in effect, in one line, so that every run's log says what decided its windows */
    msg("policy: slack fraction %.2f, p99 guard %.2f, duty cap %.0f%%%s, credit windows %s (trials asking >= %llu us), "
        "step-duty cap %s, max window %llu us, default window %llu us", cfg.slack_frac, cfg.p99_guard, 100.0 * cfg.duty,
        cfg.duty_headroom ? " following the headroom" : "", cfg.credit_borrow ? "on" : "off",
        (unsigned long long)(cfg.credit_min / US), cfg.step_duty ? "on" : "off", (unsigned long long)(cfg.max_window / US),
        (unsigned long long)((cfg.default_window && cfg.default_window < cfg.max_window ? cfg.default_window
                                                                                       : cfg.max_window) / US));
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    if (!cfg.no_hw)
        nvml_load();
    for (int i = 0; i < ngpu; i++) {
        struct gpu *g = &gpus[i];
        int fresh = gpu_open(g);
        if (fresh < 0)
            return 1;
        if (nv.ok && nv.by_uuid(g->uuid, &g->nvh) != 0)
            g->nvh = NULL;
        for (int k = 0; k < g->nmem; k++) {
            /* this card's gate file becomes a link to the block; a block of its own that nobody holds is replaced */
            const char *base = strrchr(g->b.path, '/');
            pd_block_path(g->mem[k].link, sizeof g->mem[k].link, g->mem[k].uuid);
            struct stat st;
            if (lstat(g->mem[k].link, &st) == 0 && !S_ISLNK(st.st_mode)) {
                int fd = open(g->mem[k].link, O_RDWR | O_CLOEXEC);
                int held = fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) != 0;
                if (fd >= 0)
                    close(fd);
                if (held) {
                    msg("%s has a gate block held by another arbiter; it cannot join %s", g->mem[k].uuid, g->uuid);
                    return 1;
                }
            }
            unlink(g->mem[k].link);
            if (symlink(base ? base + 1 : g->b.path, g->mem[k].link) != 0) {
                msg("cannot link %s: %s", g->mem[k].link, strerror(errno));
                return 1;
            }
            if (nv.ok && nv.by_uuid(g->mem[k].uuid, &g->mem[k].nvh) != 0)
                g->mem[k].nvh = NULL;
            msg("%s: card %s shares this gate block (%s)", g->uuid, g->mem[k].uuid, g->mem[k].link);
        }
        if (cfg.log_dir) {
            char p[1024];
            mkdir(cfg.log_dir, 0755);
            snprintf(p, sizeof p, "%s/windows-%s.csv", cfg.log_dir, g->uuid);
            g->log = fopen(p, "a");
            if (g->log) {
                setvbuf(g->log, NULL, _IOFBF, 1 << 16);
                fprintf(g->log, "# arbiter pid %d started real_ns=%llu mono_ns=%llu\n", (int)getpid(),
                        (unsigned long long)pd_realtime(), (unsigned long long)pd_now());
                fprintf(g->log, "# seq,guest_pid,flags,n_hosts,t_req,t_close,t_ack,t_grant,t_rel,t_open,want_us,granted_us,"
                                "submit_delta,drain_wait_us,drain_sync_us,hold_us,parked,t_first_wait,"
                                "hw_clock_mhz,hw_power_w,hw_temp_c,hw_reasons\n");
            }
        }
        if (cfg.log_dir && g->nmem > 0) {
            char p[1024];
            snprintf(p, sizeof p, "%s/aborts-%s.csv", cfg.log_dir, g->uuid);
            g->ablog = fopen(p, "a");
            if (g->ablog)
                fprintf(g->ablog, "# seq,t_mono_ns,waited_ns, then per worker pid:acked|NOT:inflight:parked:launches:submits\n");
        }
        gpu_init_ctl(g, fresh);
        msg("%s: gate block %s (%s), policy %s%s%s, max window %llu us, hosts attached %d, card state %s", g->uuid,
            g->b.path, fresh ? "new" : "reused", g->slack_path[0] ? "slack" : "static", g->slack_path[0] ? " from " : "",
            g->slack_path, (unsigned long long)(cfg.max_window / 1000), live_hosts(g, NULL),
            g->nvh ? "read after every window" : "not read");
    }
    for (int i = 0; i < ngpu; i++)
        pthread_create(&gpus[i].th, NULL, gpu_main, &gpus[i]);
    for (int i = 0; i < ngpu; i++)
        pthread_join(gpus[i].th, NULL);
    msg("stopped; gates open");
    return 0;
}
