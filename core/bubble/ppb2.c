/*
 * ppb2.c -- pipeline-bubble interposer, version 2.
 *
 * LD_PRELOAD into the training processes.  Interposes NCCL, measures how long every
 * receive and every collective waits for its peers (always on), and, when a guest
 * process waits on this GPU, holds back the NCCL call of a wait that is long enough
 * and lends the idle GPU to the guest until the peer is ready.
 *
 * See README.md for the design, the environment variables and the limits.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define API __attribute__((visibility("default")))

typedef int ncclResult_t;
typedef void *ncclComm_t;
typedef struct { char internal[128]; } ncclUniqueId;
typedef int ncclDataType_t;
typedef int ncclRedOp_t;
typedef void *cudaStream_t;
typedef void *CUevent;
typedef void *CUcontext;
typedef int CUresult;

/* ------------------------------------------------------------------------- */
/* Shared memory layout                                                       */
/* ------------------------------------------------------------------------- */
#define MAXR 8          /* max ranks of a communicator we track */
#define NSLOT 8         /* GPU slots (CUDA device ordinal of the host process) */
#define MAX_COMMS 64
#define RING 16
#define NCAT 3          /* measurement / lending categories */
#define NKIND 3         /* hold kinds */
#define NHIST 32
#define SHM_MAGIC 0x5050423256320007ull   /* "PPB2V2" + layout version */
#define DPS 4           /* r9: steps of a data-parallel job kept per rank */
#define DPHN 48         /* r9: (forward time, remaining time) samples kept per rank */

enum { CAT_RECV = 0, CAT_SR = 1, CAT_COLL = 2 };
enum { K_PURE = 0, K_COMB = 1, K_GATE = 2 };

struct ring_ent { uint64_t seq, t; };

struct chan {                    /* ordered pair (src -> dst) of comm-local ranks */
    uint64_t ready_seq;          /* highest seq whose send-ready event completed at src */
    struct ring_ent ring[RING];  /* (seq, mono time) of the last RING ready messages */
    uint32_t futex;              /* bumped on every publication relevant to a waiter at dst */
    uint32_t pad;
    uint64_t r_ver;              /* seqlock version of the receiver state below */
    uint64_t r_awaited;          /* dst publishes: seq from src it now awaits */
    uint64_t r_comp;             /* dst publishes: seq of its send to src in the same group (0 none) */
    uint64_t r_final;            /* 1 = published at the outermost GroupEnd, 0 = provisional (at ncclRecv) */
    struct { uint64_t ver, awaited, comp; } rring[RING];   /* receiver states by awaited seq (seq % RING) */
};

struct dp_step { uint64_t seq0, arr, finlb, end, called, held; };   /* r9: one step of one rank; seq0 = seq of the step's first collective */
struct coll_rank {
    uint64_t ready_seq;
    struct ring_ent ring[RING];
    uint32_t futex, pad;
    /* r9 slack gate.  dps[(seq0 / P) % DPS]: called = the host called the first collective of the step, arr = own
     * compute stream reached it, finlb = lower bound of the time it reaches the last one, end = the time it did.
     * tab: the rank's recent steps, (host time to the call, forward time to arr, time from arr to end), written under
     * the seqlock tab_ver; the others bound this rank's end with it while it has not arrived. */
    struct dp_step dps[DPS];
    uint64_t tab_ver;
    uint32_t tab_n, pad2;
    uint64_t tab_hf[DPHN], tab_f[DPHN], tab_lb[DPHN];
};

struct comm_ent {
    uint64_t key;                /* 0 = free; claimed by CAS, never freed */
    uint32_t nranks, pad;
    struct chan ch[MAXR][MAXR];
    struct coll_rank cr[MAXR];
};

struct win {
    uint32_t open;
    uint32_t win_id;
    uint32_t guest_busy;         /* 0 = free, else token (= win_id) of the window the guest holds */
    uint32_t guest_waiting;
    uint64_t open_mono_ns;
    uint64_t deadline_mono_ns;
    uint64_t beat_ns;            /* guest heartbeat while inside pp_guest_wait_window */
    uint32_t cat;                /* category of the open / last window */
    uint32_t pad;
    /* v1-compatible counters (pp_get_rank_stats) */
    uint64_t n_bubbles, total_bubble_ns, n_windows, total_lent_ns, host_wait_guest_ns, n_early_arrivals;
};

/* Per-slot statistics: plain uint64 array, field names exported by pp2_stats_fields(). */
#define STAT_FIELDS(X) \
    X(pid) X(comms_known) X(comms_split) X(comms_unknown) \
    X(meas_n_recv) X(meas_ns_recv) X(meas_n4_recv) X(meas_ns4_recv) \
    X(meas_n_sr) X(meas_ns_sr) X(meas_n4_sr) X(meas_ns4_sr) \
    X(meas_n_coll) X(meas_ns_coll) X(meas_n4_coll) X(meas_ns4_coll) \
    X(meas_dropped) \
    X(holds_pure) X(holds_comb) X(holds_gate) \
    X(hold_ns_pure) X(hold_ns_comb) X(hold_ns_gate) \
    X(timeouts_pure) X(timeouts_comb) X(timeouts_gate) \
    X(failopen_pure) X(failopen_comb) X(failopen_gate) \
    X(late_after_sync) X(comb_skip_peer) X(comb_release_peer) \
    X(windows_recv) X(windows_sr) X(windows_coll) \
    X(lent_ns_recv) X(lent_ns_sr) X(lent_ns_coll) \
    X(revoked) X(late_end_ignored) X(p2p_groups) X(colls) X(sites_used) X(site_overflow) \
    X(early_pure) X(early_comb) X(early_gate) X(spin_holds) \
    X(dp_locks) X(dp_breaks) X(lease_ext) \
    X(sl_steps) X(sl_skip_class) X(sl_skip_last) X(sl_nohold) X(sl_probes) X(sl_probe_ns) X(sl_holds) X(sl_hold_ns) \
    X(sl_over_n) X(sl_over_ns) X(sl_left_ns) X(sl_judged) X(sl_adj_ns) X(sl_samples)

struct slot_stats {
#define DECL(n) uint64_t n;
    STAT_FIELDS(DECL)
#undef DECL
    uint64_t hist[NCAT][NHIST];  /* log2 histogram of measured wait length in microseconds */
};
#define N_SCALAR_STATS (sizeof(struct slot_stats) / 8 - NCAT * NHIST)

struct pp_shm {
    uint64_t magic;
    uint64_t size;
    struct win win[NSLOT];
    struct slot_stats st[NSLOT];
    struct comm_ent comms[MAX_COMMS];
};

/* ------------------------------------------------------------------------- */
/* Small helpers                                                              */
/* ------------------------------------------------------------------------- */
#define LD(p) __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define ST(p, v) __atomic_store_n(p, v, __ATOMIC_RELEASE)
#define ADD(p, v) __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL)

static inline uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static inline void futex_wake_all(uint32_t *a) { syscall(SYS_futex, a, FUTEX_WAKE, 0x7fffffff, NULL, NULL, 0); }
static inline void futex_wait_us(uint32_t *a, uint32_t v, uint64_t us) {
    struct timespec ts = { (time_t)(us / 1000000ull), (long)((us % 1000000ull) * 1000ull) };
    syscall(SYS_futex, a, FUTEX_WAIT, v, &ts, NULL, 0);
}
static inline void bump_wake(uint32_t *a) { ADD(a, 1); futex_wake_all(a); }
static void nap_us(long us) { struct timespec t = {0, us * 1000L}; nanosleep(&t, NULL); }

static uint64_t fnv1a(const void *p, size_t n, uint64_t h) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

/* ------------------------------------------------------------------------- */
/* Real symbols                                                               */
/* ------------------------------------------------------------------------- */
static ncclResult_t (*r_InitRank)(ncclComm_t *, int, ncclUniqueId, int);
static ncclResult_t (*r_InitRankConfig)(ncclComm_t *, int, ncclUniqueId, int, void *);
static ncclResult_t (*r_InitRankScalable)(ncclComm_t *, int, int, int, ncclUniqueId *, void *);
static ncclResult_t (*r_Split)(ncclComm_t, int, int, ncclComm_t *, void *);
static ncclResult_t (*r_Destroy)(ncclComm_t);
static ncclResult_t (*r_Abort)(ncclComm_t);
static ncclResult_t (*r_GroupStart)(void);
static ncclResult_t (*r_GroupEnd)(void);
static ncclResult_t (*r_Send)(const void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_Recv)(void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_AllReduce)(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_Reduce)(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_Broadcast)(const void *, void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_Bcast)(void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_AllGather)(const void *, void *, size_t, ncclDataType_t, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_ReduceScatter)(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);
static ncclResult_t (*r_CommUserRank)(const ncclComm_t, int *);
static ncclResult_t (*r_CommCount)(const ncclComm_t, int *);
static ncclResult_t (*r_CommCuDevice)(const ncclComm_t, int *);

static CUresult (*r_cuCtxSynchronize)(void);
static CUresult (*r_cuEventCreate)(CUevent *, unsigned int);
static CUresult (*r_cuEventRecord)(CUevent, cudaStream_t);
static CUresult (*r_cuEventQuery)(CUevent);
static CUresult (*r_cuCtxGetCurrent)(CUcontext *);
static CUresult (*r_cuCtxSetCurrent)(CUcontext);
static CUresult (*r_cuCtxGetDevice)(int *);
static CUresult (*r_cuDeviceGetUuid)(unsigned char *, int);

/* ------------------------------------------------------------------------- */
/* Configuration and process state                                            */
/* ------------------------------------------------------------------------- */
static struct pp_shm *g_shm;
static int g_shm_tried;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_syms_done;
static int g_harvest = 0, g_measure = 1, g_combined = 1, g_gate = 0, g_rule_flag = 0, g_early = 0, g_spin = 1;
static int g_dp_period = 1;        /* r8: periodic collective sites in processes without P2P (PP2_DP_PERIOD) */
static uint64_t g_lease_ns = 0;    /* r8: PP2_LEASE_US, gate windows granted in leases renewed while a peer is missing */
static int g_slack = 0;            /* r9: PP2_SLACK, lend only a rank's slack (data-parallel jobs) */
static uint64_t g_sl_safety_ns = 1500000ull, g_sl_grace_ns = 4000000ull;
static int g_sl_warm = 6, g_sl_nohold = 0;
static uint64_t g_sl_commit_ns = 500000ull, g_sl_pen_ns = 2000000ull;
static double g_sl_floor = 0.75, g_sl_win = 0.8;
static uint64_t g_sl_force_ns = 0;   /* diagnostic: hold exactly this long after arr (ranks that are ever ahead) */
static uint64_t g_sl_callwait_ns = 1500000ull;
static int g_sl_tie = 1, g_sl_wait = 0;
static const char *g_trace_prefix;  /* r9: PP2_TRACE */
static int g_trace_coll = 1;
static uint64_t g_min_ns = 4000000ull, g_margin_ns = 2000000ull;
static uint64_t g_hold_max_ns = 3000000000ull, g_grace_ns = 50000000ull;
static FILE *g_dbg;
static pthread_mutex_t g_dbg_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_exiting;
static void ppb2_fini(void);
static int g_failopen[NKIND];
static int g_timeouts[NKIND];
static int g_proc_slot = -1;

static void dbg(const char *fmt, ...) {
    if (!g_dbg) return;
    va_list ap;
    pthread_mutex_lock(&g_dbg_mu);
    fprintf(g_dbg, "%.6f pid=%d ", mono_ns() / 1e9, (int)getpid());
    va_start(ap, fmt); vfprintf(g_dbg, fmt, ap); va_end(ap);
    fputc('\n', g_dbg); fflush(g_dbg);
    pthread_mutex_unlock(&g_dbg_mu);
}

static uint64_t env_u64(const char *n, uint64_t def) {
    const char *s = getenv(n);
    if (!s || !*s) return def;
    return strtoull(s, NULL, 10);
}

static void open_shm_once(void) {
    if (g_shm || g_shm_tried) return;
    pthread_mutex_lock(&g_init_mu);
    if (g_shm || g_shm_tried) { pthread_mutex_unlock(&g_init_mu); return; }
    const char *path = getenv("PP_BUBBLE_SHM");
    if (!path || !*path) path = "/pp_bubble_default";
    size_t sz = sizeof(struct pp_shm);
    int fd = shm_open(path, O_RDWR | O_CREAT, 0666);
    if (fd >= 0) {
        struct stat stt;
        if (fstat(fd, &stt) == 0 && (size_t)stt.st_size < sz && ftruncate(fd, sz) != 0) { close(fd); fd = -1; }
    }
    if (fd >= 0) {
        void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p != MAP_FAILED) {
            struct pp_shm *s = (struct pp_shm *)p;
            uint64_t zero = 0;
            /* the first process stamps the layout; a different layout => stay pass-through */
            if (__atomic_compare_exchange_n(&s->magic, &zero, SHM_MAGIC, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                ST(&s->size, (uint64_t)sz);
                g_shm = s;
            } else if (zero == SHM_MAGIC) {
                g_shm = s;
            } else {
                munmap(p, sz);
            }
        }
    }
    g_shm_tried = 1;
    pthread_mutex_unlock(&g_init_mu);
}

/* ------------------------------------------------------------------------- */
/* Local communicator table                                                   */
/* ------------------------------------------------------------------------- */
#define MAX_LCOMMS 128
struct lcomm {
    ncclComm_t comm;             /* NULL = free */
    uint64_t key;
    struct comm_ent *ent;        /* shared entry, NULL = unknown */
    int me, n, slot;
    uint32_t nsplit;             /* splits of this comm so far (part of child keys) */
    uint64_t send_seq[MAXR], recv_seq[MAXR], coll_seq;
};
static struct lcomm g_lc[MAX_LCOMMS];
static pthread_mutex_t g_lc_mu = PTHREAD_MUTEX_INITIALIZER;

static struct lcomm *lc_find(ncclComm_t c) {
    if (!c) return NULL;
    struct lcomm *r = NULL;
    pthread_mutex_lock(&g_lc_mu);
    for (int i = 0; i < MAX_LCOMMS; i++)
        if (g_lc[i].comm == c) { r = &g_lc[i]; break; }
    pthread_mutex_unlock(&g_lc_mu);
    return r;
}

static struct comm_ent *ent_find_or_create(uint64_t key, int n) {
    if (!g_shm) return NULL;
    for (int i = 0; i < MAX_COMMS; i++) {
        struct comm_ent *e = &g_shm->comms[i];
        uint64_t k = LD(&e->key);
        if (k == key) return e;
        if (k == 0) {
            uint64_t exp = 0;
            if (__atomic_compare_exchange_n(&e->key, &exp, key, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                ST(&e->nranks, (uint32_t)n);
                return e;
            }
            if (exp == key) return e;
        }
    }
    return NULL;
}

/* r11.  PP_BUBBLE_CARDS="GPU-...,GPU-...": the cards of the job in the order of their slots (the node daemon sets it).
 * The slot of a process is then the place of its card in that list, whatever ordinal the card has inside the process:
 * a launcher that shows every rank only its own card gives them all ordinal 0, and a guest that knows its card by
 * UUID could not tell which slot is the card's.  A card that is not in the list has no slot (-1: nothing is measured
 * or held for it).  Without the variable the slot is the ordinal, as before. */
static int slot_by_card(int dev) {
    const char *list = getenv("PP_BUBBLE_CARDS");
    if (!list || !*list) return dev;
    unsigned char b[16];
    char u[48];
    if (!r_cuDeviceGetUuid || r_cuDeviceGetUuid(b, dev) != 0) return -1;
    snprintf(u, sizeof u, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    size_t n = strlen(u);
    int k = 0;
    for (const char *q = list; *q; k++) {
        size_t len = strcspn(q, ",");
        if (len == n && strncmp(q, u, n) == 0) return k < NSLOT ? k : -1;
        q += len;
        if (*q == ',') q++;
    }
    return -1;
}

static int slot_of(ncclComm_t c) {
    int dev = -1;
    if (r_CommCuDevice && r_CommCuDevice(c, &dev) == 0 && dev >= 0) return slot_by_card(dev);
    if (r_cuCtxGetDevice && r_cuCtxGetDevice(&dev) == 0) return slot_by_card(dev);
    return -1;
}

#define SLOTSTAT(slot, f) (&g_shm->st[(slot)].f)

static void lc_register(ncclComm_t c, uint64_t key, int me, int n, const char *how, uint64_t parent) {
    if (!c) return;
    int known = g_shm && key && n > 0 && n <= MAXR && me >= 0 && me < n;
    struct comm_ent *e = known ? ent_find_or_create(key, n) : NULL;
    int slot = slot_of(c);
    pthread_mutex_lock(&g_lc_mu);
    struct lcomm *l = NULL;
    for (int i = 0; i < MAX_LCOMMS; i++) if (g_lc[i].comm == c) { l = &g_lc[i]; break; }
    if (!l) for (int i = 0; i < MAX_LCOMMS; i++) if (!g_lc[i].comm) { l = &g_lc[i]; break; }
    if (l) {
        memset(l, 0, sizeof(*l));
        l->key = key; l->ent = e; l->me = me; l->n = n; l->slot = slot;
        __atomic_store_n(&l->comm, c, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_lc_mu);
    if (g_proc_slot < 0 && slot >= 0 && slot < NSLOT) g_proc_slot = slot;
    if (g_shm && slot >= 0 && slot < NSLOT) {
        ST(SLOTSTAT(slot, pid), (uint64_t)getpid());
        if (e) ADD(strcmp(how, "split") == 0 ? SLOTSTAT(slot, comms_split) : SLOTSTAT(slot, comms_known), 1);
        else ADD(SLOTSTAT(slot, comms_unknown), 1);
    }
    dbg("register how=%s comm=%p key=%016llx parent=%016llx rank=%d/%d dev=%d shm_entry=%ld",
        how, c, (unsigned long long)key, (unsigned long long)parent, me, n, slot,
        e ? (long)(e - g_shm->comms) : -1L);
}

static void lc_forget(ncclComm_t c) {
    pthread_mutex_lock(&g_lc_mu);
    for (int i = 0; i < MAX_LCOMMS; i++)
        if (g_lc[i].comm == c) { g_lc[i].comm = NULL; g_lc[i].ent = NULL; }
    pthread_mutex_unlock(&g_lc_mu);
}

/* a comm we act on: known, shared entry present, <= 8 ranks */
static inline int lc_active(struct lcomm *l) { return l && l->ent && l->n <= MAXR; }

/* ------------------------------------------------------------------------- */
/* Shared-memory publications                                                 */
/* ------------------------------------------------------------------------- */
static void ring_put(uint64_t *ready, struct ring_ent *ring, uint64_t seq, uint64_t t) {
    struct ring_ent *r = &ring[seq % RING];
    ST(&r->seq, 0);
    ST(&r->t, t);
    ST(&r->seq, seq);
    uint64_t cur = LD(ready);
    while (seq > cur && !__atomic_compare_exchange_n(ready, &cur, seq, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {}
}
static int ring_get(struct ring_ent *ring, uint64_t seq, uint64_t *t) {
    struct ring_ent *r = &ring[seq % RING];
    if (LD(&r->seq) != seq) return 0;
    uint64_t v = LD(&r->t);
    if (LD(&r->seq) != seq) return 0;
    *t = v;
    return 1;
}

static void rstate_pub(struct chan *c, uint64_t awaited, uint64_t comp, int final) {
    uint64_t v = LD(&c->r_ver);
    ST(&c->r_ver, v + 1);
    ST(&c->r_awaited, awaited);
    ST(&c->r_comp, comp);
    ST(&c->r_final, (uint64_t)final);
    ST(&c->r_ver, v + 2);
    /* the same state, kept per awaited seq: a host far ahead has already moved on to later receives */
    __typeof__(&c->rring[0]) e = &c->rring[awaited % RING];
    uint64_t ev = LD(&e->ver);
    ST(&e->ver, ev + 1);
    ST(&e->awaited, awaited);
    ST(&e->comp, comp);
    ST(&e->ver, ev + 2);
}
static void rstate_get(struct chan *c, uint64_t *awaited, uint64_t *comp, uint64_t *final) {
    for (int i = 0; i < 1000; i++) {
        uint64_t v1 = LD(&c->r_ver);
        if (v1 & 1) { sched_yield(); continue; }
        *awaited = LD(&c->r_awaited); *comp = LD(&c->r_comp); *final = LD(&c->r_final);
        if (LD(&c->r_ver) == v1) return;
    }
    *awaited = 0; *comp = 0; *final = 0;  /* writer died mid-update: treat as nothing published */
}

/* ------------------------------------------------------------------------- */
/* Statistics                                                                 */
/* ------------------------------------------------------------------------- */

static void record_measure(int slot, int cat, uint64_t len) {
    if (!g_shm || slot < 0 || slot >= NSLOT) return;
    struct slot_stats *s = &g_shm->st[slot];
    uint64_t *n, *ns, *n4, *ns4;
    switch (cat) {
    case CAT_RECV: n = &s->meas_n_recv; ns = &s->meas_ns_recv; n4 = &s->meas_n4_recv; ns4 = &s->meas_ns4_recv; break;
    case CAT_SR:   n = &s->meas_n_sr;   ns = &s->meas_ns_sr;   n4 = &s->meas_n4_sr;   ns4 = &s->meas_ns4_sr;   break;
    default:       n = &s->meas_n_coll; ns = &s->meas_ns_coll; n4 = &s->meas_n4_coll; ns4 = &s->meas_ns4_coll; break;
    }
    ADD(n, 1); ADD(ns, len);
    if (len >= 4000000ull) { ADD(n4, 1); ADD(ns4, len); }
    uint64_t us = len / 1000;
    int b = 0;
    while (us > 1 && b < NHIST - 1) { us >>= 1; b++; }
    ADD(&s->hist[cat][b], 1);
}

/* ------------------------------------------------------------------------- */
/* Site estimates                                                             */
/* ------------------------------------------------------------------------- */
#define NSITES 4096      /* tensor parallelism adds one collective site per all-reduce: about 450 per step for 12 layers per stage */
struct site { uint64_t key; uint64_t est_ns; uint64_t n; };
static struct site g_sites[NSITES];
static pthread_mutex_t g_site_mu = PTHREAD_MUTEX_INITIALIZER;

static int site_get(uint64_t key) {          /* key != 0 */
    pthread_mutex_lock(&g_site_mu);
    uint64_t h = mix64(key);
    int idx = -1;
    for (int i = 0; i < NSITES; i++) {
        int j = (int)((h + (uint64_t)i) % NSITES);
        if (g_sites[j].key == key) { idx = j; break; }
        if (g_sites[j].key == 0) {
            g_sites[j].key = key; idx = j;
            if (g_shm && g_proc_slot >= 0) ADD(SLOTSTAT(g_proc_slot, sites_used), 1);
            break;
        }
    }
    if (idx < 0 && g_shm && g_proc_slot >= 0) ADD(SLOTSTAT(g_proc_slot, site_overflow), 1);
    pthread_mutex_unlock(&g_site_mu);
    return idx;
}
static uint64_t site_est(int s) { return s < 0 ? 0 : LD(&g_sites[s].est_ns); }
static void site_update(int s, uint64_t len) {
    if (s < 0) return;
    pthread_mutex_lock(&g_site_mu);
    uint64_t e = g_sites[s].est_ns;
    if (g_sites[s].n == 0) e = len;
    else if (len < e) e = (e + len) / 2;
    else e += (len - e) / 4;
    g_sites[s].n++;
    ST(&g_sites[s].est_ns, e);
    pthread_mutex_unlock(&g_site_mu);
}

/* ------------------------------------------------------------------------- */
/* Pending CUDA events and pending measurements (resolved by the poller)      */
/* ------------------------------------------------------------------------- */
enum { EV_SEND = 1, EV_IDLE = 2, EV_COLL = 3,
       EV_CMP0 = 4, EV_CMPL = 5,      /* r9: own compute stream reached the first / last collective of a step (dst = lcomm index) */
       EV_TCMP = 6, EV_TDONE = 7,     /* r9 trace: compute stream at the call, NCCL stream after the call */
       EV_AHEAD = 8 };                /* r9: compute stream at the call of a later collective of a step (seq = step, meas = host call time in us since the step's first call) */
#define NEV 512
struct pev {
    CUevent ev;
    CUcontext ctx;
    int kind;
    struct comm_ent *e;
    int src, dst;               /* EV_SEND: src->dst; EV_COLL: src = my rank */
    uint64_t seq;
    int meas;                   /* EV_IDLE: index of the pending measurement */
    int tr;                     /* r9: trace record of the collective, -1 none */
    uint64_t ord;               /* r9: order of recording; events on one stream complete in that order */
    cudaStream_t stream;
    int active;
};
static struct pev g_ev[NEV];
static pthread_mutex_t g_ev_mu = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_bell;
static int g_poller_started;
static uint64_t g_ev_ord;

#define NMEAS 1024
struct meas {
    int used;
    int kind;                   /* 0 = p2p wait, 1 = collective wait */
    struct comm_ent *e;
    int src, me, n;             /* p2p: awaited message src->me; coll: n ranks */
    uint64_t seq;
    uint64_t own_t;             /* 0 = not yet known (own-idle event pending) */
    uint64_t t_created;
    int cat, site, slot;
};
static struct meas g_meas[NMEAS];
static int g_meas_count;
static pthread_mutex_t g_meas_mu = PTHREAD_MUTEX_INITIALIZER;

static int meas_new(int kind, struct comm_ent *e, int src, int me, int n, uint64_t seq, uint64_t own_t,
                    int cat, int site, int slot) {
    int idx = -1;
    pthread_mutex_lock(&g_meas_mu);
    for (int i = 0; i < NMEAS; i++) if (!g_meas[i].used) { idx = i; break; }
    if (idx >= 0) {
        struct meas *m = &g_meas[idx];
        m->used = 1; m->kind = kind; m->e = e; m->src = src; m->me = me; m->n = n; m->seq = seq;
        m->own_t = own_t; m->t_created = mono_ns(); m->cat = cat; m->site = site; m->slot = slot;
        g_meas_count++;
    }
    pthread_mutex_unlock(&g_meas_mu);
    if (idx < 0 && g_shm && slot >= 0 && slot < NSLOT) ADD(SLOTSTAT(slot, meas_dropped), 1);
    return idx;
}

static CUcontext cur_ctx(void) {
    CUcontext c = NULL;
    if (r_cuCtxGetCurrent) r_cuCtxGetCurrent(&c);
    return c;
}

/* returns 0 on success */
static int ev_enqueue2(int kind, struct comm_ent *e, int src, int dst, uint64_t seq, int meas, cudaStream_t stream, int tr) {
    if (!r_cuEventRecord || !r_cuEventCreate) return -1;
    int ok = -1;
    CUcontext ctx = cur_ctx();
    pthread_mutex_lock(&g_ev_mu);
    for (int i = 0; i < NEV; i++) {
        struct pev *p = &g_ev[i];
        if (LD(&p->active)) continue;
        if (p->ev && p->ctx != ctx) continue;            /* event belongs to another context */
        if (!p->ev) {
            if (r_cuEventCreate(&p->ev, 0x2 /* CU_EVENT_DISABLE_TIMING */) != 0) { p->ev = NULL; break; }
            p->ctx = ctx;
        }
        if (r_cuEventRecord(p->ev, stream) != 0) break;
        p->kind = kind; p->e = e; p->src = src; p->dst = dst; p->seq = seq; p->meas = meas; p->tr = tr;
        p->ord = ++g_ev_ord; p->stream = stream;
        ST(&p->active, 1);
        ok = 0;
        break;
    }
    pthread_mutex_unlock(&g_ev_mu);
    if (ok == 0) bump_wake(&g_bell);
    return ok;
}

static int ev_enqueue(int kind, struct comm_ent *e, int src, int dst, uint64_t seq, int meas, cudaStream_t stream) {
    return ev_enqueue2(kind, e, src, dst, seq, meas, stream, -1);
}
static void dp_on_arrive(int li, uint64_t seq0, uint64_t t);
static void dp_on_end(int li, uint64_t seq0, uint64_t t);
static void tr_set(int li, int tr, int what, uint64_t t);
static void dp_on_ahead(int li, uint64_t seq0, uint64_t t_call_off_us, uint64_t t);
static void dp_on_ready(int li, uint64_t seq, uint64_t t);

static void publish_send_ready(struct comm_ent *e, int src, int dst, uint64_t seq, uint64_t t) {
    struct chan *c = &e->ch[src][dst];
    ring_put(&c->ready_seq, c->ring, seq, t);
    bump_wake(&c->futex);
}
static void publish_coll_ready(struct comm_ent *e, int me, uint64_t seq, uint64_t t) {
    struct coll_rank *c = &e->cr[me];
    ring_put(&c->ready_seq, c->ring, seq, t);
    int n = (int)LD(&e->nranks);
    for (int r = 0; r < n && r < MAXR; r++) bump_wake(&e->cr[r].futex);
}

/* try to resolve pending measurements; called by the poller */
static void meas_resolve(uint64_t now) {
    pthread_mutex_lock(&g_meas_mu);
    if (g_meas_count == 0) { pthread_mutex_unlock(&g_meas_mu); return; }
    for (int i = 0; i < NMEAS; i++) {
        struct meas *m = &g_meas[i];
        if (!m->used) continue;
        int done = 0, drop = 0;
        uint64_t len = 0;
        if (m->own_t) {
            if (m->kind == 0) {
                struct chan *c = &m->e->ch[m->src][m->me];
                uint64_t t;
                if (ring_get(c->ring, m->seq, &t)) { len = t > m->own_t ? t - m->own_t : 0; done = 1; }
                else if (LD(&c->ready_seq) >= m->seq + RING) drop = 1;
            } else {
                uint64_t tmax = 0, tme = 0; int all = 1;
                for (int r = 0; r < m->n; r++) {
                    uint64_t t;
                    if (!ring_get(m->e->cr[r].ring, m->seq, &t)) {
                        all = 0;
                        if (LD(&m->e->cr[r].ready_seq) >= m->seq + RING) drop = 1;
                        break;
                    }
                    if (t > tmax) tmax = t;
                    if (r == m->me) tme = t;
                }
                if (all) { len = tmax - tme; done = 1; }
            }
        }
        if (!done && !drop && now > m->t_created && now - m->t_created > 30000000000ull) drop = 1;
        if (done) {
            record_measure(m->slot, m->cat, len);
            site_update(m->site, len);
        }
        if (done || drop) {
            if (drop && g_shm && m->slot >= 0 && m->slot < NSLOT) {
                ADD(SLOTSTAT(m->slot, meas_dropped), 1);
                dbg("measurement dropped kind=%d src=%d me=%d seq=%llu own_t=%llu age_ms=%.1f", m->kind, m->src, m->me,
                    (unsigned long long)m->seq, (unsigned long long)m->own_t, (now - m->t_created) / 1e6);
            }
            m->used = 0;
            g_meas_count--;
        }
    }
    pthread_mutex_unlock(&g_meas_mu);
}

static void meas_set_own(int idx, uint64_t t) {
    if (idx < 0) return;
    pthread_mutex_lock(&g_meas_mu);
    if (g_meas[idx].used) g_meas[idx].own_t = t ? t : 1;
    pthread_mutex_unlock(&g_meas_mu);
}

static void pev_done(struct pev *p, uint64_t t) {
    if (p->kind == EV_SEND) publish_send_ready(p->e, p->src, p->dst, p->seq, t);
    else if (p->kind == EV_COLL) { publish_coll_ready(p->e, p->src, p->seq, t); dp_on_ready(p->dst, p->seq, t); if (p->tr >= 0) tr_set(p->dst, p->tr, 1, t); }
    else if (p->kind == EV_IDLE) meas_set_own(p->meas, t);
    else if (p->kind == EV_CMP0) dp_on_arrive(p->dst, p->seq, t);
    else if (p->kind == EV_CMPL) dp_on_end(p->dst, p->seq, t);
    else if (p->kind == EV_TCMP) tr_set(p->dst, p->tr, 0, t);
    else if (p->kind == EV_AHEAD) dp_on_ahead(p->dst, p->seq, (uint64_t)(uint32_t)p->meas, t);
    else if (p->kind == EV_TDONE) tr_set(p->dst, p->tr, 2, t);
    ST(&p->active, 0);
}

/* r9: only the oldest pending event of each stream is queried (events on a stream complete in the order they were
 * recorded), so the cost of a round does not grow with the number of pending events; r8 queried every one, and with
 * about 150 pending per step (data parallelism with the trace) that slowed a step that is bound by its host */
#define NHEAD 16
static void *poller(void *arg) {
    (void)arg;
    CUcontext have = NULL;
    while (!g_exiting) {
        int any = 0, progress;
        do {
            struct { cudaStream_t st; CUcontext ctx; int idx; uint64_t ord; } head[NHEAD];
            int nh = 0;
            progress = 0;
            for (int i = 0; i < NEV && !g_exiting; i++) {
                struct pev *p = &g_ev[i];
                if (!LD(&p->active)) continue;
                any = 1;
                int j;
                for (j = 0; j < nh; j++) if (head[j].st == p->stream && head[j].ctx == p->ctx) break;
                if (j < nh) { if (p->ord < head[j].ord) { head[j].idx = i; head[j].ord = p->ord; } }
                else if (nh < NHEAD) { head[nh].st = p->stream; head[nh].ctx = p->ctx; head[nh].idx = i; head[nh].ord = p->ord; nh++; }
                else {                                         /* more streams than heads: query it on its own */
                    if (p->ctx && p->ctx != have && r_cuCtxSetCurrent) { r_cuCtxSetCurrent(p->ctx); have = p->ctx; }
                    if (r_cuEventQuery(p->ev) != 600) { pev_done(p, mono_ns()); progress = 1; }
                }
            }
            for (int j = 0; j < nh && !g_exiting; j++) {
                struct pev *p = &g_ev[head[j].idx];
                if (!LD(&p->active)) continue;
                if (p->ctx && p->ctx != have && r_cuCtxSetCurrent) { r_cuCtxSetCurrent(p->ctx); have = p->ctx; }
                /* an error (not 0, not NOT_READY) is published too, so that nobody waits on a broken event */
                if (r_cuEventQuery(p->ev) != 600 /* CUDA_ERROR_NOT_READY */) { pev_done(p, mono_ns()); progress = 1; }
            }
        } while (progress && !g_exiting);
        uint64_t now = mono_ns();
        meas_resolve(now);
        if (any) nap_us(30);
        else {
            uint32_t b = LD(&g_bell);
            int pend;
            pthread_mutex_lock(&g_meas_mu); pend = g_meas_count; pthread_mutex_unlock(&g_meas_mu);
            futex_wait_us(&g_bell, b, pend ? 1000 : 100000);
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* Initialisation                                                             */
/* ------------------------------------------------------------------------- */
/* Installed for the whole node (/etc/ld.so.preload, after libpaod_host.so), this library is in every process. Which
 * processes act as ranks of a job that lends its waits:
 *   - a burst test the node daemon started (PAOD_ROLE=guest or PAOD_GPU set): never. Its own NCCL calls pass through;
 *     the guest calls (pp_guest_*) work as before, on the shared memory the guest library names;
 *   - a process with PP_BUBBLE_SHM in its environment (a job started with paod-run --host --bubble): as before;
 *   - any other process: if the daemon has written <gate dir>/bubble-<GPU UUID> for the card it uses (paodd.py --bubble,
 *     gate dir $PAOD_DIR or /dev/shm/paod-gate), it takes its settings from that file (KEY=VALUE lines; its own
 *     environment wins). Read at its first NCCL call, when its card is current. No file: every call passes through.
 * Returns 0 when the process lends nothing. */
static int g_node_off;
static int node_config(void) {
    const char *role = getenv("PAOD_ROLE");
    if ((role && !strcmp(role, "guest")) || getenv("PAOD_GPU")) return 0;
    if (getenv("PP_BUBBLE_SHM")) return 1;
    void *hc = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!hc) return 0;
    CUresult (*getdev)(int *) = (CUresult (*)(int *))dlsym(hc, "cuCtxGetDevice");
    CUresult (*getuuid)(unsigned char *, int) = (CUresult (*)(unsigned char *, int))dlsym(hc, "cuDeviceGetUuid_v2");
    if (!getuuid) getuuid = (CUresult (*)(unsigned char *, int))dlsym(hc, "cuDeviceGetUuid");
    int dev = -1;
    unsigned char b[16];
    if (!getdev || !getuuid || getdev(&dev) != 0 || getuuid(b, dev) != 0) return 0;
    const char *dir = getenv("PAOD_DIR");
    char path[512];
    snprintf(path, sizeof path, "%s/bubble-GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             dir && *dir ? dir : "/dev/shm/paod-gate", b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10],
             b[11], b[12], b[13], b[14], b[15]);
    FILE *f = fopen(path, "re");
    if (!f) return 0;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (line[0] == '#' || !eq || eq == line) continue;
        *eq = 0;
        char *v = eq + 1;
        v[strcspn(v, "\r\n")] = 0;
        setenv(line, v, 0);
    }
    fclose(f);
    return getenv("PP_BUBBLE_SHM") != NULL;
}

static void init_syms(void) {
    if (LD(&g_syms_done)) return;
    pthread_mutex_lock(&g_init_mu);
    if (!g_syms_done && !node_config()) g_node_off = 1;
    pthread_mutex_unlock(&g_init_mu);
    if (!g_node_off) open_shm_once();
    pthread_mutex_lock(&g_init_mu);
    if (g_syms_done) { pthread_mutex_unlock(&g_init_mu); return; }
    const char *h = getenv("PP_BUBBLE_HARVEST");
    g_harvest = (h && h[0] == '1');
    g_measure = (int)env_u64("PP2_MEASURE", 1) != 0 || g_harvest;
    g_combined = (int)env_u64("PP2_COMBINED", 1) != 0;
    g_gate = (int)env_u64("PP2_GATE", 0) != 0;
    g_rule_flag = (int)env_u64("PP2_TEST_FLAG_RULE", 0) != 0;
    g_early = (int)env_u64("PP2_EARLY", 0) != 0;
    g_dp_period = (int)env_u64("PP2_DP_PERIOD", 1) != 0;
    g_lease_ns = env_u64("PP2_LEASE_US", 0) * 1000ull;
    g_slack = (int)env_u64("PP2_SLACK", 0) != 0;
    g_sl_safety_ns = env_u64("PP2_SLACK_SAFETY_US", 1500) * 1000ull;
    g_sl_grace_ns = env_u64("PP2_SLACK_GRACE_US", 4000) * 1000ull;
    g_sl_warm = (int)env_u64("PP2_SLACK_WARM", 6);
    g_sl_commit_ns = env_u64("PP2_SLACK_COMMIT_US", 500) * 1000ull;
    g_sl_pen_ns = env_u64("PP2_SLACK_PEN_US", 2000) * 1000ull;
    g_sl_floor = (double)env_u64("PP2_SLACK_FLOOR_PCT", 75) / 100.0;
    g_sl_force_ns = env_u64("PP2_SLACK_FORCE_US", 0) * 1000ull;
    g_sl_callwait_ns = env_u64("PP2_SLACK_CALLWAIT_US", 1500) * 1000ull;
    g_sl_tie = (int)env_u64("PP2_SLACK_TIE", 1) != 0;
    g_sl_wait = (int)env_u64("PP2_SLACK_WAIT", 0) != 0;
    g_sl_nohold = (int)env_u64("PP2_SLACK_NOHOLD", 0) != 0;     /* decide and record, never hold (dry run) */
    { const char *tp = getenv("PP2_TRACE"); g_trace_prefix = (tp && *tp) ? strdup(tp) : NULL; }
    g_trace_coll = (int)env_u64("PP2_TRACE_COLL", 1) != 0;
    g_spin = (int)env_u64("PP2_SPIN", 1) != 0;     /* default on: sleeping holds cost 1.3-1.9 % at 4 microbatches */
    if (g_node_off) g_measure = g_harvest = 0;   /* lib_on() stays false: every call passes through */
    g_min_ns = env_u64("PP2_MIN_US", 4000) * 1000ull;
    g_margin_ns = env_u64("PP2_MARGIN_US", 2000) * 1000ull;
    g_hold_max_ns = env_u64("PP2_HOLD_MAX_MS", 3000) * 1000000ull;
    g_grace_ns = env_u64("PP2_GUEST_GRACE_MS", 50) * 1000000ull;
    const char *d = getenv("PP2_DEBUG");
    if (d && *d) {
        char path[4096];
        snprintf(path, sizeof(path), "%s.%d.log", d, (int)getpid());
        g_dbg = fopen(path, "a");
    }

    void *hn = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_NOLOAD);
    if (!hn) hn = RTLD_NEXT;
#define R(var, name) var = dlsym(hn, name); if (!var && hn != RTLD_NEXT) var = dlsym(RTLD_NEXT, name)
    R(r_InitRank, "ncclCommInitRank");
    R(r_InitRankConfig, "ncclCommInitRankConfig");
    R(r_InitRankScalable, "ncclCommInitRankScalable");
    R(r_Split, "ncclCommSplit");
    R(r_Destroy, "ncclCommDestroy");
    R(r_Abort, "ncclCommAbort");
    R(r_GroupStart, "ncclGroupStart");
    R(r_GroupEnd, "ncclGroupEnd");
    R(r_Send, "ncclSend");
    R(r_Recv, "ncclRecv");
    R(r_AllReduce, "ncclAllReduce");
    R(r_Reduce, "ncclReduce");
    R(r_Broadcast, "ncclBroadcast");
    R(r_Bcast, "ncclBcast");
    R(r_AllGather, "ncclAllGather");
    R(r_ReduceScatter, "ncclReduceScatter");
    R(r_CommUserRank, "ncclCommUserRank");
    R(r_CommCount, "ncclCommCount");
    R(r_CommCuDevice, "ncclCommCuDevice");
#undef R
    void *hc = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!hc) hc = dlopen("libcuda.so.1", RTLD_LAZY);
    if (hc) {
        r_cuCtxSynchronize = dlsym(hc, "cuCtxSynchronize");
        r_cuEventCreate = dlsym(hc, "cuEventCreate");
        r_cuEventRecord = dlsym(hc, "cuEventRecord");
        r_cuEventQuery = dlsym(hc, "cuEventQuery");
        r_cuCtxGetCurrent = dlsym(hc, "cuCtxGetCurrent");
        r_cuCtxSetCurrent = dlsym(hc, "cuCtxSetCurrent");
        r_cuCtxGetDevice = dlsym(hc, "cuCtxGetDevice");
        r_cuDeviceGetUuid = dlsym(hc, "cuDeviceGetUuid_v2");
        if (!r_cuDeviceGetUuid) r_cuDeviceGetUuid = dlsym(hc, "cuDeviceGetUuid");
    }
    if (!r_cuEventQuery || !r_cuEventRecord || !r_cuEventCreate || !r_cuCtxSynchronize) {
        g_shm = NULL;   /* without the driver we cannot do anything: pure pass-through */
    }
    if (g_shm && (g_measure || g_harvest) && !g_poller_started) {
        g_poller_started = 1;
        atexit(ppb2_fini);   /* runs before library destructors: stop the poller before CUDA unloads */
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_create(&th, &at, poller, NULL);
        pthread_attr_destroy(&at);
    }
    dbg("init r11 shm=%s harvest=%d measure=%d combined=%d gate=%d early=%d spin=%d min_us=%llu margin_us=%llu hold_max_ms=%llu grace_ms=%llu",
        g_shm ? "ok" : "none", g_harvest, g_measure, g_combined, g_gate, g_early, g_spin,
        (unsigned long long)(g_min_ns / 1000), (unsigned long long)(g_margin_ns / 1000),
        (unsigned long long)(g_hold_max_ns / 1000000), (unsigned long long)(g_grace_ns / 1000000));
    ST(&g_syms_done, 1);
    pthread_mutex_unlock(&g_init_mu);
}

/* is the library doing anything at all in this process? */
static inline int lib_on(void) { return g_shm && (g_measure || g_harvest); }

/* ------------------------------------------------------------------------- */
/* Communicator creation hooks                                                */
/* ------------------------------------------------------------------------- */
API ncclResult_t ncclCommInitRank(ncclComm_t *newcomm, int nranks, ncclUniqueId id, int rank) {
    init_syms();
    ncclResult_t r = r_InitRank(newcomm, nranks, id, rank);
    if ((r == 0 || r == 7 /* ncclInProgress */) && newcomm && *newcomm && lib_on()) {
        uint64_t k = fnv1a(&id, sizeof(id), 1469598103934665603ull);
        lc_register(*newcomm, k ? k : 1, rank, nranks, "init", 0);
    }
    return r;
}

API ncclResult_t ncclCommInitRankConfig(ncclComm_t *newcomm, int nranks, ncclUniqueId id, int rank, void *config) {
    init_syms();
    ncclResult_t r = r_InitRankConfig(newcomm, nranks, id, rank, config);
    if ((r == 0 || r == 7) && newcomm && *newcomm && lib_on()) {
        uint64_t k = fnv1a(&id, sizeof(id), 1469598103934665603ull);
        lc_register(*newcomm, k ? k : 1, rank, nranks, "init", 0);
    }
    return r;
}

API ncclResult_t ncclCommInitRankScalable(ncclComm_t *newcomm, int nranks, int myrank, int nId,
                                          ncclUniqueId *commIds, void *config) {
    init_syms();
    if (!r_InitRankScalable) return 5; /* ncclInvalidUsage: symbol missing in this NCCL */
    ncclResult_t r = r_InitRankScalable(newcomm, nranks, myrank, nId, commIds, config);
    if ((r == 0 || r == 7) && newcomm && *newcomm && lib_on() && commIds && nId > 0) {
        uint64_t k = fnv1a(commIds, sizeof(ncclUniqueId) * (size_t)nId, 1469598103934665603ull);
        lc_register(*newcomm, k ? k : 1, myrank, nranks, "init_scalable", 0);
    }
    return r;
}

API ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t *newcomm, void *config) {
    init_syms();
    struct lcomm *p = lib_on() ? lc_find(comm) : NULL;
    uint64_t pkey = 0; uint32_t idx = 0;
    if (p) { pkey = p->key; idx = __atomic_fetch_add(&p->nsplit, 1, __ATOMIC_ACQ_REL); }
    ncclResult_t r = r_Split(comm, color, key, newcomm, config);
    if ((r == 0 || r == 7) && newcomm && *newcomm && lib_on()) {
        int me = -1, n = -1;
        if (r_CommUserRank) r_CommUserRank(*newcomm, &me);
        if (r_CommCount) r_CommCount(*newcomm, &n);
        if (p && pkey) {
            uint64_t k = mix64(pkey ^ mix64(((uint64_t)idx << 32) ^ (uint32_t)color ^ 0x5a5a000000000000ull));
            lc_register(*newcomm, k ? k : 1, me, n, "split", pkey);
        } else {
            lc_register(*newcomm, 0, me, n, "split_unknown_parent", 0);
        }
    }
    return r;
}

API ncclResult_t ncclCommDestroy(ncclComm_t comm) {
    init_syms();
    lc_forget(comm);
    return r_Destroy(comm);
}

API ncclResult_t ncclCommAbort(ncclComm_t comm) {
    init_syms();
    lc_forget(comm);
    return r_Abort(comm);
}

/* ------------------------------------------------------------------------- */
/* Group state (per thread)                                                   */
/* ------------------------------------------------------------------------- */
#define GS_MAXOPS 16
struct gop { struct lcomm *l; int peer; uint64_t seq; };
struct gstate {
    int depth;
    int nsend, nrecv, ncoll, nother;       /* nother: ops on comms we do not act on */
    struct gop sends[GS_MAXOPS];
    int nsends_rec;
    struct lcomm *rl; int rpeer; uint64_t rseq; cudaStream_t rstream; int rmulti;
    struct lcomm *cl; uint64_t cseq; cudaStream_t cstream; uint64_t csig;
    int s_hi, s_lo, r_hi, r_lo;
    int maxdepth;
};
static __thread struct gstate T;

static void gs_reset(void) {
    int d = T.depth;
    memset(&T, 0, sizeof(T));
    T.depth = d;
}

/* per-process site history */
static uint32_t g_codes;            /* last 4 P2P group codes, 3 bits each */
static uint32_t g_coll_idx;         /* collectives since the last P2P group */

static uint64_t group_send_seq_to(struct lcomm *l, int peer) {
    uint64_t s = 0;
    for (int i = 0; i < T.nsends_rec; i++)
        if (T.sends[i].l == l && T.sends[i].peer == peer && T.sends[i].seq > s) s = T.sends[i].seq;
    return s;
}

API ncclResult_t ncclGroupEnd(void);

API ncclResult_t ncclGroupStart(void) {
    init_syms();
    if (T.depth++ == 0) gs_reset();
    if (T.depth > T.maxdepth) T.maxdepth = T.depth;
    return r_GroupStart();
}

/* ------------------------------------------------------------------------- */
/* P2P hooks                                                                  */
/* ------------------------------------------------------------------------- */
API ncclResult_t ncclSend(const void *buf, size_t count, ncclDataType_t dt, int peer, ncclComm_t comm, cudaStream_t stream) {
    init_syms();
    if (!lib_on()) return r_Send(buf, count, dt, peer, comm, stream);
    struct lcomm *l = lc_find(comm);
    if (!lc_active(l) || peer < 0 || peer >= l->n || peer == l->me) {
        if (T.depth > 0) T.nother++;
        return r_Send(buf, count, dt, peer, comm, stream);
    }
    if (T.depth == 0) {          /* implicit group of one: process it like an explicit group */
        ncclResult_t a = ncclGroupStart();
        if (a != 0) return a;
        ncclResult_t r = ncclSend(buf, count, dt, peer, comm, stream);
        ncclResult_t b = ncclGroupEnd();
        return r != 0 ? r : b;
    }
    uint64_t seq = ++l->send_seq[peer];
    if (ev_enqueue(EV_SEND, l->ent, l->me, peer, seq, -1, stream) != 0)
        publish_send_ready(l->ent, l->me, peer, seq, mono_ns());   /* cannot track: declare ready now */
    T.nsend++;
    if (peer > l->me) T.s_hi++; else T.s_lo++;
    if (T.nsends_rec < GS_MAXOPS) { T.sends[T.nsends_rec].l = l; T.sends[T.nsends_rec].peer = peer; T.sends[T.nsends_rec].seq = seq; T.nsends_rec++; }
    return r_Send(buf, count, dt, peer, comm, stream);
}

API ncclResult_t ncclRecv(void *buf, size_t count, ncclDataType_t dt, int peer, ncclComm_t comm, cudaStream_t stream) {
    init_syms();
    if (!lib_on()) return r_Recv(buf, count, dt, peer, comm, stream);
    struct lcomm *l = lc_find(comm);
    if (!lc_active(l) || peer < 0 || peer >= l->n || peer == l->me) {
        if (T.depth > 0) T.nother++;
        return r_Recv(buf, count, dt, peer, comm, stream);
    }
    if (T.depth == 0) {
        ncclResult_t a = ncclGroupStart();
        if (a != 0) return a;
        ncclResult_t r = ncclRecv(buf, count, dt, peer, comm, stream);
        ncclResult_t b = ncclGroupEnd();
        return r != 0 ? r : b;
    }
    uint64_t seq = ++l->recv_seq[peer];
    T.nrecv++;
    if (peer > l->me) T.r_hi++; else T.r_lo++;
    if (!T.rl) { T.rl = l; T.rpeer = peer; T.rseq = seq; T.rstream = stream; }
    else if (T.rl == l && T.rpeer == peer) { T.rseq = seq; T.rstream = stream; }
    else T.rmulti = 1;
    /* provisional publication: what I now await from peer and my send to peer in this group so far */
    rstate_pub(&l->ent->ch[peer][l->me], seq, group_send_seq_to(l, peer), 0);
    bump_wake(&l->ent->ch[l->me][peer].futex);    /* peer, if holding, sleeps on the channel me->peer */
    return r_Recv(buf, count, dt, peer, comm, stream);
}

/* ------------------------------------------------------------------------- */
/* Windows                                                                    */
/* ------------------------------------------------------------------------- */
static int guest_waiting(int slot) {
    if (!g_shm || slot < 0 || slot >= NSLOT) return 0;
    struct win *w = &g_shm->win[slot];
    if (LD(&w->guest_waiting) == 0) return 0;
    uint64_t b = LD(&w->beat_ns), now = mono_ns();
    return b + 20000000ull > now;       /* heartbeat younger than 20 ms: a live guest is waiting */
}

static void win_open(int slot, uint64_t t0, uint64_t grant, int cat) {
    struct win *w = &g_shm->win[slot];
    ST(&w->cat, (uint32_t)cat);
    ST(&w->open_mono_ns, t0);
    ST(&w->deadline_mono_ns, t0 + grant);
    uint32_t id = LD(&w->win_id) + 1;
    if (id == 0) id = 1;
    ST(&w->win_id, id);
    ST(&w->open, 1);
    futex_wake_all(&w->open);
}

/* close the window and wait (bounded) for the guest to leave; returns host time spent waiting */
static void win_close(int slot, uint64_t t_ready, int cat) {
    struct win *w = &g_shm->win[slot];
    struct slot_stats *s = &g_shm->st[slot];
    ST(&w->deadline_mono_ns, t_ready);
    ST(&w->open, 0);
    uint64_t tc = mono_ns();
    if (LD(&w->guest_busy)) {
        ADD(&w->n_early_arrivals, 1);
        while (LD(&w->guest_busy) && mono_ns() - tc < g_grace_ns) {
            sched_yield();
            if (mono_ns() - tc > 200000ull) nap_us(20);
        }
        uint32_t b = LD(&w->guest_busy);
        if (b && __atomic_compare_exchange_n(&w->guest_busy, &b, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            ADD(&s->revoked, 1);
            dbg("revoked window slot=%d token=%u after %.1f ms grace", slot, b, (mono_ns() - tc) / 1e6);
        }
    }
    uint64_t te = mono_ns();
    if (te > t_ready) ADD(&w->host_wait_guest_ns, te - t_ready);
    ADD(&w->n_windows, 1);
    ADD(cat == CAT_RECV ? &s->windows_recv : cat == CAT_SR ? &s->windows_sr : &s->windows_coll, 1);
}

/* PP2_EARLY: how long the holder may sleep before it looks again, and whether it should stop holding now.
 * A hold ends early when the window's deadline (estimate - margin) has passed and no guest is inside the
 * window: the real NCCL call is then posted before the peer is ready, as it is without the library, so the
 * transfer starts the moment the peer arrives instead of after the holder has woken up and posted it.
 * Returns 0 = release now, else microseconds to sleep. */
static uint64_t hold_nap_us(int slot, uint64_t dl, uint64_t now) {
    if (!g_early) return 500;
    if (now < dl) { uint64_t us = (dl - now) / 1000 + 1; return us < 500 ? us : 500; }
    return LD(&g_shm->win[slot].guest_busy) ? 100 : 0;      /* a guest still inside: look again soon */
}

/* PP2_SPIN: a holder waits by spinning instead of sleeping on the futex, as the host thread does without the
 * library (CUDA's and NCCL's waits spin), so its core is not idle and slowed down when the hold ends. */
static inline void hold_wait(uint32_t *futex, uint32_t seen, uint64_t us) {
    if (!g_spin) { futex_wait_us(futex, seen, us); return; }
    uint64_t t = mono_ns(), lim = us * 1000ull;
    if (lim > 20000ull) lim = 20000ull;                  /* look at the conditions again every 20 us at most */
    while (LD(futex) == seen && mono_ns() - t < lim) __builtin_ia32_pause();
}

static void note_timeout(int kind, int slot) {
    static const char *nm[NKIND] = {"pure", "combined", "gate"};
    struct slot_stats *s = &g_shm->st[slot];
    ADD(kind == K_PURE ? &s->timeouts_pure : kind == K_COMB ? &s->timeouts_comb : &s->timeouts_gate, 1);
    int t = __atomic_add_fetch(&g_timeouts[kind], 1, __ATOMIC_ACQ_REL);
    dbg("hold timeout kind=%s slot=%d count=%d", nm[kind], slot, t);
    if (t >= 3 && !LD(&g_failopen[kind])) {
        ST(&g_failopen[kind], 1);
        ADD(kind == K_PURE ? &s->failopen_pure : kind == K_COMB ? &s->failopen_comb : &s->failopen_gate, 1);
        dbg("fail-open kind=%s slot=%d: stop holding this kind in this process", nm[kind], slot);
    }
}

static void note_hold(int kind, int slot, uint64_t ns) {
    struct slot_stats *s = &g_shm->st[slot];
    ADD(kind == K_PURE ? &s->holds_pure : kind == K_COMB ? &s->holds_comb : &s->holds_gate, 1);
    ADD(kind == K_PURE ? &s->hold_ns_pure : kind == K_COMB ? &s->hold_ns_comb : &s->hold_ns_gate, ns);
    struct win *w = &g_shm->win[slot];
    ADD(&w->n_bubbles, 1);
    ADD(&w->total_bubble_ns, ns);
}

/* ------------------------------------------------------------------------- */
/* Holding                                                                    */
/* ------------------------------------------------------------------------- */
static inline int p2p_ready(struct lcomm *l, int src, uint64_t seq) {
    return LD(&l->ent->ch[src][l->me].ready_seq) >= seq;
}

/* combined group (send s to peer, receive u from peer): must I release?  The peer awaits my
 * message s from a group that does not send me u (it needs my data before it can send u). */
static int peer_blocks(struct lcomm *l, int peer, uint64_t s, uint64_t u) {
    struct chan *c = &l->ent->ch[l->me][peer];
    uint64_t aw, comp, fin;
    rstate_get(c, &aw, &comp, &fin);
    (void)fin;
    if (aw < s) return 0;                          /* the peer has not posted the receive of s yet */
    /* the peer posted the receive of s: in a group whose send to me is comp */
    __typeof__(&c->rring[0]) e = &c->rring[s % RING];
    uint64_t ecomp = 0;
    int found = 0;
    for (int i = 0; i < 100 && !found; i++) {
        uint64_t v1 = LD(&e->ver);
        if (v1 & 1) continue;
        uint64_t a = LD(&e->awaited);
        ecomp = LD(&e->comp);
        if (LD(&e->ver) != v1) continue;
        if (a != s) return 1;                      /* overwritten: unknown, release (safe) */
        found = 1;
    }
    if (!found) return 1;
    if (g_rule_flag) return ecomp == 0;            /* test knob: the has-companion-flag rule of the design */
    return ecomp != u;
}

/* Hold a P2P group.  Returns 1 if a hold took place (own time = *t_sync). */
static int p2p_hold(struct lcomm *l, int peer, uint64_t rseq, uint64_t sseq, int kind, int cat, uint64_t est, uint64_t *t_sync) {
    int slot = l->slot;
    r_cuCtxSynchronize();
    uint64_t t0 = mono_ns();
    *t_sync = t0;
    struct slot_stats *s = &g_shm->st[slot];
    if (p2p_ready(l, peer, rseq) || (kind == K_COMB && peer_blocks(l, peer, sseq, rseq))) {
        ADD(&s->late_after_sync, 1);
        return 1;
    }
    win_open(slot, t0, est - g_margin_ns, cat);
    struct chan *c = &l->ent->ch[peer][l->me];
    uint64_t dl = t0 + est - g_margin_ns;
    int timeout = 0, rel_peer = 0, early = 0;
    for (;;) {
        uint32_t fw = LD(&c->futex);
        if (p2p_ready(l, peer, rseq)) break;
        if (kind == K_COMB && peer_blocks(l, peer, sseq, rseq)) { rel_peer = 1; break; }
        uint64_t now = mono_ns();
        if (now - t0 >= g_hold_max_ns) { timeout = 1; break; }
        uint64_t us = hold_nap_us(slot, dl, now);
        if (!us) { early = 1; break; }
        hold_wait(&c->futex, fw, us);
    }
    uint64_t t1 = mono_ns();
    win_close(slot, t1, cat);
    note_hold(kind, slot, t1 - t0);
    if (early) ADD(kind == K_PURE ? &s->early_pure : &s->early_comb, 1);
    if (g_spin) ADD(&s->spin_holds, 1);
    if (rel_peer) ADD(&s->comb_release_peer, 1);
    if (timeout) note_timeout(kind, slot);
    return 1;
}

static int coll_all_others_ready(struct lcomm *l, uint64_t seq) {
    for (int r = 0; r < l->n; r++)
        if (r != l->me && LD(&l->ent->cr[r].ready_seq) < seq) return 0;
    return 1;
}

/* ------------------------------------------------------------------------- */
/* r8: sites of collectives in processes without point-to-point traffic       */
/* ------------------------------------------------------------------------- */
/* A collective's site key above counts the collectives since the last P2P group. Pure data parallelism has no P2P
 * group, so that count never resets: every call got a new site, never an estimate, and the gate never held (and the
 * site table filled up). In a process that has not made a P2P group (PP2_DP_PERIOD=1, default) the key is instead the
 * collective's phase in the periodic sequence of calls on its communicator. Each call has a signature (kind, count,
 * type, op, root); the period P is the smallest one with which the last max(2P, DP_VERIFY) signatures repeat. While
 * no period holds, the call gets no site (measured, never gated). A call that breaks the period (an extra collective,
 * e.g. a loss reduction every n steps) unlocks it; it is searched again from the next call on. The phase origin is
 * arbitrary but the same in every step, which is all a site needs. */
#define DPH 4096
#define DP_VERIFY 128
static int g_seen_p2p;

/* r9: the slack gate (PP2_SLACK=1).  In a data-parallel job a rank may lend its card only for as long as it would
 * otherwise wait at the END of the step: holding it at the first gradient collective until the last rank arrives
 * there (the r8 gate) is free only if that last rank also has the most work left, and it lends only the part of the
 * wait that has built up by then.  Each rank therefore keeps, per step, when its own compute stream reached the
 * step's first collective (arr) and its last one (end), and learns from its own steps how the time from arr to end
 * goes with its forward time f (previous step's end to arr): rem_g, measured when it was not held, and rem_h, what it
 * needs when it is held (the launch time of the rest counts too, a held rank has lost its host's lead).  It
 * publishes arr, a lower bound of its end (finlb) and a table of lower bounds of rem_g by f.  A rank at its first
 * collective holds while  now + (largest rem_h seen for forward times up to its own) + safety  is still before the
 * latest lower bound of the others' ends: a rank that has arrived counts with its finlb, one that has not with
 * now + its table's bound for a forward of at least (now - previous end).  The window's deadline follows that bound.
 * The step's first collective is the phase of the period with the longest host time since the previous call. */
/* A sample is one finished step of this rank: hf = host time from the previous step's end to the call of the first
 * collective (known at the call: it tells a rank that is slow on the host, e.g. one that meets a new input shape,
 * from one that is not), f as above, rem_g = arr (or the release) to end, rem_h = what the rank needs once it has been
 * drained at arr (the longer of the GPU's and the host's remaining time), pen = what a drain at arr costs it (its
 * host's lead over its card, as far as the rest of the step is bound by the host). */
struct dpsamp { uint64_t hf, f, rem_g, rem_h, pen; int held;      /* held: 0 clean, 1 held, 2 delayed by a probe */
                uint64_t seq0; int64_t net; int has_net; };       /* net: how long the step could have been held at arr
                                                                      (the others' end - own end, less the cost of a drain
                                                                      for an undisturbed step, plus the hold for a held one) */
struct dpstep_l {                 /* one step as this process sees it */
    uint64_t seq0;                /* seq of its first collective; 0 = unused */
    uint64_t t_call0, t_callL;    /* host: first / last collective called */
    uint64_t arr, end;            /* own compute stream reached the first / last collective */
    uint64_t eprev, f;            /* end of the previous step over all ranks; arr - eprev */
    uint64_t t_open, t_rel;       /* window opened; real call posted after a hold or a probe (0: neither) */
    uint64_t ru, need, bound;     /* at the decision: own remaining (upper), ru + safety, the others' bound at the end of the hold */
    uint64_t probe_ns, hf, pen_up;
    uint64_t min_ahead;           /* least time by which the host called a later collective before the card got there */
    int n_ahead;
    int held, decision;           /* 1 skip (nobody can end later), 2 skip (no room, drain not free), 3 drained, no slack, 4 probe only,
                                     5 held, 6 not ready, 7 dry run, 8 skip (host time not seen before) */
    int judged, logged, samp;     /* samp: index of the step's sample + 1 */
    int64_t slack;                /* latest end of the others - own end */
};
struct trc { uint64_t i, seq; uint32_t ph, pad; uint64_t t_call, t_exit, t_post, t_cmp, t_rdy, t_done; };
struct dpper {
    uint64_t h[DPH]; uint64_t n, base; uint32_t P, locks, misses, lastP;
    struct lcomm *l;
    double *gap; uint32_t gapP;   /* per phase: EMA of the host time from the previous hook exit to this call */
    double *rgap;                 /* r10, per phase: EMA of the card time from the previous collective's ready event to this one's */
    uint64_t rdy_t, rdy_seq, seq_off;   /* r10: last ready event seen (time, seq); seq - call index of this communicator */
    uint64_t last_exit, since_lock;
    int phi0, phi0_ok;
    struct dpstep_l st[DPS];
    struct dpsamp hs[DPHN]; int hn, hpos;
    uint64_t adj;                 /* added to the safety margin after steps that ended with less slack than the margin */
    struct trc *tr; size_t ntr, captr;
    struct dpstep_l *ts; size_t nts, capts;
};
static struct dpper *g_dp[MAX_LCOMMS];
static pthread_mutex_t g_dp_mu = PTHREAD_MUTEX_INITIALIZER;
struct dpinfo { struct dpper *d; int li; uint64_t i; uint32_t ph, P; int first, last, tr; };
static __thread struct { int li, tr; } T_tr = { -1, -1 };

static uint64_t coll_sig(int kind, size_t n, int dt, int op, int root) {
    return mix64((uint64_t)n ^ mix64(((uint64_t)kind << 48) ^ ((uint64_t)(dt & 0xff) << 40) ^ ((uint64_t)(op & 0xff) << 32)
                                     ^ (uint64_t)(uint32_t)root));
}

static int dp_try_lock(struct dpper *d) {
    uint64_t i = d->n - 1, s = d->h[i % DPH], maxp = (DPH - 1) / 3;
    for (uint64_t p = 1; p <= maxp && p <= i; p++) {
        if (d->h[(i - p) % DPH] != s) continue;
        uint64_t L = 2 * p > DP_VERIFY ? 2 * p : DP_VERIFY, k;
        if (i + 1 < L + p) return 0;              /* too little history for this p, and for every longer one */
        for (k = 0; k < L; k++)
            if (d->h[(i - k) % DPH] != d->h[(i - k - p) % DPH]) break;
        if (k == L) { d->P = d->lastP = (uint32_t)p; d->base = i; d->locks++; return 1; }
    }
    return 0;
}

/* ---- shared step records and tables ---- */
static inline uint32_t dp_sidx(uint32_t P, uint64_t seq0) { return (uint32_t)((seq0 / (P ? P : 1)) % DPS); }
static void dps_put(struct coll_rank *cr, uint32_t idx, uint64_t seq0, uint64_t arr, uint64_t finlb, uint64_t called) {
    struct dp_step *x = &cr->dps[idx];
    if (LD(&x->seq0) != seq0) {
        ST(&x->seq0, 0); ST(&x->end, 0); ST(&x->arr, 0); ST(&x->held, 0); ST(&x->called, called); ST(&x->finlb, finlb); ST(&x->arr, arr); ST(&x->seq0, seq0);
    } else {
        if (called && !LD(&x->called)) ST(&x->called, called);
        if (arr) { ST(&x->finlb, finlb); ST(&x->arr, arr); }
    }
}
static void dps_set_end(struct coll_rank *cr, uint32_t idx, uint64_t seq0, uint64_t end) {
    struct dp_step *x = &cr->dps[idx];
    if (LD(&x->seq0) != seq0) { ST(&x->seq0, 0); ST(&x->arr, 0); ST(&x->finlb, 0); ST(&x->called, 0); ST(&x->held, 0); ST(&x->end, end); ST(&x->seq0, seq0); }
    else ST(&x->end, end);
}
static int dps_get(struct coll_rank *cr, uint32_t idx, uint64_t seq0, struct dp_step *out) {
    struct dp_step *x = &cr->dps[idx];
    if (LD(&x->seq0) != seq0) return 0;
    out->arr = LD(&x->arr); out->finlb = LD(&x->finlb); out->end = LD(&x->end); out->called = LD(&x->called); out->held = LD(&x->held);
    if (LD(&x->seq0) != seq0) return 0;
    out->seq0 = seq0;
    return 1;
}
static inline int dp_similar(uint64_t a, uint64_t b) {        /* host times of the same kind of step */
    uint64_t d = a > b ? a - b : b - a, tol = b / 8;
    return d <= (tol > 1000000ull ? tol : 1000000ull);
}
static void tab_publish(struct coll_rank *cr, struct dpper *d) {
    uint64_t v = LD(&cr->tab_ver);
    int n = 0;
    ST(&cr->tab_ver, v + 1);
    for (int i = 0; i < d->hn; i++) {
        struct dpsamp *x = &d->hs[i];
        if (!x->rem_g || !x->f || !x->hf) continue;
        ST(&cr->tab_hf[n], x->hf); ST(&cr->tab_f[n], x->f); ST(&cr->tab_lb[n], x->rem_g);
        n++;
    }
    ST(&cr->tab_n, (uint32_t)n);
    ST(&cr->tab_ver, v + 2);
}
/* Lower bound of the END of a rank that has not arrived at the first collective by `now`, from its recent steps.
 *  - It has called the collective (after a host time hf): among its steps with such a host time and a forward of at
 *    least F = now - eprev, the least remaining time, scaled down to F (a step with a forward a fifth longer may have
 *    had a fifth more work): end >= now + that.  If it was never that slow in such steps: what the slowest needed.
 *  - It has not called yet: its host time will be at least H = now - eprev, so this is one of its steps that are slow
 *    on the host; of those, the least whole duration, scaled down to H but by no more than PP2_SLACK_FLOOR_PCT (such
 *    steps are another kind of step, not a longer version of the fast ones): end >= eprev + that.
 * Returns 0 if nothing is known.  *cap: the longest remaining time in the table (no bound can ask for more). */
static uint64_t tab_end_lb(struct coll_rank *cr, uint64_t eprev, uint64_t now, uint64_t called, uint64_t *cap) {
    uint64_t F = now > eprev ? now - eprev : 0;
    for (int t = 0; t < 64; t++) {
        uint64_t v1 = LD(&cr->tab_ver);
        if (v1 & 1) continue;
        uint32_t n = LD(&cr->tab_n);
        if (n > DPHN) n = DPHN;
        uint64_t res = ~0ull, c = 0, fbest = 0, rbest = 0, hbest = 0, dbest = 0;
        uint64_t hfp = called > eprev ? called - eprev : 0;
        for (uint32_t i = 0; i < n; i++) {
            uint64_t hi = LD(&cr->tab_hf[i]), fi = LD(&cr->tab_f[i]), ri = LD(&cr->tab_lb[i]);
            if (!fi || !hi) continue;
            if (ri > c) c = ri;
            if (called) {
                if (!dp_similar(hi, hfp)) continue;
                if (fi >= fbest) { fbest = fi; rbest = ri; }
                if (fi >= F) {
                    uint64_t x = now + (uint64_t)((double)ri * (double)F / (double)fi);
                    if (x < res) res = x;
                }
            } else {
                if (hi >= hbest) { hbest = hi; dbest = fi + ri; }
                if (hi >= F) {
                    double k = (double)F / (double)hi;
                    uint64_t x = eprev + (uint64_t)((double)(fi + ri) * (k > g_sl_floor ? k : g_sl_floor));
                    if (x < res) res = x;
                }
            }
        }
        if (res == ~0ull) res = called ? (fbest ? now + rbest : 0) : (hbest ? eprev + dbest : 0);
        if (res && res < now) res = now;
        if (LD(&cr->tab_ver) == v1) { if (cap) *cap = c; return res; }
    }
    if (cap) *cap = 0;
    return 0;
}

/* ---- a rank's own samples (g_dp_mu held) ---- */
struct dpcls { int n, n_net; uint64_t f_up, least, ru_max, pen_up; int64_t net_lo, net_hi; };
/* this rank's host time to the first collective when its host is not behind: the 10th percentile of the kept steps.
 * (Not the median: in a variable-length run on an H100 machine more than half of a rank's early steps were
 * host-slow, a length met for the first time, and against the median 455 of 892 such rank-steps passed as normal;
 * against the 10th percentile 13 of 892, and none of the 1411 + 1172 normal ones of two workloads is taken for slow.) */
static uint64_t dp_hf_ref(struct dpper *d) {
    uint64_t v[DPHN]; int n = 0;
    for (int i = 0; i < d->hn; i++) if (d->hs[i].hf) v[n++] = d->hs[i].hf;
    for (int i = 1; i < n; i++) { uint64_t k = v[i]; int j = i - 1; while (j >= 0 && v[j] > k) { v[j + 1] = v[j]; j--; } v[j + 1] = k; }
    return n ? v[(n - 1) / 10] : 0;
}
/* the steps whose host time to the first collective was like hf.  net_lo: how long such a step may be held without a
 * proof, because steps like it have ended that much before the others time after time: the least net slack of the
 * latest DP_NET_N of them, and 0 unless there are DP_NET_MIN of them, the least is DP_NET_STABLE of their median and
 * the most at most DP_NET_SPREAD times the least (a rank that happened to be ahead for a dozen steps, by amounts all
 * over the place, is not a rank that is always ahead: on an H100 machine, with variable lengths, a rule of
 * 16 steps and no limit on the spread held a rank 55 ms too long about once in 600 steps) */
#define DP_NET_N 40
#define DP_NET_MIN 32
#define DP_NET_STABLE 0.6
#define DP_NET_SPREAD 1.5
static void dp_class(struct dpper *d, uint64_t hf, struct dpcls *c) {
    int64_t nets[DP_NET_N];
    memset(c, 0, sizeof *c);
    c->least = ~0ull;
    for (int k = 1; k <= d->hn; k++) {                         /* newest first */
        struct dpsamp *x = &d->hs[(d->hpos - k + 2 * DPHN) % DPHN];
        if (!dp_similar(x->hf, hf)) continue;
        c->n++;
        if (x->f > c->f_up) c->f_up = x->f;
        if (x->rem_h < c->least) c->least = x->rem_h;
        if (x->rem_h > c->ru_max) c->ru_max = x->rem_h;
        if (x->pen > c->pen_up) c->pen_up = x->pen;
        if (x->has_net && c->n_net < DP_NET_N) nets[c->n_net++] = x->net;
    }
    if (!c->n) c->least = 0;
    if (c->n_net >= 16) {
        for (int i = 1; i < c->n_net; i++) {                   /* sort ascending */
            int64_t v = nets[i]; int j = i - 1;
            while (j >= 0 && nets[j] > v) { nets[j + 1] = nets[j]; j--; }
            nets[j + 1] = v;
        }
        int64_t lo = nets[0], med = nets[c->n_net / 2];
        c->net_hi = nets[c->n_net - 1];
        if (c->n_net >= DP_NET_MIN && lo > 0 && (double)lo >= DP_NET_STABLE * (double)med && (double)c->net_hi <= DP_NET_SPREAD * (double)lo)
            c->net_lo = lo;
    }
}
/* what I need once drained, for a forward of f in a step with host time hf.  From such steps: those with a forward
 * up to a fifth shorter than f, scaled up to f; the next slower one, as it was (a longer forward does not go with less
 * work); if there is neither, the nearest faster one scaled up to f, else the nearest slower one. */
static uint64_t dp_rem_up(struct dpper *d, uint64_t hf, uint64_t f) {
    uint64_t m = 0, fbelow = 0, rbelow = 0, fabove = ~0ull, rabove = 0;
    for (int i = 0; i < d->hn; i++) {
        struct dpsamp *x = &d->hs[i];
        if (!dp_similar(x->hf, hf) || !x->f) continue;
        if (x->f > f) {
            if (x->f < fabove || (x->f == fabove && x->rem_h > rabove)) { fabove = x->f; rabove = x->rem_h; }
            continue;
        }
        if (x->f > fbelow || (x->f == fbelow && x->rem_h > rbelow)) { fbelow = x->f; rbelow = x->rem_h; }
        if ((double)x->f >= g_sl_win * (double)f) {
            uint64_t v = (uint64_t)((double)x->rem_h * (double)f / (double)x->f);
            if (v > m) m = v;
        }
    }
    int near_above = fabove != ~0ull && (double)f >= g_sl_win * (double)fabove;
    if (near_above && rabove > m) m = rabove;
    if (m) return m;
    if (fbelow) return (uint64_t)((double)rbelow * (double)f / (double)fbelow);
    return fabove != ~0ull ? rabove : 0;
}
/* lower bound of arr -> end for a forward of f in a step with host time hf (0: nothing known) */
static uint64_t dp_lb_g(struct dpper *d, uint64_t hf, uint64_t f) {
    uint64_t m = ~0ull, fbest = 0, rbest = 0;
    for (int pass = 0; pass < 2 && m == ~0ull && !fbest; pass++)
        for (int i = 0; i < d->hn; i++) {
            struct dpsamp *x = &d->hs[i];
            if (!x->rem_g || !x->f || (pass == 0 && !dp_similar(x->hf, hf))) continue;
            if (x->f >= fbest) { fbest = x->f; rbest = x->rem_g; }
            if (x->f >= f) {
                uint64_t v = (uint64_t)((double)x->rem_g * (double)f / (double)x->f);
                if (v < m) m = v;
            }
        }
    return m == ~0ull ? rbest : m;
}

/* when every rank's compute stream had reached the last collective of the step before seq0 (0: not known yet).
 * *others: the latest of the other ranks; of those that were not held in that step if there is one (a rank that was
 * held too is no measure of when the step would have ended) */
static uint64_t dp_eprev(struct lcomm *l, uint32_t P, uint64_t seq0, uint64_t *others) {
    if (seq0 <= P) return 0;
    uint64_t ps = seq0 - P, mx = 0, om = 0, om_free = 0;
    uint32_t idx = dp_sidx(P, ps);
    for (int r = 0; r < l->n; r++) {
        struct dp_step x;
        if (!dps_get(&l->ent->cr[r], idx, ps, &x) || !x.end) return 0;
        if (x.end > mx) mx = x.end;
        if (r != l->me) {
            if (x.end > om) om = x.end;
            if (!x.held && x.end > om_free) om_free = x.end;
        }
    }
    if (others) *others = om_free ? om_free : om;
    return mx;
}

static void dp_log_step(struct dpper *d, struct dpstep_l *p) {
    if (p->logged || !g_trace_prefix) return;
    p->logged = 1;
    if (d->nts == d->capts) {
        size_t nc = d->capts ? d->capts * 2 : 1024;
        if (nc > 2000000) return;
        struct dpstep_l *q = realloc(d->ts, nc * sizeof *q);
        if (!q) return;
        d->ts = q; d->capts = nc;
    }
    d->ts[d->nts++] = *p;
}

/* slack of the step before seq0: how long before the last of the others did I reach the last collective */
static void dp_judge_prev(struct lcomm *l, struct dpper *d, uint64_t seq0) {
    if (seq0 <= d->P) return;
    uint64_t ps = seq0 - d->P;
    struct dpstep_l *p = &d->st[dp_sidx(d->P, ps)];
    if (p->seq0 != ps || p->judged || !p->end) return;
    uint64_t om = 0;
    if (!dp_eprev(l, d->P, seq0, &om) || !om) return;
    p->slack = (int64_t)om - (int64_t)p->end;
    p->judged = 1;
    if (p->samp > 0 && p->samp <= DPHN && d->hs[p->samp - 1].seq0 == ps) {
        struct dpsamp *x = &d->hs[p->samp - 1];
        if (p->t_rel) x->net = p->slack + (int64_t)(p->t_rel > p->arr ? p->t_rel - p->arr : 0);
        else x->net = p->slack - (int64_t)x->pen;
        x->has_net = 1;
    }
    int slot = l->slot;
    if (g_shm && slot >= 0 && slot < NSLOT) {
        struct slot_stats *S = &g_shm->st[slot];
        ADD(&S->sl_judged, 1);
        if (p->held) {
            if (p->slack < 0) { ADD(&S->sl_over_n, 1); ADD(&S->sl_over_ns, (uint64_t)(-p->slack)); }
            else ADD(&S->sl_left_ns, (uint64_t)p->slack);
        }
        /* the margin grows when a held step ended less than the margin before the others, and shrinks again with
         * every step that did not */
        int64_t err = (int64_t)g_sl_safety_ns - p->slack;
        if (p->held && err > 0 && !g_sl_force_ns) d->adj += (uint64_t)err / 4;
        else d->adj -= d->adj / 16;
        if (d->adj > 20000000ull) d->adj = 20000000ull;
        ST(&S->sl_adj_ns, d->adj);
    }
    dp_log_step(d, p);
}

/* poller: own compute stream reached the first collective of step seq0 */
static void dp_on_arrive(int li, uint64_t seq0, uint64_t t) {
    if (li < 0 || li >= MAX_LCOMMS) return;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (!d || !d->P || !d->l || !d->l->ent) { pthread_mutex_unlock(&g_dp_mu); return; }
    struct lcomm *l = d->l;
    uint32_t idx = dp_sidx(d->P, seq0);
    struct dpstep_l *s = &d->st[idx];
    if (s->seq0 != seq0) { pthread_mutex_unlock(&g_dp_mu); return; }
    if (!s->arr || t < s->arr) s->arr = t;
    if (!s->eprev) s->eprev = dp_eprev(l, d->P, seq0, NULL);
    if (s->eprev && s->arr > s->eprev) s->f = s->arr - s->eprev;
    if (!s->hf && s->eprev && s->t_call0 > s->eprev) s->hf = s->t_call0 - s->eprev;
    uint64_t arr = s->arr, lbg = s->f ? dp_lb_g(d, s->hf, s->f) : 0;
    dp_judge_prev(l, d, seq0);
    struct coll_rank *cr = &l->ent->cr[l->me];
    int n = l->n;
    struct comm_ent *e = l->ent;
    pthread_mutex_unlock(&g_dp_mu);
    dps_put(cr, idx, seq0, arr, arr + lbg, 0);
    for (int r = 0; r < n && r < MAXR; r++) bump_wake(&e->cr[r].futex);
}

/* poller: own compute stream reached the last collective of step seq0 */
static void dp_on_end(int li, uint64_t seq0, uint64_t t) {
    if (li < 0 || li >= MAX_LCOMMS) return;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (!d || !d->P || !d->l || !d->l->ent) { pthread_mutex_unlock(&g_dp_mu); return; }
    struct lcomm *l = d->l;
    uint32_t idx = dp_sidx(d->P, seq0);
    struct dpstep_l *s = &d->st[idx];
    struct coll_rank *cr = &l->ent->cr[l->me];
    if (s->seq0 == seq0 && !s->end) {
        s->end = t;
        if (!s->hf && s->eprev && s->t_call0 > s->eprev) s->hf = s->t_call0 - s->eprev;
        if (s->arr && s->f && s->hf && t > s->arr) {
            struct dpsamp x;
            uint64_t lead = s->arr > s->t_call0 ? s->arr - s->t_call0 : 0;
            x.hf = s->hf; x.f = s->f;
            x.held = s->held ? 1 : (s->probe_ns > 300000ull ? 2 : 0);
            if (!s->t_rel) {                                   /* nothing stopped me at the first collective */
                /* a drain at arr would have stopped my host for `lead`; the card would then have had to wait for it
                 * wherever the host was less than that ahead */
                uint64_t ah = s->n_ahead ? s->min_ahead : 0;
                x.rem_g = t - s->arr;
                x.pen = lead > ah ? lead - ah : 0;
                x.rem_h = x.rem_g + x.pen;
            } else {                                           /* drained at arr, went on at t_rel */
                uint64_t go = s->t_rel > s->arr ? s->t_rel : s->arr;
                x.rem_g = x.rem_h = t > go ? t - go : 0;
                x.pen = s->pen_up;                             /* what was assumed when it was drained */
            }
            x.seq0 = seq0; x.net = 0; x.has_net = 0;
            d->hs[d->hpos] = x;
            s->samp = d->hpos + 1;
            d->hpos = (d->hpos + 1) % DPHN;
            if (d->hn < DPHN) d->hn++;
            tab_publish(cr, d);
            if (g_shm && l->slot >= 0 && l->slot < NSLOT) ADD(SLOTSTAT(l->slot, sl_samples), 1);
        }
    }
    pthread_mutex_unlock(&g_dp_mu);
    dps_set_end(cr, idx, seq0, t);
}

static void dp_on_ahead(int li, uint64_t seq0, uint64_t t_call_off_us, uint64_t t) {
    if (li < 0 || li >= MAX_LCOMMS) return;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (d && d->P) {
        struct dpstep_l *s = &d->st[dp_sidx(d->P, seq0)];
        if (s->seq0 == seq0) {
            uint64_t tc = s->t_call0 + t_call_off_us * 1000ull, ah = t > tc ? t - tc : 0;
            if (!s->n_ahead || ah < s->min_ahead) s->min_ahead = ah;
            s->n_ahead++;
        }
    }
    pthread_mutex_unlock(&g_dp_mu);
}

/* r10, poller: the ready event of collective seq has completed on the card (the event is recorded on the collective's
 * stream before the call, so it completes when the card has reached the call and the previous collective is done).
 * The gap to the previous collective's ready event is card time: compute between the two collectives, the previous
 * collective itself and its wait for the other ranks. */
static void dp_on_ready(int li, uint64_t seq, uint64_t t) {
    if (li < 0 || li >= MAX_LCOMMS) return;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (d && d->P && d->rgap && d->gapP == d->P && seq >= d->seq_off) {
        uint64_t i = seq - d->seq_off;
        if (i >= d->base && d->rdy_t && seq == d->rdy_seq + 1 && t > d->rdy_t) {
            double g = (double)(t - d->rdy_t), *e = &d->rgap[(i - d->base) % d->P];
            *e = *e == 0 ? g : 0.75 * *e + 0.25 * g;
        }
    }
    if (d) { d->rdy_t = t; d->rdy_seq = seq; }
    pthread_mutex_unlock(&g_dp_mu);
}

static void tr_set(int li, int tr, int what, uint64_t t) {
    if (li < 0 || li >= MAX_LCOMMS || tr < 0) return;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (d && (size_t)tr < d->ntr) {
        if (what == 0) d->tr[tr].t_cmp = t; else if (what == 1) d->tr[tr].t_rdy = t; else d->tr[tr].t_done = t;
    }
    pthread_mutex_unlock(&g_dp_mu);
}

/* site key of a collective in a process without P2P, and (r9) where the call stands in its step */
static uint64_t dp_site_key(struct lcomm *l, uint64_t sig, uint64_t seq, uint64_t t_call, struct dpinfo *di) {
    int li = (int)(l - g_lc);
    if (li < 0 || li >= MAX_LCOMMS) return 0;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (!d) d = g_dp[li] = calloc(1, sizeof *d);
    uint64_t key = 0;
    if (d) {
        d->l = l;
        di->li = li;
        uint64_t i = d->n++;
        d->seq_off = seq - i;
        d->h[i % DPH] = sig;
        if (d->P && !(i >= d->P && d->h[(i - d->P) % DPH] == sig)) {
            d->P = 0; d->misses++; d->phi0_ok = 0; d->gapP = 0;
            if (g_shm && l->slot >= 0 && l->slot < NSLOT) ADD(SLOTSTAT(l->slot, dp_breaks), 1);
            dbg("dp period of comm %d broken at call %llu (misses %u)", li, (unsigned long long)i, d->misses);
        }
        if (!d->P && dp_try_lock(d)) {
            if (g_shm && l->slot >= 0 && l->slot < NSLOT) ADD(SLOTSTAT(l->slot, dp_locks), 1);
            dbg("dp period of comm %d: %u calls, locked at call %llu (lock %u)", li, d->P, (unsigned long long)i, d->locks);
        }
        if (d->P) {
            uint64_t ph = (i - d->base) % d->P;
            key = 0xC000000000000000ull ^ mix64(l->key ^ (ph << 20) ^ mix64(sig ^ 0x5dull));
            if (!key) key = 1;
            di->i = i; di->ph = (uint32_t)ph; di->P = d->P;
            if (g_slack || g_trace_prefix) {
                if (d->gapP != d->P) {
                    free(d->gap); free(d->rgap);
                    d->gap = calloc(d->P, sizeof(double));
                    d->rgap = calloc(d->P, sizeof(double));
                    d->gapP = d->gap ? d->P : 0;
                    d->phi0_ok = 0; d->since_lock = 0;
                    for (int k = 0; k < DPS; k++) { if (d->st[k].seq0) dp_log_step(d, &d->st[k]); memset(&d->st[k], 0, sizeof d->st[k]); }
                }
                if (d->gapP == d->P) {
                    if (d->last_exit && t_call > d->last_exit) {
                        double g = (double)(t_call - d->last_exit), *e = &d->gap[ph];
                        *e = *e == 0 ? g : 0.75 * *e + 0.25 * g;
                    }
                    d->since_lock++;
                    if (ph == d->P - 1 && d->since_lock >= 3ull * d->P) {
                        /* Which collective is the first of a step.  r9 took the phase with the largest host gap before
                         * it, if that gap was at least twice the next largest.  With a large batch the host stops once
                         * in the middle of the backward pass for nearly as long (it has issued as far ahead of its card
                         * as it can), and no phase passed: the library then never lent (4x H100 and 4x H200, 16 x 1024
                         * tokens per card).  The card-side gap alone fails the other way: with data
                         * imbalance the wait for the last rank at the first collective is as long as the step boundary.
                         * r10: a step boundary is long on both clocks (optimizer and forward pass, issued and computed),
                         * a host stop is short on the card, a wait for the other ranks is short on the host.  So the
                         * score of a phase is the smaller of its two gaps; the r9 rule stays as the second choice, only
                         * for a phase whose card-side gap is not small. */
                        double m1 = 0, m2 = 0, s1 = 0, s2 = 0, rmax = 0; int best = 0, sbest = 0, pick = -1;
                        for (uint32_t k = 0; k < d->P; k++) {
                            double g = d->gap[k], r = d->rgap ? d->rgap[k] : 0, sc = g < r ? g : r;
                            if (g > m1) { m2 = m1; m1 = g; best = (int)k; } else if (g > m2) m2 = g;
                            if (sc > s1) { s2 = s1; s1 = sc; sbest = (int)k; } else if (sc > s2) s2 = sc;
                            if (r > rmax) rmax = r;
                        }
                        if (s1 > 0 && s1 >= 2 * s2) pick = sbest;
                        else if (m1 >= 2 * m2 && (rmax == 0 || d->rgap[best] >= 0.5 * rmax)) pick = best;
                        if (pick >= 0 && (!d->phi0_ok || d->phi0 != pick)) {
                            dbg("dp step of comm %d: first collective is phase %d of %u (%s; host gap %.2f ms, next largest %.2f ms; "
                                "card gap %.2f ms, largest %.2f ms; smaller of the two %.2f ms, next largest %.2f ms)",
                                li, pick, d->P, pick == sbest && s1 >= 2 * s2 ? "host and card" : "host only", d->gap[pick] / 1e6,
                                (pick == best ? m2 : m1) / 1e6, (d->rgap ? d->rgap[pick] : 0) / 1e6, rmax / 1e6, s1 / 1e6, s2 / 1e6);
                            d->phi0 = pick; d->phi0_ok = 1;
                            for (int k = 0; k < DPS; k++) { if (d->st[k].seq0) dp_log_step(d, &d->st[k]); memset(&d->st[k], 0, sizeof d->st[k]); }
                        } else if (pick < 0 && !d->phi0_ok && g_dbg && (d->since_lock / d->P) % 50 == 3) {
                            dbg("dp step of comm %d: no first collective yet (host gap: phase %d %.2f ms, next %.2f ms; "
                                "smaller of host and card gap: phase %d %.2f ms, next %.2f ms)",
                                li, best, m1 / 1e6, m2 / 1e6, sbest, s1 / 1e6, s2 / 1e6);
                        }
                    }
                    if (d->phi0_ok && d->P > 1) {
                        di->d = d;
                        di->first = (int)ph == d->phi0;
                        di->last = ph == (uint64_t)((d->phi0 + d->P - 1) % d->P);
                    }
                }
            }
            if (g_trace_prefix && g_trace_coll) {
                if (d->ntr == d->captr) {
                    size_t nc = d->captr ? d->captr * 2 : 8192;
                    struct trc *q = nc <= 4000000 ? realloc(d->tr, nc * sizeof *q) : NULL;
                    if (q) { d->tr = q; d->captr = nc; }
                }
                if (d->ntr < d->captr) {
                    struct trc *x = &d->tr[d->ntr];
                    memset(x, 0, sizeof *x);
                    x->i = i; x->seq = seq; x->ph = (uint32_t)ph; x->t_call = t_call;
                    di->tr = (int)d->ntr++;
                }
            }
        }
    }
    pthread_mutex_unlock(&g_dp_mu);
    return key;
}

struct dpb { uint64_t B, arrmax, capmax; int notarr, uncalled; };
/* the others' end, as far as it is known at `now`: B = the latest lower bound */
static void dp_bound(struct lcomm *l, uint32_t idx, uint64_t seq0, uint64_t eprev, uint64_t now, struct dpb *b) {
    memset(b, 0, sizeof *b);
    for (int r = 0; r < l->n; r++) {
        if (r == l->me) continue;
        struct coll_rank *cr = &l->ent->cr[r];
        struct dp_step x;
        int have = dps_get(cr, idx, seq0, &x);
        if (have && x.arr) {
            if (x.finlb > b->arrmax) b->arrmax = x.finlb;
            if (x.finlb > b->B) b->B = x.finlb;
        } else {
            uint64_t cap = 0, lb = tab_end_lb(cr, eprev, now, have ? x.called : 0, &cap);
            b->notarr++;
            if (!have || !x.called) b->uncalled++;
            if (cap > b->capmax) b->capmax = cap;
            if (lb > b->B) b->B = lb;
        }
    }
}

static void win_open(int slot, uint64_t t0, uint64_t grant, int cat);
static void win_close(int slot, uint64_t t_ready, int cat);
static inline void hold_wait(uint32_t *futex, uint32_t seen, uint64_t us);
static void note_hold(int kind, int slot, uint64_t ns);
static void note_timeout(int kind, int slot);
static int guest_waiting(int slot);

/* the gate at the first collective of a step (main thread) */
static void dp_slack_gate(struct lcomm *l, struct dpper *d, uint64_t seq0, int slot, uint32_t P) {
    struct slot_stats *S = &g_shm->st[slot];
    uint32_t idx = dp_sidx(P, seq0);
    struct dpstep_l *s = &d->st[idx];
    uint64_t t_c = mono_ns();
    struct dpcls c;
    memset(&c, 0, sizeof c);
    pthread_mutex_lock(&g_dp_mu);
    int warm = d->hn >= g_sl_warm;
    uint64_t eprev = dp_eprev(l, P, seq0, NULL);
    uint64_t safety = g_sl_safety_ns + d->adj;
    uint64_t hf = (eprev && t_c > eprev) ? t_c - eprev : 0;
    if (warm && hf) dp_class(d, hf, &c);
    uint64_t hf_ref = warm ? dp_hf_ref(d) : 0;
    if (s->seq0 == seq0) { s->eprev = eprev; s->hf = hf; s->pen_up = c.pen_up; }
    pthread_mutex_unlock(&g_dp_mu);
#define DP_DECIDE(code) do { pthread_mutex_lock(&g_dp_mu); if (s->seq0 == seq0) s->decision = (code); pthread_mutex_unlock(&g_dp_mu); } while (0)
    if (!warm || !hf || !guest_waiting(slot)) { DP_DECIDE(6); return; }
    struct dpb b;
    if (g_sl_wait) {
        /* PP2_SLACK_WAIT=1: the plain rule.  A rank holds from its arrival at the first collective until the last of
         * the others has arrived there, unless it has no slack to lend: its own host is behind in this step (the host
         * took half again as long to get here as in its quick steps), or steps like this one have never ended before the others,
         * or it is itself the last to arrive.  The window is granted in leases (PP2_SLACK_GRACE_US) renewed while a
         * rank is missing. */
        int host_slow = hf_ref && hf > hf_ref + hf_ref / 2;
        dp_bound(l, idx, seq0, eprev, t_c, &b);
        if (host_slow) { ADD(&S->sl_skip_class, 1); DP_DECIDE(2); return; }
        if (!b.notarr || (c.n_net >= 16 && c.net_hi <= (int64_t)g_sl_safety_ns)) { ADD(&S->sl_skip_last, 1); DP_DECIDE(1); return; }
        r_cuCtxSynchronize();
        uint64_t a = mono_ns();
        pthread_mutex_lock(&g_dp_mu);
        if (s->seq0 != seq0) { pthread_mutex_unlock(&g_dp_mu); return; }
        if (!s->arr || s->arr > a) s->arr = a;
        a = s->arr;
        s->f = a > eprev ? a - eprev : 1;
        uint64_t lbg = dp_lb_g(d, hf, s->f);
        pthread_mutex_unlock(&g_dp_mu);
        struct coll_rank *me = &l->ent->cr[l->me];
        dps_put(me, idx, seq0, a, a + lbg, 0);
        for (int r = 0; r < l->n && r < MAXR; r++) bump_wake(&l->ent->cr[r].futex);
        int open = 0, timeout = 0;
        uint64_t t_open = 0, dl = 0, now = a;
        for (;;) {
            uint32_t fw = LD(&me->futex);
            now = mono_ns();
            dp_bound(l, idx, seq0, eprev, now, &b);
            if (!b.notarr) break;
            if (!open) { win_open(slot, now, g_sl_grace_ns, CAT_COLL); open = 1; t_open = now; dl = now + g_sl_grace_ns; ST(&me->dps[idx].held, 1); }
            else if (now - t_open >= g_hold_max_ns) { timeout = 1; break; }
            else if (dl < now + g_sl_grace_ns / 2) { dl = now + g_sl_grace_ns; ST(&g_shm->win[slot].deadline_mono_ns, dl); }
            hold_wait(&me->futex, fw, 100);
        }
        uint64_t t1 = mono_ns();
        if (open) {
            win_close(slot, t1, CAT_COLL);
            uint64_t t2 = mono_ns();
            note_hold(K_GATE, slot, t2 - a);
            ADD(&S->sl_holds, 1); ADD(&S->sl_hold_ns, t2 - a);
            if (g_spin) ADD(&S->spin_holds, 1);
            if (timeout) note_timeout(K_GATE, slot);
            t1 = t2;
        } else ADD(&S->sl_nohold, 1);
        pthread_mutex_lock(&g_dp_mu);
        if (s->seq0 == seq0) { s->held = open; s->t_open = t_open; s->t_rel = t1; s->bound = b.B; s->decision = open ? 5 : 3; }
        pthread_mutex_unlock(&g_dp_mu);
        return;
    }
    if (c.n < 3) { ADD(&S->sl_skip_class, 1); DP_DECIDE(8); return; }          /* a kind of step I do not know yet */
    dp_bound(l, idx, seq0, eprev, t_c, &b);
    /* 0. steps like this one have ended that much before the others, time after time: hold that long (less the margin) */
    uint64_t hist = c.net_lo > (int64_t)safety ? (uint64_t)c.net_lo - safety : 0;
    int by_hist = hist >= g_min_ns, forced = 0;
    if (g_sl_force_ns && !(c.n_net >= 16 && c.net_hi <= (int64_t)g_sl_safety_ns)) { by_hist = forced = 1; hist = g_sl_force_ns; }
    /* 1. the rank on the critical path stops here, without a drain: steps like this one have never ended before the
     *    others, or everybody else has arrived and none of them will end late enough after me */
    if (!by_hist && ((c.n_net >= 16 && c.net_hi <= (int64_t)g_sl_safety_ns)
                     || (!b.notarr && (b.arrmax <= t_c || c.least + safety + g_sl_commit_ns > b.arrmax - t_c)))) {
        ADD(&S->sl_skip_last, 1); DP_DECIDE(1); return;
    }
    /* 2. a drain makes me lose my host's lead.  It is worth it if I have slack even so, by what is known now, or if
     *    it costs nothing (my card is already here, or steps like this one lose next to nothing) and a rank is still
     *    missing (it may turn out to be slow).  A rank that has not even called its first collective a moment after
     *    me is slow on its host: I wait that moment (PP2_SLACK_CALLWAIT_US) for the others' calls. */
    int sure = 0, here = 0;
    for (;;) {
        uint64_t now = mono_ns();
        dp_bound(l, idx, seq0, eprev, now, &b);
        sure = eprev + c.f_up + c.ru_max + safety + g_sl_commit_ns <= b.B && now + c.ru_max + safety + g_sl_commit_ns <= b.B;
        pthread_mutex_lock(&g_dp_mu); here = s->seq0 == seq0 && s->arr != 0; pthread_mutex_unlock(&g_dp_mu);
        if (by_hist || sure || !b.uncalled || now - t_c >= g_sl_callwait_ns) break;
        for (int k = 0; k < 200; k++) __builtin_ia32_pause();
    }
    if (!by_hist && !sure && !(b.notarr && (here || c.pen_up <= g_sl_pen_ns))) { ADD(&S->sl_skip_class, 1); DP_DECIDE(2); return; }
    r_cuCtxSynchronize();
    uint64_t a = mono_ns();
    pthread_mutex_lock(&g_dp_mu);
    if (s->seq0 != seq0) { pthread_mutex_unlock(&g_dp_mu); return; }
    if (!s->arr || s->arr > a) s->arr = a;
    a = s->arr;
    uint64_t f = a > eprev ? a - eprev : 1;
    s->f = f;
    uint64_t ru = dp_rem_up(d, hf, f), lbg = dp_lb_g(d, hf, f);
    uint64_t need = ru + safety;
    s->ru = ru; s->need = need;
    pthread_mutex_unlock(&g_dp_mu);
    struct coll_rank *me = &l->ent->cr[l->me];
    dps_put(me, idx, seq0, a, a + lbg, 0);
    for (int r = 0; r < l->n && r < MAXR; r++) bump_wake(&l->ent->cr[r].futex);

    int committed = 0, open = 0, timeout = 0, dry = 0;
    uint64_t t_open = 0, dl = 0, B = 0, now = a;
    for (;;) {
        uint32_t fw = LD(&me->futex);
        now = mono_ns();
        dp_bound(l, idx, seq0, eprev, now, &b);
        B = b.B;
        uint64_t R = B > need ? B - need : 0;                 /* the latest moment at which I may go on */
        if (by_hist && a + hist > R) R = a + hist;
        /* never past the moment the last of the others arrives (PP2_SLACK_TIE=1, default): from then on its first
         * all-reduce waits for mine, and the rank that is ahead is the one whose backward grows.  H100, card 3 at
         * 1200 MHz: not held, the fast cards (6 ms ahead) need 29.7-29.9 ms from the first bucket to the last against
         * 25.4-25.6 ms among four equal cards, with one of their own all-reduce kernels on the card for 99.7 % of that
         * time instead of 34-42 %; released
         * 2.1 / 3.6 / 5.1 ms after the slow card's arrival, it is the slow card's backward that grows, from 29.6-30.0
         * to 31.0 / 32.1 / 32.8 ms, and the step ends that much later.  Whatever on its host waits
         * for the device waits for me too. */
        if (g_sl_tie && !b.notarr && R > now) R = now;
        if (forced) R = a + hist;
        if (!committed) {
            if (R >= now + g_sl_commit_ns) {
                if (g_sl_nohold) { dry = 1; break; }
                if (!open) { win_open(slot, now, R - now, CAT_COLL); open = 1; t_open = now; }
                else ST(&g_shm->win[slot].deadline_mono_ns, R);
                committed = 1; dl = R;
                ST(&me->dps[idx].held, 1);
            } else if (b.notarr && need + g_sl_commit_ns <= b.capmax && now - a < g_sl_grace_ns && !g_sl_nohold) {
                /* a rank is missing: it may still turn out to be slow.  The card is empty meanwhile: lend that too */
                if (!open && a + g_sl_grace_ns > now + g_sl_commit_ns) {
                    win_open(slot, now, a + g_sl_grace_ns - now, CAT_COLL); open = 1; t_open = now; dl = a + g_sl_grace_ns;
                    ST(&me->dps[idx].held, 1);
                }
                hold_wait(&me->futex, fw, 20);
                continue;
            } else break;
        } else {
            if (now >= R) break;
            if (now - t_open >= g_hold_max_ns) { timeout = 1; break; }
            if (R > dl + 50000ull || R + 50000ull < dl) { ST(&g_shm->win[slot].deadline_mono_ns, R); dl = R; }
        }
        hold_wait(&me->futex, fw, 100);
    }
    uint64_t t1 = mono_ns();
    if (open) {
        win_close(slot, t1, CAT_COLL);
        uint64_t t2 = mono_ns();
        note_hold(K_GATE, slot, t2 - a);
        if (committed) { ADD(&S->sl_holds, 1); ADD(&S->sl_hold_ns, t2 - a); }
        else { ADD(&S->sl_probes, 1); ADD(&S->sl_probe_ns, t2 - a); }
        if (g_spin) ADD(&S->spin_holds, 1);
        if (timeout) note_timeout(K_GATE, slot);
        pthread_mutex_lock(&g_dp_mu);
        if (s->seq0 == seq0) {
            s->held = committed; s->t_open = t_open; s->t_rel = t2; s->bound = B; s->decision = committed ? 5 : 4;
            s->probe_ns = committed ? t_open - a : t2 - a;
        }
        pthread_mutex_unlock(&g_dp_mu);
    } else {
        ADD(&S->sl_nohold, 1);
        pthread_mutex_lock(&g_dp_mu);
        if (s->seq0 == seq0) {
            s->probe_ns = t1 - a; s->bound = B; s->decision = dry ? 7 : 3;
            s->t_rel = t1;                                    /* drained: the rest of the step starts here */
        }
        pthread_mutex_unlock(&g_dp_mu);
    }
#undef DP_DECIDE
}

/* main thread: the first collective of a step is being called */
static void dp_step_first(struct lcomm *l, struct dpinfo *di, uint64_t seq, int slot, int allow_gate, uint64_t t_call) {
    struct dpper *d = di->d;
    uint32_t idx = dp_sidx(di->P, seq);
    pthread_mutex_lock(&g_dp_mu);
    struct dpstep_l *s = &d->st[idx];
    if (s->seq0 && s->seq0 != seq) dp_log_step(d, s);
    memset(s, 0, sizeof *s);
    s->seq0 = seq; s->t_call0 = t_call;
    pthread_mutex_unlock(&g_dp_mu);
    dps_put(&l->ent->cr[l->me], idx, seq, 0, 0, t_call);
    if (ev_enqueue(EV_CMP0, l->ent, l->me, di->li, seq, -1, NULL) != 0) dp_on_arrive(di->li, seq, mono_ns());
    ADD(SLOTSTAT(slot, sl_steps), 1);
    if (!(allow_gate && g_harvest && g_gate && !LD(&g_failopen[K_GATE]))) return;
    dp_slack_gate(l, d, seq, slot, di->P);
}
/* main thread: a later collective of a step is being called: how far is the host ahead of its card here? */
static void dp_step_later(struct lcomm *l, struct dpinfo *di, uint64_t seq, uint64_t t_call) {
    struct dpper *d = di->d;
    uint32_t off = (di->ph + di->P - (uint32_t)d->phi0) % di->P;      /* position in the step, 1 .. P-1 */
    if (!off || seq < off) return;
    uint64_t seq0 = seq - off, t0;
    pthread_mutex_lock(&g_dp_mu);
    struct dpstep_l *s = &d->st[dp_sidx(di->P, seq0)];
    int ok = s->seq0 == seq0;
    t0 = s->t_call0;
    pthread_mutex_unlock(&g_dp_mu);
    if (!ok || t_call < t0) return;
    uint64_t us = (t_call - t0) / 1000ull;
    if (us > 0x7fffffffull) return;
    ev_enqueue(EV_AHEAD, l->ent, l->me, di->li, seq0, (int)us, NULL);
}
/* main thread: the last collective of a step is being called */
static void dp_step_last(struct lcomm *l, struct dpinfo *di, uint64_t seq, uint64_t t_call) {
    struct dpper *d = di->d;
    uint64_t seq0 = seq + 1 - di->P;
    pthread_mutex_lock(&g_dp_mu);
    struct dpstep_l *s = &d->st[dp_sidx(di->P, seq0)];
    int ok = s->seq0 == seq0;
    if (ok) s->t_callL = t_call;
    pthread_mutex_unlock(&g_dp_mu);
    if (!ok) return;
    if (ev_enqueue(EV_CMPL, l->ent, l->me, di->li, seq0, -1, NULL) != 0) dp_on_end(di->li, seq0, mono_ns());
}

/* trace files (PP2_TRACE=prefix): prefix.slot<S>.rank<R>.{coll,step}.csv, written at exit; times in ns, CLOCK_MONOTONIC */
static void dp_dump(void) {
    if (!g_trace_prefix) return;
    pthread_mutex_lock(&g_dp_mu);
    for (int li = 0; li < MAX_LCOMMS; li++) {
        struct dpper *d = g_dp[li];
        if (!d || (!d->ntr && !d->nts && !d->P)) continue;
        for (int k = 0; k < DPS; k++) if (d->st[k].seq0) dp_log_step(d, &d->st[k]);
        int slot = d->l ? d->l->slot : -1, me = d->l ? d->l->me : -1;
        char path[4096];
        if (d->ntr) {
            snprintf(path, sizeof path, "%s.slot%d.rank%d.c%d.coll.csv", g_trace_prefix, slot, me, li);
            FILE *f = fopen(path, "w");
            if (f) {
                fprintf(f, "i,seq,ph,t_call,t_exit,t_post,t_cmp,t_rdy,t_done\n");
                for (size_t k = 0; k < d->ntr; k++) {
                    struct trc *x = &d->tr[k];
                    fprintf(f, "%llu,%llu,%u,%llu,%llu,%llu,%llu,%llu,%llu\n", (unsigned long long)x->i, (unsigned long long)x->seq, x->ph,
                            (unsigned long long)x->t_call, (unsigned long long)x->t_exit, (unsigned long long)x->t_post,
                            (unsigned long long)x->t_cmp, (unsigned long long)x->t_rdy, (unsigned long long)x->t_done);
                }
                fclose(f);
            }
        }
        if (d->nts) {
            snprintf(path, sizeof path, "%s.slot%d.rank%d.c%d.step.csv", g_trace_prefix, slot, me, li);
            FILE *f = fopen(path, "w");
            if (f) {
                fprintf(f, "seq0,P,phi0,t_call0,arr,eprev,f,decision,probe_ns,held,t_open,t_rel,bound,ru,need,t_callL,end,judged,slack,hf,pen_up\n");
                for (size_t k = 0; k < d->nts; k++) {
                    struct dpstep_l *x = &d->ts[k];
                    fprintf(f, "%llu,%u,%d,%llu,%llu,%llu,%llu,%d,%llu,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d,%lld,%llu,%llu\n",
                            (unsigned long long)x->seq0, d->lastP, d->phi0, (unsigned long long)x->t_call0, (unsigned long long)x->arr,
                            (unsigned long long)x->eprev, (unsigned long long)x->f, x->decision, (unsigned long long)x->probe_ns, x->held,
                            (unsigned long long)x->t_open, (unsigned long long)x->t_rel, (unsigned long long)x->bound,
                            (unsigned long long)x->ru, (unsigned long long)x->need, (unsigned long long)x->t_callL,
                            (unsigned long long)x->end, x->judged, (long long)x->slack, (unsigned long long)x->hf,
                            (unsigned long long)x->pen_up);
                }
                fclose(f);
            }
        }
    }
    pthread_mutex_unlock(&g_dp_mu);
}

/* collective: count, record ready event, measure, maybe gate.  in_group: 1 if called at GroupEnd */
static void coll_pre_inner(struct lcomm *l, uint64_t seq, cudaStream_t stream, int allow_gate, uint64_t sig, struct dpinfo *di) {
    int slot = l->slot;
    uint64_t t_call = mono_ns();
    if (g_shm && slot >= 0 && slot < NSLOT) ADD(SLOTSTAT(slot, colls), 1);
    uint64_t skey;
    if (g_dp_period && !LD(&g_seen_p2p)) skey = dp_site_key(l, sig, seq, t_call, di);
    else {
        skey = 0x8000000000000000ull ^ mix64(l->key ^ ((uint64_t)g_coll_idx << 40) ^ ((uint64_t)g_codes << 8) ^ 0x77);
        if (!skey) skey = 1;
    }
    g_coll_idx++;
    int site = skey ? site_get(skey) : -1;
    if (ev_enqueue2(EV_COLL, l->ent, l->me, di->li, seq, -1, stream, di->tr) != 0)
        publish_coll_ready(l->ent, l->me, seq, mono_ns());
    if (di->tr >= 0) ev_enqueue2(EV_TCMP, l->ent, l->me, di->li, seq, -1, NULL, di->tr);
    if (slot < 0 || slot >= NSLOT) return;
    meas_new(1, l->ent, 0, l->me, l->n, seq, 1 /* own time comes from the ring */, CAT_COLL, site, slot);
    if (g_slack && di->d) {                       /* r9: a step of a data-parallel job, gated by slack */
        if (di->first) dp_step_first(l, di, seq, slot, allow_gate, t_call);
        else dp_step_later(l, di, seq, t_call);
        if (di->last) dp_step_last(l, di, seq, t_call);
        return;
    }
    if (g_slack && di->li >= 0) return;           /* slack mode: no estimate gate in a data-parallel process */
    if (!(allow_gate && g_harvest && g_gate && !LD(&g_failopen[K_GATE]))) return;
    uint64_t est = site_est(site);
    if (est < g_min_ns + g_margin_ns) return;
    if (!guest_waiting(slot)) return;
    if (coll_all_others_ready(l, seq)) return;           /* the last rank to arrive never holds */
    r_cuCtxSynchronize();
    uint64_t t0 = mono_ns();
    struct slot_stats *s = &g_shm->st[slot];
    if (coll_all_others_ready(l, seq)) { ADD(&s->late_after_sync, 1); return; }
    /* r8 lease mode (PP2_LEASE_US): when the wait cannot be predicted (data-parallel stragglers), the window is
     * granted for one lease and renewed while some rank is still missing, so the guest can always use it to the end
     * and a late peer never finds it closed early; a peer that arrives in the middle of a guest's trial waits for at
     * most that trial (the guest sizes its trials to the remaining time, which is at most one lease). */
    uint64_t grant = g_lease_ns ? g_lease_ns : est - g_margin_ns;
    win_open(slot, t0, grant, CAT_COLL);
    struct coll_rank *me = &l->ent->cr[l->me];
    uint64_t dl = t0 + grant;
    int timeout = 0, early = 0;
    for (;;) {
        uint32_t fw = LD(&me->futex);
        if (coll_all_others_ready(l, seq)) break;
        uint64_t now = mono_ns();
        if (now - t0 >= g_hold_max_ns) { timeout = 1; break; }
        if (g_lease_ns && dl < now + g_lease_ns / 2) {
            dl = now + g_lease_ns;
            ST(&g_shm->win[slot].deadline_mono_ns, dl);
            ADD(&s->lease_ext, 1);
        }
        uint64_t us = hold_nap_us(slot, dl, now);
        if (!us) { early = 1; break; }
        hold_wait(&me->futex, fw, us);
    }
    uint64_t t1 = mono_ns();
    win_close(slot, t1, CAT_COLL);
    note_hold(K_GATE, slot, t1 - t0);
    if (early) ADD(&s->early_gate, 1);
    if (g_spin) ADD(&s->spin_holds, 1);
    if (timeout) note_timeout(K_GATE, slot);
}
static void coll_pre(struct lcomm *l, uint64_t seq, cudaStream_t stream, int allow_gate, uint64_t sig) {
    struct dpinfo di = { NULL, -1, 0, 0, 0, 0, 0, -1 };
    coll_pre_inner(l, seq, stream, allow_gate, sig, &di);
    T_tr.li = di.li; T_tr.tr = di.tr;
    if (di.li >= 0) {                             /* the host gap to the next call starts here, after any hold */
        uint64_t t = mono_ns();
        pthread_mutex_lock(&g_dp_mu);
        struct dpper *d = g_dp[di.li];
        if (d) { d->last_exit = t; if (di.tr >= 0 && (size_t)di.tr < d->ntr) d->tr[di.tr].t_exit = t; }
        pthread_mutex_unlock(&g_dp_mu);
    }
}
/* r9 trace: after the real call of a collective outside a group */
static void coll_post(cudaStream_t st) {
    int li = T_tr.li, tr = T_tr.tr;
    T_tr.tr = -1;
    if (tr < 0 || li < 0) return;
    uint64_t t = mono_ns();
    struct comm_ent *e = NULL; int me = 0;
    pthread_mutex_lock(&g_dp_mu);
    struct dpper *d = g_dp[li];
    if (d && (size_t)tr < d->ntr && d->l) { d->tr[tr].t_post = t; e = d->l->ent; me = d->l->me; }
    pthread_mutex_unlock(&g_dp_mu);
    if (e) ev_enqueue2(EV_TDONE, e, me, li, 0, -1, st, tr);
}

/* ------------------------------------------------------------------------- */
/* GroupEnd                                                                   */
/* ------------------------------------------------------------------------- */
API ncclResult_t ncclGroupEnd(void) {
    init_syms();
    if (T.depth <= 0) { T.depth = 0; return r_GroupEnd(); }
    if (--T.depth > 0 || !lib_on()) return r_GroupEnd();

    int np2p = T.nsend + T.nrecv;
    static int dbg_groups;
    if (g_dbg && np2p > 0 && dbg_groups < 4) {
        dbg_groups++;
        dbg("p2p group #%d sends=%d recvs=%d colls=%d other=%d max_depth=%d", dbg_groups, T.nsend, T.nrecv, T.ncoll, T.nother, T.maxdepth);
    }
    if (np2p > 0) {
        int code;
        if (T.nrecv == 0) code = (T.s_lo == 0) ? 1 : (T.s_hi == 0) ? 2 : 7;
        else if (T.nsend == 0) code = T.rmulti ? 7 : (T.r_hi == 0) ? 3 : 4;
        else if (T.nsend == 1 && T.nrecv == 1 && !T.rmulti && T.sends[0].l == T.rl && T.sends[0].peer == T.rpeer)
            code = (T.rpeer > T.rl->me) ? 5 : 6;
        else code = 7;
        if (T.ncoll || T.nother) code = 7;
        g_codes = ((g_codes << 3) | (uint32_t)code) & 0xFFFu;
        g_coll_idx = 0;
        if (!LD(&g_seen_p2p)) ST(&g_seen_p2p, 1);
        int slot = T.rl ? T.rl->slot : (T.nsends_rec ? T.sends[0].l->slot : -1);
        if (g_shm && slot >= 0 && slot < NSLOT) ADD(SLOTSTAT(slot, p2p_groups), 1);

        if (T.nrecv > 0 && !T.rmulti && T.rl && slot >= 0 && slot < NSLOT) {
            struct lcomm *l = T.rl;
            int peer = T.rpeer;
            uint64_t rseq = T.rseq;
            uint64_t sseq = group_send_seq_to(l, peer);
            /* final publication of what this group awaits from peer and whether it sends to peer */
            rstate_pub(&l->ent->ch[peer][l->me], rseq, sseq, 1);
            bump_wake(&l->ent->ch[l->me][peer].futex);

            int cat = (T.nsend == 0) ? CAT_RECV : CAT_SR;
            int site = site_get(0x4000000000000000ull | g_codes);
            int kind = -1;
            if (T.nsend == 0 && T.nrecv == 1 && !T.nother && !T.ncoll) kind = K_PURE;
            else if (code == 5 || code == 6) kind = g_combined ? K_COMB : -1;
            int held = 0;
            uint64_t t_sync = 0, est = site_est(site);
            if (kind >= 0 && g_harvest && !LD(&g_failopen[kind]) && !p2p_ready(l, peer, rseq)
                && est >= g_min_ns + g_margin_ns && guest_waiting(slot)) {
                if (kind == K_COMB && peer_blocks(l, peer, sseq, rseq)) ADD(SLOTSTAT(slot, comb_skip_peer), 1);
                else held = p2p_hold(l, peer, rseq, sseq, kind, cat, est, &t_sync);
            }
            if (held) {
                meas_new(0, l->ent, peer, l->me, l->n, rseq, t_sync, cat, site, slot);
            } else {
                int m = meas_new(0, l->ent, peer, l->me, l->n, rseq, 0, cat, site, slot);
                if (m >= 0 && ev_enqueue(EV_IDLE, l->ent, l->me, peer, rseq, m, T.rstream) != 0)
                    meas_set_own(m, mono_ns());
            }
        }
        if (T.cl) coll_pre(T.cl, T.cseq, T.cstream, 0, T.csig);   /* collective mixed with P2P: measure, never gate */
    } else if (T.cl) {
        /* a group holding exactly one collective (gated) or one collective plus ops on unknown comms */
        coll_pre(T.cl, T.cseq, T.cstream, T.nother == 0, T.csig);
    }
    return r_GroupEnd();
}

/* ------------------------------------------------------------------------- */
/* Collective hooks                                                           */
/* ------------------------------------------------------------------------- */
/* returns 1 if the caller should go on with the real call (always), does bookkeeping */
static int g_dbg_coll_lines;
static void coll_hook(ncclComm_t comm, cudaStream_t stream, uint64_t sig) {
    T_tr.tr = -1;
    if (!lib_on()) return;
    struct lcomm *l = lc_find(comm);
    if (g_dbg && g_dbg_coll_lines < 3) {
        g_dbg_coll_lines++;
        dbg("collective call #%d comm=%p known=%d group_depth=%d", g_dbg_coll_lines, comm, lc_active(l), T.depth);
    }
    if (!lc_active(l)) { if (T.depth > 0) T.nother++; return; }
    uint64_t seq = ++l->coll_seq;
    if (T.depth == 0) { coll_pre(l, seq, stream, 1, sig); return; }
    T.ncoll++;
    if (T.ncoll == 1) { T.cl = l; T.cseq = seq; T.cstream = stream; T.csig = sig; }
    else coll_pre(l, seq, stream, 0, sig);     /* several collectives in one group: measure, never gate */
    if (T.ncoll == 2) { coll_pre(T.cl, T.cseq, T.cstream, 0, T.csig); T.cl = NULL; }
}

API ncclResult_t ncclAllReduce(const void *s, void *r, size_t n, ncclDataType_t dt, ncclRedOp_t op, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(1, n, (int)dt, (int)op, -1));
    ncclResult_t rc = r_AllReduce(s, r, n, dt, op, comm, st);
    coll_post(st);
    return rc;
}
API ncclResult_t ncclReduce(const void *s, void *r, size_t n, ncclDataType_t dt, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(2, n, (int)dt, (int)op, root));
    ncclResult_t rc = r_Reduce(s, r, n, dt, op, root, comm, st);
    coll_post(st);
    return rc;
}
API ncclResult_t ncclBroadcast(const void *s, void *r, size_t n, ncclDataType_t dt, int root, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(3, n, (int)dt, -1, root));
    ncclResult_t rc = r_Broadcast(s, r, n, dt, root, comm, st);
    coll_post(st);
    return rc;
}
API ncclResult_t ncclBcast(void *b, size_t n, ncclDataType_t dt, int root, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(4, n, (int)dt, -1, root));
    ncclResult_t rc = r_Bcast(b, n, dt, root, comm, st);
    coll_post(st);
    return rc;
}
API ncclResult_t ncclAllGather(const void *s, void *r, size_t n, ncclDataType_t dt, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(5, n, (int)dt, -1, -1));
    ncclResult_t rc = r_AllGather(s, r, n, dt, comm, st);
    coll_post(st);
    return rc;
}
API ncclResult_t ncclReduceScatter(const void *s, void *r, size_t n, ncclDataType_t dt, ncclRedOp_t op, ncclComm_t comm, cudaStream_t st) {
    init_syms(); coll_hook(comm, st, coll_sig(6, n, (int)dt, (int)op, -1));
    ncclResult_t rc = r_ReduceScatter(s, r, n, dt, op, comm, st);
    coll_post(st);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Guest API (source-compatible with v1)                                      */
/* ------------------------------------------------------------------------- */
static uint32_t g_guest_tok[NSLOT];

API int pp_guest_wait_window(int slot, uint64_t min_need_ns, uint64_t timeout_ms, uint64_t *rem_ns_out) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT) return -1;
    struct win *w = &g_shm->win[slot];
    uint64_t lim = mono_ns() + timeout_ms * 1000000ull;
    ST(&w->beat_ns, mono_ns());
    ADD(&w->guest_waiting, 1);
    for (;;) {
        uint64_t now = mono_ns();
        ST(&w->beat_ns, now);
        if (LD(&w->open)) {
            uint64_t dl = LD(&w->deadline_mono_ns);
            uint32_t tok = LD(&w->win_id);
            if (dl > now + min_need_ns && tok) {
                uint32_t exp = 0;
                if (__atomic_compare_exchange_n(&w->guest_busy, &exp, tok, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    if (LD(&w->open) && LD(&w->win_id) == tok) {
                        __atomic_fetch_sub(&w->guest_waiting, 1, __ATOMIC_ACQ_REL);
                        g_guest_tok[slot] = tok;
                        if (rem_ns_out) *rem_ns_out = dl - now;
                        return 0;
                    }
                    uint32_t mine = tok;
                    __atomic_compare_exchange_n(&w->guest_busy, &mine, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                }
            }
        }
        if (now >= lim) {
            __atomic_fetch_sub(&w->guest_waiting, 1, __ATOMIC_ACQ_REL);
            return -110;
        }
        if (LD(&w->open)) nap_us(100);       /* open but too short or taken: do not spin */
        else futex_wait_us(&w->open, 0, 400);
    }
}

API uint64_t pp_guest_remaining_ns(int slot) {
    if (!g_shm || slot < 0 || slot >= NSLOT) return 0;
    struct win *w = &g_shm->win[slot];
    if (!LD(&w->open)) return 0;
    if (g_guest_tok[slot] && LD(&w->guest_busy) != g_guest_tok[slot]) return 0;   /* revoked */
    uint64_t now = mono_ns();
    uint64_t dl = LD(&w->deadline_mono_ns);
    return dl > now ? dl - now : 0;
}

API void pp_guest_end_window(int slot, uint64_t used_ns) {
    if (!g_shm || slot < 0 || slot >= NSLOT) return;
    struct win *w = &g_shm->win[slot];
    struct slot_stats *s = &g_shm->st[slot];
    uint32_t tok = g_guest_tok[slot];
    g_guest_tok[slot] = 0;
    uint32_t cat = LD(&w->cat);
    if (tok && __atomic_compare_exchange_n(&w->guest_busy, &tok, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        ADD(&w->total_lent_ns, used_ns);
        ADD(cat == CAT_RECV ? &s->lent_ns_recv : cat == CAT_SR ? &s->lent_ns_sr : &s->lent_ns_coll, used_ns);
    } else {
        ADD(&s->late_end_ignored, 1);    /* window was revoked: ignore the late end */
    }
}

API int pp_get_rank_stats(int slot, uint64_t out[6]) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT) return -1;
    struct win *w = &g_shm->win[slot];
    out[0] = LD(&w->n_bubbles);
    out[1] = LD(&w->total_bubble_ns);
    out[2] = LD(&w->n_windows);
    out[3] = LD(&w->total_lent_ns);
    out[4] = LD(&w->host_wait_guest_ns);
    out[5] = LD(&w->n_early_arrivals);
    return 0;
}

/* Flat statistics of one GPU slot: the scalar fields named by pp2_stats_fields() in that order,
 * followed by NCAT*NHIST histogram counters (category-major).  Returns the number of values
 * available (copies min(n, available)). */
API int pp2_get_stats(int slot, uint64_t *buf, int n) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT || !buf) return -1;
    const uint64_t *src = (const uint64_t *)&g_shm->st[slot];
    int avail = (int)(sizeof(struct slot_stats) / 8);
    for (int i = 0; i < avail && i < n; i++) buf[i] = __atomic_load_n(&src[i], __ATOMIC_RELAXED);
    return avail;
}

API const char *pp2_stats_fields(void) {
    return
#define NAME(n) #n ","
        STAT_FIELDS(NAME)
#undef NAME
        ;
}
/* category of the open (or last) window of a slot: 0 pure receive, 1 send+receive, 2 collective;
 * -1 if there is no shared memory or no window was ever opened on the slot */
API int pp2_window_cat(int slot) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT) return -1;
    if (LD(&g_shm->win[slot].win_id) == 0) return -1;
    return (int)LD(&g_shm->win[slot].cat);
}
/* granted length of the open window (deadline - open time, ns), 0 if no window is open */
API uint64_t pp2_window_grant_ns(int slot) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT) return 0;
    struct win *w = &g_shm->win[slot];
    if (!LD(&w->open)) return 0;
    uint64_t o = LD(&w->open_mono_ns), d = LD(&w->deadline_mono_ns);
    return d > o ? d - o : 0;
}

/* test helper: the guest_busy word of a slot (0 = no guest inside a window) */
API uint32_t pp2_guest_busy(int slot) {
    open_shm_once();
    if (!g_shm || slot < 0 || slot >= NSLOT) return 0;
    return LD(&g_shm->win[slot].guest_busy);
}
API int pp2_hist_dims(int *ncat, int *nbins) { if (ncat) *ncat = NCAT; if (nbins) *nbins = NHIST; return 0; }

static void ppb2_fini(void) {
    if (g_exiting) return;
    if (g_dbg && g_shm && g_proc_slot >= 0) {
        struct slot_stats *s = &g_shm->st[g_proc_slot];
        dbg("exit slot=%d p2p_groups=%llu colls=%llu meas recv=%llu/%.1fms sr=%llu/%.1fms coll=%llu/%.1fms dropped=%llu "
            "holds=%llu/%llu/%llu timeouts=%llu/%llu/%llu failopen=%d/%d/%d revoked=%llu sites=%llu",
            g_proc_slot, (unsigned long long)s->p2p_groups, (unsigned long long)s->colls,
            (unsigned long long)s->meas_n_recv, s->meas_ns_recv / 1e6, (unsigned long long)s->meas_n_sr, s->meas_ns_sr / 1e6,
            (unsigned long long)s->meas_n_coll, s->meas_ns_coll / 1e6, (unsigned long long)s->meas_dropped,
            (unsigned long long)s->holds_pure, (unsigned long long)s->holds_comb, (unsigned long long)s->holds_gate,
            (unsigned long long)s->timeouts_pure, (unsigned long long)s->timeouts_comb, (unsigned long long)s->timeouts_gate,
            g_failopen[0], g_failopen[1], g_failopen[2], (unsigned long long)s->revoked, (unsigned long long)s->sites_used);
    }
    dp_dump();
    g_exiting = 1;
}
__attribute__((destructor)) static void ppb2_dtor(void) { ppb2_fini(); }
