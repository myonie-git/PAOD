/*
 * CPU-only mock of the NCCL + CUDA-driver functions that ppb2 uses, for testing the
 * interposer's concurrency logic without a GPU.  Installed twice under the names
 * libnccl.so.2 and libcuda.so.1 (symlinks to one file).
 *
 * Model: each process has one "GPU stream" whose work finishes at stream_t (monotonic ns).
 *  - mock_compute(ns): enqueue ns of work (stream_t = max(stream_t, now) + ns), CPU returns at once.
 *  - cuEventRecord: the event completes at the current stream_t; cuEventQuery compares with now.
 *  - cuCtxSynchronize / mock_sync: sleep until stream_t.
 *  - outermost ncclGroupEnd: posts every send with time stream_t, then BLOCKS THE CPU until each
 *    receive's matching send has been posted (stricter than NCCL, where only the GPU waits), and
 *    sets stream_t = max(stream_t, send time) + 50 us.  A wait over MOCK_DEADLOCK_S (default 20 s)
 *    prints DEADLOCK and exits 99.
 *  - collectives: post arrival, block until all ranks arrived, stream_t = max over ranks + 50 us.
 *
 * MOCK_ASYNC=1 (for data-parallel tests): collectives are kernels on a second stream, as in NCCL.  The
 * call posts the collective and returns at once.  Collective k of a rank can start when that rank's compute stream has
 * reached the call and collective k-1 is done; it is done MOCK_COLL_US (default 170) after the last rank's has started.
 * An event recorded on a non-NULL stream completes when the caller's compute so far and the last collective it posted
 * are done; one recorded on stream NULL when the compute so far is done.  cuCtxSynchronize / mock_sync wait for both.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { char internal[128]; } ncclUniqueId;
struct mcomm { int rank, n, idx; int nsplit; };

#define MC 16
#define MR 8
#define RG 256
struct mshm {
    uint64_t ccount;                         /* comm table slots in use */
    uint64_t ckey[MC];
    uint64_t sent_seq[MC][MR][MR];
    uint64_t sent_t[MC][MR][MR][RG];
    uint64_t coll_seq[MC][MR];
    uint64_t coll_t[MC][MR][RG];
};
static struct mshm *S;
static volatile uint64_t stream_t;
static __thread int depth;
struct op { int send; struct mcomm *c; int peer; };
static __thread struct op ops[64];
static __thread int nops;
static uint64_t sseq[MC][MR], rseq[MC][MR], cseq[MC];
static int g_async = -1;
static uint64_t g_coll_ns = 170000;
static struct mcomm *g_ac;                   /* async: the communicator of the collectives */
static volatile uint64_t a_last;             /* async: seq of the last collective this process posted */
static volatile uint64_t a_done[RG], a_done_seq[RG];

static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static void sleep_until(uint64_t t) { for (uint64_t n; (n = now()) < t;) { uint64_t d = t - n; struct timespec s = { d / 1000000000ull, d % 1000000000ull }; nanosleep(&s, NULL); } }
static void shm(void) {
    if (S) return;
    const char *n = getenv("MOCK_SHM"); if (!n) n = "/mock_gpu";
    int fd = shm_open(n, O_RDWR | O_CREAT, 0666);
    if (ftruncate(fd, sizeof(struct mshm))) {}
    S = mmap(NULL, sizeof(struct mshm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
}
static uint64_t deadlock_ns(void) { const char *s = getenv("MOCK_DEADLOCK_S"); return (s ? atoll(s) : 20) * 1000000000ull; }
static void die_deadlock(const char *what, int a, int b, uint64_t seq) {
    fprintf(stderr, "DEADLOCK pid=%d %s %d->%d seq=%llu\n", getpid(), what, a, b, (unsigned long long)seq);
    fflush(stderr); _exit(99);
}
static int comm_slot(uint64_t key) {
    shm();
    for (int i = 0; i < MC; i++) {
        uint64_t k = __atomic_load_n(&S->ckey[i], __ATOMIC_ACQUIRE);
        if (k == key) return i;
        if (k == 0) { uint64_t e = 0; if (__atomic_compare_exchange_n(&S->ckey[i], &e, key, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) || e == key) return i; }
    }
    return -1;
}

static int async_on(void) {
    if (g_async < 0) {
        const char *s = getenv("MOCK_ASYNC"); g_async = s && s[0] == '1';
        s = getenv("MOCK_COLL_US"); if (s) g_coll_ns = (uint64_t)atoll(s) * 1000ull;
    }
    return g_async;
}
/* async: when collective k is done on every rank; 0 = not known yet (a rank has not posted it) */
static uint64_t a_donetime(struct mcomm *c, uint64_t k) {
    if (k == 0 || !c) return 1;
    if (a_done_seq[k % RG] == k) return a_done[k % RG];
    uint64_t prev = a_donetime(c, k - 1);
    if (!prev) return 0;
    uint64_t mx = prev;
    for (int r = 0; r < c->n; r++) {
        if (__atomic_load_n(&S->coll_seq[c->idx][r], __ATOMIC_ACQUIRE) < k) return 0;
        uint64_t t = S->coll_t[c->idx][r][k % RG];
        if (t > mx) mx = t;
    }
    uint64_t d = mx + g_coll_ns;
    a_done[k % RG] = d; a_done_seq[k % RG] = k;
    return d;
}
static void a_wait_colls(void) {
    uint64_t t0 = now(), d;
    while (!(d = a_donetime(g_ac, a_last)) || now() < d) {
        if (now() - t0 > deadlock_ns()) die_deadlock("sync", -1, g_ac ? g_ac->rank : -1, a_last);
        usleep(20);
    }
}

/* ---- mock control API (called by the test driver) ---- */
void mock_compute(uint64_t ns) { uint64_t n = now(); uint64_t s = stream_t; stream_t = (s > n ? s : n) + ns; }
void mock_sync(void) { sleep_until(stream_t); if (async_on() && g_ac) a_wait_colls(); }
uint64_t mock_now(void) { return now(); }

/* ---- CUDA driver ---- */
struct ev { volatile uint64_t t, dep; };
int cuEventCreate(void **e, unsigned f) { (void)f; *e = calloc(1, sizeof(struct ev)); return 0; }
int cuEventRecord(void *e, void *st) {
    struct ev *v = e;
    v->dep = (async_on() && st) ? a_last : 0;
    v->t = stream_t;
    return 0;
}
int cuEventQuery(void *e) {
    struct ev *v = e;
    uint64_t n = now();
    if (n < v->t) return 600;
    if (v->dep) { uint64_t d = a_donetime(g_ac, v->dep); if (!d || n < d) return 600; }
    return 0;
}
int cuCtxSynchronize(void) { sleep_until(stream_t); if (async_on() && g_ac) a_wait_colls(); return 0; }
int cuCtxGetCurrent(void **c) { *c = (void *)0x1; return 0; }
int cuCtxSetCurrent(void *c) { (void)c; return 0; }
int cuCtxGetDevice(int *d) { const char *s = getenv("MOCK_DEV"); *d = s ? atoi(s) : 0; return 0; }

/* ---- NCCL ---- */
static int mk(void **out, int n, uint64_t key, int rank) {
    struct mcomm *c = calloc(1, sizeof(*c));
    c->rank = rank; c->n = n; c->idx = comm_slot(key);
    *out = c; return c->idx < 0 ? 3 : 0;
}
static uint64_t idkey(ncclUniqueId *id) { uint64_t k; memcpy(&k, id->internal, 8); return k ? k : 1; }
int ncclCommInitRank(void **c, int n, ncclUniqueId id, int r) { return mk(c, n, idkey(&id), r); }
int ncclCommInitRankConfig(void **c, int n, ncclUniqueId id, int r, void *cfg) { (void)cfg; return mk(c, n, idkey(&id), r); }
int ncclCommSplit(void *p, int color, int key, void **nc, void *cfg) {
    (void)key; (void)cfg;
    struct mcomm *pc = p;
    int si = pc->nsplit++;
    if (color < 0) { *nc = NULL; return 0; }
    /* test only splits with one color for all ranks: same ranks */
    return mk(nc, pc->n, (S->ckey[pc->idx] * 31 + si + 1) * 7 + color, pc->rank);
}
int ncclCommDestroy(void *c) { (void)c; return 0; }
int ncclCommAbort(void *c) { (void)c; return 0; }
int ncclCommUserRank(void *c, int *r) { *r = ((struct mcomm *)c)->rank; return 0; }
int ncclCommCount(void *c, int *n) { *n = ((struct mcomm *)c)->n; return 0; }
int ncclCommCuDevice(void *c, int *d) { (void)c; return cuCtxGetDevice(d); }
int ncclGroupStart(void) { if (depth++ == 0) nops = 0; return 0; }

static void run_ops(void) {
    shm();
    uint64_t st = stream_t, n0 = now();
    if (n0 > st) st = n0;                 /* the NCCL kernel starts when launched and the stream is free */
    for (int i = 0; i < nops; i++) if (ops[i].send) {
        struct mcomm *c = ops[i].c; int p = ops[i].peer;
        uint64_t q = ++sseq[c->idx][p];
        S->sent_t[c->idx][c->rank][p][q % RG] = st;
        __atomic_store_n(&S->sent_seq[c->idx][c->rank][p], q, __ATOMIC_RELEASE);
    }
    uint64_t mx = st;
    for (int i = 0; i < nops; i++) if (!ops[i].send) {
        struct mcomm *c = ops[i].c; int p = ops[i].peer;
        uint64_t q = ++rseq[c->idx][p];
        uint64_t t0 = now();
        while (__atomic_load_n(&S->sent_seq[c->idx][p][c->rank], __ATOMIC_ACQUIRE) < q) {
            if (now() - t0 > deadlock_ns()) die_deadlock("recv", p, c->rank, q);
            usleep(20);
        }
        uint64_t t = S->sent_t[c->idx][p][c->rank][q % RG];
        if (t > mx) mx = t;
    }
    stream_t = mx + 50000;
    nops = 0;
}
int ncclGroupEnd(void) { if (depth > 0 && --depth == 0) run_ops(); return 0; }
static int p2p(int send, int peer, void *c) {
    if (nops < 64) { ops[nops].send = send; ops[nops].c = c; ops[nops].peer = peer; nops++; }
    if (depth == 0) run_ops();
    return 0;
}
int ncclSend(const void *b, size_t n, int dt, int peer, void *c, void *s) { (void)b; (void)n; (void)dt; (void)s; return p2p(1, peer, c); }
int ncclRecv(void *b, size_t n, int dt, int peer, void *c, void *s) { (void)b; (void)n; (void)dt; (void)s; return p2p(0, peer, c); }
static int coll(void *cv) {
    shm();
    struct mcomm *c = cv;
    if (async_on()) {
        g_ac = c;
        uint64_t q0 = ++cseq[c->idx], n1 = now(), t = stream_t > n1 ? stream_t : n1;
        S->coll_t[c->idx][c->rank][q0 % RG] = t;
        __atomic_store_n(&S->coll_seq[c->idx][c->rank], q0, __ATOMIC_RELEASE);
        a_last = q0;
        return 0;
    }
    uint64_t q = ++cseq[c->idx];
    uint64_t n0 = now();
    if (n0 > stream_t) stream_t = n0;
    S->coll_t[c->idx][c->rank][q % RG] = stream_t;
    __atomic_store_n(&S->coll_seq[c->idx][c->rank], q, __ATOMIC_RELEASE);
    uint64_t mx = stream_t, t0 = now();
    for (int r = 0; r < c->n; r++) {
        while (__atomic_load_n(&S->coll_seq[c->idx][r], __ATOMIC_ACQUIRE) < q) {
            if (now() - t0 > deadlock_ns()) die_deadlock("coll", r, c->rank, q);
            usleep(20);
        }
        uint64_t t = S->coll_t[c->idx][r][q % RG];
        if (t > mx) mx = t;
    }
    stream_t = mx + 50000;
    return 0;
}
int ncclAllReduce(const void *a, void *b, size_t n, int d, int o, void *c, void *s) { (void)a; (void)b; (void)n; (void)d; (void)o; (void)s; return coll(c); }
int ncclReduce(const void *a, void *b, size_t n, int d, int o, int r, void *c, void *s) { (void)a; (void)b; (void)n; (void)d; (void)o; (void)r; (void)s; return coll(c); }
int ncclBroadcast(const void *a, void *b, size_t n, int d, int r, void *c, void *s) { (void)a; (void)b; (void)n; (void)d; (void)r; (void)s; return coll(c); }
int ncclBcast(void *b, size_t n, int d, int r, void *c, void *s) { (void)b; (void)n; (void)d; (void)r; (void)s; return coll(c); }
int ncclAllGather(const void *a, void *b, size_t n, int d, void *c, void *s) { (void)a; (void)b; (void)n; (void)d; (void)s; return coll(c); }
int ncclReduceScatter(const void *a, void *b, size_t n, int d, int o, void *c, void *s) { (void)a; (void)b; (void)n; (void)d; (void)o; (void)s; return coll(c); }
