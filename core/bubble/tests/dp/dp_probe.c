/* dp_probe.c - LD_PRELOAD probe for NCCL collectives issued by PyTorch DDP.
 *
 * For every collective call it records (per process):
 *   seq, op, comm, count, dtype bytes, host mono time at call / return,
 *   three CUDA events:
 *     ev_rdy  : recorded on the NCCL stream (the stream passed to NCCL) before the real call
 *               -> completes when everything queued earlier on that stream is finished
 *                  (PyTorch makes the NCCL stream wait on the compute stream first, so this is
 *                   max(compute for this bucket done, previous collective on NCCL stream done))
 *     ev_cmp  : recorded on the legacy default stream (stream 0 = PyTorch compute stream in a plain
 *               training loop) at the same moment -> completes when the compute queued so far is done
 *     ev_done : recorded on the NCCL stream right after the real call returns
 *   Each event's completion is observed by a helper thread polling cuEventQuery every
 *   DP_PROBE_POLL_US microseconds (default 25) -> host mono time "poll_*".
 *   The events are also timing-enabled; at flush time cuEventElapsedTime against two anchor
 *   events (taken at the first collective and at flush, each after cuCtxSynchronize) gives a
 *   GPU-clock time mapped linearly to CLOCK_MONOTONIC -> "gpu_*" (no polling granularity).
 *
 * Python calls dp_probe_flush(path) (via ctypes) after torch.cuda.synchronize() at the end.
 * Env: DP_PROBE_POLL_US (default 25), DP_PROBE_OFF=1 (pass-through, no events, no thread).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef int ncclResult_t;
typedef void *ncclComm_t;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUcontext;
typedef int CUresult;

#define MAXREC 200000
enum { OP_ALLREDUCE = 0, OP_REDUCESCATTER, OP_ALLGATHER, OP_BROADCAST, OP_REDUCE, NOPS };
static const char *op_names[NOPS] = {"AllReduce", "ReduceScatter", "AllGather", "Broadcast", "Reduce"};

struct rec {
    uint64_t seq;
    int op;
    int dtype;
    uint64_t count;
    uint64_t comm;
    uint64_t stream;
    uint64_t t_call, t_ret;
    CUevent ev[3]; /* 0 = rdy (nccl stream), 1 = cmp (stream 0), 2 = done (nccl stream) */
    volatile uint64_t poll[3];
    uint64_t gpu[3];
    int pthread_tid;
};

static struct rec *g_rec;
static volatile uint64_t g_n = 0; /* published count */
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_off = 0, g_inited = 0, g_thread_started = 0;
static long g_poll_us = 25;
static uint64_t g_op_count[NOPS];
static CUcontext g_ctx = NULL;
static volatile int g_stop = 0;
static CUevent g_anchor0 = NULL;
static uint64_t g_anchor0_mono = 0;
static uint64_t g_poll_loops = 0, g_poll_queries = 0;

static ncclResult_t (*r_AllReduce)(const void *, void *, size_t, int, int, ncclComm_t, CUstream);
static ncclResult_t (*r_ReduceScatter)(const void *, void *, size_t, int, int, ncclComm_t, CUstream);
static ncclResult_t (*r_AllGather)(const void *, void *, size_t, int, ncclComm_t, CUstream);
static ncclResult_t (*r_Broadcast)(const void *, void *, size_t, int, int, ncclComm_t, CUstream);
static ncclResult_t (*r_Reduce)(const void *, void *, size_t, int, int, int, ncclComm_t, CUstream);

static CUresult (*c_EventCreate)(CUevent *, unsigned int);
static CUresult (*c_EventRecord)(CUevent, CUstream);
static CUresult (*c_EventQuery)(CUevent);
static CUresult (*c_EventSynchronize)(CUevent);
static CUresult (*c_EventElapsedTime)(float *, CUevent, CUevent);
static CUresult (*c_CtxGetCurrent)(CUcontext *);
static CUresult (*c_CtxSetCurrent)(CUcontext);
static CUresult (*c_CtxSynchronize)(void);

static inline uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int dtype_bytes(int dt) {
    /* ncclInt8=0 Uint8=1 Int32=2 Uint32=3 Int64=4 Uint64=5 Float16=6 Float32=7 Float64=8 Bfloat16=9 fp8=10,11 */
    switch (dt) {
    case 0: case 1: case 10: case 11: return 1;
    case 6: case 9: return 2;
    case 2: case 3: case 7: return 4;
    case 4: case 5: case 8: return 8;
    default: return 0;
    }
}

static void *poll_thread(void *arg) {
    (void)arg;
    if (g_ctx) c_CtxSetCurrent(g_ctx);
    uint64_t lo = 0;
    struct timespec nap = {0, g_poll_us * 1000};
    while (!g_stop) {
        uint64_t n = __atomic_load_n(&g_n, __ATOMIC_ACQUIRE);
        g_poll_loops++;
        uint64_t i = lo;
        int all_done_prefix = 1;
        for (; i < n; i++) {
            struct rec *r = &g_rec[i];
            int done = 1;
            for (int k = 0; k < 3; k++) {
                if (r->poll[k]) continue;
                g_poll_queries++;
                if (c_EventQuery(r->ev[k]) == 0) r->poll[k] = mono_ns();
                else done = 0;
            }
            if (done && all_done_prefix) lo = i + 1;
            else all_done_prefix = 0;
        }
        nanosleep(&nap, NULL);
    }
    return NULL;
}

static void init(void) {
    if (g_inited) return;
    pthread_mutex_lock(&g_mu);
    if (!g_inited) {
        const char *s = getenv("DP_PROBE_OFF");
        g_off = (s && *s == '1');
        s = getenv("DP_PROBE_POLL_US");
        if (s) g_poll_us = atol(s);
        void *hn = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_NOLOAD);
        if (!hn) hn = RTLD_NEXT;
        r_AllReduce = dlsym(hn, "ncclAllReduce");
        r_ReduceScatter = dlsym(hn, "ncclReduceScatter");
        r_AllGather = dlsym(hn, "ncclAllGather");
        r_Broadcast = dlsym(hn, "ncclBroadcast");
        r_Reduce = dlsym(hn, "ncclReduce");
        void *hc = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!hc) hc = dlopen("libcuda.so.1", RTLD_LAZY);
        c_EventCreate = dlsym(hc, "cuEventCreate");
        c_EventRecord = dlsym(hc, "cuEventRecord");
        c_EventQuery = dlsym(hc, "cuEventQuery");
        c_EventSynchronize = dlsym(hc, "cuEventSynchronize");
        c_EventElapsedTime = dlsym(hc, "cuEventElapsedTime_v2");
        if (!c_EventElapsedTime) c_EventElapsedTime = dlsym(hc, "cuEventElapsedTime");
        c_CtxGetCurrent = dlsym(hc, "cuCtxGetCurrent");
        c_CtxSetCurrent = dlsym(hc, "cuCtxSetCurrent");
        c_CtxSynchronize = dlsym(hc, "cuCtxSynchronize");
        if (!g_off) g_rec = calloc(MAXREC, sizeof(struct rec));
        __atomic_store_n(&g_inited, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_mu);
}

/* Called from the issuing thread before the real NCCL call. Returns record index or -1. */
static long pre(int op, size_t count, int dt, ncclComm_t comm, CUstream stream) {
    init();
    if (g_off) return -1;
    pthread_mutex_lock(&g_mu);
    g_op_count[op]++;
    if (!g_thread_started) {
        c_CtxGetCurrent(&g_ctx);
        /* anchor 0: GPU idle -> event completes right after record */
        c_EventCreate(&g_anchor0, 0);
        c_CtxSynchronize();
        uint64_t t0 = mono_ns();
        c_EventRecord(g_anchor0, NULL);
        c_EventSynchronize(g_anchor0);
        uint64_t t1 = mono_ns();
        g_anchor0_mono = (t0 + t1) / 2;
        g_thread_started = 1;
        pthread_t th;
        pthread_create(&th, NULL, poll_thread, NULL);
        pthread_detach(th);
    }
    uint64_t i = g_n;
    if (i >= MAXREC) { pthread_mutex_unlock(&g_mu); return -1; }
    struct rec *r = &g_rec[i];
    r->seq = i;
    r->op = op;
    r->dtype = dt;
    r->count = count;
    r->comm = (uint64_t)comm;
    r->stream = (uint64_t)stream;
    for (int k = 0; k < 3; k++) c_EventCreate(&r->ev[k], 0); /* timing enabled */
    r->t_call = mono_ns();
    c_EventRecord(r->ev[0], stream);
    c_EventRecord(r->ev[1], NULL);
    return (long)i; /* mutex still held; released in post() */
}

static void post(long i, CUstream stream) {
    if (i < 0) return;
    struct rec *r = &g_rec[i];
    c_EventRecord(r->ev[2], stream);
    r->t_ret = mono_ns();
    __atomic_store_n(&g_n, (uint64_t)i + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_mu);
}

#define EXPORT __attribute__((visibility("default")))

EXPORT ncclResult_t ncclAllReduce(const void *s, void *d, size_t n, int dt, int op, ncclComm_t c, CUstream st) {
    long i = pre(OP_ALLREDUCE, n, dt, c, st);
    ncclResult_t res = r_AllReduce(s, d, n, dt, op, c, st);
    post(i, st);
    return res;
}
EXPORT ncclResult_t ncclReduceScatter(const void *s, void *d, size_t n, int dt, int op, ncclComm_t c, CUstream st) {
    long i = pre(OP_REDUCESCATTER, n, dt, c, st);
    ncclResult_t res = r_ReduceScatter(s, d, n, dt, op, c, st);
    post(i, st);
    return res;
}
EXPORT ncclResult_t ncclAllGather(const void *s, void *d, size_t n, int dt, ncclComm_t c, CUstream st) {
    long i = pre(OP_ALLGATHER, n, dt, c, st);
    ncclResult_t res = r_AllGather(s, d, n, dt, c, st);
    post(i, st);
    return res;
}
EXPORT ncclResult_t ncclBroadcast(const void *s, void *d, size_t n, int dt, int root, ncclComm_t c, CUstream st) {
    long i = pre(OP_BROADCAST, n, dt, c, st);
    ncclResult_t res = r_Broadcast(s, d, n, dt, root, c, st);
    post(i, st);
    return res;
}
EXPORT ncclResult_t ncclReduce(const void *s, void *d, size_t n, int dt, int op, int root, ncclComm_t c, CUstream st) {
    long i = pre(OP_REDUCE, n, dt, c, st);
    ncclResult_t res = r_Reduce(s, d, n, dt, op, root, c, st);
    post(i, st);
    return res;
}

/* Call after torch.cuda.synchronize(). Writes CSV; returns number of records. */
EXPORT long dp_probe_flush(const char *path) {
    init();
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "# op_counts");
    for (int k = 0; k < NOPS; k++) fprintf(f, " %s=%lu", op_names[k], (unsigned long)g_op_count[k]);
    fprintf(f, " poll_us=%ld off=%d\n", g_poll_us, g_off);
    if (g_off || !g_thread_started) {
        fprintf(f, "seq,op,count,bytes,comm,stream,t_call,t_ret,poll_rdy,poll_cmp,poll_done,gpu_rdy,gpu_cmp,gpu_done\n");
        fclose(f);
        return 0;
    }
    pthread_mutex_lock(&g_mu);
    uint64_t n = g_n;
    c_CtxSetCurrent(g_ctx);
    c_CtxSynchronize();
    /* anchor 1 */
    CUevent a1;
    c_EventCreate(&a1, 0);
    uint64_t t0 = mono_ns();
    c_EventRecord(a1, NULL);
    c_EventSynchronize(a1);
    uint64_t t1 = mono_ns();
    uint64_t a1_mono = (t0 + t1) / 2;
    float a1_ms = 0.f;
    c_EventElapsedTime(&a1_ms, g_anchor0, a1);
    double gpu_span_ns = (double)a1_ms * 1e6;
    double host_span_ns = (double)(a1_mono - g_anchor0_mono);
    double scale = gpu_span_ns > 0 ? host_span_ns / gpu_span_ns : 1.0;
    /* let the poller catch up on any stragglers */
    usleep(20000);
    g_stop = 1;
    usleep(5000);
    fprintf(f, "# anchor0_mono=%lu anchor1_mono=%lu host_span_ns=%.0f gpu_span_ns=%.0f scale=%.9f poll_loops=%lu poll_queries=%lu\n",
            (unsigned long)g_anchor0_mono, (unsigned long)a1_mono, host_span_ns, gpu_span_ns, scale,
            (unsigned long)g_poll_loops, (unsigned long)g_poll_queries);
    fprintf(f, "seq,op,count,bytes,comm,stream,t_call,t_ret,poll_rdy,poll_cmp,poll_done,gpu_rdy,gpu_cmp,gpu_done\n");
    for (uint64_t i = 0; i < n; i++) {
        struct rec *r = &g_rec[i];
        uint64_t g[3];
        for (int k = 0; k < 3; k++) {
            float ms = -1.f;
            if (c_EventElapsedTime(&ms, g_anchor0, r->ev[k]) == 0)
                g[k] = g_anchor0_mono + (uint64_t)((double)ms * 1e6 * scale);
            else
                g[k] = 0;
        }
        fprintf(f, "%lu,%s,%lu,%lu,0x%lx,0x%lx,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",
                (unsigned long)r->seq, op_names[r->op], (unsigned long)r->count,
                (unsigned long)(r->count * dtype_bytes(r->dtype)), (unsigned long)r->comm,
                (unsigned long)r->stream, (unsigned long)r->t_call, (unsigned long)r->t_ret,
                (unsigned long)r->poll[0], (unsigned long)r->poll[1], (unsigned long)r->poll[2],
                (unsigned long)g[0], (unsigned long)g[1], (unsigned long)g[2]);
    }
    fclose(f);
    pthread_mutex_unlock(&g_mu);
    return (long)n;
}
