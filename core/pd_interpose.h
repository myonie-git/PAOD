/* Interposition on the CUDA driver API, shared by the host, guest and trace libraries.
 *
 * How calls reach the driver. Nothing in a PyTorch process links libcuda.so.1 directly. The CUDA
 * runtime (libcudart, and the copies of it inside NCCL, cuDNN, ...) dlopen()s it, looks a few
 * functions up with dlsym() and asks the driver itself for the rest: cuGetProcAddress(name, &ptr,
 * version, ...), where one name yields different functions depending on the version asked for
 * (cuLaunchKernel, cuLaunchKernel_ptsz, cuMemcpyHtoD_v2, ...).
 *
 * What this library does. It is preloaded and defines dlsym(). At the first driver lookup it reads
 * the export table of the loaded libcuda.so.1 and gives every exported function that matches its
 * name patterns a wrapper from a fixed pool. From then on, whenever a lookup (dlsym's or
 * cuGetProcAddress's) yields the address of such a function, the caller gets the wrapper instead.
 * Matching is by address, so versioned and per-thread-stream variants cannot slip by, and no CUDA
 * header is needed. Functions that are not wrapped are returned untouched and cost nothing.
 *
 * Wrappers are generic: every driver function wrapped here takes only integer and pointer
 * arguments (at most 11) and returns an int, so one shape - 14 machine words in, int out - fits all.
 *
 * The including file defines, before including this header (after "pd_common.h"):
 *   PD_PRE_<CLASS>(s) / PD_POST_<CLASS>(s)  for CLASS in SUBMIT SYNC EVENT CTX OTHER, expanded
 *       inside the wrapper: s is the slot (struct pd_slot *), a0, a1, ... the arguments, r the result
 *   static void pd_role_ready(void);            called once, when the driver library is first seen
 *   static void pd_role_ctx_added(int index);   called once per new context, registry locked
 *   optional PD_WRAP_ALL                        wrap every exported driver function (trace build)
 *   optional PD_ALLOC_HOOK                      the role defines  static int pd_role_alloc(pd_fn real, args)
 *                                                and answers cuMemAlloc itself (e.g. with another kind of memory),
 *                                                and  static int pd_role_free(pd_fn real, args)  for cuMemFree
 *   optional PD_LOOKUP_HOOK(asked, version, via, real, slot_index)   called for every lookup
 */
#ifndef PD_INTERPOSE_H
#define PD_INTERPOSE_H
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <pthread.h>

#include "pd_common.h"

#define PD_CLS_NONE   0
#define PD_CLS_SUBMIT 1      /* puts work on the card: kernel and graph launches, copies, fills */
#define PD_CLS_SYNC   2      /* blocking waits: context, stream, event synchronize */
#define PD_CLS_EVENT  3      /* event record / query / elapsed time, stream query */
#define PD_CLS_CTX    4      /* makes a context current, or destroys one */
#define PD_CLS_OTHER  5
#define PD_CLS_ALLOC  6      /* cuMemAlloc: device memory of the ordinary kind */
#define PD_CLS_FREE   7      /* cuMemFree; only classified when the role answers allocations itself (PD_ALLOC_HOOK) */

/* functions whose arguments the hooks look at */
enum {
    PD_K_NONE = 0,
    PD_K_CTX_SET,            /* cuCtxSetCurrent(ctx), cuCtxPushCurrent(ctx) */
    PD_K_CTX_CREATE,         /* cuDevicePrimaryCtxRetain(&ctx, dev), cuCtxCreate(&ctx, flags, dev) */
    PD_K_CTX_DESTROY,        /* cuCtxDestroy(ctx) */
    PD_K_CTX_SYNC,           /* cuCtxSynchronize() / _v2(ctx) */
    PD_K_STREAM_SYNC,        /* cuStreamSynchronize(stream) */
    PD_K_EVENT_SYNC,         /* cuEventSynchronize(event) */
    PD_K_EVENT_RECORD,       /* cuEventRecord(event, stream) */
    PD_K_EVENT_ELAPSED,      /* cuEventElapsedTime(&ms, start, end) */
    PD_K_EVENT_CREATE,       /* cuEventCreate(&event, flags) */
    PD_K_EVENT_DESTROY,      /* cuEventDestroy(event) */
    PD_K_DTOH,               /* cuMemcpyDtoH(dst, src, n): synchronous copy to the host */
    PD_K_GRAPH_LAUNCH,       /* cuGraphLaunch(graph, stream) */
    PD_K_KERNEL_LAUNCH,      /* cuLaunchKernel... */
    PD_K_HTOD,               /* cuMemcpyHtoD[Async](dst, src, n), cuMemcpy[Async](dst, src, n): may bring host data to the card */
};

#define PD_NSLOT 1000
struct pd_slot {
    void *real;               /* the driver's function */
    void *wrap;               /* our wrapper */
    unsigned char cls;
    unsigned char kind;
    unsigned short index;
    char name[52];
};
static struct pd_slot pd_slots[PD_NSLOT];
static int pd_nslot;

#define PD_TLS __thread __attribute__((tls_model("initial-exec")))

typedef uintptr_t pd_w;      /* one machine word of argument */
#define PD_ARGS_DECL pd_w a0, pd_w a1, pd_w a2, pd_w a3, pd_w a4, pd_w a5, pd_w a6, \
                      pd_w a7, pd_w a8, pd_w a9, pd_w a10, pd_w a11, pd_w a12, pd_w a13
#define PD_ARGS a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13
typedef int (*pd_fn)(PD_ARGS_DECL);

static inline void pd_thread_check(void);
static inline void pd_ctx_hook(const struct pd_slot *s, pd_w a0, int r);

#ifdef PD_ALLOC_HOOK
static int pd_role_alloc(pd_fn real, PD_ARGS_DECL);
static int pd_role_free(pd_fn real, PD_ARGS_DECL);
#define PD_CALL_ALLOC(s, real) pd_role_alloc((real), PD_ARGS)
#define PD_CALL_FREE(s, real) pd_role_free((real), PD_ARGS)
#else
#define PD_CALL_ALLOC(s, real) (real)(PD_ARGS)
#define PD_CALL_FREE(s, real) (real)(PD_ARGS)
#endif

static inline __attribute__((always_inline)) int pd_dispatch(const int k, PD_ARGS_DECL)
{
    struct pd_slot *const s = &pd_slots[k];
    const pd_fn real = (pd_fn)s->real;
    int r;
    switch (s->cls) {
    case PD_CLS_SUBMIT:
        PD_PRE_SUBMIT(s);
        r = real(PD_ARGS);
        PD_POST_SUBMIT(s);
        break;
    case PD_CLS_SYNC:
        PD_PRE_SYNC(s);
        r = real(PD_ARGS);
        PD_POST_SYNC(s);
        break;
    case PD_CLS_EVENT:
        PD_PRE_EVENT(s);
        r = real(PD_ARGS);
        PD_POST_EVENT(s);
        break;
    case PD_CLS_CTX:
        PD_PRE_CTX(s);
        r = real(PD_ARGS);
        PD_POST_CTX(s);
        break;
    case PD_CLS_ALLOC:
        r = PD_CALL_ALLOC(s, real);
        break;
    case PD_CLS_FREE:
        r = PD_CALL_FREE(s, real);
        break;
    default:
        PD_PRE_OTHER(s);
        r = real(PD_ARGS);
        PD_POST_OTHER(s);
        break;
    }
    return r;
}

/* The pool: PD_NSLOT identical wrappers that differ only in their slot number (digits a b c). */
#define PD_D1(X, a, b) X(a, b, 0) X(a, b, 1) X(a, b, 2) X(a, b, 3) X(a, b, 4) X(a, b, 5) X(a, b, 6) X(a, b, 7) X(a, b, 8) X(a, b, 9)
#define PD_D2(X, a) PD_D1(X, a, 0) PD_D1(X, a, 1) PD_D1(X, a, 2) PD_D1(X, a, 3) PD_D1(X, a, 4) \
                     PD_D1(X, a, 5) PD_D1(X, a, 6) PD_D1(X, a, 7) PD_D1(X, a, 8) PD_D1(X, a, 9)
#define PD_POOL(X) PD_D2(X, 0) PD_D2(X, 1) PD_D2(X, 2) PD_D2(X, 3) PD_D2(X, 4) \
                    PD_D2(X, 5) PD_D2(X, 6) PD_D2(X, 7) PD_D2(X, 8) PD_D2(X, 9)
#define PD_DEF(a, b, c) \
    static int iosw_##a##b##c(PD_ARGS_DECL) { return pd_dispatch(1##a##b##c - 1000, PD_ARGS); }
#define PD_REF(a, b, c) (void *)iosw_##a##b##c,
PD_POOL(PD_DEF)
static void *const pd_pool[PD_NSLOT] = {PD_POOL(PD_REF)};

/* ---- state ------------------------------------------------------------------------------- */
static void *(*pd_real_dlsym)(void *, const char *);
static void *pd_cuda_handle;
static int (*pd_cuCtxGetCurrent)(void **);
static int (*pd_cuCtxGetDevice)(int *);
static int (*pd_cuDeviceGetUuid)(unsigned char *, int);
static int (*pd_cuCtxSetCurrent)(void *);
static int (*pd_cuCtxSynchronize)(void);
static int (*iosr_gpa)(const char *, void **, int, unsigned long long);
static int (*iosr_gpa2)(const char *, void **, int, unsigned long long, void *);
static int pd_disabled;             /* PAOD_DISABLE=1: load but hook nothing */
static int pd_debug;                /* PAOD_DEBUG=1: messages on stderr */
static volatile int pd_ready;       /* 1 tables built, -1 gave up (pass-through) */

static void pd_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void pd_log(const char *fmt, ...)
{
    if (!pd_debug)
        return;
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

static void pd_init_real_dlsym(void)
{
    void *p = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!p)
        p = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!p) {
        static const char msg[] = "paod: cannot find the C library's dlsym; aborting\n";
        if (write(2, msg, sizeof msg - 1) < 0) {
        }
        _exit(127);
    }
    const char *e = getenv("PAOD_DISABLE");
    pd_disabled = e && *e && *e != '0';
    e = getenv("PAOD_DEBUG");
    pd_debug = e && *e && *e != '0';
    __atomic_store_n(&pd_real_dlsym, p, __ATOMIC_RELEASE);
}

static void *pd_own(const char *name)
{
    return pd_cuda_handle ? pd_real_dlsym(pd_cuda_handle, name) : NULL;
}

/* ---- classification by exported name ------------------------------------------------------- */
static int pd_has_prefix(const char *s, const char *p)
{
    return strncmp(s, p, strlen(p)) == 0;
}

/* name without the variant suffixes: cuMemcpyDtoHAsync_v2_ptsz -> cuMemcpyDtoHAsync */
static void pd_base_name(char *out, size_t n, const char *name)
{
    snprintf(out, n, "%s", name);
    for (;;) {
        size_t l = strlen(out);
        if (l > 5 && (!strcmp(out + l - 5, "_ptsz") || !strcmp(out + l - 5, "_ptds")))
            out[l - 5] = 0;
        else if (l > 3 && out[l - 3] == '_' && out[l - 2] == 'v' && out[l - 1] >= '0' && out[l - 1] <= '9')
            out[l - 3] = 0;
        else
            break;
    }
}

static void pd_classify(const char *name, unsigned char *cls, unsigned char *kind)
{
    char b[64];
    pd_base_name(b, sizeof b, name);
    *cls = PD_CLS_OTHER;
    *kind = PD_K_NONE;
    if (pd_has_prefix(b, "cuLaunch")) {
        *cls = PD_CLS_SUBMIT;
        *kind = PD_K_KERNEL_LAUNCH;
    } else if (!strcmp(b, "cuGraphLaunch")) {
        *cls = PD_CLS_SUBMIT;
        *kind = PD_K_GRAPH_LAUNCH;
    } else if (pd_has_prefix(b, "cuMemcpy") || pd_has_prefix(b, "cuMemset")) {
        *cls = PD_CLS_SUBMIT;
        if (!strcmp(b, "cuMemcpyDtoH"))
            *kind = PD_K_DTOH;
        else if (!strcmp(b, "cuMemcpyHtoD") || !strcmp(b, "cuMemcpyHtoDAsync") || !strcmp(b, "cuMemcpy")
                 || !strcmp(b, "cuMemcpyAsync"))
            *kind = PD_K_HTOD;
    } else if (!strcmp(b, "cuCtxSynchronize")) {
        *cls = PD_CLS_SYNC;
        *kind = PD_K_CTX_SYNC;
    } else if (!strcmp(b, "cuStreamSynchronize")) {
        *cls = PD_CLS_SYNC;
        *kind = PD_K_STREAM_SYNC;
    } else if (!strcmp(b, "cuEventSynchronize")) {
        *cls = PD_CLS_SYNC;
        *kind = PD_K_EVENT_SYNC;
    } else if (!strcmp(b, "cuEventRecord") || !strcmp(b, "cuEventRecordWithFlags")) {
        *cls = PD_CLS_EVENT;
        *kind = PD_K_EVENT_RECORD;
    } else if (!strcmp(b, "cuEventElapsedTime")) {
        *cls = PD_CLS_EVENT;
        *kind = PD_K_EVENT_ELAPSED;
    } else if (!strcmp(b, "cuEventCreate")) {
        *cls = PD_CLS_EVENT;
        *kind = PD_K_EVENT_CREATE;
    } else if (!strcmp(b, "cuEventDestroy")) {
        *cls = PD_CLS_EVENT;
        *kind = PD_K_EVENT_DESTROY;
    } else if (!strcmp(b, "cuEventQuery") || !strcmp(b, "cuStreamQuery") || !strcmp(b, "cuStreamWaitEvent")) {
        *cls = PD_CLS_EVENT;
    } else if (!strcmp(b, "cuCtxSetCurrent") || !strcmp(b, "cuCtxPushCurrent")) {
        *cls = PD_CLS_CTX;
        *kind = PD_K_CTX_SET;
    } else if (!strcmp(b, "cuDevicePrimaryCtxRetain") || !strcmp(b, "cuCtxCreate")) {
        *cls = PD_CLS_CTX;
        *kind = PD_K_CTX_CREATE;
    } else if (!strcmp(b, "cuCtxDestroy")) {
        *cls = PD_CLS_CTX;
        *kind = PD_K_CTX_DESTROY;
    } else if (!strcmp(b, "cuMemAlloc")) {
        *cls = PD_CLS_ALLOC;
#ifdef PD_ALLOC_HOOK
    } else if (!strcmp(b, "cuMemFree")) {
        *cls = PD_CLS_FREE;
#endif
    }
}

/* Walk the dynamic symbol table of a loaded library. Returns the number of functions seen, -1 on error. */
static int pd_enum_exports(void *handle, void (*cb)(const char *name, void *addr))
{
    struct link_map *lm = NULL;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) != 0 || !lm || !lm->l_ld)
        return -1;
    const ElfW(Sym) *symtab = NULL;
    const char *strtab = NULL;
    const uint32_t *gnu = NULL, *sysv = NULL;
    uintptr_t base = (uintptr_t)lm->l_addr;
    for (const ElfW(Dyn) *d = lm->l_ld; d->d_tag != DT_NULL; d++) {
        uintptr_t p = (uintptr_t)d->d_un.d_ptr;
        if (p < base)                /* the C library may or may not have relocated the entry in place */
            p += base;
        if (d->d_tag == DT_SYMTAB)
            symtab = (const void *)p;
        else if (d->d_tag == DT_STRTAB)
            strtab = (const void *)p;
        else if (d->d_tag == DT_GNU_HASH)
            gnu = (const void *)p;
        else if (d->d_tag == DT_HASH)
            sysv = (const void *)p;
    }
    if (!symtab || !strtab)
        return -1;
    size_t nsym = 0;
    if (sysv) {
        nsym = sysv[1];
    } else if (gnu) {
        uint32_t nbuckets = gnu[0], symoffset = gnu[1], bloom = gnu[2];
        const uint32_t *buckets = gnu + 4 + bloom * (sizeof(ElfW(Addr)) / 4);
        const uint32_t *chain = buckets + nbuckets;
        uint32_t last = 0;
        for (uint32_t i = 0; i < nbuckets; i++)
            if (buckets[i] > last)
                last = buckets[i];
        if (last < symoffset) {
            nsym = symoffset;
        } else {
            while (!(chain[last - symoffset] & 1))
                last++;
            nsym = (size_t)last + 1;
        }
    }
    int n = 0;
    for (size_t i = 0; i < nsym; i++) {
        const ElfW(Sym) *s = &symtab[i];
        if (ELF64_ST_TYPE(s->st_info) != STT_FUNC || s->st_shndx == SHN_UNDEF || !s->st_value)
            continue;
        cb(strtab + s->st_name, (void *)(base + s->st_value));
        n++;
    }
    return n;
}

static void pd_add_export(const char *name, void *addr)
{
    if (!(name[0] == 'c' && name[1] == 'u' && name[2] >= 'A' && name[2] <= 'Z'))
        return;
    if (!strcmp(name, "cuGetProcAddress") || !strcmp(name, "cuGetProcAddress_v2"))
        return;                              /* wrapped by hand below */
    unsigned char cls, kind;
    pd_classify(name, &cls, &kind);
#ifndef PD_WRAP_ALL
    if (cls == PD_CLS_OTHER)
        return;
#else
    if (pd_has_prefix(name, "cuTexRef"))    /* the only driver calls with float arguments */
        return;
#endif
    if (strlen(name) >= sizeof pd_slots[0].name) {
        pd_log("name too long, not wrapped: %s", name);
        return;
    }
    for (int i = 0; i < pd_nslot; i++)
        if (pd_slots[i].real == addr)       /* two names, one function */
            return;
    if (pd_nslot >= PD_NSLOT) {
        pd_log("wrapper pool full, not wrapped: %s", name);
        return;
    }
    struct pd_slot *s = &pd_slots[pd_nslot];
    s->real = addr;
    s->wrap = pd_pool[pd_nslot];
    s->cls = cls;
    s->kind = kind;
    s->index = (unsigned short)pd_nslot;
    snprintf(s->name, sizeof s->name, "%s", name);
    pd_nslot++;
}

static void pd_role_ready(void);

/* Returns 1 once the driver library is loaded and the tables are built. */
static int pd_prepare(void)
{
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int st = __atomic_load_n(&pd_ready, __ATOMIC_ACQUIRE);
    if (st)
        return st > 0;
    pthread_mutex_lock(&mu);
    if (!pd_ready) {
        void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);   /* NULL while it is not loaded */
        if (!h) {
            pthread_mutex_unlock(&mu);
            return 0;
        }
        pd_cuda_handle = h;
        int n = pd_enum_exports(h, pd_add_export);
        /* the table we read must agree with the dynamic linker on a function we always wrap */
        void *probe = pd_own("cuLaunchKernel");
        int ok = 0;
        for (int i = 0; n > 0 && probe && i < pd_nslot; i++)
            if (pd_slots[i].real == probe)
                ok = 1;
        if (!ok) {
            static const char msg[] = "paod: could not read the driver's export table; running without interposition\n";
            if (write(2, msg, sizeof msg - 1) < 0) {
            }
            pd_nslot = 0;
            __atomic_store_n(&pd_ready, -1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&mu);
            return 0;
        }
        iosr_gpa = pd_own("cuGetProcAddress");
        iosr_gpa2 = pd_own("cuGetProcAddress_v2");
        pd_cuCtxGetCurrent = pd_own("cuCtxGetCurrent");
        pd_cuCtxGetDevice = pd_own("cuCtxGetDevice");
        pd_cuDeviceGetUuid = pd_own("cuDeviceGetUuid_v2");
        if (!pd_cuDeviceGetUuid)
            pd_cuDeviceGetUuid = pd_own("cuDeviceGetUuid");
        pd_cuCtxSetCurrent = pd_own("cuCtxSetCurrent");
        pd_cuCtxSynchronize = pd_own("cuCtxSynchronize");
        pd_log("driver library found: %d exported functions, %d wrapped", n, pd_nslot);
        pd_role_ready();
        __atomic_store_n(&pd_ready, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&mu);
    return pd_ready > 0;
}

static int iosw_gpa(const char *symbol, void **pfn, int version, unsigned long long flags);
static int iosw_gpa2(const char *symbol, void **pfn, int version, unsigned long long flags, void *status);

/* `real` came out of a lookup for `asked`. Return what the caller should get. */
static void *pd_substitute(void *real, const char *asked, int version, int via)
{
    void *out = real;
    int idx = -1;
    if (real == (void *)iosr_gpa) {
        out = (void *)iosw_gpa;
    } else if (real == (void *)iosr_gpa2) {
        out = (void *)iosw_gpa2;
    } else {
        for (int i = 0; i < pd_nslot; i++)
            if (pd_slots[i].real == real) {
                out = pd_slots[i].wrap;
                idx = i;
                break;
            }
    }
#ifdef PD_LOOKUP_HOOK
    PD_LOOKUP_HOOK(asked, version, via, real, idx);
#endif
    (void)idx;
    return out;
}

static int iosw_gpa(const char *symbol, void **pfn, int version, unsigned long long flags)
{
    int r = iosr_gpa(symbol, pfn, version, flags);
    if (r == 0 && pfn && *pfn)
        *pfn = pd_substitute(*pfn, symbol, version, 1);
    return r;
}

static int iosw_gpa2(const char *symbol, void **pfn, int version, unsigned long long flags, void *status)
{
    int r = iosr_gpa2(symbol, pfn, version, flags, status);
    if (r == 0 && pfn && *pfn)
        *pfn = pd_substitute(*pfn, symbol, version, 2);
    return r;
}

static void *pd_dlsym_cu(void *handle, const char *name)
{
    void *real = pd_real_dlsym(handle, name);
    if (!real || !pd_prepare())
        return real;
    return pd_substitute(real, name, 0, 0);
}

/* The interposed dlsym. Names that are not driver functions take the tail call, so the C library
 * still sees the original caller (RTLD_NEXT keeps its meaning). */
__attribute__((visibility("default"))) void *dlsym(void *handle, const char *name)
{
    if (pd_unlikely(!__atomic_load_n(&pd_real_dlsym, __ATOMIC_ACQUIRE)))
        pd_init_real_dlsym();
    /* driver functions are named cu<Capital>...; cublas*, cudnn*, curl_* and the like are not ours */
    if (name && name[0] == 'c' && name[1] == 'u' && name[2] >= 'A' && name[2] <= 'Z' && !pd_disabled)
        return pd_dlsym_cu(handle, name);
    return pd_real_dlsym(handle, name);
}

/* ---- contexts ------------------------------------------------------------------------------ */
#define PD_MAX_CTX 16
struct pd_ctxent {
    void *ctx;
    int att;                         /* role-defined; -1 = card not managed */
    int dead;
    char uuid[48];                   /* "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" */
};
static struct pd_ctxent pd_ctx[PD_MAX_CTX];
static int pd_nctx;
static pthread_mutex_t pd_ctx_mu = PTHREAD_MUTEX_INITIALIZER;
static PD_TLS void *pd_tls_ctx;    /* last context this thread reported */
static PD_TLS int pd_tls_checked;

static void pd_role_ctx_added(int idx);

static void pd_fmt_uuid(char *out, size_t n, const unsigned char *b)
{
    snprintf(out, n, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

/* ctx is current on the calling thread. */
static void pd_ctx_seen(void *ctx)
{
    if (!ctx || ctx == pd_tls_ctx)
        return;
    pd_tls_ctx = ctx;
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++)
        if (pd_ctx[i].ctx == ctx && !pd_ctx[i].dead) {
            pthread_mutex_unlock(&pd_ctx_mu);
            return;
        }
    if (pd_nctx < PD_MAX_CTX) {
        struct pd_ctxent *e = &pd_ctx[pd_nctx];
        memset(e, 0, sizeof *e);
        e->ctx = ctx;
        e->att = -1;
        int dev = -1;
        unsigned char id[16];
        if (pd_cuCtxGetDevice && pd_cuDeviceGetUuid && pd_cuCtxGetDevice(&dev) == 0
            && pd_cuDeviceGetUuid(id, dev) == 0)
            pd_fmt_uuid(e->uuid, sizeof e->uuid, id);
        pd_log("context %p on %s", ctx, e->uuid[0] ? e->uuid : "(unknown card)");
        int idx = pd_nctx;
        __atomic_store_n(&pd_nctx, pd_nctx + 1, __ATOMIC_RELEASE);
        pd_role_ctx_added(idx);
    }
    pthread_mutex_unlock(&pd_ctx_mu);
}

static void pd_ctx_gone(void *ctx)
{
    pthread_mutex_lock(&pd_ctx_mu);
    for (int i = 0; i < pd_nctx; i++)
        if (pd_ctx[i].ctx == ctx)
            pd_ctx[i].dead = 1;
    pthread_mutex_unlock(&pd_ctx_mu);
}

/* First driver call of a thread: learn the context it already has (set before we could see it). */
static inline void pd_thread_check(void)
{
    if (pd_unlikely(!pd_tls_checked)) {
        pd_tls_checked = 1;
        void *c = NULL;
        if (pd_cuCtxGetCurrent && pd_cuCtxGetCurrent(&c) == 0 && c)
            pd_ctx_seen(c);
    }
}

/* Hook for the CTX class: learn contexts as they are made current, forget destroyed ones. */
static inline void pd_ctx_hook(const struct pd_slot *s, pd_w a0, int r)
{
    if (r != 0)
        return;
    if (s->kind == PD_K_CTX_SET)
        pd_ctx_seen((void *)a0);
    else if (s->kind == PD_K_CTX_DESTROY)
        pd_ctx_gone((void *)a0);
}

#endif
