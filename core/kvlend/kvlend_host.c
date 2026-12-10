#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* kvlend_host.c -- libpaod_kvlend.so: lending a serving engine's free KV-cache memory to burst tests.
 *
 * Preloaded into the serving engine (after libpaod_host.so when started by paod-run --host); the engine itself
 * is not changed: no code, configuration or argument of it. Device memory of the engine is made of separately mapped
 * physical chunks (KV_VMM_CHUNK_MB, default 8 MiB; the part of a size that is not a whole number of them in 2 MiB chunks,
 * the driver's granularity), so that a part of it can be unmapped
 * and its memory given to another process, and mapped again later at the same addresses (CUDA graphs and pointers stay
 * valid). Nothing is copied. Two ways memory reaches the engine, both covered:
 *   cuMemAlloc of at least KV_VMM_MIN_MB (default 32 MiB): answered with a reserved range backed by chunks;
 *   the engine's own virtual-memory calls (vLLM >= 0.34 keeps its KV cache in a reserved range it maps itself;
 *   SGLang has a similar arena): cuMemCreate is answered with a handle of this library made of chunks, cuMemMap maps
 *   the chunks, cuMemUnmap, cuMemRelease, cuMemAddressFree, cuMemSetAccess, cuMemRetainAllocationHandle,
 *   cuMemGetAllocationPropertiesFromHandle and cuMemExportToShareableHandle follow (KV_VMM_HOOK_NATIVE=0: off).
 * The adapter inside the engine (kvlend/adapter) decides which parts: KV blocks the engine has free.
 *
 * Installed for the whole node (listed in /etc/ld.so.preload after libpaod_host.so, by root), the library is in
 * every process and acts only where it should: not at all in a burst test the daemon started (PAOD_ROLE=guest or
 * PAOD_GPU set), and memory is made of chunks only on cards the daemon lends from, marked by the directory
 * <gate dir>/kvlend-<GPU UUID> (gate dir: $PAOD_DIR or /dev/shm/paod-gate, as for libpaod_host.so).
 * In a Python process on such a node (a card marked kvlend-<UUID> or trainlend-<UUID>) it puts the adapter's directory
 * in front of PYTHONPATH before the interpreter starts (PAOD_KVLEND_AUTO=1 tells the adapter to find its control
 * directory by the card it runs on).
 * Started by paod-run --host --kv-lend (PAOD_KVLEND_DIR set), it acts on every card of the process.
 *
 * Calls (ctypes, from the adapter; any thread):
 *   kv_vmm_capture_context()                 remember the calling thread's context (once, from the engine thread)
 *   kv_vmm_punch_ranges(va[], len[], n)      unmap every chunk lying wholly inside one of the ranges; bytes freed
 *   kv_vmm_refill_ranges(va[], len[], n, &bytes)  map fresh memory under every hole touching the ranges; all or
 *                                            nothing: 0; -2 when the card does not have the memory (nothing touched,
 *                                            try again); -1 after undoing what the call mapped (a driver error)
 *   kv_vmm_punch_blocks / kv_vmm_refill_blocks(base, stride, ids, n[, &bytes])   the same for blocks
 *                                            [base + id * stride, + stride)
 *   kv_vmm_refill_all(&bytes), kv_vmm_punch_range(va, len), kv_vmm_refill_range(va, len, &bytes)
 *   kv_vmm_chunk_at(va)                      chunk size of the memory at va (0: not made of chunks)
 *   kv_vmm_lend_dir(buf, n)                  the lending directory of the calling thread's card; 1 if it lends
 *   kv_vmm_train_mode(dir)                   a training process gave memory away: an allocation that then fails for
 *                                            lack of memory asks the daemon for it (<dir>/need) and waits for it
 *   kv_vmm_holes_in(va, len)                 bytes unmapped by this library inside the range
 *   kv_vmm_regions_in(va, len, base[], size[], chunk[], max)   the regions (and their chunk sizes) over a range
 *   kv_vmm_largest_region(&base, &size), kv_vmm_stats(out[4])
 * Environment: KV_VMM_CHUNK_MB (8; a power of two, at least 2), KV_VMM_MIN_MB (32), KV_VMM_REFILL_RESERVE_MB (memory a refill
 * leaves free, 64), KV_VMM_HOOK_NATIVE (1), KV_VMM_LOG=file (a line per region made or freed).
 *
 * Rules: a refill is all or nothing; every mapping is unmapped by its own call, with the result checked; a region
 * with holes is freed chunk by chunk; the calls work from a helper thread and in batches. The engine's own
 * virtual-memory calls are intercepted as well: the driver's own handles are kept per chunk, so a handle mapped while still in use elsewhere is refused instead of
 * being backed by new memory; a handle counts references (cuMemRetainAllocationHandle); cuMemSetAccess over a range
 * with lent holes sets the mapped parts only (vLLM grants access per mapped run, holes included); the property
 * struct is copied at its real size (32 bytes); a refill that runs out of memory half way reports -2; the lock is
 * released between pieces of a long punch or refill, so that an allocation of the engine never waits seconds.
 */
#define API __attribute__((visibility("default")))

typedef uint64_t CUdeviceptr;
typedef uint64_t CUmemGenericAllocationHandle;
typedef int CUresult;

#define CU_OK 0
#define CU_INVALID_VALUE 1
#define CU_OUT_OF_MEMORY 2
#define CU_NOT_SUPPORTED 801

#define MAX_REGIONS 8192
#define MAX_NAT 16384
#define NAT_TAG  0x4B564E4154000000ULL       /* handles of this library: "KVNAT" in the high bytes, slot below */
#define NAT_MASK 0xFFFFFFFFFF000000ULL
#define IS_NAT(h) (((uint64_t)(h) & NAT_MASK) == NAT_TAG)
#define NAT_IDX(h) ((int)((uint64_t)(h) & ~NAT_MASK))
#define YIELD_CHUNKS 64                       /* a long punch or refill lets the engine's allocations in this often */

static unsigned g_shift = 23;                 /* KV_VMM_CHUNK_MB (default 8 MiB; tails of 2 MiB) */
static size_t g_min_vmm = 32ull << 20;        /* KV_VMM_MIN_MB */
static size_t g_refill_reserve = 64ull << 20; /* KV_VMM_REFILL_RESERVE_MB */
static int g_native = 1;                      /* KV_VMM_HOOK_NATIVE */
static int g_env_read, g_table_full_said, g_nat_full_said, g_alias_said, g_export_said;
static const char *g_log_path;
static unsigned long g_unmap_errors;

struct cu_mem_prop {                          /* CUmemAllocationProp of cuda.h */
    int type;
    int handle_types;
    int loc_type;
    int loc_id;
    void *win32;
    unsigned char alloc_flags[8];
};
_Static_assert(sizeof(struct cu_mem_prop) == 32, "CUmemAllocationProp is 32 bytes");

struct cu_mem_access_desc {
    int loc_type;
    int loc_id;
    int flags;
};

/* One mapping made of chunks: either the answer to a cuMemAlloc (nat < 0), or one cuMemMap of a handle of this
 * library (nat = its slot, nat_off = the handle's first chunk mapped here). h[c] == 0: chunk c is punched. */
struct vmm_region {
    uint64_t base, alloc_base;                /* alloc_base: the cuMemAlloc pointer (its large and its 2 MiB part) */
    size_t req_size, aligned_size, n_chunks, nat_off, alloc_size;
    unsigned shift;
    int dev, nat;
    struct cu_mem_prop prop;
    CUmemGenericAllocationHandle *h;
};

/* A handle of this library: the driver handles of its chunks while they are not mapped (sub), whether a chunk is
 * covered by a live mapping (mapped), references (cuMemCreate and every cuMemRetainAllocationHandle add one).
 * Chunks 0 .. n_big-1 are (1 << shift) bytes, the rest 2 MiB: a size that is not a whole number of large chunks
 * keeps large chunks for its bulk (fewer driver calls when lent memory comes back) and 2 MiB ones for its tail. */
struct nat_handle {
    int in_use, refs, dev, mapped_regions;
    unsigned shift;
    size_t size, n_chunks, n_big;
    struct cu_mem_prop prop;
    CUmemGenericAllocationHandle *sub;
    unsigned char *mapped;
};

#define SMALL_SHIFT 21

static uint64_t unit_off(const struct nat_handle *nh, size_t k) {
    return k < nh->n_big ? (uint64_t)k << nh->shift
                         : ((uint64_t)nh->n_big << nh->shift) + ((uint64_t)(k - nh->n_big) << SMALL_SHIFT);
}

static size_t unit_bytes(const struct nat_handle *nh, size_t k) {
    return 1ull << (k < nh->n_big ? nh->shift : SMALL_SHIFT);
}

/* the chunk starting at byte `off` of the handle (n_chunks for its end); -1 when no chunk starts there */
static long unit_at(const struct nat_handle *nh, uint64_t off) {
    uint64_t big_end = (uint64_t)nh->n_big << nh->shift;
    if (off < big_end) return (off & ((1ull << nh->shift) - 1)) ? -1 : (long)(off >> nh->shift);
    uint64_t rem = off - big_end;
    if (rem & ((1ull << SMALL_SHIFT) - 1)) return -1;
    size_t k = nh->n_big + (rem >> SMALL_SHIFT);
    return k <= nh->n_chunks ? (long)k : -1;
}

static struct vmm_region g_regs[MAX_REGIONS];
static int g_hi;                              /* slots in use are below this */
static struct nat_handle g_nat[MAX_NAT];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

static void *(*real_dlsym)(void *, const char *);
static CUresult (*real_gpa)(const char *, void **, int, uint64_t);
static CUresult (*real_gpa2)(const char *, void **, int, uint64_t, void *);
static CUresult (*real_alloc_v1)(CUdeviceptr *, size_t);
static CUresult (*real_alloc_v2)(CUdeviceptr *, size_t);
static CUresult (*real_free_v1)(CUdeviceptr);
static CUresult (*real_free_v2)(CUdeviceptr);
static CUresult (*real_cuCtxGetDevice)(int *);
static CUresult (*real_cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
static CUresult (*real_cuMemAddressFree)(CUdeviceptr, size_t);
static CUresult (*real_cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const void *, unsigned long long);
static CUresult (*real_cuMemRelease)(CUmemGenericAllocationHandle);
static CUresult (*real_cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
static CUresult (*real_cuMemUnmap)(CUdeviceptr, size_t);
static CUresult (*real_cuMemSetAccess)(CUdeviceptr, size_t, const void *, size_t);
static CUresult (*real_cuMemGetInfo)(size_t *, size_t *);
static CUresult (*real_cuMemGetInfo_v1)(size_t *, size_t *);
static CUresult (*real_cuCtxGetCurrent)(void **);
static CUresult (*real_cuCtxSetCurrent)(void *);
static CUresult (*real_cuCtxSynchronize)(void);
static CUresult (*real_cuMemRetain)(CUmemGenericAllocationHandle *, void *);
static CUresult (*real_cuMemGetProps)(void *, CUmemGenericAllocationHandle);
static CUresult (*real_cuMemExport)(void *, CUmemGenericAllocationHandle, int, unsigned long long);
static void *g_ctx;                           /* the engine's context, for calls from a helper thread */

static void kv_log(const char *what, int slot, size_t bytes) {
    if (!g_log_path || !*g_log_path) return;
    char b[96];
    int n = snprintf(b, sizeof b, "%d %s slot=%d %zu\n", (int)getpid(), what, slot, bytes);
    int fd = open(g_log_path, O_WRONLY | O_APPEND | O_CREAT, 0644);
    if (fd < 0) return;
    if (n > 0 && write(fd, b, (size_t)n) < 0) {}
    close(fd);
}

static void init_dlsym(void) {
    if (__atomic_load_n(&real_dlsym, __ATOMIC_ACQUIRE)) return;
    void *p = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!p) p = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    __atomic_store_n(&real_dlsym, p, __ATOMIC_RELEASE);
}

static void read_env(void) {
    if (g_env_read) return;
    const char *e = getenv("KV_VMM_MIN_MB");
    if (e && *e) g_min_vmm = (size_t)strtoull(e, NULL, 10) << 20;
    e = getenv("KV_VMM_REFILL_RESERVE_MB");
    if (e && *e) g_refill_reserve = (size_t)strtoull(e, NULL, 10) << 20;
    e = getenv("KV_VMM_CHUNK_MB");
    if (e && *e) {
        unsigned long mb = strtoul(e, NULL, 10);
        for (unsigned s = 21; s <= 30; s++)
            if ((1ul << (s - 20)) == mb) g_shift = s;
    }
    e = getenv("KV_VMM_HOOK_NATIVE");
    if (e && *e) g_native = atoi(e);
    g_log_path = getenv("KV_VMM_LOG");
    g_env_read = 1;
}

static int resolve_vmm(void) {
    if (__atomic_load_n(&real_cuMemSetAccess, __ATOMIC_ACQUIRE)) return 1;
    init_dlsym();
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) return 0;
    read_env();
    real_alloc_v1 = real_dlsym(h, "cuMemAlloc");
    real_alloc_v2 = real_dlsym(h, "cuMemAlloc_v2");
    real_free_v1  = real_dlsym(h, "cuMemFree");
    real_free_v2  = real_dlsym(h, "cuMemFree_v2");
    real_cuCtxGetDevice = real_dlsym(h, "cuCtxGetDevice");
    real_cuMemAddressReserve = real_dlsym(h, "cuMemAddressReserve");
    real_cuMemAddressFree = real_dlsym(h, "cuMemAddressFree");
    real_cuMemCreate = real_dlsym(h, "cuMemCreate");
    real_cuMemRelease = real_dlsym(h, "cuMemRelease");
    real_cuMemMap = real_dlsym(h, "cuMemMap");
    real_cuMemUnmap = real_dlsym(h, "cuMemUnmap");
    real_gpa = real_dlsym(h, "cuGetProcAddress");
    real_gpa2 = real_dlsym(h, "cuGetProcAddress_v2");
    real_cuMemGetInfo = real_dlsym(h, "cuMemGetInfo_v2");
    real_cuMemGetInfo_v1 = real_dlsym(h, "cuMemGetInfo");
    real_cuCtxGetCurrent = real_dlsym(h, "cuCtxGetCurrent");
    real_cuCtxSetCurrent = real_dlsym(h, "cuCtxSetCurrent");
    real_cuCtxSynchronize = real_dlsym(h, "cuCtxSynchronize");
    real_cuMemRetain = real_dlsym(h, "cuMemRetainAllocationHandle");
    real_cuMemGetProps = real_dlsym(h, "cuMemGetAllocationPropertiesFromHandle");
    real_cuMemExport = real_dlsym(h, "cuMemExportToShareableHandle");
    void *sa = real_dlsym(h, "cuMemSetAccess");
    __atomic_store_n(&real_cuMemSetAccess, sa, __ATOMIC_RELEASE);
    return sa != NULL;
}

static CUresult plain_alloc(CUdeviceptr *dptr, size_t n) { return (real_alloc_v2 ? real_alloc_v2 : real_alloc_v1)(dptr, n); }

static int mem_free(size_t *fr);

/* ---- a training process that gave its cached memory to a burst test (set by the training hook, train_lend.py) */
static char g_train_dir[512];
static uint64_t g_need_seq;

API void kv_vmm_train_mode(const char *dir) { snprintf(g_train_dir, sizeof g_train_dir, "%s", dir ? dir : ""); }

/* An allocation failed for lack of memory in a process that gave memory away: tell the daemon (<dir>/need: pid,
 * sequence, bytes; atomic rename), which stops the burst tests on that card at once, and wait until the card has the
 * memory (2 ms steps, at most KV_VMM_NEED_WAIT_S, default 30 s). The caller then tries once more. */
static void wait_for_memory(size_t bytes) {
    if (!g_train_dir[0]) return;
    char tmp[600], path[600], b[96];
    uint64_t seq = __atomic_add_fetch(&g_need_seq, 1, __ATOMIC_RELAXED);
    snprintf(path, sizeof path, "%s/need", g_train_dir);
    snprintf(tmp, sizeof tmp, "%s/need.tmp.%d", g_train_dir, (int)getpid());
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd >= 0) {
        int n = snprintf(b, sizeof b, "%d %llu %zu\n", (int)getpid(), (unsigned long long)seq, bytes);
        if (n > 0 && write(fd, b, (size_t)n) < 0) {}
        close(fd);
        if (rename(tmp, path) != 0) unlink(tmp);
    }
    const char *e = getenv("KV_VMM_NEED_WAIT_S");
    long ms = (e && *e) ? (long)(atof(e) * 1000) : 30000;
    struct timespec ts = {0, 2000000};
    for (long t = 0; t < ms; t += 2) {
        size_t fr = 0;
        if (mem_free(&fr) && fr >= bytes + (64ull << 20)) break;
        nanosleep(&ts, NULL);
    }
    unlink(path);                             /* answered (or given up on): nobody needs to act on it any more */
}

/* ---- where the library acts */
static int g_proc = -1;                       /* -1 not decided, 0 a burst test or switched off: pass everything on */
static signed char g_dev_lends[64];           /* per device ordinal: 0 not known, 1 lends, -1 does not */
static CUresult (*real_cuDeviceGetUuid)(unsigned char *, int);

static int proc_acts(void) {
    if (g_proc >= 0) return g_proc;
    const char *r = getenv("PAOD_ROLE"), *g = getenv("PAOD_GPU"), *off = getenv("KV_VMM_OFF");
    g_proc = !((r && !strcmp(r, "guest")) || (g && *g) || (off && *off == '1'));
    return g_proc;
}

static const char *gate_dir(void) {
    const char *d = getenv("PAOD_DIR");
    return (d && *d) ? d : "/dev/shm/paod-gate";
}

/* does device `dev` (an ordinal of this process) lend? started by the launcher: every card; installed for the node:
 * the cards marked by <gate dir>/kvlend-<UUID> */
static int dev_lends(int dev) {
    if (!proc_acts()) return 0;
    const char *e = getenv("PAOD_KVLEND_DIR");
    if (e && *e) return 1;
    if (dev < 0 || dev >= 64) return 0;
    if (g_dev_lends[dev]) return g_dev_lends[dev] > 0;
    unsigned char u[16];
    int ok = 0;
    if (!real_cuDeviceGetUuid && real_dlsym) {
        void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (h) real_cuDeviceGetUuid = real_dlsym(h, "cuDeviceGetUuid");
    }
    if (real_cuDeviceGetUuid && real_cuDeviceGetUuid(u, dev) == CU_OK) {
        char path[512];
        snprintf(path, sizeof path, "%s/kvlend-GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", gate_dir(),
                 u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        struct stat st;
        ok = stat(path, &st) == 0 && S_ISDIR(st.st_mode);
    }
    g_dev_lends[dev] = ok ? 1 : -1;
    return ok;
}

/* installed for the node: a Python process gets the adapter in front of PYTHONPATH (before the interpreter reads it),
 * when the node lends from any card */
__attribute__((constructor)) static void kv_ctor(void) {
    if (!proc_acts() || getenv("PAOD_KVLEND_DIR") || getenv("PAOD_KVLEND_NO_PY")) return;
    char exe[512];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) return;
    exe[n] = 0;
    const char *b = strrchr(exe, '/');
    b = b ? b + 1 : exe;
    if (strncmp(b, "python", 6) != 0) return;
    DIR *dp = opendir(gate_dir());
    if (!dp) return;
    int any = 0;
    struct dirent *de;
    while (!any && (de = readdir(dp)) != NULL) any = !strncmp(de->d_name, "kvlend-", 7) || !strncmp(de->d_name, "trainlend-", 10);
    closedir(dp);
    if (!any) return;
    Dl_info di;
    if (!dladdr((void *)kv_ctor, &di) || !di.dli_fname) return;
    char lib[512], ad[600], probe[700];
    snprintf(lib, sizeof lib, "%s", di.dli_fname);
    char *sl = strrchr(lib, '/');
    if (!sl) return;
    *sl = 0;
    const char *cand[2] = {"%s/../kvlend/adapter", "%s/kvlend-adapter"};   /* the source tree; an installed layout */
    int found = 0;
    for (int i = 0; i < 2 && !found; i++) {
        snprintf(ad, sizeof ad, cand[i], lib);
        snprintf(probe, sizeof probe, "%s/sitecustomize.py", ad);
        found = access(probe, R_OK) == 0;
    }
    if (!found) return;
    const char *pp = getenv("PYTHONPATH");
    if (pp && strstr(pp, ad)) return;
    size_t len = strlen(ad) + (pp ? strlen(pp) : 0) + 2;
    char *np = malloc(len);
    if (!np) return;
    snprintf(np, len, "%s%s%s", ad, (pp && *pp) ? ":" : "", (pp && *pp) ? pp : "");
    setenv("PYTHONPATH", np, 1);
    setenv("PAOD_KVLEND_AUTO", "1", 1);
    free(np);
}

static int mem_free(size_t *fr) {
    size_t tot = 0;
    CUresult (*gi)(size_t *, size_t *) = real_cuMemGetInfo ? real_cuMemGetInfo : real_cuMemGetInfo_v1;
    return gi && gi(fr, &tot) == 0;
}

static int reg_slot_locked(void) {
    for (int i = 0; i < MAX_REGIONS; i++)
        if (!g_regs[i].base) {
            if (i >= g_hi) g_hi = i + 1;
            return i;
        }
    if (!g_table_full_said) {                 /* say it once instead of silently giving plain memory */
        g_table_full_said = 1;
        fprintf(stderr, "kv_vmm: region table full (%d): later memory cannot be lent\n", MAX_REGIONS);
    }
    return -1;
}

static int reg_at_locked(uint64_t va) {       /* the region containing va, or -1 */
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (r->base && va >= r->base && va < r->base + r->aligned_size) return i;
    }
    return -1;
}

static void dev_prop(struct cu_mem_prop *p, int dev) {
    memset(p, 0, sizeof *p);
    p->type = 1;                              /* CU_MEM_ALLOCATION_TYPE_PINNED */
    p->loc_type = 1;                          /* CU_MEM_LOCATION_TYPE_DEVICE */
    p->loc_id = dev;
}

/* create one chunk and map it at va (no access yet); the driver's result */
static CUresult map_chunk(uint64_t va, size_t cb, const struct cu_mem_prop *prop, CUmemGenericAllocationHandle *out) {
    CUmemGenericAllocationHandle h = 0;
    CUresult rc = real_cuMemCreate(&h, cb, prop, 0);
    if (rc != CU_OK) return rc;
    rc = real_cuMemMap(va, cb, 0, h, 0);
    if (rc != CU_OK) {
        real_cuMemRelease(h);
        return rc;
    }
    *out = h;
    return CU_OK;
}

/* ======================== cuMemAlloc / cuMemFree ======================== */

static CUresult alloc_once(CUdeviceptr *dptr, size_t bytesize) {
    if (!resolve_vmm() || bytesize < g_min_vmm || !proc_acts()) return plain_alloc(dptr, bytesize);
    {
        int d = -1;
        if (real_cuCtxGetDevice(&d) != CU_OK || !dev_lends(d)) return plain_alloc(dptr, bytesize);
    }
    /* 2 MiB-rounded; large chunks for the bulk, 2 MiB ones for the rest (two regions behind one pointer) */
    const size_t a2 = (bytesize + (1ull << SMALL_SHIFT) - 1) & ~((1ull << SMALL_SHIFT) - 1);
    const size_t nb = a2 >> g_shift, ns = (a2 - (nb << g_shift)) >> SMALL_SHIFT;
    const size_t cnt[2] = {nb, ns};
    const unsigned sh[2] = {g_shift, SMALL_SHIFT};
    pthread_mutex_lock(&g_mu);
    int dev = 0, slot[2] = {-1, -1};
    for (int p = 0; p < 2; p++) {
        if (!cnt[p]) continue;
        slot[p] = reg_slot_locked();
        if (slot[p] < 0) break;
        g_regs[slot[p]].base = 1;             /* taken: the next slot search skips it */
    }
    if ((cnt[0] && slot[0] < 0) || (cnt[1] && slot[1] < 0) || real_cuCtxGetDevice(&dev) != CU_OK) {
        for (int p = 0; p < 2; p++)
            if (slot[p] >= 0) g_regs[slot[p]].base = 0;
        pthread_mutex_unlock(&g_mu);
        return plain_alloc(dptr, bytesize);
    }
    CUdeviceptr va = 0;
    if (real_cuMemAddressReserve(&va, a2, 1ull << SMALL_SHIFT, 0, 0) != CU_OK) {
        for (int p = 0; p < 2; p++)
            if (slot[p] >= 0) g_regs[slot[p]].base = 0;
        pthread_mutex_unlock(&g_mu);
        return plain_alloc(dptr, bytesize);
    }
    struct cu_mem_prop prop;
    dev_prop(&prop, dev);
    CUmemGenericAllocationHandle *hs[2] = {NULL, NULL};
    uint64_t at[2] = {va, va + (nb << g_shift)};
    CUresult rc = CU_OK;
    for (int p = 0; p < 2 && rc == CU_OK; p++) {
        if (!cnt[p]) continue;
        hs[p] = calloc(cnt[p], sizeof *hs[p]);
        if (!hs[p]) rc = CU_OUT_OF_MEMORY;
        for (size_t c = 0; rc == CU_OK && c < cnt[p]; c++)
            rc = map_chunk(at[p] + (c << sh[p]), 1ull << sh[p], &prop, &hs[p][c]);
    }
    struct cu_mem_access_desc acc = {1, dev, 3};
    if (rc == CU_OK) rc = real_cuMemSetAccess(va, a2, &acc, 1);   /* one call for the whole range */
    if (rc != CU_OK) {
        for (int p = 0; p < 2; p++) {
            for (size_t j = 0; hs[p] && j < cnt[p]; j++)
                if (hs[p][j]) {
                    real_cuMemUnmap(at[p] + (j << sh[p]), 1ull << sh[p]);
                    real_cuMemRelease(hs[p][j]);
                }
            free(hs[p]);
            if (slot[p] >= 0) g_regs[slot[p]].base = 0;
        }
        real_cuMemAddressFree(va, a2);
        pthread_mutex_unlock(&g_mu);
        return CU_OUT_OF_MEMORY;
    }
    for (int p = 0; p < 2; p++) {
        if (!cnt[p]) continue;
        struct vmm_region *r = &g_regs[slot[p]];
        r->base = at[p];
        r->alloc_base = va;
        r->alloc_size = a2;
        r->aligned_size = cnt[p] << sh[p];
        r->req_size = p == 0 || !cnt[0] ? bytesize : r->aligned_size;
        r->n_chunks = cnt[p];
        r->shift = sh[p];
        r->dev = dev;
        r->nat = -1;
        r->nat_off = 0;
        r->prop = prop;
        r->h = hs[p];
        kv_log("alloc", slot[p], r->aligned_size);
    }
    *dptr = va;
    pthread_mutex_unlock(&g_mu);
    return CU_OK;
}

static CUresult my_cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    CUresult rc = alloc_once(dptr, bytesize);
    if (rc == CU_OUT_OF_MEMORY && g_train_dir[0]) {   /* memory given to a burst test: get it back, then once more */
        wait_for_memory(bytesize);
        rc = alloc_once(dptr, bytesize);
    }
    return rc;
}

static CUresult my_cuMemFree(CUdeviceptr dptr) {
    resolve_vmm();
    /* cuMemFree synchronizes with the work already submitted; cuMemUnmap and cuMemRelease do not. Callers (PyTorch's
     * caching allocator releasing cached blocks) rely on that: a block they free may still be used by queued kernels.
     * So when the pointer is ours, wait for the context's work first, as cuMemFree would. */
    int ours = 0;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; dptr && i < g_hi && !ours; i++)
        ours = g_regs[i].base && g_regs[i].nat < 0 && g_regs[i].alloc_base == dptr;
    pthread_mutex_unlock(&g_mu);
    if (ours && real_cuCtxSynchronize) real_cuCtxSynchronize();
    pthread_mutex_lock(&g_mu);
    size_t total = 0;
    for (int i = 0; dptr && i < g_hi; i++) {  /* the regions of this pointer: its large and its 2 MiB part */
        struct vmm_region *r = &g_regs[i];
        if (!r->base || r->nat >= 0 || r->alloc_base != dptr) continue;
        size_t cb = 1ull << r->shift;
        for (size_t c = 0; c < r->n_chunks; c++)  /* per mapping, holes skipped */
            if (r->h[c]) {
                if (real_cuMemUnmap(r->base + (c << r->shift), cb) != CU_OK) g_unmap_errors++;
                real_cuMemRelease(r->h[c]);
            }
        free(r->h);
        total = r->alloc_size;
        kv_log("free", i, r->aligned_size);
        memset(r, 0, sizeof *r);
    }
    if (total) {
        real_cuMemAddressFree(dptr, total);
        pthread_mutex_unlock(&g_mu);
        return CU_OK;
    }
    pthread_mutex_unlock(&g_mu);
    return (real_free_v2 ? real_free_v2 : real_free_v1)(dptr);
}

/* ======================== the engine's own virtual-memory calls ======================== */

static void nat_free_if_done_locked(int s) {
    struct nat_handle *nh = &g_nat[s];
    if (!nh->in_use || nh->refs > 0 || nh->mapped_regions > 0) return;
    for (size_t c = 0; nh->sub && c < nh->n_chunks; c++)
        if (nh->sub[c]) real_cuMemRelease(nh->sub[c]);
    free(nh->sub);
    free(nh->mapped);
    memset(nh, 0, sizeof *nh);
}

static CUresult create_once(CUmemGenericAllocationHandle *handle, size_t size, const void *prop_ptr,
                             unsigned long long flags);

static CUresult my_cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop_ptr,
                               unsigned long long flags) {
    CUresult rc = create_once(handle, size, prop_ptr, flags);
    if (rc == CU_OUT_OF_MEMORY && g_train_dir[0]) {
        wait_for_memory(size);
        rc = create_once(handle, size, prop_ptr, flags);
    }
    return rc;
}

static CUresult create_once(CUmemGenericAllocationHandle *handle, size_t size, const void *prop_ptr,
                            unsigned long long flags) {
    if (!resolve_vmm() || !g_native || !handle || !prop_ptr || flags != 0)
        return real_cuMemCreate(handle, size, prop_ptr, flags);
    struct cu_mem_prop prop;
    memcpy(&prop, prop_ptr, sizeof prop);
    /* device memory only; memory other processes import (handle types set) only when it is large, so that
     * communication buffers pass untouched */
    if (prop.type != 1 || prop.loc_type != 1 || (prop.handle_types != 0 && size < g_min_vmm) || !dev_lends(prop.loc_id))
        return real_cuMemCreate(handle, size, prop_ptr, flags);
    if (size < (1ull << SMALL_SHIFT) || (size & ((1ull << SMALL_SHIFT) - 1)))
        return real_cuMemCreate(handle, size, prop_ptr, flags);
    const unsigned cs = g_shift;
    const size_t n_big = size >> cs, n = n_big + ((size - (n_big << cs)) >> SMALL_SHIFT);
    pthread_mutex_lock(&g_mu);
    int s = -1;
    for (int i = 0; i < MAX_NAT && s < 0; i++)
        if (!g_nat[i].in_use) s = i;
    if (s < 0) {
        if (!g_nat_full_said) {
            g_nat_full_said = 1;
            fprintf(stderr, "kv_vmm: handle table full (%d): later memory cannot be lent\n", MAX_NAT);
        }
        pthread_mutex_unlock(&g_mu);
        return real_cuMemCreate(handle, size, prop_ptr, flags);
    }
    CUmemGenericAllocationHandle *sub = calloc(n, sizeof *sub);
    unsigned char *mapped = calloc(n, 1);
    CUresult rc = (sub && mapped) ? CU_OK : CU_OUT_OF_MEMORY;
    for (size_t c = 0; rc == CU_OK && c < n; c++)
        rc = real_cuMemCreate(&sub[c], 1ull << (c < n_big ? cs : SMALL_SHIFT), &prop, 0);
    if (rc != CU_OK) {
        for (size_t c = 0; sub && c < n; c++)
            if (sub[c]) real_cuMemRelease(sub[c]);
        free(sub);
        free(mapped);
        pthread_mutex_unlock(&g_mu);
        return rc;
    }
    struct nat_handle *nh = &g_nat[s];
    nh->in_use = 1;
    nh->refs = 1;
    nh->dev = prop.loc_id;
    nh->mapped_regions = 0;
    nh->shift = cs;
    nh->size = size;
    nh->n_chunks = n;
    nh->n_big = n_big;
    nh->prop = prop;
    nh->sub = sub;
    nh->mapped = mapped;
    *handle = (CUmemGenericAllocationHandle)(NAT_TAG | (uint64_t)s);
    pthread_mutex_unlock(&g_mu);
    return CU_OK;
}

static CUresult my_cuMemMap(CUdeviceptr va, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                            unsigned long long flags) {
    resolve_vmm();
    if (!IS_NAT(handle)) return real_cuMemMap(va, size, offset, handle, flags);
    pthread_mutex_lock(&g_mu);
    int s = NAT_IDX(handle);
    struct nat_handle *nh = (s >= 0 && s < MAX_NAT && g_nat[s].in_use) ? &g_nat[s] : NULL;
    long u0 = nh ? unit_at(nh, offset) : -1, u1 = nh ? unit_at(nh, (uint64_t)offset + size) : -1;
    if (!nh || flags != 0 || !size || offset + size > nh->size || u0 < 0 || u1 <= u0 || (va & ((1ull << SMALL_SHIFT) - 1))) {
        pthread_mutex_unlock(&g_mu);
        return CU_INVALID_VALUE;
    }
    for (long k = u0; k < u1; k++)
        if (nh->mapped[k]) {                  /* the same memory at a second address: cannot be given */
            if (!g_alias_said) {
                g_alias_said = 1;
                fprintf(stderr, "kv_vmm: a handle mapped a second time while still mapped: refused\n");
            }
            pthread_mutex_unlock(&g_mu);
            return CU_NOT_SUPPORTED;
        }
    /* one region per chunk size: the large chunks [u0, mid), the 2 MiB tail [mid, u1) */
    const size_t nb = nh->n_big;
    const long mid = u1 < (long)nb ? u1 : (u0 > (long)nb ? u0 : (long)nb);
    const long lo[2] = {u0, mid}, hi[2] = {mid, u1};
    int rs[2] = {-1, -1};
    CUmemGenericAllocationHandle *hs[2] = {NULL, NULL};
    CUresult rc = CU_OK;
    for (int p = 0; p < 2 && rc == CU_OK; p++) {
        if (hi[p] <= lo[p]) continue;
        rs[p] = reg_slot_locked();
        hs[p] = rs[p] >= 0 ? calloc((size_t)(hi[p] - lo[p]), sizeof *hs[p]) : NULL;
        if (!hs[p]) rc = CU_OUT_OF_MEMORY;
        else g_regs[rs[p]].base = 1;          /* taken: the next slot search skips it */
    }
    long k = u0;
    for (; rc == CU_OK && k < u1; k++) {
        int p = k < mid ? 0 : 1;
        CUmemGenericAllocationHandle ch = nh->sub[k];
        int fresh = 0;
        if (!ch) {                            /* lent while mapped before and never given back: new memory */
            rc = real_cuMemCreate(&ch, unit_bytes(nh, (size_t)k), &nh->prop, 0);
            if (rc != CU_OK) break;
            fresh = 1;
        }
        rc = real_cuMemMap(va + (unit_off(nh, (size_t)k) - offset), unit_bytes(nh, (size_t)k), 0, ch, 0);
        if (rc != CU_OK) {
            if (fresh) real_cuMemRelease(ch);
            break;
        }
        hs[p][k - lo[p]] = ch;
        nh->sub[k] = 0;                       /* the mapping holds it now */
    }
    if (rc != CU_OK) {                        /* undo: unmapped again, chunks back to the handle */
        for (long j = u0; j < k; j++) {
            int p = j < mid ? 0 : 1;
            real_cuMemUnmap(va + (unit_off(nh, (size_t)j) - offset), unit_bytes(nh, (size_t)j));
            nh->sub[j] = hs[p][j - lo[p]];
        }
        for (int p = 0; p < 2; p++) {
            if (rs[p] >= 0) g_regs[rs[p]].base = 0;
            free(hs[p]);
        }
        pthread_mutex_unlock(&g_mu);
        return rc;
    }
    for (k = u0; k < u1; k++) nh->mapped[k] = 1;
    for (int p = 0; p < 2; p++) {
        if (hi[p] <= lo[p]) continue;
        struct vmm_region *r = &g_regs[rs[p]];
        r->base = va + (unit_off(nh, (size_t)lo[p]) - offset);
        r->aligned_size = unit_off(nh, (size_t)hi[p]) - unit_off(nh, (size_t)lo[p]);
        r->req_size = r->aligned_size;
        r->n_chunks = (size_t)(hi[p] - lo[p]);
        r->shift = p == 0 ? nh->shift : SMALL_SHIFT;
        r->dev = nh->dev;
        r->nat = s;
        r->nat_off = (size_t)lo[p];
        r->prop = nh->prop;
        r->h = hs[p];
        nh->mapped_regions++;
        kv_log("map", rs[p], r->aligned_size);
    }
    pthread_mutex_unlock(&g_mu);
    return CU_OK;
}

static void unmap_nat_region_locked(int i) {
    struct vmm_region *r = &g_regs[i];
    const size_t cb = 1ull << r->shift;
    struct nat_handle *nh = (r->nat >= 0 && r->nat < MAX_NAT && g_nat[r->nat].in_use) ? &g_nat[r->nat] : NULL;
    for (size_t c = 0; c < r->n_chunks; c++) {
        if (r->h[c]) {
            if (real_cuMemUnmap(r->base + (c << r->shift), cb) != CU_OK) g_unmap_errors++;
            if (nh && nh->refs > 0 && !nh->sub[r->nat_off + c]) nh->sub[r->nat_off + c] = r->h[c];
            else real_cuMemRelease(r->h[c]);
        }
        if (nh) nh->mapped[r->nat_off + c] = 0;
    }
    free(r->h);
    kv_log("unmap", i, r->req_size);
    int s = r->nat;
    memset(r, 0, sizeof *r);
    if (nh) {
        nh->mapped_regions--;
        nat_free_if_done_locked(s);
    }
}

static CUresult my_cuMemUnmap(CUdeviceptr va, size_t size) {
    resolve_vmm();
    const uint64_t end = va + size;
    pthread_mutex_lock(&g_mu);
    int inside = 0;
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (!r->base || r->nat < 0 || r->base >= end || r->base + r->aligned_size <= va) continue;
        if (r->base < va || r->base + r->aligned_size > end) {   /* part of a mapping: the driver refuses it too */
            pthread_mutex_unlock(&g_mu);
            return CU_INVALID_VALUE;
        }
        inside++;
    }
    if (!inside) {
        pthread_mutex_unlock(&g_mu);
        return real_cuMemUnmap(va, size);
    }
    /* the mappings of this library inside the range go; the parts between them belong to the driver */
    uint64_t at = va;
    CUresult rc = CU_OK;
    while (at < end) {
        int best = -1;
        for (int i = 0; i < g_hi; i++) {
            struct vmm_region *r = &g_regs[i];
            if (r->base && r->nat >= 0 && r->base >= at && r->base < end && (best < 0 || r->base < g_regs[best].base))
                best = i;
        }
        uint64_t next = best >= 0 ? g_regs[best].base : end;
        if (next > at && rc == CU_OK) rc = real_cuMemUnmap(at, next - at);
        if (best < 0) break;
        at = g_regs[best].base + g_regs[best].aligned_size;
        unmap_nat_region_locked(best);
    }
    pthread_mutex_unlock(&g_mu);
    return rc;
}

static CUresult my_cuMemRelease(CUmemGenericAllocationHandle handle) {
    resolve_vmm();
    if (!IS_NAT(handle)) return real_cuMemRelease(handle);
    pthread_mutex_lock(&g_mu);
    int s = NAT_IDX(handle);
    struct nat_handle *nh = (s >= 0 && s < MAX_NAT && g_nat[s].in_use) ? &g_nat[s] : NULL;
    if (!nh || nh->refs <= 0) {
        pthread_mutex_unlock(&g_mu);
        return CU_INVALID_VALUE;
    }
    if (--nh->refs == 0) {                    /* chunks not mapped go now; mapped ones when they are unmapped */
        for (size_t c = 0; c < nh->n_chunks; c++)
            if (nh->sub[c]) {
                real_cuMemRelease(nh->sub[c]);
                nh->sub[c] = 0;
            }
        nat_free_if_done_locked(s);
    }
    pthread_mutex_unlock(&g_mu);
    return CU_OK;
}

static CUresult my_cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    resolve_vmm();
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_hi; i++) {          /* mappings left in the range would outlive it */
        struct vmm_region *r = &g_regs[i];
        if (r->base && r->nat >= 0 && r->base >= ptr && r->base + r->aligned_size <= ptr + size)
            unmap_nat_region_locked(i);
    }
    pthread_mutex_unlock(&g_mu);
    return real_cuMemAddressFree(ptr, size);
}

static CUresult my_cuMemRetain(CUmemGenericAllocationHandle *out, void *addr) {
    resolve_vmm();
    pthread_mutex_lock(&g_mu);
    int i = reg_at_locked((uint64_t)addr);
    if (i >= 0 && g_regs[i].nat >= 0 && out) {
        g_nat[g_regs[i].nat].refs++;
        *out = (CUmemGenericAllocationHandle)(NAT_TAG | (uint64_t)g_regs[i].nat);
        pthread_mutex_unlock(&g_mu);
        return CU_OK;
    }
    pthread_mutex_unlock(&g_mu);
    return real_cuMemRetain ? real_cuMemRetain(out, addr) : CU_NOT_SUPPORTED;
}

static CUresult my_cuMemGetProps(void *prop_out, CUmemGenericAllocationHandle handle) {
    resolve_vmm();
    if (IS_NAT(handle)) {
        pthread_mutex_lock(&g_mu);
        int s = NAT_IDX(handle);
        int ok = s >= 0 && s < MAX_NAT && g_nat[s].in_use && prop_out;
        if (ok) memcpy(prop_out, &g_nat[s].prop, sizeof g_nat[s].prop);
        pthread_mutex_unlock(&g_mu);
        return ok ? CU_OK : CU_INVALID_VALUE;
    }
    return real_cuMemGetProps ? real_cuMemGetProps(prop_out, handle) : CU_NOT_SUPPORTED;
}

static CUresult my_cuMemExport(void *out, CUmemGenericAllocationHandle handle, int type, unsigned long long flags) {
    resolve_vmm();
    if (IS_NAT(handle)) {                     /* made of chunks: no single handle to hand to another process */
        if (!g_export_said) {
            g_export_said = 1;
            fprintf(stderr, "kv_vmm: export of memory made of chunks refused (KV_VMM_HOOK_NATIVE=0 keeps it whole)\n");
        }
        return CU_NOT_SUPPORTED;
    }
    return real_cuMemExport ? real_cuMemExport(out, handle, type, flags) : CU_NOT_SUPPORTED;
}

/* cuMemSetAccess over a range that holds lent chunks: the mapped parts only (the driver refuses unmapped ones;
 * vLLM grants access over whole mapped runs as it knows them, lent chunks included) */
static CUresult my_cuMemSetAccess(CUdeviceptr va, size_t size, const void *desc, size_t count) {
    resolve_vmm();
    const uint64_t end = va + size;
    pthread_mutex_lock(&g_mu);
    size_t nh = 0, cap = 0;
    uint64_t *lo = NULL;
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (!r->base || r->base >= end || r->base + r->aligned_size <= va) continue;
        for (size_t c = 0; c < r->n_chunks; c++) {
            uint64_t a = r->base + (c << r->shift);
            if (r->h[c] || a >= end || a + (1ull << r->shift) <= va) continue;
            if (nh == cap) {
                cap = cap ? 2 * cap : 64;
                uint64_t *t = realloc(lo, cap * 2 * sizeof *lo);
                if (!t) {
                    free(lo);
                    pthread_mutex_unlock(&g_mu);
                    return CU_OUT_OF_MEMORY;
                }
                lo = t;
            }
            lo[2 * nh] = a;
            lo[2 * nh + 1] = a + (1ull << r->shift);
            nh++;
        }
    }
    if (!nh) {
        pthread_mutex_unlock(&g_mu);
        return real_cuMemSetAccess(va, size, desc, count);
    }
    for (size_t k = 1; k < nh; k++) {         /* by address */
        uint64_t a = lo[2 * k], b = lo[2 * k + 1];
        size_t j = k;
        while (j > 0 && lo[2 * (j - 1)] > a) {
            lo[2 * j] = lo[2 * (j - 1)];
            lo[2 * j + 1] = lo[2 * (j - 1) + 1];
            j--;
        }
        lo[2 * j] = a;
        lo[2 * j + 1] = b;
    }
    CUresult rc = CU_OK;
    uint64_t at = va;
    for (size_t k = 0; k <= nh && rc == CU_OK; k++) {
        uint64_t hole_lo = k < nh ? (lo[2 * k] > va ? lo[2 * k] : va) : end;
        if (hole_lo > at) rc = real_cuMemSetAccess(at, hole_lo - at, desc, count);
        if (k < nh && lo[2 * k + 1] > at) at = lo[2 * k + 1];
    }
    free(lo);
    pthread_mutex_unlock(&g_mu);
    return rc;
}

/* ======================== lending: punch and refill ======================== */

API int kv_vmm_capture_context(void) {
    resolve_vmm();
    void *c = NULL;
    if (!real_cuCtxGetCurrent || real_cuCtxGetCurrent(&c) != CU_OK || !c) return -1;
    g_ctx = c;
    return 0;
}

static void ensure_ctx(void) {
    void *c = NULL;
    if (!real_cuCtxGetCurrent || !real_cuCtxSetCurrent || !g_ctx) return;
    if (real_cuCtxGetCurrent(&c) == CU_OK && c) return;
    real_cuCtxSetCurrent(g_ctx);
}

/* Unmap the chunks lying wholly inside [*at, hi), in address order, at most `budget` of them; *at is left where
 * the next call goes on (hi when done). Chunk boundaries count from each region's base. A chunk whose unmap fails
 * keeps its memory and stays usable. Caller holds g_mu. */
static size_t punch_locked(uint64_t *at, uint64_t hi, size_t budget) {
    size_t freed = 0, done = 0;
    while (*at < hi) {
        int best = -1;                        /* the lowest region reaching past *at */
        for (int i = 0; i < g_hi; i++) {
            struct vmm_region *r = &g_regs[i];
            if (!r->base || r->base + r->aligned_size <= *at || r->base >= hi) continue;
            if (best < 0 || r->base < g_regs[best].base) best = i;
        }
        if (best < 0) {
            *at = hi;
            break;
        }
        struct vmm_region *r = &g_regs[best];
        const size_t cb = 1ull << r->shift;
        uint64_t a = *at > r->base ? *at : r->base, b = hi < r->base + r->aligned_size ? hi : r->base + r->aligned_size;
        a = r->base + ((a - r->base + cb - 1) & ~(uint64_t)(cb - 1));
        b = r->base + ((b - r->base) & ~(uint64_t)(cb - 1));
        for (uint64_t x = a; x < b; x += cb) {
            size_t c = (x - r->base) >> r->shift;
            if (!r->h[c]) continue;
            if (done == budget) {
                *at = x;
                return freed;
            }
            done++;
            if (real_cuMemUnmap(x, cb) != CU_OK) {
                g_unmap_errors++;
                continue;
            }
            real_cuMemRelease(r->h[c]);
            r->h[c] = 0;
            freed += cb;
        }
        *at = r->base + r->aligned_size;
    }
    return freed;
}

static size_t punch_one(uint64_t lo, uint64_t hi) {
    size_t freed = 0;
    uint64_t at = lo;
    while (at < hi) {                         /* in pieces, the lock released in between */
        pthread_mutex_lock(&g_mu);
        freed += punch_locked(&at, hi, YIELD_CHUNKS);
        pthread_mutex_unlock(&g_mu);
    }
    return freed;
}

API size_t kv_vmm_punch_ranges(const uint64_t *va, const uint64_t *len, size_t n) {
    resolve_vmm();
    ensure_ctx();
    size_t freed = 0;
    for (size_t k = 0; k < n; k++)
        if (len[k]) freed += punch_one(va[k], va[k] + len[k]);
    return freed;
}

API size_t kv_vmm_punch_range(uint64_t va, size_t len) {
    uint64_t l = len;
    return kv_vmm_punch_ranges(&va, &l, 1);
}

API size_t kv_vmm_punch_blocks(uint64_t base, size_t stride, const uint64_t *ids, size_t n) {
    resolve_vmm();
    ensure_ctx();
    size_t freed = 0;
    for (size_t k = 0; k < n; k++) freed += punch_one(base + ids[k] * stride, base + ids[k] * stride + stride);
    return freed;
}

struct todo {
    uint64_t va, base;
    int reg, state;                           /* 0 to map, 1 mapped by this call, 2 nothing to do */
    unsigned shift;
};

static int todo_cmp(const void *a, const void *b) {
    uint64_t x = ((const struct todo *)a)->va, y = ((const struct todo *)b)->va;
    return x < y ? -1 : x > y;
}

/* Map fresh memory under every hole overlapping one of the n ranges (all of them for n == 0): a range given back may
 * cut through a chunk that was punched as part of a longer range, and every byte of the blocks given back must be
 * mapped. (Punching takes only chunks lying wholly inside a range, so a hole never holds bytes of a block in use.) All or
 * nothing: 0; -2 when the card does not have the memory (nothing touched, or what was mapped undone when it ran out
 * on the way); -1 after undoing what this call mapped when the driver failed otherwise. Access is granted once per run
 * of adjacent chunks (a call per chunk costs about a millisecond). The lock is released every YIELD_CHUNKS chunks;
 * a region freed meanwhile is skipped. */
static int refill_core(const uint64_t *va, const uint64_t *len, size_t n, size_t *bytes_out) {
    resolve_vmm();
    ensure_ctx();
    if (bytes_out) *bytes_out = 0;
    pthread_mutex_lock(&g_mu);
    size_t nt = 0, cap = 0, need = 0;
    struct todo *t = NULL;
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (!r->base) continue;
        const size_t cb = 1ull << r->shift;
        for (size_t c = 0; c < r->n_chunks; c++) {
            if (r->h[c]) continue;
            uint64_t x = r->base + (c << r->shift);
            int in = n == 0;                  /* any overlap: blocks given back must have all their memory */
            for (size_t k = 0; k < n && !in; k++) in = x < va[k] + len[k] && x + cb > va[k];
            if (!in) continue;
            if (nt == cap) {
                cap = cap ? 2 * cap : 256;
                struct todo *nt2 = realloc(t, cap * sizeof *t);
                if (!nt2) {
                    free(t);
                    pthread_mutex_unlock(&g_mu);
                    return -3;
                }
                t = nt2;
            }
            t[nt].va = x;
            t[nt].base = r->base;
            t[nt].reg = i;
            t[nt].state = 0;
            t[nt].shift = r->shift;
            nt++;
            need += cb;
        }
    }
    if (!nt) {
        pthread_mutex_unlock(&g_mu);
        free(t);
        return 0;
    }
    size_t fr = 0;
    /* KV_VMM_TEST_NO_PRECHECK=1 (tests only) skips this check so that the undo path can be exercised */
    if (!getenv("KV_VMM_TEST_NO_PRECHECK") && mem_free(&fr) && fr < need + g_refill_reserve) {
        pthread_mutex_unlock(&g_mu);
        free(t);
        return -2;
    }
    qsort(t, nt, sizeof *t, todo_cmp);
    int rc = 0;
    size_t since = 0;
    long open = -1;                           /* first entry of the run mapped by this call and not granted yet */
    for (size_t k = 0; k < nt && rc == 0; k++) {
        struct vmm_region *r = &g_regs[t[k].reg];
        const size_t cb = 1ull << t[k].shift;
        size_t c = (t[k].va - t[k].base) >> t[k].shift;
        if (r->base != t[k].base || r->h[c]) {
            t[k].state = 2;                   /* gone, or mapped by someone else meanwhile */
        } else {
            CUresult e = map_chunk(t[k].va, cb, &r->prop, &r->h[c]);
            if (e != CU_OK) {
                rc = e == CU_OUT_OF_MEMORY ? -2 : -1;
                break;
            }
            t[k].state = 1;
            since++;
            if (open < 0) open = (long)k;
        }
        /* the open run ends here unless the next entry is the adjacent chunk of the same region */
        int ends = k + 1 == nt || t[k + 1].reg != t[k].reg || t[k + 1].va != t[k].va + cb || t[k].state != 1;
        if (open >= 0 && ends) {
            size_t z = t[k].state == 1 ? k : k - 1;          /* last entry of the run */
            struct vmm_region *rr = &g_regs[t[open].reg];
            struct cu_mem_access_desc acc = {1, rr->dev, 3};
            if (real_cuMemSetAccess(t[open].va, t[z].va + (1ull << t[z].shift) - t[open].va, &acc, 1) != CU_OK) {
                rc = -1;
                break;
            }
            open = -1;
            if (since >= YIELD_CHUNKS) {      /* let an allocation of the engine in */
                since = 0;
                pthread_mutex_unlock(&g_mu);
                pthread_mutex_lock(&g_mu);
            }
        }
    }
    size_t bytes = 0;
    for (size_t k = 0; k < nt; k++) {
        if (t[k].state != 1) continue;
        struct vmm_region *r = &g_regs[t[k].reg];
        size_t c = (t[k].va - t[k].base) >> t[k].shift;
        if (rc != 0) {                        /* undo: back to the punched state, memory returned */
            if (r->base != t[k].base || !r->h[c]) continue;
            real_cuMemUnmap(t[k].va, 1ull << t[k].shift);
            real_cuMemRelease(r->h[c]);
            r->h[c] = 0;
        } else {
            bytes += 1ull << t[k].shift;
        }
    }
    pthread_mutex_unlock(&g_mu);
    free(t);
    if (rc == 0 && bytes_out) *bytes_out = bytes;
    return rc;
}

API int kv_vmm_refill_ranges(const uint64_t *va, const uint64_t *len, size_t n, size_t *bytes_out) {
    if (!n) {
        if (bytes_out) *bytes_out = 0;
        return 0;
    }
    return refill_core(va, len, n, bytes_out);
}

API int kv_vmm_refill_range(uint64_t va, size_t len, size_t *bytes_out) {
    uint64_t l = len;
    return kv_vmm_refill_ranges(&va, &l, 1, bytes_out);
}

API int kv_vmm_refill_all(size_t *bytes_out) { return refill_core(NULL, NULL, 0, bytes_out); }

API int kv_vmm_refill_blocks(uint64_t base, size_t stride, const uint64_t *ids, size_t n, size_t *bytes_out) {
    if (!n) {
        if (bytes_out) *bytes_out = 0;
        return 0;
    }
    uint64_t *a = malloc(2 * n * sizeof *a);
    if (!a) return -3;
    for (size_t k = 0; k < n; k++) {
        a[k] = base + ids[k] * stride;
        a[n + k] = stride;
    }
    int rc = refill_core(a, a + n, n, bytes_out);
    free(a);
    return rc;
}

/* the lending directory of the calling thread's card (<gate dir>/kvlend-<UUID>, installed for the node) into out;
 * 1 when the card lends, 0 otherwise (out then holds the path it would have) */
API int kv_vmm_lend_dir(char *out, size_t n) {
    resolve_vmm();
    ensure_ctx();
    int d = -1;
    unsigned char u[16];
    if (!out || !n) return 0;
    out[0] = 0;
    if (!real_cuCtxGetDevice || real_cuCtxGetDevice(&d) != CU_OK) return 0;
    if (!real_cuDeviceGetUuid && real_dlsym) {
        void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (h) real_cuDeviceGetUuid = real_dlsym(h, "cuDeviceGetUuid");
    }
    if (!real_cuDeviceGetUuid || real_cuDeviceGetUuid(u, d) != CU_OK) return 0;
    snprintf(out, n, "%s/kvlend-GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", gate_dir(),
             u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    struct stat st;
    return stat(out, &st) == 0 && S_ISDIR(st.st_mode);
}

API size_t kv_vmm_chunk_at(uint64_t va) {
    pthread_mutex_lock(&g_mu);
    int i = reg_at_locked(va);
    size_t cb = i >= 0 ? (1ull << g_regs[i].shift) : 0;
    pthread_mutex_unlock(&g_mu);
    return cb;
}

/* the region holding va: its base, size and chunk size; 0 when va is not memory made of chunks */
API int kv_vmm_region_at(uint64_t va, uint64_t *base, size_t *size, size_t *chunk) {
    pthread_mutex_lock(&g_mu);
    int i = reg_at_locked(va);
    if (i >= 0) {
        *base = g_regs[i].base;
        *size = g_regs[i].aligned_size;
        *chunk = 1ull << g_regs[i].shift;
    }
    pthread_mutex_unlock(&g_mu);
    return i >= 0;
}

/* the regions overlapping [va, va + len), lowest first: base, size and chunk size of at most max of them; the count */
API size_t kv_vmm_regions_in(uint64_t va, size_t len, uint64_t *base, uint64_t *size, uint64_t *chunk, size_t max) {
    size_t n = 0;
    uint64_t at = va;
    pthread_mutex_lock(&g_mu);
    while (n < max) {
        int best = -1;
        for (int i = 0; i < g_hi; i++) {
            struct vmm_region *r = &g_regs[i];
            if (!r->base || r->base + r->aligned_size <= at || r->base >= va + len) continue;
            if (best < 0 || r->base < g_regs[best].base) best = i;
        }
        if (best < 0) break;
        base[n] = g_regs[best].base;
        size[n] = g_regs[best].aligned_size;
        chunk[n] = 1ull << g_regs[best].shift;
        at = base[n] + size[n];
        n++;
    }
    pthread_mutex_unlock(&g_mu);
    return n;
}

API size_t kv_vmm_holes_in(uint64_t va, size_t len) {
    size_t holes = 0;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (!r->base) continue;
        for (size_t c = 0; c < r->n_chunks; c++) {
            uint64_t x = r->base + (c << r->shift);
            if (!r->h[c] && x >= va && x + (1ull << r->shift) <= va + len) holes += 1ull << r->shift;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return holes;
}

/* base and requested size of the largest live region (for a test hook that has no tensor at hand) */
API int kv_vmm_largest_region(uint64_t *base, size_t *req_size) {
    int best = -1;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_hi; i++)
        if (g_regs[i].base && (best < 0 || g_regs[i].req_size > g_regs[best].req_size)) best = i;
    if (best >= 0) {
        *base = g_regs[best].base;
        *req_size = g_regs[best].req_size;
    }
    pthread_mutex_unlock(&g_mu);
    return best;
}

/* regions in use, bytes behind them, bytes punched now, failed unmaps */
API void kv_vmm_stats(uint64_t out[4]) {
    uint64_t n = 0, bytes = 0, holes = 0;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_hi; i++) {
        struct vmm_region *r = &g_regs[i];
        if (!r->base) continue;
        n++;
        bytes += r->aligned_size;
        for (size_t c = 0; c < r->n_chunks; c++)
            if (!r->h[c]) holes += 1ull << r->shift;
    }
    pthread_mutex_unlock(&g_mu);
    out[0] = n;
    out[1] = bytes;
    out[2] = holes;
    out[3] = g_unmap_errors;
}

/* ======================== symbol interposition (dlsym, cuGetProcAddress) ======================== */

static CUresult my_gpa(const char *, void **, int, uint64_t);
static CUresult my_gpa2(const char *, void **, int, uint64_t, void *);

static void *sub_addr(void *fn) {
    if (!fn || !proc_acts()) return fn;       /* a burst test (or switched off): the driver's own functions */
    resolve_vmm();
    if (fn == (void *)real_gpa) return (void *)my_gpa;
    if (fn == (void *)real_gpa2) return (void *)my_gpa2;
    if (fn == (void *)real_alloc_v1 || fn == (void *)real_alloc_v2) return (void *)my_cuMemAlloc;
    if (fn == (void *)real_free_v1 || fn == (void *)real_free_v2) return (void *)my_cuMemFree;
    if (fn == (void *)real_cuMemSetAccess) return (void *)my_cuMemSetAccess;
    if (g_native) {
        if (fn == (void *)real_cuMemCreate) return (void *)my_cuMemCreate;
        if (fn == (void *)real_cuMemMap) return (void *)my_cuMemMap;
        if (fn == (void *)real_cuMemUnmap) return (void *)my_cuMemUnmap;
        if (fn == (void *)real_cuMemRelease) return (void *)my_cuMemRelease;
        if (fn == (void *)real_cuMemAddressFree) return (void *)my_cuMemAddressFree;
        if (real_cuMemRetain && fn == (void *)real_cuMemRetain) return (void *)my_cuMemRetain;
        if (real_cuMemGetProps && fn == (void *)real_cuMemGetProps) return (void *)my_cuMemGetProps;
        if (real_cuMemExport && fn == (void *)real_cuMemExport) return (void *)my_cuMemExport;
    }
    return fn;
}

static CUresult my_gpa(const char *symbol, void **pfn, int v, uint64_t flags) {
    resolve_vmm();
    CUresult r = real_gpa(symbol, pfn, v, flags);
    if (r == CU_OK && pfn && *pfn) *pfn = sub_addr(*pfn);
    return r;
}

static CUresult my_gpa2(const char *symbol, void **pfn, int v, uint64_t flags, void *st) {
    resolve_vmm();
    CUresult r = real_gpa2(symbol, pfn, v, flags, st);
    if (r == CU_OK && pfn && *pfn) *pfn = sub_addr(*pfn);
    return r;
}

static __attribute__((noinline)) void *dlsym_cu(void *handle, const char *name) {
    void *real = real_dlsym(handle, name);
    return sub_addr(real);
}

static void *kv_dlsym(void *handle, const char *name) {
    if (!__atomic_load_n(&real_dlsym, __ATOMIC_ACQUIRE)) init_dlsym();
    if (name && name[0] == 'c' && name[1] == 'u' && name[2] >= 'A' && name[2] <= 'Z') return dlsym_cu(handle, name);
    return real_dlsym(handle, name);
}

/* dlsym under both versions of the C library: programs built against glibc >= 2.34 call dlsym@GLIBC_2.34, older ones
 * and another interposer looking for the next dlsym with dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5") (libpaod_host.so
 * does) find GLIBC_2.2.5. kvlend.map declares the two versions. */
API void *kvlend_dlsym_old(void *handle, const char *name) { return kv_dlsym(handle, name); }
API void *kvlend_dlsym_new(void *handle, const char *name) { return kv_dlsym(handle, name); }
__asm__(".symver kvlend_dlsym_old, dlsym@GLIBC_2.2.5");
__asm__(".symver kvlend_dlsym_new, dlsym@@GLIBC_2.34");
