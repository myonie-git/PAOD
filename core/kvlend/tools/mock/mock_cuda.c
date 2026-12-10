/* CPU-only stand-in for the parts of libcuda.so.1 that kvlend_host.c uses: a device with a memory budget,
 * VA reservations, allocation handles, mappings with an access flag.  For testing the bookkeeping of the
 * interposer without a GPU.  MOCK_STRICT_UNMAP=1: cuMemUnmap accepts exactly one mapping per call (the wording of
 * cuda.h); otherwise it accepts a range that is a gap-free union of whole mappings (what drivers 560 and 580 do). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t CUdeviceptr;
typedef uint64_t H;
#define MAXH 65536
#define MAXM 65536
static uint64_t g_total = 1ull << 30, g_used, g_guest, g_va = 0x100000000ull;
static struct { uint64_t size; int live, released, mapped; } g_h[MAXH];
static struct { uint64_t va, size; H h; int access, live; } g_m[MAXM];
static int g_nh = 1, g_nm;
static unsigned long g_fail_unmap, g_fail_map;

void mock_set_total(uint64_t t) { g_total = t; }
uint64_t mock_used(void) { return g_used; }
int mock_take(uint64_t b) { if (g_used + b > g_total) return -1; g_used += b; g_guest += b; return 0; }   /* a guest allocates */
void mock_give(uint64_t b) { g_used -= b; g_guest -= b; }
unsigned long mock_failed_unmaps(void) { return g_fail_unmap; }
unsigned long mock_failed_maps(void) { return g_fail_map; }
static void maybe_free(H h) { if (g_h[h].live && g_h[h].released && !g_h[h].mapped) { g_used -= g_h[h].size; g_h[h].live = 0; } }

int cuCtxGetDevice(int *d) { *d = 0; return 0; }
int cuDeviceGetUuid(unsigned char *u, int dev) { for (int i = 0; i < 16; i++) u[i] = (unsigned char)(i + 16 * dev); return 0; }
int cuMemGetInfo_v2(size_t *fr, size_t *tot) { *fr = g_total - g_used; *tot = g_total; return 0; }
int cuMemAlloc_v2(CUdeviceptr *p, size_t n) { if (g_used + n > g_total) return 2; g_used += n; *p = g_va; g_va += (n + 0xffffff) & ~0xffffffull; return 0; }
int cuMemAlloc(CUdeviceptr *p, size_t n) { return cuMemAlloc_v2(p, n); }
int cuMemFree_v2(CUdeviceptr p) { (void)p; return 0; }
int cuMemFree(CUdeviceptr p) { (void)p; return 0; }
int cuMemAddressReserve(CUdeviceptr *p, size_t n, size_t al, CUdeviceptr a, unsigned long long f) {
    (void)a; (void)f; if (!al) al = 1 << 21; g_va = (g_va + al - 1) & ~(uint64_t)(al - 1); *p = g_va; g_va += n; return 0; }
int cuMemAddressFree(CUdeviceptr p, size_t n) { (void)p; (void)n; return 0; }
static int no_ctx(void);
int cuMemCreate(H *h, size_t n, const void *prop, unsigned long long f) {
    (void)prop; (void)f; if (no_ctx()) return 201; if (g_used + n > g_total || g_nh >= MAXH) return 2;
    g_used += n; g_h[g_nh].size = n; g_h[g_nh].live = 1; g_h[g_nh].released = 0; g_h[g_nh].mapped = 0; *h = g_nh++; return 0; }
int cuMemRelease(H h) { if (!h || h >= MAXH || !g_h[h].live || g_h[h].released) return 1; g_h[h].released = 1; maybe_free(h); return 0; }
int cuMemMap(CUdeviceptr va, size_t n, size_t off, H h, unsigned long long f) {
    (void)off; (void)f; if (no_ctx()) return 201;
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && va < g_m[i].va + g_m[i].size && g_m[i].va < va + n) { g_fail_map++; return 1; }
    int s = -1; for (int i = 0; i < g_nm; i++) if (!g_m[i].live) { s = i; break; }
    if (s < 0) { if (g_nm >= MAXM) return 1; s = g_nm++; }
    g_m[s].va = va; g_m[s].size = n; g_m[s].h = h; g_m[s].access = 0; g_m[s].live = 1; g_h[h].mapped++; return 0; }
/* as the driver: every byte of the range must be mapped (a range with an unmapped part is refused, nothing set) */
static unsigned long g_fail_access;
unsigned long mock_failed_access(void) { return g_fail_access; }
int cuMemSetAccess(CUdeviceptr va, size_t n, const void *d, size_t c) {
    (void)d; (void)c; uint64_t cov = 0; if (no_ctx()) return 201;
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && g_m[i].va < va + n && va < g_m[i].va + g_m[i].size) {
        uint64_t lo = g_m[i].va > va ? g_m[i].va : va, hi = (g_m[i].va + g_m[i].size < va + n) ? g_m[i].va + g_m[i].size : va + n;
        cov += hi - lo; }
    if (cov != n || !n) { g_fail_access++; return 1; }
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && g_m[i].va < va + n && va < g_m[i].va + g_m[i].size) g_m[i].access = 1;
    return 0; }
/* the handle calls the interposer passes on for handles of the driver */
int cuMemRetainAllocationHandle(H *h, void *addr) {
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && (uint64_t)addr >= g_m[i].va && (uint64_t)addr < g_m[i].va + g_m[i].size) { *h = g_m[i].h; return 0; }
    return 1; }
int cuMemGetAllocationPropertiesFromHandle(void *prop, H h) { if (!h || h >= MAXH || !g_h[h].live) return 1; memset(prop, 0, 32); return 0; }
int cuMemExportToShareableHandle(void *out, H h, int type, unsigned long long f) { (void)type; (void)f; if (!h || h >= MAXH || !g_h[h].live) return 1; *(int *)out = 1000 + (int)h; return 0; }
int mock_handles_live(void) { int k = 0; for (int i = 1; i < g_nh; i++) if (g_h[i].live) k++; return k; }
int cuMemUnmap(CUdeviceptr va, size_t n) {
    uint64_t covered = 0; int cnt = 0; if (no_ctx()) { g_fail_unmap++; return 201; }
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && g_m[i].va >= va && g_m[i].va + g_m[i].size <= va + n) { covered += g_m[i].size; cnt++; }
    const char *strict = getenv("MOCK_STRICT_UNMAP");
    if (covered != n || cnt == 0 || (strict && *strict == '1' && cnt != 1)) { g_fail_unmap++; return 1; }
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && g_m[i].va >= va && g_m[i].va + g_m[i].size <= va + n) {
        g_m[i].live = 0; g_h[g_m[i].h].mapped--; maybe_free(g_m[i].h); }
    return 0; }
/* 2 = every byte mapped with access, 1 = mapped but some of it without access, 0 = some of it not mapped */
int mock_state(CUdeviceptr va, size_t n) {
    uint64_t cov = 0, acc = 0;
    for (int i = 0; i < g_nm; i++) if (g_m[i].live && g_m[i].va < va + n && va < g_m[i].va + g_m[i].size) {
        uint64_t lo = g_m[i].va > va ? g_m[i].va : va, hi = (g_m[i].va + g_m[i].size < va + n) ? g_m[i].va + g_m[i].size : va + n;
        cov += hi - lo; if (g_m[i].access) acc += hi - lo; }
    return cov < n ? 0 : (acc < n ? 1 : 2); }
/* contexts: one fake context; a thread that never set it has none */
static __thread void *t_ctx;
static int g_ctx_obj;
int cuCtxGetCurrent(void **c) { *c = t_ctx; return 0; }
int cuCtxSetCurrent(void *c) { t_ctx = c; return 0; }
void mock_make_current(void) { t_ctx = &g_ctx_obj; }
static int no_ctx(void) { const char *e = getenv("MOCK_NEED_CTX"); return e && *e == '1' && !t_ctx; }
