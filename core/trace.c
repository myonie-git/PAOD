/* libpaod_trace.so: records what a process asks of the CUDA driver. Measurement tool only.
 *
 * Every function the driver library exports is wrapped (except the texture-reference calls, the
 * only ones with float arguments). Per function: a call counter. For the submitting, synchronizing,
 * event and context calls also one record at entry and one at return (time, thread, function) in a
 * ring. Output, created when the process first touches the driver:
 *   $PAOD_TRACE_DIR/trace-<pid>.bin      header, counters, ring (see struct tr_hdr)
 *   $PAOD_TRACE_DIR/trace-<pid>.names    "index class name" per line
 *   $PAOD_TRACE_DIR/trace-<pid>.lookups  every driver-function lookup: how asked, what came back
 * PAOD_TRACE_RING = ring entries (default 1048576).
 */
#include "pd_common.h"

struct pd_slot;
static void tr_rec(const struct pd_slot *s, int phase, int event);
static void tr_lookup(const char *asked, int version, int via, void *real, int idx);

#define PD_WRAP_ALL
#define PD_PRE_SUBMIT(s)  do { pd_thread_check(); tr_rec(s, 0, 1); } while (0)
#define PD_POST_SUBMIT(s) tr_rec(s, 1, 1)
#define PD_PRE_SYNC(s)    tr_rec(s, 0, 1)
#define PD_POST_SYNC(s)   tr_rec(s, 1, 1)
#define PD_PRE_EVENT(s)   tr_rec(s, 0, 1)
#define PD_POST_EVENT(s)  tr_rec(s, 1, 1)
#define PD_PRE_CTX(s)     tr_rec(s, 0, 1)
#define PD_POST_CTX(s)    do { tr_rec(s, 1, 1); pd_ctx_hook(s, a0, r); } while (0)
#define PD_PRE_OTHER(s)   tr_rec(s, 0, 0)
#define PD_POST_OTHER(s)  (void)0
#define PD_LOOKUP_HOOK(asked, version, via, real, idx) tr_lookup(asked, version, via, real, idx)

#include "pd_interpose.h"

struct tr_hdr {                      /* 4096 bytes */
    uint64_t magic;                  /* "IOSTRACE" */
    uint32_t nfunc;
    uint32_t ring_n;
    uint64_t head;                   /* records written; slot = head % ring_n */
    uint64_t start_mono_ns;
    uint64_t start_real_ns;
    uint32_t pid;
    uint32_t pad;
    uint64_t counts_off;
    uint64_t ring_off;
};
struct tr_ev {
    uint64_t t;
    uint32_t tid;
    uint16_t idx;
    uint16_t phase;                  /* 0 entry, 1 return */
};

static struct tr_hdr *tr_h;
static uint64_t *tr_counts;
static struct tr_ev *tr_ring;
static uint32_t tr_ring_n;
static char tr_dir[200];
static PD_TLS uint32_t tr_tid;

static void tr_rec(const struct pd_slot *s, int phase, int event)
{
    if (!tr_h)
        return;
    if (phase == 0)
        __atomic_fetch_add(&tr_counts[s->index], 1, __ATOMIC_RELAXED);
    if (!event)
        return;
    if (pd_unlikely(!tr_tid))
        tr_tid = (uint32_t)syscall(SYS_gettid);
    uint64_t i = __atomic_fetch_add(&tr_h->head, 1, __ATOMIC_RELAXED);
    struct tr_ev *e = &tr_ring[i % tr_ring_n];
    e->t = pd_now();
    e->tid = tr_tid;
    e->idx = s->index;
    e->phase = (uint16_t)phase;
}

/* One line per lookup: how it was asked, what the driver returned, wrapped or not. */
static void tr_lookup(const char *asked, int version, int via, void *real, int idx)
{
    if (!tr_dir[0])
        return;
    char path[256], line[320];
    Dl_info di;
    int have = dladdr(real, &di) && di.dli_sname;
    snprintf(path, sizeof path, "%s/trace-%d.lookups", tr_dir, (int)getpid());
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0)
        return;
    int n = snprintf(line, sizeof line, "%s %s %d -> %s+%ld %s\n", via == 0 ? "dlsym" : via == 1 ? "gpa" : "gpa2",
                     asked ? asked : "?", version, have ? di.dli_sname : "?",
                     have ? (long)((char *)real - (char *)di.dli_saddr) : -1L, idx >= 0 ? pd_slots[idx].name : "-");
    if (write(fd, line, (size_t)n) < 0) {
    }
    close(fd);
}

static void pd_role_ready(void)
{
    const char *d = getenv("PAOD_TRACE_DIR");
    if (!d || !*d)
        return;
    snprintf(tr_dir, sizeof tr_dir, "%s", d);
    const char *rn = getenv("PAOD_TRACE_RING");
    tr_ring_n = rn ? (uint32_t)strtoul(rn, NULL, 0) : (1u << 20);
    if (tr_ring_n < 1024)
        tr_ring_n = 1024;
    size_t counts_off = 4096;
    size_t ring_off = counts_off + (((size_t)PD_NSLOT * 8 + 4095) & ~(size_t)4095);
    size_t total = ring_off + (size_t)tr_ring_n * sizeof(struct tr_ev);
    char path[256];
    snprintf(path, sizeof path, "%s/trace-%d.bin", tr_dir, (int)getpid());
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0 || ftruncate(fd, (off_t)total) != 0) {
        if (fd >= 0)
            close(fd);
        return;
    }
    void *m = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return;
    struct tr_hdr *h = m;
    h->magic = 0x4543415254534f49ULL;
    h->nfunc = (uint32_t)pd_nslot;
    h->ring_n = tr_ring_n;
    h->start_mono_ns = pd_now();
    h->start_real_ns = pd_realtime();
    h->pid = (uint32_t)getpid();
    h->counts_off = counts_off;
    h->ring_off = ring_off;
    tr_counts = (uint64_t *)((char *)m + counts_off);
    tr_ring = (struct tr_ev *)((char *)m + ring_off);
    snprintf(path, sizeof path, "%s/trace-%d.names", tr_dir, (int)getpid());
    FILE *f = fopen(path, "w");
    if (f) {
        for (int i = 0; i < pd_nslot; i++)
            fprintf(f, "%d %d %s\n", i, pd_slots[i].cls, pd_slots[i].name);
        fclose(f);
    }
    __atomic_store_n(&tr_h, h, __ATOMIC_RELEASE);
}

static void pd_role_ctx_added(int idx)
{
    (void)idx;
}
