/* libpaod_guest.so: the measuring side. See paod.h for the interface.
 *
 * Two ways to use it. Linked or loaded with ctypes, it is just the window interface. Preloaded
 * (LD_PRELOAD) into a benchmark process, it additionally learns the process's card from its CUDA
 * context, counts the work the process submits inside and outside windows, and synchronizes the
 * context before a window is given back.
 *
 * Environment: PAOD_DIR, PAOD_GPU (card UUID), PAOD_CLEAN_CPU (core for the timing thread),
 * PAOD_RESERVED_CGROUP (cgroup of the reserved core), PAOD_GUEST_NOSYNC=1, PAOD_DEBUG=1.
 */
#define PD_RAW_CLOCK                /* this library defines clock_gettime (segmented mode): see pd_now */
#include <sys/syscall.h>
#include "pd_common.h"

#include <dirent.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/ioctl.h>

#include "paod.h"
#include "pd_plan.h"

struct pd_slot;
static inline void guest_count(void);
static int g_seg;                    /* segmented mode: all GPU work of the process runs inside windows */
static int g_auto_ev;                /* whole-trial atomic CUevent auto-detection (PAOD_AUTO=1 / PAOD_SEGMENT=1) */
static void seg_pre(void);
static void seg_post(void);
static void seg_pre_event(const struct pd_slot *s, uintptr_t a0, uintptr_t a1);
static void seg_event(const struct pd_slot *s, uintptr_t a0, uintptr_t a1, uintptr_t a2, int r);
static void seg_post_sync(const struct pd_slot *s, uintptr_t a0, int r);
static void seg_sync_exit(void);
static __thread int g_seg_depth;
static int g_sync_in;                /* threads waiting in a synchronize call: the card is busy with our own work */
static __thread int g_sync_mine;     /* this thread is counted in g_sync_in */
static __thread uint64_t g_sync_t0;  /* when it entered the call */

static int g_vram_admit;
static volatile int g_vram_done;
static void vram_admit_once(void);
static void vram_post_ctx(const struct pd_slot *s, int r);

#define PD_PRE_SUBMIT(s)  do { pd_thread_check(); if (g_seg) seg_pre(); guest_count(); } while (0)
#define PD_POST_SUBMIT(s) do { if (g_seg) seg_post(); } while (0)
/* A thread blocked in a synchronize call is waiting for the process's own GPU work: the card is not idle, so the
 * idle give-back (seg_idle_thread) must not count that time; it counts from the moment the wait ends. */
#define PD_PRE_SYNC(s)    do { if (g_seg && !g_sync_mine) { g_sync_mine = 1; g_sync_t0 = pd_now(); __atomic_fetch_add(&g_sync_in, 1, __ATOMIC_ACQ_REL); } } while (0)
#define PD_POST_SYNC(s)   do { if (g_sync_mine) seg_sync_exit(); if (g_auto_ev) seg_post_sync(s, a0, r); } while (0)
#define PD_PRE_EVENT(s)   do { if (g_auto_ev) seg_pre_event(s, a0, a1); } while (0)
#define PD_POST_EVENT(s)  do { if (g_seg || g_auto_ev) seg_event(s, a0, a1, a2, r); } while (0)
#define PD_PRE_CTX(s)     do { if (g_vram_admit && !__atomic_load_n(&g_vram_done, __ATOMIC_ACQUIRE)) vram_admit_once(); } while (0)
#define PD_POST_CTX(s)    do { pd_ctx_hook(s, a0, r); if (g_vram_admit) vram_post_ctx(s, r); } while (0)
#define PD_PRE_OTHER(s)   (void)0
#define PD_POST_OTHER(s)  (void)0
#define PD_ALLOC_HOOK

#include "pd_interpose.h"

#define API __attribute__((visibility("default")))

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static struct pd_block g_blk;
static struct pd_guest *g_me;
static char g_uuid[64];
static int g_unmanaged;              /* tried, and the card has no gate block */
static uint32_t g_req;               /* request number of the current/last request */
static int g_held;
static struct paod_grant g_cur;
static uint64_t g_spin_ns;
static struct paod_stats g_stats;
static pid_t g_pid;
static int g_cgroup_done;
static int g_cg_threaded = -1;       /* $PAOD_RESERVED_CGROUP is a threaded cgroup: threads, not the process, move */
static __thread int t_in_reserved;   /* (threaded) this thread is in the reserved cgroup now */
static int g_clean_cpu = -2;         /* -2 uninitialized, -1 none, >=0 reserved core for exclusive windows */
static cpu_set_t g_prep_cpuset;
static int g_has_prep_cpuset;

/* $PAOD_CLEAN_CPU names the core reserved for timed sections on this card (the daemon sets it). $PAOD_RESERVED_CGROUP,
 * when root has set one up, is the cgroup whose cpuset partition holds that core: only its members may run there.
 * If it is a domain cgroup, the whole process enters it once, so all its threads (the framework's helpers as well)
 * then share the reserved core. If it is a threaded cgroup (cgroup.type "threaded", next to a threaded sibling on the
 * ordinary cores, $PAOD_PREP_CGROUP, in which the daemon starts guests), only the timing thread enters it, by its
 * thread id, and the other threads stay on the ordinary cores. Two ways to use the core:
 *   default: the thread that asks for the first window moves there and stays; it waits for grants and runs
 *            its trials on that core, away from the preparation cores;
 *   PAOD_CLEAN_CPU_PER_WINDOW=1 (daemon --policy experimental): the thread is on the core only while it
 *            holds a window and goes back to its preparation cpuset at the release, so guests sharing a card do not
 *            crowd one core while they wait or prepare. */
static int g_clean_per_window = -1;
static int g_clean_pinned;

static int clean_per_window(void)
{
    if (g_clean_per_window < 0) {
        const char *e = getenv("PAOD_CLEAN_CPU_PER_WINDOW");
        g_clean_per_window = e && e[0] == '1';
    }
    return g_clean_per_window;
}

static int cg_write(const char *dir, const char *file, long id)
{
    char path[320], buf[32];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    int n = snprintf(buf, sizeof buf, "%ld\n", id);
    int ok = fd >= 0 && write(fd, buf, (size_t)n) == n;
    int e = errno;
    if (fd >= 0)
        close(fd);
    errno = e;
    return ok ? 0 : -1;
}

static void enter_clean_cpu(void)
{
    const char *rcg = getenv("PAOD_RESERVED_CGROUP");
    if (g_cg_threaded < 0) {
        g_cg_threaded = 0;
        if (rcg && *rcg) {
            char path[320], type[32] = "";
            snprintf(path, sizeof path, "%s/cgroup.type", rcg);
            int fd = open(path, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                ssize_t k = read(fd, type, sizeof type - 1);
                if (k > 0)
                    type[k] = 0;
                close(fd);
            }
            g_cg_threaded = !strncmp(type, "threaded", 8);
        }
    }
    if (g_cg_threaded && !t_in_reserved) {
        const long tid = (long)syscall(SYS_gettid);
        if (cg_write(rcg, "cgroup.threads", tid) != 0) {
            pd_log("cannot move thread %ld into the reserved cgroup %s: %s", tid, rcg, strerror(errno));
        } else {
            static int logged;
            t_in_reserved = 1;
            if (!logged++)
                pd_log("timing thread %ld moved into the reserved cgroup %s (threaded: the other threads stay)", tid, rcg);
        }
    }
    if (!g_cgroup_done && !g_cg_threaded) {
        g_cgroup_done = 1;
        const char *cg = rcg;
        if (cg && *cg) {
            char path[320], buf[32];
            snprintf(path, sizeof path, "%s/cgroup.procs", cg);
            int fd = open(path, O_WRONLY | O_CLOEXEC);
            int n = snprintf(buf, sizeof buf, "%d\n", (int)getpid());
            if (fd < 0 || write(fd, buf, (size_t)n) != n)
                pd_log("cannot enter the reserved cgroup %s: %s", cg, strerror(errno));
            else
                pd_log("process moved into the reserved cgroup %s", cg);
            if (fd >= 0)
                close(fd);
        }
    }
    if (g_clean_cpu == -2) {
        const char *e = getenv("PAOD_CLEAN_CPU");
        g_clean_cpu = (e && *e) ? atoi(e) : -1;
        if (g_clean_cpu >= 0 && sched_getaffinity(0, sizeof g_prep_cpuset, &g_prep_cpuset) == 0) {
            /* Only restore prep_cpuset if it has cores other than g_clean_cpu */
            int others = 0;
            for (int c = 0; c < CPU_SETSIZE; c++)
                if (c != g_clean_cpu && CPU_ISSET(c, &g_prep_cpuset)) {
                    others = 1;
                    break;
                }
            g_has_prep_cpuset = others;
        }
    }
    if (g_clean_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(g_clean_cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set) != 0)
            pd_log("cannot move timing thread to cpu %d: %s", g_clean_cpu, strerror(errno));
    }
}

static void leave_clean_cpu(void)
{
    if (g_cg_threaded > 0 && t_in_reserved) {
        /* per-window use: the thread goes back to the ordinary cores (first the cgroup, then the affinity, which the
         * reserved cgroup's cpuset would not allow) */
        const char *pcg = getenv("PAOD_PREP_CGROUP");
        if (pcg && *pcg && cg_write(pcg, "cgroup.threads", (long)syscall(SYS_gettid)) == 0)
            t_in_reserved = 0;
    }
    if (g_clean_cpu >= 0 && g_has_prep_cpuset)
        sched_setaffinity(0, sizeof g_prep_cpuset, &g_prep_cpuset);
}

static inline void guest_count(void)
{
    if (g_held)
        __atomic_fetch_add(&g_stats.submits_in_window, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_stats.submits_outside, 1, __ATOMIC_RELAXED);
}

static void seg_init(void);

/* PAOD_PAGEABLE=1: this guest's device memory is "managed" (pageable) memory: cuMemAlloc is answered with
 * cuMemAllocManaged. The service's memory is of the ordinary kind and stays on the card, so
 *   - an allocation of the service never fails because of a guest: the driver pushes the guest's pages to the host
 *     (measured on a 4090: the service got 4 GB that a guest had filled, in 1.4 s, and the guest went on correctly);
 *   - once its pages are on the card the guest runs at the speed of ordinary memory (the first touch of a page costs);
 *   - if its pages were moved, the guest's windows say so (PAOD_WF_PAGED below) instead of giving wrong times.
 * An allocation that does not fit what is free on the card is refused, as an ordinary one would be: see pd_role_alloc.
 * PAOD_PAGEABLE=over allows it; the guest then runs by paging (slowly), and the service pays for the page traffic.
 * Nothing in the guest program changes. Not for guests that span cards (their pages would move between cards). */
static int g_pageable;                               /* 0 off, 1 pageable and must fit, 2 pageable and may exceed */
static int (*g_alloc_managed)(pd_w, pd_w, unsigned);        /* cuMemAllocManaged(CUdeviceptr *, size_t, flags) */
static int (*g_mem_info)(size_t *, size_t *);                 /* cuMemGetInfo_v2(free, total) of the current context */
static uint64_t g_n_managed, g_bytes_managed, g_n_refused;
static uint64_t g_pg_reserve = 256ull << 20;         /* PAOD_PAGEABLE_RESERVE_MB: left free for the service */
static uint64_t g_reserve;                           /* PAOD_RESERVE_MB: an ordinary allocation that would leave less than
                                                      * this free on the card is refused (0 = no such rule) */
static uint64_t g_n_reserve_refused;
/* What this process holds in pageable memory, block by block, so that a free gives its bytes back. Allocations and
 * frees are rare (frameworks keep their blocks), so a plain array under a lock is enough; a block that finds the
 * array full is simply not counted. */
#define PG_BLOCKS 4096
static struct {
    uint64_t ptr, size;
} g_pg_blk[PG_BLOCKS];
static pthread_mutex_t g_pg_blk_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_pg_held;                           /* bytes of pageable memory allocated and not freed */
static uint64_t g_pg_room;                           /* free on the card when the first block was asked for */

#include "guest_vram.h"

static void pd_role_ready(void)
{
    seg_init();
    const char *p = getenv("PAOD_RESERVE_MB");
    g_mem_info = (int (*)(size_t *, size_t *))pd_own("cuMemGetInfo_v2");
    if (p && *p && g_mem_info)
        g_reserve = (uint64_t)(atof(p) * 1048576.0);
    const char *va = getenv("PAOD_VRAM_ADMIT");
    const char *vn = getenv("PAOD_VRAM_NEED_MB");
    if ((va && *va && *va != '0') || (vn && atof(vn) > 0)) {
        g_vram_admit = 1;
        g_vram_need = (vn && atof(vn) > 0) ? (uint64_t)(atof(vn) * 1048576.0) : (1024ull << 20);
        if ((p = getenv("PAOD_VRAM_RESERVE_MB")) && *p)
            g_vram_keep = (uint64_t)(atof(p) * 1048576.0);
        else if (g_reserve > 0)
            g_vram_keep = g_reserve;
        if ((p = getenv("PAOD_VRAM_TIMEOUT_S")) && atof(p) > 0)
            g_vram_timeout_ns = (uint64_t)(atof(p) * 1e9);
    }
    p = getenv("PAOD_PAGEABLE");
    if (p && (*p == '1' || !strcmp(p, "over"))) {
        g_alloc_managed = (int (*)(pd_w, pd_w, unsigned))pd_own("cuMemAllocManaged");
        g_pageable = g_alloc_managed == NULL ? 0 : *p == '1' ? 1 : 2;
        if (!g_pageable)
            fprintf(stderr, "paod: PAOD_PAGEABLE=%s but the driver library has no cuMemAllocManaged: ordinary memory\n", p);
        if ((p = getenv("PAOD_PAGEABLE_RESERVE_MB")) && *p)
            g_pg_reserve = (uint64_t)(atof(p) * 1048576.0);
    }
}

/* Has pageable memory of this process been moved, or faulted in on the card?
 *
 * With pageable memory a timed trial can meet pages that are not on the card: a first touch, or pages the driver pushed
 * out to host memory when the service needed room. The driver then handles page faults in the middle of the trial; the
 * time is inside the measurement and nothing else shows it. The driver counts these things per process (the counters
 * behind CUDA's unified-memory profiling): bytes moved host -> card and card -> host, and page faults taken on the card.
 * A process may read its own without privileges through /dev/nvidia-uvm-tools: it hands the driver one of its pages and
 * the driver keeps the counters there, so reading them is a memory load.
 *
 * They are read when a window is granted and when it is given back. If they moved, the report carries PAOD_WF_PAGED
 * and the caller measures the trials of that window again (paod.run_trials does). Request numbers and structure
 * layouts are those of the driver's own nvidia-uvm/uvm_ioctl.h (checked for 560 and 580; the second layout below has a
 * version field that 580 does not have, so the status is looked for in both places). */
enum { PG_HTD = 0, PG_DTH = 1, PG_FAULTS = 9 };  /* UvmCounterNameBytesXferHtD, ...BytesXferDtH, ...GpuPageFaultCount */
static volatile uint64_t *g_pg;                      /* the driver's counters for this process; NULL: not available */
static int g_pg_state;                               /* 0 not tried, 1 available, -1 not available */
static uint64_t g_pg_w0[3];                          /* host->card bytes, card->host bytes, faults at the grant */
static uint64_t g_pg_windows, g_pg_paged, g_pg_in_win[3];

static void pg_read(uint64_t v[3])
{
    v[0] = __atomic_load_n(&g_pg[PG_HTD], __ATOMIC_RELAXED);
    v[1] = __atomic_load_n(&g_pg[PG_DTH], __ATOMIC_RELAXED);
    v[2] = __atomic_load_n(&g_pg[PG_FAULTS], __ATOMIC_RELAXED);
}

/* Once, after the first pageable allocation (the driver library has its nvidia-uvm file open by then). */
static void pg_init(void)
{
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (g_pg_state != 0) {
        pthread_mutex_unlock(&mu);
        return;
    }
    const char *why = NULL;
    int tfd = -1, ok = 0;
    size_t pgsz = (size_t)sysconf(_SC_PAGESIZE);
    void *page = mmap(NULL, pgsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);   /* page-aligned: the
                                                          driver maps the page that holds the address it is given */
    if (page == MAP_FAILED) {
        why = "no memory for the counter page";
        goto out;
    }
    memset(page, 0, pgsz);
    tfd = open("/dev/nvidia-uvm-tools", O_RDWR | O_CLOEXEC);
    if (tfd < 0) {
        why = "cannot open /dev/nvidia-uvm-tools";
        goto out;
    }
    /* UVM_TOOLS_INIT_EVENT_TRACKER (56) with no event queue = a set of counters, for all processors, on the address
     * space behind one of this process's own nvidia-uvm descriptors. */
    DIR *d = opendir("/proc/self/fd");
    for (struct dirent *e; d && !ok && (e = readdir(d));) {
        char link[320], tgt[64];
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        snprintf(link, sizeof link, "/proc/self/fd/%s", e->d_name);
        ssize_t n = readlink(link, tgt, sizeof tgt - 1);
        if (n <= 0)
            continue;
        tgt[n] = 0;
        if (strcmp(tgt, "/dev/nvidia-uvm") != 0)
            continue;
        struct {
            uint64_t queue, queue_size, control;
            uint8_t processor[16];
            uint32_t all, uvm_fd;
            uint32_t a, b;               /* 580: a = status (out). 560: a = version (in), b = status (out) */
        } p;
        memset(&p, 0, sizeof p);
        p.control = (uint64_t)(uintptr_t)page;
        p.all = 1;
        p.uvm_fd = (uint32_t)atoi(e->d_name);
        p.a = 2;
        p.b = 0xffffffffu;
        if (ioctl(tfd, 56, &p) != 0)
            continue;
        ok = (p.b == 0xffffffffu ? p.a : p.b) == 0;
    }
    if (d)
        closedir(d);
    if (!ok) {
        why = "the driver did not accept a counter set for this process";
        goto out;
    }
    struct {
        uint64_t flags;
        uint32_t status, pad;
    } en = { 0x1 | 0x2 | 0x200, 0xffffffffu, 0 };    /* UVM_TOOLS_ENABLE_COUNTERS (60): the three counters above */
    if (ioctl(tfd, 60, &en) != 0 || en.status != 0) {
        ok = 0;
        why = "the driver did not enable the counters";
    }
out:
    if (ok) {
        g_pg = (volatile uint64_t *)page;            /* the descriptor stays open: the counters live as long as it does */
        pd_log("pageable memory: the driver's page counters are on");
    } else {
        if (tfd >= 0)
            close(tfd);
        if (page != MAP_FAILED)
            munmap(page, pgsz);
        fprintf(stderr, "paod: pageable memory, but page movement cannot be seen (%s): windows are not checked for it\n",
                why ? why : "?");
    }
    __atomic_store_n(&g_pg_state, ok ? 1 : -1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&mu);
}

static int pd_role_alloc(pd_fn real, PD_ARGS_DECL)
{
    if (g_vram_admit && !__atomic_load_n(&g_vram_done, __ATOMIC_ACQUIRE))
        vram_admit_once();
    if (g_pageable) {
        if (g_pageable == 1 && g_mem_info) {
            /* Must fit: pageable memory never fails for lack of room on the card, the driver pages instead. Next to a
             * service that is the wrong answer: measured on a 4090, a guest that pages while it shares the card puts
             * the service's first token at 4 s (median), and even confined to windows 3% of the requests miss a
             * 0.5 s limit. So an allocation that an ordinary one could not satisfy is refused in the same way, with a
             * little left free for the service. Two tests, because what is free counts a page of this process only
             * once it has been touched: the block must fit what is free now, and everything this process holds must
             * fit what was free when it asked for its first block (or what is free now, if that is more). */
            size_t fr = 0, tot = 0;
            if (g_mem_info(&fr, &tot) == 0) {
                pthread_mutex_lock(&g_pg_blk_mu);
                if (g_pg_room == 0)
                    g_pg_room = (uint64_t)fr;
                const uint64_t room = g_pg_room > (uint64_t)fr ? g_pg_room : (uint64_t)fr, held = g_pg_held;
                pthread_mutex_unlock(&g_pg_blk_mu);
                if ((uint64_t)a1 + g_pg_reserve > (uint64_t)fr || held + (uint64_t)a1 + g_pg_reserve > room) {
                    if (__atomic_fetch_add(&g_n_refused, 1, __ATOMIC_RELAXED) == 0)
                        fprintf(stderr, "paod: pageable memory: an allocation of %llu MiB does not fit (this process holds %llu "
                                "MiB; %llu MiB are free on the card now, %llu MiB were free for it at the start; %llu MiB are "
                                "kept for the service): refused like an ordinary allocation. PAOD_PAGEABLE=over lets the "
                                "driver page instead, at the service's expense\n", (unsigned long long)((uint64_t)a1 >> 20),
                                (unsigned long long)(held >> 20), (unsigned long long)((uint64_t)fr >> 20),
                                (unsigned long long)(room >> 20), (unsigned long long)(g_pg_reserve >> 20));
                    return 2;                        /* CUDA_ERROR_OUT_OF_MEMORY */
                }
            }
        }
        int r = g_alloc_managed(a0, a1, 1 /* CU_MEM_ATTACH_GLOBAL */);
        if (r == 0) {
            __atomic_fetch_add(&g_n_managed, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_bytes_managed, (uint64_t)a1, __ATOMIC_RELAXED);
            const uint64_t ptr = a0 ? *(const uint64_t *)a0 : 0;
            pthread_mutex_lock(&g_pg_blk_mu);
            for (int i = 0; ptr && i < PG_BLOCKS; i++)
                if (g_pg_blk[i].ptr == 0) {
                    g_pg_blk[i].ptr = ptr;
                    g_pg_blk[i].size = (uint64_t)a1;
                    g_pg_held += (uint64_t)a1;
                    break;
                }
            pthread_mutex_unlock(&g_pg_blk_mu);
            if (__atomic_load_n(&g_pg_state, __ATOMIC_ACQUIRE) == 0)
                pg_init();
            if (g_vram_slot && ptr) {
                pthread_mutex_lock(&g_vram_mu);
                for (int i = 0; i < VA_BLOCKS; i++)
                    if (g_va_blk[i].ptr == 0) {
                        g_va_blk[i].ptr = ptr;
                        g_va_blk[i].size = (uint64_t)a1;
                        __atomic_fetch_add(&g_vram_slot->alloc_bytes, (uint64_t)a1, __ATOMIC_RELAXED);
                        break;
                    }
                pthread_mutex_unlock(&g_vram_mu);
            }
        }
        return r;
    }
    if (g_reserve) {
        /* Room for the service (optional, off unless PAOD_RESERVE_MB is set). A service that needs more memory
         * later finds none if a guest holds all that was free. Next to vLLM at 2 and at 8 requests/s a guest that left
         * 63 MiB free did no harm (the engine takes its memory at start), so this is a precaution for engines that
         * grow, not something the measurements called for. An allocation that would leave less than the reserve free
         * is refused, as if the card were full. */
        size_t fr = 0, tot = 0;
        if (g_mem_info(&fr, &tot) == 0 && (uint64_t)a1 + g_reserve > (uint64_t)fr) {
            if (__atomic_fetch_add(&g_n_reserve_refused, 1, __ATOMIC_RELAXED) == 0)
                fprintf(stderr, "paod: an allocation of %llu MiB would leave less than the %llu MiB kept free for the "
                        "service (%llu MiB are free on the card): refused\n", (unsigned long long)((uint64_t)a1 >> 20),
                        (unsigned long long)(g_reserve >> 20), (unsigned long long)((uint64_t)fr >> 20));
            return 2;                                /* CUDA_ERROR_OUT_OF_MEMORY */
        }
    }
    int r = real(PD_ARGS);
    if (r == 0 && g_vram_slot && a0) {
        const uint64_t ptr = *(const uint64_t *)a0;
        if (ptr) {
            pthread_mutex_lock(&g_vram_mu);
            for (int i = 0; i < VA_BLOCKS; i++)
                if (g_va_blk[i].ptr == 0) {
                    g_va_blk[i].ptr = ptr;
                    g_va_blk[i].size = (uint64_t)a1;
                    __atomic_fetch_add(&g_vram_slot->alloc_bytes, (uint64_t)a1, __ATOMIC_RELAXED);
                    break;
                }
            pthread_mutex_unlock(&g_vram_mu);
        }
    }
    return r;
}

static int pd_role_free(pd_fn real, PD_ARGS_DECL)        /* cuMemFree(CUdeviceptr) */
{
    if (g_vram_slot && a0) {
        pthread_mutex_lock(&g_vram_mu);
        for (int i = 0; i < VA_BLOCKS; i++)
            if (g_va_blk[i].ptr == (uint64_t)a0) {
                uint64_t sz = g_va_blk[i].size;
                g_va_blk[i].ptr = 0;
                uint64_t cur = __atomic_load_n(&g_vram_slot->alloc_bytes, __ATOMIC_RELAXED);
                __atomic_store_n(&g_vram_slot->alloc_bytes, cur > sz ? cur - sz : 0, __ATOMIC_RELAXED);
                break;
            }
        pthread_mutex_unlock(&g_vram_mu);
    }
    if (g_pageable && a0) {
        pthread_mutex_lock(&g_pg_blk_mu);
        for (int i = 0; i < PG_BLOCKS; i++)
            if (g_pg_blk[i].ptr == (uint64_t)a0) {
                g_pg_held -= g_pg_blk[i].size;
                g_pg_blk[i].ptr = 0;
                break;
            }
        pthread_mutex_unlock(&g_pg_blk_mu);
    }
    return real(PD_ARGS);
}

API void paod_pageable_info(uint64_t out[2])       /* [0] allocations answered with pageable memory, [1] their bytes */
{
    out[0] = __atomic_load_n(&g_n_managed, __ATOMIC_RELAXED);
    out[1] = __atomic_load_n(&g_bytes_managed, __ATOMIC_RELAXED);
}

API void paod_paging_info(uint64_t out[12])
{
    memset(out, 0, 12 * sizeof out[0]);
    out[8] = (uint64_t)g_pageable;
    out[9] = __atomic_load_n(&g_n_refused, __ATOMIC_RELAXED);
    out[10] = g_pg_reserve;
    out[11] = g_pg_held;
    if (!g_pg)
        return;
    uint64_t v[3];
    pg_read(v);
    out[0] = 1;
    out[1] = g_pg_windows;
    out[2] = g_pg_paged;
    out[3] = g_pg_in_win[0];
    out[4] = g_pg_in_win[1];
    out[5] = g_pg_in_win[2];
    out[6] = v[0];
    out[7] = v[1];
}

API void paod_vram_info(uint64_t out[6])
{
    memset(out, 0, 6 * sizeof out[0]);
    out[0] = (uint64_t)g_vram_admit;
    out[1] = (uint64_t)__atomic_load_n(&g_vram_done, __ATOMIC_ACQUIRE);
    out[2] = g_vram_wait_ns;
    out[3] = g_vram_need;
    out[4] = g_vram_keep;
    out[5] = g_vram_peers_at_entry;
}

static void pd_role_ctx_added(int idx)
{
    (void)idx;
}

static int arbiter_alive(const struct pd_ctl *c, uint64_t now)
{
    uint64_t hb = __atomic_load_n(&c->hb_mono_ns, __ATOMIC_RELAXED);
    return c->daemon_pid != 0 && (now < hb || now - hb < 2000000000ull);
}

/* The cards of the block this process works on: those named in PAOD_GPU (one, or several separated by commas:
 * an operator that runs on several cards at once) and those it has a context on. */
static char g_cards[400];                            /* the list the process attached with ("UUID" or "UUID,UUID") */

static uint16_t guest_cards(const struct pd_ctl *c)
{
    uint16_t m = 0;
    static int warned;
    for (const char *p = g_cards; *p;) {
        uint16_t b = pd_card_bit(c, p);
        if (!b && !warned) {
            warned = 1;
            pd_log("card %.40s is not a card of gate block %s: windows do not cover it", p, g_blk.path);
        }
        m |= b;
        p = strchr(p, ',');
        if (!p)
            break;
        p++;
    }
    int n = __atomic_load_n(&pd_nctx, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (pd_ctx[i].uuid[0] && !pd_ctx[i].dead)
            m |= pd_card_bit(c, pd_ctx[i].uuid);
    return m ? m : pd_card_bit(c, g_uuid);
}

/* g_mu held. */
static int attach_locked(const char *uuid)
{
    if (g_me)
        return 0;
    if (!uuid || !*uuid)
        uuid = getenv("PAOD_GPU");
    if ((!uuid || !*uuid) && __atomic_load_n(&pd_nctx, __ATOMIC_ACQUIRE) > 0 && pd_ctx[0].uuid[0])
        uuid = pd_ctx[0].uuid;
    if (!uuid || !*uuid)
        return -ENODEV;
    char first[64];                                  /* several cards: the block is found through the first */
    snprintf(g_cards, sizeof g_cards, "%s", uuid);
    snprintf(first, sizeof first, "%.*s", (int)strcspn(uuid, ","), uuid);
    uuid = first;
    char path[256];
    pd_block_path(path, sizeof path, uuid);
    if (pd_block_open(&g_blk, path) != 0) {
        g_unmanaged = 1;
        snprintf(g_uuid, sizeof g_uuid, "%s", uuid);
        return PAOD_UNMANAGED;
    }
    uint32_t pid = (uint32_t)getpid();
    struct pd_guest *me = NULL;
    for (int i = 0; i < PD_MAX_GUESTS && !me; i++) {
        uint32_t z = 0;
        if (pd_cas(&g_blk.guests[i].pid, &z, pid))
            me = &g_blk.guests[i];
    }
    if (!me) {
        pd_block_close(&g_blk);
        return -EBUSY;
    }
    memset((char *)me + sizeof me->pid, 0, sizeof *me - sizeof me->pid);
    me->start_ticks = pd_proc_start(pid);
    snprintf(g_uuid, sizeof g_uuid, "%s", uuid);
    me->card_mask = guest_cards(g_blk.ctl);          /* a block shared by several cards: which ones this guest is on */
    pd_store(&me->start_real_ns, pd_realtime());
    g_me = me;
    g_req = 0;
    g_pid = (pid_t)pid;
    g_unmanaged = 0;
    pd_log("guest attached: card %s, slot %d", g_uuid, (int)(me - g_blk.guests));
    return 0;
}

API int paod_attach(const char *gpu_uuid)
{
    pthread_mutex_lock(&g_mu);
    int r = attach_locked(gpu_uuid);
    pthread_mutex_unlock(&g_mu);
    return r;
}

#include "guest_bubble.h"

static void ring(struct pd_ctl *c)
{
    pd_add(&c->doorbell, 1);
    pd_futex_wake(&c->doorbell, INT_MAX);
}

/* Withdraw request n and wait until the arbiter has closed it out. */
static void withdraw(struct pd_guest *me, struct pd_ctl *c, uint32_t n)
{
    pd_store(&me->rel, n);
    ring(c);
    uint64_t t_end = pd_now() + 1000000000ull;
    for (;;) {
        uint32_t d = pd_load(&me->done);
        if (d == n || pd_now() >= t_end || !arbiter_alive(c, pd_now()))
            return;
        pd_futex_wait(&me->done, d, 20000000ll);
    }
}

static int window_begin_impl(uint64_t want_ns, uint64_t min_ns, int64_t timeout_ns, struct paod_grant *g)
{
    pthread_mutex_lock(&g_mu);
    if (g)
        memset(g, 0, sizeof *g);
    if (g_held) {
        pthread_mutex_unlock(&g_mu);
        return -EALREADY;
    }
    /* A card without an arbiter can still have a training job that lends its waits: look for one before saying so. */
    const int att = g_me ? 0 : attach_locked(NULL);
    if (att != 0 && att != PAOD_UNMANAGED) {
        pthread_mutex_unlock(&g_mu);
        return att;
    }
    if (!clean_per_window() && !g_clean_pinned) {
        g_clean_pinned = 1;                          /* default: move there with the first request and stay */
        enter_clean_cpu();
    }
    uint64_t t0 = pd_now();
    const uint64_t t_end = timeout_ns < 0 ? UINT64_MAX : t0 + (uint64_t)timeout_ns;
    const int b = bubble_begin(want_ns, min_ns, t0, t_end);        /* a wait of the training job on this card, if any */
    if (b != 0) {
        if (b < 0) {
            g_stats.not_granted++;
            pthread_mutex_unlock(&g_mu);
            return b;
        }
        if (clean_per_window())
            enter_clean_cpu();
        if (g_pg)
            pg_read(g_pg_w0);
        __atomic_store_n(&g_held, 1, __ATOMIC_RELEASE);
        g_stats.wait_ns_total += g_cur.grant_mono_ns - t0;
        if (g)
            *g = g_cur;
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    struct pd_guest *me = g_me;
    struct pd_ctl *c = me ? g_blk.ctl : NULL;
    if (!me || !arbiter_alive(c, t0)) {
        pthread_mutex_unlock(&g_mu);
        return PAOD_UNMANAGED;
    }
    const uint32_t n = ++g_req;
    me->card_mask = guest_cards(c);                  /* contexts on further cards may have appeared since */
    me->want_ns = want_ns;
    me->min_ns = min_ns;
    me->req_mono_ns = t0;
    pd_store(&me->req, n);
    ring(c);
    int rc = 0;
    for (;;) {
        uint32_t gr = pd_load(&me->grant);
        if (gr == n)
            break;
        if (pd_load(&me->done) == n) {           /* closed out without a grant */
            rc = -ECANCELED;
            break;
        }
        uint64_t now = pd_now();
        if (now >= t_end) {
            withdraw(me, c, n);
            rc = -ETIMEDOUT;
            break;
        }
        if (!arbiter_alive(c, now)) {
            pd_store(&me->rel, n);               /* a later arbiter closes it out */
            rc = -ENODEV;
            break;
        }
        if (now - t0 < g_spin_ns) {
            pd_relax();
            continue;
        }
        uint64_t rem = t_end - now;
        pd_futex_wait(&me->grant, gr, (int64_t)(rem < 20000000ull ? rem : 20000000ull));
    }
    if (rc != 0) {
        g_stats.not_granted++;
        pthread_mutex_unlock(&g_mu);
        return rc;
    }
    if (clean_per_window())
        enter_clean_cpu();
    g_cur.win_seq = me->win_seq;
    g_cur.request_mono_ns = t0;
    g_cur.grant_mono_ns = me->grant_mono_ns;
    g_cur.deadline_mono_ns = me->deadline_mono_ns;
    g_cur.length_ns = me->deadline_mono_ns - me->grant_mono_ns;
    g_cur.hosts = me->report_hosts;
    g_cur.source = PAOD_SRC_GATE;
    if (g_pg)
        pg_read(g_pg_w0);
    __atomic_store_n(&g_held, 1, __ATOMIC_RELEASE);
    g_stats.wait_ns_total += g_cur.grant_mono_ns - t0;
    if (g)
        *g = g_cur;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

static int window_end_impl(struct paod_report *r)
{
    pthread_mutex_lock(&g_mu);
    if (r)
        memset(r, 0, sizeof *r);
    if (!g_held) {
        pthread_mutex_unlock(&g_mu);
        return -EINVAL;
    }
    struct pd_guest *me = g_me;
    struct pd_ctl *c = g_blk.ctl;
    const uint32_t n = g_req;
    /* nothing of ours may still be running when the card goes back */
    if (pd_ready > 0 && pd_cuCtxGetCurrent && pd_cuCtxSynchronize && !getenv("PAOD_GUEST_NOSYNC")) {
        void *cur = NULL;
        int have = pd_cuCtxGetCurrent(&cur) == 0 && cur;
        int nctx = __atomic_load_n(&pd_nctx, __ATOMIC_ACQUIRE);
        if (nctx > 1 && pd_cuCtxSetCurrent) {
            /* an operator on several cards: every context of the process, then back to the caller's */
            pthread_mutex_lock(&pd_ctx_mu);
            for (int i = 0; i < pd_nctx; i++)
                if (!pd_ctx[i].dead && pd_cuCtxSetCurrent(pd_ctx[i].ctx) == 0)
                    pd_cuCtxSynchronize();
            pthread_mutex_unlock(&pd_ctx_mu);
            pd_cuCtxSetCurrent(have ? cur : NULL);
        } else if (have) {
            pd_cuCtxSynchronize();
        }
    }
    int paged = 0;                                   /* our work is finished: did the driver move pages for it? */
    if (g_pg) {
        uint64_t v[3];
        pg_read(v);
        for (int i = 0; i < 3; i++) {
            if (v[i] != g_pg_w0[i])
                paged = 1;
            g_pg_in_win[i] += v[i] - g_pg_w0[i];
        }
        g_pg_windows++;
        g_pg_paged += (uint64_t)paged;
    }
    __atomic_store_n(&g_held, 0, __ATOMIC_RELEASE);
    if (b_held) {                                    /* the window was a wait of the training job: it goes back to the job */
        bubble_end(r, paged);
        if (clean_per_window())
            leave_clean_cpu();
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    pd_store(&me->rel, n);
    ring(c);
    if (clean_per_window())
        leave_clean_cpu();
    uint64_t t_end = pd_now() + 1000000000ull;
    int rc = 0;
    for (unsigned it = 0;; it++) {
        uint32_t d = pd_load(&me->done);
        if (d == n)
            break;
        uint64_t now = pd_now();
        if (now >= t_end || !arbiter_alive(c, now)) {
            rc = -ENODEV;
            break;
        }
        if (it < 200) {
            pd_relax();
            continue;
        }
        pd_futex_wait(&me->done, d, 20000000ll);
    }
    g_stats.windows++;
    if (rc == 0) {
        uint32_t f = me->report_flags;
        if (r) {
            r->win_seq = g_cur.win_seq;
            r->flags = f | (paged ? PAOD_WF_PAGED : 0);
            r->hosts = me->report_hosts;
            r->used_ns = me->used_ns;
            r->clock_mhz = me->hw_clock_mhz;
            r->power_w = me->hw_power_w;
            r->temp_c = me->hw_temp_c;
            r->hw_reasons = me->hw_reasons;
        }
        if (!(f & PAOD_WF_BREACH))
            g_stats.clean++;
        if (f & PD_WF_REVOKED)
            g_stats.revoked++;
        g_stats.held_ns_total += me->used_ns;
    }
    pthread_mutex_unlock(&g_mu);
    return rc;
}

API void paod_set_wait_spin_ns(uint64_t ns)
{
    g_spin_ns = ns;
}

API uint64_t paod_now_ns(void)
{
    return pd_now();
}

/* Time left in the window this process holds; 0 if it holds none or the arbiter has taken the card back early
 * (the deadline in the shared block is live: the arbiter moves it to "now" when it revokes a window). */
API uint64_t paod_window_remaining_ns(void)
{
    struct pd_guest *me = g_me;
    if (!__atomic_load_n(&g_held, __ATOMIC_ACQUIRE))
        return 0;
    if (b_held)
        return bubble_remaining();
    if (!me)
        return 0;
    uint64_t dl = pd_load(&me->deadline_mono_ns), now = pd_now();
    return dl > now ? dl - now : 0;
}

/* Longest window the arbiter of this card grants, 0 if not attached. */
API uint64_t paod_max_window_ns(void)
{
    pthread_mutex_lock(&g_mu);
    if (!g_me && !g_unmanaged)
        attach_locked(NULL);
    uint64_t v = g_me ? g_blk.ctl->max_window_ns : 0;
    pthread_mutex_unlock(&g_mu);
    return v;
}

API void paod_get_stats(struct paod_stats *s)
{
    *s = g_stats;
}

API const char *paod_gpu(void)
{
    return g_uuid;
}

/* The state of segmented mode and of automatic windowing (guest_seg.h, guest_auto.h) is under this lock. */
static pthread_mutex_t g_seg_mu = PTHREAD_MUTEX_INITIALIZER;

#include "guest_auto.h"
#include "guest_seg.h"
#include "guest_plan_api.h"

__attribute__((destructor)) static void guest_fini(void)
{
    /* Note: g_vram_slot is intentionally NOT cleared here before exit_files() closes /dev/nvidia*;
     * pd_slot_alive() clears it once the process reaches EXIT_ZOMBIE and NVML free VRAM rises back up. */
    if (g_held && b_held && b_end) {                  /* a wait of the training job held at exit: the job gets it back now */
        b_end(b_slot, pd_now() - g_cur.grant_mono_ns);
        b_held = 0;
        g_held = 0;
    }
    if (!g_me || g_pid != getpid())
        return;
    tr_exit_summary();
    if (g_held) {
        pd_store(&g_me->rel, g_req);
        ring(g_blk.ctl);
        withdraw(g_me, g_blk.ctl, g_req);
    }
    pd_store(&g_me->start_real_ns, 0);
    pd_store(&g_me->pid, 0);
}
