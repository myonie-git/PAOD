/* guest_vram.h: the admission queue for guests' device memory (PAOD_VRAM_ADMIT=1 / PAOD_VRAM_NEED_MB). Part of
 * libpaod_guest.so, included once by guest.c (it uses the pageable-memory state declared before it). */

/* ---- multi-agent VRAM admission queue (PAOD_VRAM_ADMIT=1 / PAOD_VRAM_NEED_MB) --------- *
 * CPU preparation (imports, nvcc / Triton compilation) runs in parallel with zero VRAM held.
 * Right before the first device allocation (cuMemAlloc), guests coordinate in FIFO order via a
 * kernel-managed flock queue (<dir>/vram-<uuid>.q) and a shared ledger (<dir>/vram-<uuid>.shm)
 * that tracks each live guest's unmaterialized reservation max(0, need_j - alloc_j), preventing
 * lazy-allocation stampedes and auto-reclaiming slots if a guest crashes or receives SIGKILL. */
#define VRAM_MAGIC 0x4d415256534f4950ull             /* "PIOSVRAM" */
#define VRAM_SLOTS 64
struct vram_slot {
    uint32_t pid;
    uint32_t start_ticks;
    uint64_t need_bytes;
    uint64_t alloc_bytes;
    uint64_t admit_mono_ns;
};
struct vram_shm {
    uint64_t magic;
    uint64_t n_admitted;
    uint64_t n_waited;
    uint64_t wait_ns_total;
    struct vram_slot slots[VRAM_SLOTS];
    uint8_t pad[4096 - 32 - VRAM_SLOTS * sizeof(struct vram_slot)];
};
_Static_assert(sizeof(struct vram_shm) == 4096, "vram_shm size");

static uint64_t g_vram_need;                         /* PAOD_VRAM_NEED_MB (default 1024 MiB when enabled) */
static uint64_t g_vram_keep = 512ull << 20;          /* PAOD_VRAM_RESERVE_MB (default 512 MiB kept for service) */
static uint64_t g_vram_timeout_ns = 300000000000ull; /* PAOD_VRAM_TIMEOUT_S (default 300 s) */
static uint64_t g_vram_wait_ns, g_vram_peers_at_entry, g_vram_free_at_entry;
static int g_vram_ctx_counted;
static struct vram_shm *g_vram_map;
static struct vram_slot *g_vram_slot;
static pthread_mutex_t g_vram_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_nvml_dev;
static int (*g_nvml_mem)(void *, void *);
#define VA_BLOCKS 4096
static struct {
    uint64_t ptr, size;
} g_va_blk[VA_BLOCKS];

static int vram_query_free(const char *uuid, uint64_t *free_out)
{
    /* Query NVML first so waiting guests hold 0 MiB of CUDA context memory while queued! */
    if (!g_nvml_mem) {
        void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (h) {
            int (*init_fn)(void) = dlsym(h, "nvmlInit_v2");
            int (*by_uuid)(const char *, void **) = dlsym(h, "nvmlDeviceGetHandleByUUID");
            int (*mem_fn)(void *, void *) = dlsym(h, "nvmlDeviceGetMemoryInfo");
            if (init_fn && by_uuid && mem_fn && init_fn() == 0 && by_uuid(uuid, &g_nvml_dev) == 0)
                g_nvml_mem = mem_fn;
        }
    }
    if (g_nvml_mem && g_nvml_dev) {
        struct { unsigned long long total, free, used; } m = {0, 0, 0};
        if (g_nvml_mem(g_nvml_dev, &m) == 0) {
            *free_out = (uint64_t)m.free;
            return 0;
        }
    }
    if (g_mem_info) {
        size_t fr = 0, tot = 0;
        if (g_mem_info(&fr, &tot) == 0) {
            *free_out = (uint64_t)fr;
            return 0;
        }
    }
    return -1;
}

static void vram_post_ctx(const struct pd_slot *s, int r)
{
    if (r != 0 || s->kind != PD_K_CTX_CREATE || !g_vram_slot || g_vram_ctx_counted)
        return;
    pthread_mutex_lock(&g_vram_mu);
    if (!g_vram_ctx_counted && g_vram_slot && g_vram_free_at_entry > 0) {
        g_vram_ctx_counted = 1;
        uint64_t fr_now = 0;
        const char *u = getenv("PAOD_GPU");
        char uuid[64] = {0};
        if (u && *u)
            snprintf(uuid, sizeof uuid, "%.*s", (int)strcspn(u, ","), u);
        if (uuid[0] && vram_query_free(uuid, &fr_now) == 0 && g_vram_free_at_entry > fr_now) {
            uint64_t ctx_b = g_vram_free_at_entry - fr_now;
            if (ctx_b > (600ull << 20))
                ctx_b = 400ull << 20;
            __atomic_fetch_add(&g_vram_slot->alloc_bytes, ctx_b, __ATOMIC_RELAXED);
        } else {
            __atomic_fetch_add(&g_vram_slot->alloc_bytes, 380ull << 20, __ATOMIC_RELAXED);
        }
    }
    pthread_mutex_unlock(&g_vram_mu);
}

static void vram_admit_once(void)
{
    if (__atomic_load_n(&g_vram_done, __ATOMIC_ACQUIRE))
        return;
    pthread_mutex_lock(&g_vram_mu);
    if (g_vram_done) {
        pthread_mutex_unlock(&g_vram_mu);
        return;
    }
    const char *u = getenv("PAOD_GPU");
    if ((!u || !*u) && __atomic_load_n(&pd_nctx, __ATOMIC_ACQUIRE) > 0 && pd_ctx[0].uuid[0])
        u = pd_ctx[0].uuid;
    if (!u || !*u) {
        __atomic_store_n(&g_vram_done, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_vram_mu);
        return;
    }
    char uuid[64], qpath[320], spath[320];
    snprintf(uuid, sizeof uuid, "%.*s", (int)strcspn(u, ","), u);
    const char *dir = pd_dir();
    mkdir(dir, 0755);
    snprintf(qpath, sizeof qpath, "%s/vram-%s.q", dir, uuid);
    snprintf(spath, sizeof spath, "%s/vram-%s.shm", dir, uuid);

    int qfd = open(qpath, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    int sfd = open(spath, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (qfd < 0 || sfd < 0) {
        if (qfd >= 0) close(qfd);
        if (sfd >= 0) close(sfd);
        __atomic_store_n(&g_vram_done, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_vram_mu);
        return;
    }
    flock(sfd, LOCK_EX);
    struct stat st;
    if (fstat(sfd, &st) == 0 && st.st_size != (off_t)sizeof(struct vram_shm)) {
        if (ftruncate(sfd, sizeof(struct vram_shm)) < 0) {}
    }
    struct vram_shm *shm = mmap(NULL, sizeof(struct vram_shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (shm != MAP_FAILED && shm->magic != VRAM_MAGIC) {
        memset(shm, 0, sizeof *shm);
        shm->magic = VRAM_MAGIC;
    }
    flock(sfd, LOCK_UN);
    if (shm == MAP_FAILED) {
        close(qfd);
        close(sfd);
        __atomic_store_n(&g_vram_done, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_vram_mu);
        return;
    }

    const uint64_t t0 = pd_now(), t_end = t0 + g_vram_timeout_ns;
    int waited = 0;
    /* Strict FIFO head-of-line queue: waiting guests hold 0 MiB of GPU context VRAM while blocked here */
    flock(qfd, LOCK_EX);
    for (;;) {
        flock(sfd, LOCK_EX);
        uint64_t unspent = 0, n_live = 0;
        int free_idx = -1;
        for (int i = 0; i < VRAM_SLOTS; i++) {
            struct vram_slot *s = &shm->slots[i];
            uint32_t spid = __atomic_load_n(&s->pid, __ATOMIC_ACQUIRE);
            if (spid && !pd_slot_alive(spid, s->start_ticks)) {
                memset(s, 0, sizeof *s);
                spid = 0;
            }
            if (spid == 0) {
                if (free_idx < 0)
                    free_idx = i;
            } else {
                n_live++;
                uint64_t nd = __atomic_load_n(&s->need_bytes, __ATOMIC_RELAXED);
                uint64_t al = __atomic_load_n(&s->alloc_bytes, __ATOMIC_RELAXED);
                if (nd > al)
                    unspent += nd - al;
            }
        }
        uint64_t fr = 0;
        int mok = (vram_query_free(uuid, &fr) == 0);
        uint64_t pred_free = (mok && fr > unspent) ? (fr - unspent) : 0;
        int ok = !mok || free_idx < 0
                 || pred_free >= g_vram_need + g_vram_keep
                 || (n_live == 0 && fr >= g_vram_need)
                 || pd_now() >= t_end;
        if (ok) {
            uint64_t now = pd_now();
            if (free_idx >= 0) {
                struct vram_slot *s = &shm->slots[free_idx];
                uint32_t mypid = (uint32_t)getpid();
                s->start_ticks = pd_proc_start(mypid);
                s->need_bytes = g_vram_need;
                s->alloc_bytes = 0;
                s->admit_mono_ns = now;
                __atomic_store_n(&s->pid, mypid, __ATOMIC_RELEASE);
                g_vram_slot = s;
            }
            shm->n_admitted++;
            if (waited) {
                shm->n_waited++;
                shm->wait_ns_total += now - t0;
            }
            g_vram_wait_ns = now - t0;
            g_vram_peers_at_entry = n_live;
            g_vram_free_at_entry = fr;
            flock(sfd, LOCK_UN);
            break;
        }
        flock(sfd, LOCK_UN);
        waited = 1;
        const struct timespec nap = { 0, 5 * 1000 * 1000 };
        nanosleep(&nap, NULL);
    }
    flock(qfd, LOCK_UN);
    close(qfd);
    close(sfd);
    g_vram_map = shm;
    __atomic_store_n(&g_vram_done, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_vram_mu);
}
