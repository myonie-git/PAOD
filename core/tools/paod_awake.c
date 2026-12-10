/* paod-awake CPU [CGROUP [GATE-BLOCK]]: keeps one CPU awake while a timing thread there waits for a window.
 *
 * A pause loop pinned to that CPU at SCHED_IDLE priority. With it the core never enters an idle state and keeps
 * its frequency, so a timing thread that slept while waiting for a window finds the core as it left it (measured
 * on a 2-socket Xeon with the schedutil governor: without it the core sits at its lowest frequency during the
 * windows and a launch-bound reading is 2.6 times too long). Needs no privileges. Exits
 * when its parent exits.
 *
 * SCHED_IDLE does not mean "runs only when nothing else wants the CPU": the scheduler still owes the loop its
 * share (weight 3 against 1024) and pays it in whole slices. Measured on Linux 6.8: a busy thread on the same CPU
 * is taken off it for 3.0 ms once every 1.03 s. In a window that is a trial 3 ms late, which overruns the window
 * when it is the last trial in it. So with GATE-BLOCK (the card's gate block, <dir>/gate-<GPU-UUID>) the loop
 * watches the grant: from the moment the arbiter grants a window until the gate opens again it sleeps, and the
 * timing thread has the CPU to itself. It keeps spinning while the gate is closed but the window not yet
 * granted: that is the time the service takes to finish what it has on the card (20 to 30 ms per window with a
 * busy LLM engine), and the core must not go idle then.
 *
 * CGROUP: a cgroup to enter first (the reserved-core cgroup, when root has set one up: only its members may
 * run on that CPU); "" for none. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "pd_gate.h"

#define STALE_NS 500000000ull       /* a deadline this far in the past: the arbiter is gone, ignore the block */

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* The gate block, mapped read-only; NULL if it is not there or not a block of this version. */
static const struct pd_ctl *map_block(const char *path)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < sizeof(struct pd_ctl)) {
        close(fd);
        return NULL;
    }
    void *m = mmap(NULL, sizeof(struct pd_ctl), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return NULL;
    const struct pd_ctl *c = m;
    if (c->magic != PD_GATE_MAGIC || c->version != PD_GATE_VERSION) {
        munmap(m, sizeof(struct pd_ctl));
        return NULL;
    }
    return c;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: paod-awake CPU [CGROUP [GATE-BLOCK]]\n");
        return 2;
    }
    int cpu = atoi(argv[1]);
    pid_t parent = getppid();
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (getppid() != parent)                       /* the parent went away before the line above */
        return 0;
    if (argc > 2 && argv[2][0]) {
        char path[512], buf[32];
        snprintf(path, sizeof path, "%s/cgroup.procs", argv[2]);
        int fd = open(path, O_WRONLY | O_CLOEXEC);
        int n = snprintf(buf, sizeof buf, "%d\n", (int)getpid());
        if (fd < 0 || write(fd, buf, (size_t)n) != n)
            fprintf(stderr, "paod-awake: cannot enter %s: %s\n", argv[2], strerror(errno));
        if (fd >= 0)
            close(fd);
    }
    const struct pd_ctl *ctl = NULL;
    if (argc > 3 && argv[3][0]) {
        ctl = map_block(argv[3]);
        if (!ctl)
            fprintf(stderr, "paod-awake: no gate block at %s: will not get out of the way during windows\n", argv[3]);
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        fprintf(stderr, "paod-awake: cannot run on cpu %d: %s\n", cpu, strerror(errno));
        return 1;
    }
    struct sched_param sp = { .sched_priority = 0 };
    if (sched_setscheduler(0, SCHED_IDLE, &sp) != 0) {
        fprintf(stderr, "paod-awake: cannot switch to SCHED_IDLE: %s\n", strerror(errno));
        return 1;
    }
    const struct timespec nap = { 0, 100 * 1000 * 1000 }, fallback = { 0, 200 * 1000 };
    unsigned n = 0;
    for (;;) {
        if (ctl) {
            /* deadline_mono_ns is set when a window is granted and cleared when the gate opens again */
            uint64_t dl = __atomic_load_n(&ctl->deadline_mono_ns, __ATOMIC_RELAXED);
            if (dl != 0) {
                uint32_t gate = __atomic_load_n(&ctl->gate, __ATOMIC_SEQ_CST);
                if (gate != 0 && now_ns() < dl + STALE_NS) {
                    /* a guest has the card: sleep until the arbiter opens the gate (it wakes this futex) */
                    long r = syscall(SYS_futex, (uint32_t *)&ctl->gate, FUTEX_WAIT, gate, &nap, NULL, 0);
                    if (r == -1 && errno != EAGAIN && errno != ETIMEDOUT && errno != EINTR)
                        nanosleep(&fallback, NULL);          /* futex on a read-only mapping refused: poll */
                    if (getppid() != parent)
                        return 0;
                    continue;
                }
            }
        }
        __builtin_ia32_pause();
        if (++n == (1u << 22)) {
            n = 0;
            if (getppid() != parent)
                return 0;
        }
    }
}
