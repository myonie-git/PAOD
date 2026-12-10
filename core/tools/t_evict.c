/* t_evict.c: test tool, not part of the system.   t-evict CPU BYTES
 *
 * An idle-priority (SCHED_IDLE) loop pinned to CPU that keeps reading BYTES of its own memory, one byte per cache
 * line. Like paod-awake it only runs while nothing else wants that CPU and keeps the core awake at full frequency;
 * unlike it, it pushes whatever the other thread of that CPU left in the caches out of them while that thread is
 * off the CPU. BYTES = 0: only spin (the same as paod-awake). Used to separate "the core went to sleep" from "the
 * caches were emptied" in the launch-bound tests. Exits when its parent is gone.
 */
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: t-evict CPU BYTES\n");
        return 2;
    }
    int cpu = atoi(argv[1]);
    size_t bytes = strtoull(argv[2], NULL, 0);
    pid_t parent = getppid();
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        perror("sched_setaffinity");
        return 1;
    }
    struct sched_param sp = {0};
    if (sched_setscheduler(0, SCHED_IDLE, &sp) != 0) {
        perror("sched_setscheduler(SCHED_IDLE)");
        return 1;
    }
    volatile unsigned char *buf = NULL;
    if (bytes) {
        buf = malloc(bytes);
        if (!buf) {
            perror("malloc");
            return 1;
        }
        memset((void *)buf, 1, bytes);
    }
    unsigned long sum = 0, n = 0;
    for (;;) {
        if (!bytes) {
            for (int i = 0; i < 4096; i++)
                __builtin_ia32_pause();
        } else {
            for (size_t i = 0; i < bytes; i += 64)
                sum += buf[i];
        }
        if ((++n & 15) == 0 && getppid() != parent)
            return (int)(sum & 0);
    }
}
