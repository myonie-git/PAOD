/* cpu_keep: keep one logical CPU busy with PAUSE so that a frequency governor that follows utilisation
 * (schedutil) holds the core at its top frequency, while leaving the core's execution resources to the sibling
 * thread.  Meant to run at nice 19 on the sibling of the CPU a guest's timing thread is pinned to.
 *   cpu_keep CPU [SECONDS]     pins itself to CPU, spins until SIGTERM or SECONDS (default 600) have passed
 * User level, no privileges.  gcc -O2 -o cpu_keep cpu_keep.c */
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stop;
static void on_term(int s) { (void)s; stop = 1; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: cpu_keep CPU [SECONDS]\n"); return 2; }
    int cpu = atoi(argv[1]);
    double secs = argc > 2 ? atof(argv[2]) : 600.0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set) != 0) { perror("sched_setaffinity"); return 1; }
    if (nice(19) == -1) { /* stays at the current priority */ }
    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (!stop) {
        for (int i = 0; i < 200000; i++) __builtin_ia32_pause();
        clock_gettime(CLOCK_MONOTONIC, &t);
        if ((t.tv_sec - t0.tv_sec) + (t.tv_nsec - t0.tv_nsec) * 1e-9 > secs) break;
    }
    return 0;
}
