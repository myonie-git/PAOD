/* Helpers shared by the libraries, the arbiter and the tools. Header only. */
#ifndef PD_COMMON_H
#define PD_COMMON_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "pd_gate.h"

#define pd_likely(x)   __builtin_expect(!!(x), 1)
#define pd_unlikely(x) __builtin_expect(!!(x), 0)

/* Sequentially consistent accesses to fields of the shared block. */
#define pd_load(p)        __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define pd_store(p, v)    __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define pd_add(p, v)      __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#define pd_sub(p, v)      __atomic_sub_fetch((p), (v), __ATOMIC_SEQ_CST)
#define pd_cas(p, e, v)   __atomic_compare_exchange_n((p), (e), (v), 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)

static inline uint64_t pd_now(void)
{
    struct timespec ts;
#ifdef PD_RAW_CLOCK                  /* a library that replaces clock_gettime in its process asks the kernel itself */
    syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t pd_realtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline void pd_relax(void)
{
    __builtin_ia32_pause();
}

/* Sleep while *addr == expect, at most timeout_ns (negative: no limit).
 * Returns 0 if woken or the value differed, 1 on timeout. */
static inline int pd_futex_wait(uint32_t *addr, uint32_t expect, int64_t timeout_ns)
{
    struct timespec ts, *tp = NULL;
    if (timeout_ns >= 0) {
        ts.tv_sec = timeout_ns / 1000000000ll;
        ts.tv_nsec = timeout_ns % 1000000000ll;
        tp = &ts;
    }
    long r = syscall(SYS_futex, addr, FUTEX_WAIT, expect, tp, NULL, 0);
    return (r == -1 && errno == ETIMEDOUT) ? 1 : 0;
}

static inline void pd_futex_wake(uint32_t *addr, int n)
{
    syscall(SYS_futex, addr, FUTEX_WAKE, n, NULL, NULL, 0);
}

static inline const char *pd_dir(void)
{
    const char *d = getenv("PAOD_DIR");
    return (d && *d) ? d : PD_DIR_DEFAULT;
}

static inline void pd_block_path(char *out, size_t n, const char *uuid)
{
    snprintf(out, n, "%s/gate-%s", pd_dir(), uuid);
}

/* Map an existing gate block. Returns 0, or -1 (missing, wrong magic/version/size). */
static inline int pd_block_open(struct pd_block *b, const char *path)
{
    memset(b, 0, sizeof *b);
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size != PD_BLOCK_SIZE) {
        close(fd);
        return -1;
    }
    void *m = mmap(NULL, PD_BLOCK_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return -1;
    struct pd_ctl *c = (struct pd_ctl *)m;
    if (c->magic != PD_GATE_MAGIC || c->version != PD_GATE_VERSION || c->block_size != PD_BLOCK_SIZE) {
        munmap(m, PD_BLOCK_SIZE);
        return -1;
    }
    b->ctl = c;
    b->hosts = (struct pd_host *)((char *)m + PD_OFF_HOSTS);
    b->guests = (struct pd_guest *)((char *)m + PD_OFF_GUESTS);
    b->wlog = (struct pd_wlog *)((char *)m + PD_OFF_WLOG);
    b->ino = (uint64_t)st.st_ino;
    snprintf(b->path, sizeof b->path, "%s", path);
    return 0;
}

static inline void pd_block_close(struct pd_block *b)
{
    if (b->ctl)
        munmap(b->ctl, PD_BLOCK_SIZE);
    memset(b, 0, sizeof *b);
}

/* 1 if a process with this pid exists (whoever owns it). */
static inline int pd_pid_alive(uint32_t pid)
{
    if (pid == 0)
        return 0;
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
}

/* Low 32 bits of a process's start time in clock ticks (/proc/PID/stat, field 22); 0 if it does not
 * exist. Together with the pid this names one process: a reused pid has another start time. */
static inline uint32_t pd_proc_start(uint32_t pid)
{
    char path[64], buf[1024];
    snprintf(path, sizeof path, "/proc/%u/stat", pid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n <= 0)
        return 0;
    buf[n] = 0;
    char *p = strrchr(buf, ')');                 /* the command name may contain spaces and parentheses */
    if (!p)
        return 0;
    p++;
    while (*p == ' ')
        p++;
    if (*p == 'Z' || *p == 'X')                  /* zombie: exit_files() already closed all descriptors */
        return 0;
    p = strchr(p, ' ');
    for (int field = 4; field <= 22 && p; field++) {
        while (*p == ' ')
            p++;
        if (field == 22) {
            unsigned long long v = strtoull(p, NULL, 10);
            return (uint32_t)v ? (uint32_t)v : 1u;
        }
        p = strchr(p, ' ');
    }
    return 0;
}

/* 1 if the process that claimed a slot (pid, start_ticks) is still that process. */
static inline int pd_slot_alive(uint32_t pid, uint32_t start_ticks)
{
    return pid != 0 && pd_proc_start(pid) == start_ticks;
}

#endif
