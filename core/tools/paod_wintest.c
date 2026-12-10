/* paod-wintest: a guest that asks for windows at a fixed pace and does nothing on the GPU.
 * Exercises the gate against a real host and measures the control path.
 *
 *   paod-wintest --gpu GPU-UUID [--n 100] [--want-us 15000] [--min-us 0] [--hold-us 14000]
 *               [--period-us 100000] [--timeout-ms 5000] [--spin-us 0] [--csv FILE] [--busy] [--secs S]
 *
 * Each round: ask for want-us, keep the window for hold-us (sleeping, or spinning with --busy), give it
 * back, then wait until period-us after the round started. hold-us longer than the grant tests the
 * revocation. Prints one summary; --csv writes one line per round.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "paod.h"

static void sleep_until(uint64_t t)
{
    uint64_t now = paod_now_ns();
    if (t <= now)
        return;
    struct timespec ts = {(time_t)((t - now) / 1000000000ull), (long)((t - now) % 1000000000ull)};
    nanosleep(&ts, NULL);
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static double pct(uint64_t *v, int n, double q)
{
    if (n == 0)
        return 0;
    int i = (int)(q * n);
    if (i >= n)
        i = n - 1;
    return (double)v[i] / 1000.0;
}

int main(int argc, char **argv)
{
    const char *gpu = NULL, *csv = NULL;
    int n = 100, busy = 0;
    uint64_t want = 15000, minw = 0, hold = 14000, period = 100000, spin = 0;
    long timeout_ms = 5000;
    double secs = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--gpu")) gpu = v, i++;
        else if (!strcmp(a, "--n")) n = atoi(v), i++;
        else if (!strcmp(a, "--want-us")) want = strtoull(v, NULL, 10), i++;
        else if (!strcmp(a, "--min-us")) minw = strtoull(v, NULL, 10), i++;
        else if (!strcmp(a, "--hold-us")) hold = strtoull(v, NULL, 10), i++;
        else if (!strcmp(a, "--period-us")) period = strtoull(v, NULL, 10), i++;
        else if (!strcmp(a, "--timeout-ms")) timeout_ms = atol(v), i++;
        else if (!strcmp(a, "--secs")) secs = atof(v), i++;
        else if (!strcmp(a, "--spin-us")) spin = strtoull(v, NULL, 10), i++;
        else if (!strcmp(a, "--csv")) csv = v, i++;
        else if (!strcmp(a, "--busy")) busy = 1;
        else {
            fprintf(stderr, "unknown option %s\n", a);
            return 2;
        }
    }
    if (!gpu) {
        fprintf(stderr, "usage: paod-wintest --gpu GPU-UUID [options]\n");
        return 2;
    }
    int r = paod_attach(gpu);
    if (r != 0) {
        fprintf(stderr, "attach: %s\n", r == PAOD_UNMANAGED ? "no gate block for this card" : strerror(-r));
        return 1;
    }
    paod_set_wait_spin_ns(spin * 1000);
    FILE *f = csv ? fopen(csv, "w") : NULL;
    if (f)
        fprintf(f, "round,rc,win_seq,request_ns,grant_ns,deadline_ns,end_call_ns,end_ret_ns,flags,hosts,used_ns\n");
    uint64_t *wait = calloc((size_t)n, 8), *len = calloc((size_t)n, 8), *endc = calloc((size_t)n, 8);
    int ok = 0, clean = 0, revoked = 0, hostact = 0, other = 0, fail = 0, clockevt = 0;
    const uint64_t t_begin = paod_now_ns();
    for (int k = 0; k < n; k++) {
        uint64_t t0 = paod_now_ns();
        if (secs > 0 && (double)(t0 - t_begin) > secs * 1e9)
            break;
        struct paod_grant g;
        struct paod_report rep;
        r = paod_window_begin(want * 1000, minw * 1000, timeout_ms < 0 ? -1 : timeout_ms * 1000000ll, &g);
        if (r != 0) {
            fail++;
            if (f)
                fprintf(f, "%d,%d,0,%llu,0,0,0,0,0,0,0\n", k, r, (unsigned long long)t0);
            sleep_until(t0 + period * 1000);
            continue;
        }
        uint64_t until = g.grant_mono_ns + hold * 1000;
        if (busy)
            while (paod_now_ns() < until) {
            }
        else
            sleep_until(until);
        uint64_t t_endc = paod_now_ns();
        int r2 = paod_window_end(&rep);
        uint64_t t_endr = paod_now_ns();
        wait[ok] = g.grant_mono_ns - g.request_mono_ns;
        len[ok] = g.length_ns;
        endc[ok] = t_endr - t_endc;
        ok++;
        if (r2 == 0 && rep.hw_reasons)
            clockevt++;
        if (r2 != 0)
            other++;
        else if (!(rep.flags & PAOD_WF_BREACH))
            clean++;
        else {
            if (rep.flags & PAOD_WF_REVOKED)
                revoked++;
            if (rep.flags & PAOD_WF_HOSTACT)
                hostact++;
            if (rep.flags & PAOD_WF_BREACH & ~(PAOD_WF_REVOKED | PAOD_WF_HOSTACT))
                other++;
        }
        if (f)
            fprintf(f, "%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%llu\n", k, r2, (unsigned long long)g.win_seq,
                    (unsigned long long)g.request_mono_ns, (unsigned long long)g.grant_mono_ns,
                    (unsigned long long)g.deadline_mono_ns, (unsigned long long)t_endc, (unsigned long long)t_endr,
                    rep.flags, rep.hosts, (unsigned long long)rep.used_ns);
        sleep_until(t0 + period * 1000);
    }
    if (f)
        fclose(f);
    qsort(wait, (size_t)ok, 8, cmp_u64);
    qsort(len, (size_t)ok, 8, cmp_u64);
    qsort(endc, (size_t)ok, 8, cmp_u64);
    printf("rounds %d granted %d clean %d revoked %d host-activity %d other %d not-granted %d | card reported a clock event after %d\n",
           n, ok, clean, revoked, hostact, other, fail, clockevt);
    printf("request->grant us: p50 %.0f p90 %.0f p99 %.0f max %.0f\n", pct(wait, ok, .5), pct(wait, ok, .9),
           pct(wait, ok, .99), pct(wait, ok, 1.0));
    printf("granted length us: min %.0f p50 %.0f max %.0f | release call us: p50 %.0f p99 %.0f\n", pct(len, ok, 0),
           pct(len, ok, .5), pct(len, ok, 1.0), pct(endc, ok, .5), pct(endc, ok, .99));
    return 0;
}
