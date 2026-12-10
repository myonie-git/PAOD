/* paod-stat: print the state of a gate block.
 *   paod-stat GPU-UUID [--wlog N]      counters, host and guest slots, the last N window records
 *   paod-stat --list                   gate blocks in the gate directory
 */
#include "pd_common.h"

#include <dirent.h>

static void show(const char *uuid, int nlog)
{
    char path[256];
    struct pd_block b;
    pd_block_path(path, sizeof path, uuid);
    if (pd_block_open(&b, path) != 0) {
        printf("%s: no gate block (%s)\n", uuid, path);
        return;
    }
    struct pd_ctl *c = b.ctl;
    uint64_t now = pd_now();
    printf("card %s  arbiter pid %u gen %llu  heartbeat %.1f ms ago  gate %u  policy %s\n", c->gpu_uuid, c->daemon_pid,
           (unsigned long long)c->daemon_gen, (double)(now - c->hb_mono_ns) / 1e6, c->gate,
           c->policy == PD_POLICY_SLACK ? "slack" : "static");
    printf("config: max window %llu us, min %llu us, gap %llu us, ack timeout %llu us, hard cap %llu us, margin %llu us, duty %.2f\n",
           (unsigned long long)c->max_window_ns / 1000, (unsigned long long)c->min_window_ns / 1000,
           (unsigned long long)c->min_gap_ns / 1000, (unsigned long long)c->ack_timeout_ns / 1000,
           (unsigned long long)c->hard_cap_ns / 1000, (unsigned long long)c->margin_ns / 1000, c->duty_ppm / 1e6);
    double up = (double)(now - c->started_mono_ns) / 1e9;
    printf("attempts %llu  granted %llu  clean %llu  revoked %llu  host-activity %llu  ack-timeouts %llu  deferred %llu\n",
           (unsigned long long)c->n_requests, (unsigned long long)c->n_granted, (unsigned long long)c->n_clean,
           (unsigned long long)c->n_revoked, (unsigned long long)c->n_hostact, (unsigned long long)c->n_ack_timeouts,
           (unsigned long long)c->n_deferred);
    printf("time: up %.1f s, granted %.3f s, gate closed %.3f s (%.2f%% of up time), waiting for acks %.3f s\n", up,
           c->total_granted_ns / 1e9, c->total_closed_ns / 1e9, up > 0 ? 100.0 * c->total_closed_ns / 1e9 / up : 0,
           c->total_ackwait_ns / 1e9);
    for (int i = 0; i < PD_MAX_HOSTS; i++) {
        struct pd_host *h = &b.hosts[i];
        if (!h->pid)
            continue;
        printf("host[%d] pid %u%s ctx %u inflight %u parked %u submits %llu syncs %llu | launches counted %llu parks %llu "
               "parked-total %.3f s fail-open %llu sync-err %llu | last drain: wait %llu us + sync %llu us | hb %.0f ms ago\n",
               i, h->pid, pd_slot_alive(h->pid, h->start_ticks) ? "" : " (gone)", h->n_ctx, h->inflight, h->parked,
               (unsigned long long)h->submits, (unsigned long long)h->syncs, (unsigned long long)h->rv_count,
               (unsigned long long)h->parks, h->park_ns_total / 1e9, (unsigned long long)h->failopens,
               (unsigned long long)h->sync_errors, (unsigned long long)h->drain_wait_ns / 1000,
               (unsigned long long)h->drain_sync_ns / 1000, (double)(now - h->hb_mono_ns) / 1e6);
    }
    for (int i = 0; i < PD_MAX_GUESTS; i++) {
        struct pd_guest *u = &b.guests[i];
        if (!u->pid)
            continue;
        printf("guest[%d] pid %u req %u grant %u rel %u done %u | windows %llu clean %llu revoked %llu not-granted %llu\n", i,
               u->pid, u->req, u->grant, u->rel, u->done, (unsigned long long)u->n_windows, (unsigned long long)u->n_clean,
               (unsigned long long)u->n_revoked, (unsigned long long)u->n_aborted);
    }
    uint64_t cnt = c->wlog_count;
    uint64_t first = cnt > (uint64_t)nlog ? cnt - (uint64_t)nlog : 0;
    if (cnt - first > PD_WLOG_N)
        first = cnt - PD_WLOG_N;
    if (nlog > 0 && cnt > first)
        printf("%8s %5s %7s %9s %9s %9s %9s %9s %7s %7s\n", "seq", "flags", "guest", "wait_us", "close>ack", "ack>grant",
               "granted", "used_us", "rel>open", "delta");
    for (uint64_t k = first; k < cnt && nlog > 0; k++) {
        struct pd_wlog *e = &b.wlog[k % PD_WLOG_N];
        printf("%8u %5x %7u %9.0f %9.0f %9.0f %9u %9.0f %7.0f %7llu\n", e->seq, e->flags, e->guest_pid,
               (double)(e->t_close - e->t_req) / 1e3, (double)(e->t_ack - e->t_close) / 1e3,
               e->t_grant ? (double)(e->t_grant - e->t_ack) / 1e3 : 0, e->granted_us,
               e->t_grant ? (double)(e->t_rel - e->t_grant) / 1e3 : 0, e->t_grant ? (double)(e->t_open - e->t_rel) / 1e3 : 0,
               (unsigned long long)e->submit_delta);
    }
    pd_block_close(&b);
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "--list")) {
        DIR *d = opendir(pd_dir());
        struct dirent *e;
        while (d && (e = readdir(d)))
            if (!strncmp(e->d_name, "gate-", 5))
                printf("%s\n", e->d_name + 5);
        if (d)
            closedir(d);
        return 0;
    }
    if (argc < 2) {
        fprintf(stderr, "usage: paod-stat GPU-UUID [--wlog N] | --list\n");
        return 2;
    }
    int nlog = 0;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--wlog") && i + 1 < argc)
            nlog = atoi(argv[++i]);
    show(argv[1], nlog);
    return 0;
}
