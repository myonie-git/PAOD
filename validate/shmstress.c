/* Torn-read check: read the forwarder section in a tight loop for N seconds, verify invariants that a
 * torn copy would break (n_inflight = waiting + decoding + nonstream + lost; seq even; seq, updates and
 * totals never go backwards; hold <= max_hold), count seqlock retries.
 * gcc -O2 -I../core -o shmstress shmstress.c && ./shmstress /dev/shm/paod-slack.8261 60 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include "paod_slack.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
  if (argc < 3) return 2;
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  const char *b = mmap(NULL, PAOD_SLACK_SIZE, PROT_READ, MAP_SHARED, fd, 0);
  double t_end = now() + atof(argv[2]);
  unsigned long long reads = 0, retries = 0, bad = 0, changes = 0, busy = 0;
  struct paod_fwd prev = {0}, f;
  while (now() < t_end) {
    const volatile uint64_t *seqp = (const volatile uint64_t *)(b + PAOD_OFF_FWD);
    int ok = 0;
    for (int i = 0; i < 100000 && !ok; i++) {
      uint64_t s1 = __atomic_load_n(seqp, __ATOMIC_ACQUIRE);
      if (s1 & 1) { retries++; continue; }
      memcpy(&f, b + PAOD_OFF_FWD, sizeof f);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (__atomic_load_n(seqp, __ATOMIC_RELAXED) == s1) ok = 1; else retries++;
    }
    if (!ok) { busy++; continue; }
    reads++;
    if (f.seq != prev.seq) changes++;
    if ((f.seq & 1) || f.n_inflight != f.n_waiting + f.n_decoding + f.n_nonstream + f.n_lost ||
        f.seq < prev.seq || f.updates < prev.updates || f.total_tokens < prev.total_tokens ||
        f.total_requests < prev.total_requests || f.hold_us < 0 || (uint64_t)f.hold_us > f.max_hold_us) {
      if (bad < 5) fprintf(stderr, "bad snapshot seq %llu prev %llu inflight %u=%u+%u+%u+%u upd %llu/%llu tok %llu/%llu hold %lld max %u\n",
                           (unsigned long long)f.seq, (unsigned long long)prev.seq, f.n_inflight, f.n_waiting, f.n_decoding,
                           f.n_nonstream, f.n_lost, (unsigned long long)f.updates, (unsigned long long)prev.updates,
                           (unsigned long long)f.total_tokens, (unsigned long long)prev.total_tokens, (long long)f.hold_us, f.max_hold_us);
      bad++;
    }
    prev = f;
  }
  printf("{\"reads\": %llu, \"distinct_versions\": %llu, \"retries\": %llu, \"busy\": %llu, \"bad\": %llu}\n",
         reads, changes, retries, busy, bad);
  return bad != 0;
}
