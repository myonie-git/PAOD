/* Minimal C reader of the PAOD slack block: checks that the C layout matches the Python writer.
 * gcc -O2 -Icore -o shmread_c shmread.c && ./shmread_c /dev/shm/paod-slack.8261 */
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "paod_slack.h"

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s /dev/shm/paod-slack.<port>\n", argv[0]); return 2; }
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  void *b = mmap(NULL, PAOD_SLACK_SIZE, PROT_READ, MAP_SHARED, fd, 0);
  if (b == MAP_FAILED) { perror("mmap"); return 1; }
  struct paod_hdr h; memcpy(&h, b, sizeof h);
  if (h.magic != PAOD_SLACK_MAGIC || h.ver_major != PAOD_SLACK_VER_MAJOR) { fprintf(stderr, "bad block\n"); return 1; }
  struct paod_fwd f;
  if (paod_read(b, PAOD_OFF_FWD, &f, sizeof f)) { fprintf(stderr, "busy\n"); return 1; }
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  double age_ms = ((double)ts.tv_sec * 1e9 + ts.tv_nsec - (double)f.publish_mono_ns) / 1e6;
  printf("seq %llu age %.3f ms hold %.3f ms (now %.3f) credit %.3f ms maxtok %.3f ms inflight %u waiting %u decoding %u lost %u "
         "bind %u step_duty %.1f%% bank %u ttft p50/p99 %.1f/%.1f ms tpot p50/p99 %.2f/%.2f ms limits %u/%u us requests %llu tokens %llu\n",
         (unsigned long long)f.seq, age_ms, f.hold_us / 1e3, f.hold_us / 1e3 - age_ms > 0 ? f.hold_us / 1e3 - age_ms : 0.0,
         f.credit_hold_us / 1e3, f.hold_maxtok_us / 1e3, f.n_inflight, f.n_waiting, f.n_decoding, f.n_lost, f.bind_kind,
         f.step_duty_ppm / 1e4, f.bank_flags,
         f.ttft_p50_us / 1e3, f.ttft_p99_us / 1e3, f.tpot_p50_us / 1e3, f.tpot_p99_us / 1e3,
         f.limit_ttft_us, f.limit_tpot_us, (unsigned long long)f.total_requests, (unsigned long long)f.total_tokens);
  return 0;
}
