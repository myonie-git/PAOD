#!/bin/bash
# Segmented mode with pageable memory, for a job that does not fit: an arbiter on an idle card (no service), a second
# process holding HOG_GB of ordinary memory, and tools/t_uvm.py job (JOB_GB in 1 GiB pieces) preloaded with
# PAOD_SEGMENT=1 PAOD_PAGEABLE=over. The job must finish with the right values; its chunks wait for pages and run
# past the end of their windows, which the counts show. With PAGEABLE=1 (pageable, but must fit) the job's allocation
# is refused instead, as with ordinary memory.
#   t_segpage.sh CARD_INDEX [RUNDIR]
# Environment: PAOD_PY, HOG_GB (16), JOB_GB (10), ROUNDS (3), PAGEABLE (over).
set -u
CARD=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
RUN=${2:-$HERE/runs/segpage-$(date +%H%M%S)}
PY=${PAOD_PY:-${PAOD_ENV:+$PAOD_ENV/venv/bin/python}}
PY=${PY:-python3}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate-segpage$CARD}
mkdir -p "$RUN" "$PAOD_DIR"
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
"$HERE/build/paod-arbiter" --gpu "$UUID" --max-window-us 60000 --log "$RUN" > "$RUN/arbiter.log" 2>&1 &
ARB=$!
HOG_GB=${HOG_GB:-16} SECS=600 $PY -I "$HERE/tools/t_uvm.py" hog > "$RUN/hog.out" 2>&1 &
HOG=$!
trap 'kill -TERM $HOG $ARB 2>/dev/null; wait $HOG $ARB 2>/dev/null' EXIT
for _ in $(seq 60); do grep -q hog_gb "$RUN/hog.out" 2>/dev/null && break; sleep 0.5; done
echo "hog: $(cat "$RUN/hog.out")"
t0=$(date +%s.%N)
LD_PRELOAD=$HERE/build/libpaod_guest.so PAOD_SEGMENT=1 PAOD_PAGEABLE=${PAGEABLE:-over} PAOD_GPU=$UUID PAOD_HOME=$HERE \
  JOB_GB=${JOB_GB:-10} PIECE_GB=1 ROUNDS=${ROUNDS:-3} TOUCH_ALL=1 timeout ${JOB_TIMEOUT:-300} $PY -I "$HERE/tools/t_uvm.py" job 2> "$RUN/job.err" | tee "$RUN/job.out" | cut -c1-900
echo "job exit ${PIPESTATUS[0]}, $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s; stderr: $(grep -c . "$RUN/job.err") lines"
grep -m3 "paod:" "$RUN/job.err" | cut -c1-240
