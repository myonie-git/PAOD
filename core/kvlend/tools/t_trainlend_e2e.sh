#!/bin/bash
# Training-side lending end to end, inside the emulated node (run through t_kvlend_node.sh with INNER=t_trainlend_e2e.sh):
# daemon with --train-lend CARD, a plain PyTorch training started with its own command (train_job.py), burst tests on
# the memory it keeps cached during its pauses (t_trainlend_e2e.py).
#   t_trainlend_e2e.sh CARD LABEL [GUEST_MIB] [GUEST_S] [GUEST_TIMEOUT_S] [N_GUESTS] [--no-guest]
set -u
C="$(cd "$(dirname "$0")/../.." && pwd)"; K="$C/kvlend/tools"; CARD=$1; L=$2; GM=${3:-70000}; GS=${4:-3}; GT=${5:-8}; NG=${6:-5}; NO=${7:-}
PY=${PY:?set PY to a Python that has PyTorch}
OUT=${OUT:-/tmp/paod-kvlend-e2e}; mkdir -p $OUT
u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $CARD)
n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] || { echo "card $CARD has $n processes: stopping"; exit 3; }
R=/dev/shm/trainlend-$L; rm -rf $R; mkdir -p $R
export PAOD_SOCK=$R/run/sock CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PAOD_DIR
echo "== $(hostname) $(date '+%F %T') card $CARD label $L guest ${GM} MiB ${GS} s timeout ${GT} s x $NG $NO; pauses ${TRAIN_PAUSES:-20,20,6}"
$PY "$C/paodd.py" --gpu $CARD --train-lend $CARD --run-dir $R/run --python $PY --lend-cooldown-s 2 > $R/daemon.log 2>&1 &
DP=$!
for i in $(seq 1 100); do [ -S $R/run/sock ] && break; sleep 0.1; done
$PY "$K/t_trainlend_e2e.py" $R/run $CARD $OUT/$L.json $GM $GS $GT $NG $NO 2>&1
echo "== stopping $(date '+%T')"
kill -TERM $DP; wait $DP 2>/dev/null
for i in $(seq 1 30); do n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] && break; sleep 1; done
echo "  after stop: $n processes on the card, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $CARD)"
grep -i "takes its memory\|released\|Traceback\|error" $R/daemon.log | cut -c1-260 | head -12
cp -f $R/daemon.log $OUT/$L.daemon.log; cp -f $R/run/jobs.jsonl $OUT/$L.jobs.jsonl 2>/dev/null
cp -f /dev/shm/paod-gate/trainlend-$u/adapter.log $OUT/$L.adapter.log 2>/dev/null
echo "  hook log:"; cut -c1-220 /dev/shm/paod-gate/trainlend-$u/adapter.log 2>/dev/null | head -12
rm -rf $R
