#!/bin/bash
# How the free KV blocks of a real vLLM scatter under a load: the engine as in t_kvlend_e2e.sh (through the daemon, so
# that the adapter runs), no guest, the adapter writing the free block ids every 5 s; then tools/sim_kv_frag.py --dumps.
#   t_kvfrag_e2e.sh CARD LABEL CONC:SECONDS [CONC:SECONDS ...]          ENGINE_ARGS: more engine arguments
# GUEST=SECONDS:MIB: SECONDS after the load starts, a command that needs MIB more than the card has free asks for it
# (it holds the memory for 5 s without computing). LABEL.lendable.txt: what the adapter says it can lend, every second.
set -u
C="$(cd "$(dirname "$0")/../.." && pwd)"; K="$C/kvlend/tools"; CARD=$1; L=$2; shift 2
PY=${PY:?set PY to a Python that has vLLM}; B=$(dirname $PY)
MODEL=${MODEL:?set MODEL to a model directory}; PORT=${PORT:-8231}; FWD=${FWD:-8377}
OUT=${OUT:-/tmp/paod-kvlend-e2e}; mkdir -p $OUT/$L.dumps
u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $CARD)
n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] || { echo "card $CARD has $n processes: stopping"; exit 3; }
for p in $PORT $FWD; do if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "port $p in use: stopping"; exit 3; fi; done
R=/dev/shm/kvfrag-e2e-$L; rm -rf $R; mkdir -p $R/dumps
export PAOD_SOCK=$R/run/sock CUDA_DEVICE_ORDER=PCI_BUS_ID PAOD_DIR=$R/gate
echo "== $(hostname) $(date '+%F %T') card $CARD label $L phases $* engine args ${ENGINE_ARGS-}"
$PY "$C/paodd.py" --gpu $CARD --service $FWD:$PORT:interactive:$CARD --kv-lend $PORT --run-dir $R/run --python $PY > $R/daemon.log 2>&1 &
DP=$!
for i in $(seq 1 100); do [ -S $R/run/sock ] && break; sleep 0.1; done
( export CUDA_VISIBLE_DEVICES=$CARD VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PAOD_KVLEND_DUMP_FREE=$R/dumps/free
  exec $PY "$C/paod-run" --host --kv-lend $PORT -- $B/vllm serve $MODEL --served-model-name host --host 127.0.0.1 --port $PORT --gpu-memory-utilization 0.8 --max-model-len 16384 --seed 0 ${ENGINE_ARGS-} ) > $R/engine.log 2>&1 &
HP=$!
ok=0
for i in $(seq 1 480); do
  kill -0 $HP 2>/dev/null || break
  if curl -s -o /dev/null -m 2 http://127.0.0.1:$PORT/health; then ok=1; break; fi
  sleep 1
done
echo "  engine ready=$ok after ${i} s; card: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i $CARD)"
grep -o -E 'Using [A-Z]+ KV cache layout|GPU KV cache size: [0-9,]+ tokens|Available KV cache memory: [0-9.]+ GiB' $R/engine.log | sort -u | sed 's/^/  /'
head -c 900 $R/run/kvlend-$PORT/adapter.log; echo
$PY "$K/t_state_watch.py" $R/run/kvlend-$PORT $OUT/$L.lendable.txt &
if [ $ok = 1 ] && [ -n "${GUEST:-}" ]; then
  ( sleep ${GUEST%%:*}
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $CARD); need=$((free + ${GUEST##*:}))
    echo "guest at $(date +%s.%N): card free $free MiB, needs $need MiB" > $OUT/$L.guest.out
    MEM_GUEST_IDLE=1 $PY "$C/paod-run" --gpu $CARD --mem $need --may-borrow --timeout 60 --max-restarts 0 -- \
        $PY "$K/mem_guest.py" $need 5 $R/guest.done >> $OUT/$L.guest.out 2>&1
    echo "exit $? at $(date +%s.%N)" >> $OUT/$L.guest.out ) &
fi
[ $ok = 1 ] && $PY "$K/t_frag_load.py" $PORT $OUT/$L.load.json "$@" 2>&1
echo "== stopping $(date '+%T'); dumps: $(ls $R/dumps | wc -l)"
kill -INT $HP 2>/dev/null
for i in $(seq 1 90); do kill -0 $HP 2>/dev/null || break; sleep 1; done
kill -0 $HP 2>/dev/null && { echo "  engine client still alive after 90 s: TERM"; kill -TERM $HP; sleep 10; }
kill -TERM $DP; wait $DP 2>/dev/null
for i in $(seq 1 30); do n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] && break; sleep 1; done
echo "  after stop: $n processes on the card; CUDA errors in engine log: $(grep -c -i 'illegal memory\|CUDA error' $R/engine.log)"
cp -f $R/dumps/* $OUT/$L.dumps/ 2>/dev/null; cp -f $R/engine.log $OUT/$L.engine.log; cp -f $R/run/kvlend-$PORT/adapter.log $OUT/$L.adapter.log 2>/dev/null
cp -f $R/daemon.log $OUT/$L.daemon.log 2>/dev/null; cp -f $R/run/jobs.jsonl $OUT/$L.jobs.jsonl 2>/dev/null
rm -rf $R
