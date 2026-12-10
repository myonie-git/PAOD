#!/bin/bash
# End to end on a real engine: daemon with --kv-lend, vLLM 0.34 started through paod-run --host --kv-lend,
# load and a guest on lent memory (t_kvlend_e2e.py). User level, one idle card.
#   t_kvlend_e2e.sh CARD LABEL [GUEST_MIB] [GUEST_S] [BURST_N] [--no-guest]
set -u
C="$(cd "$(dirname "$0")/../.." && pwd)"; K="$C/kvlend/tools"; CARD=$1; L=$2; GM=${3:-60000}; GS=${4:-25}; BN=${5:-16}; NG=${6:-}
PY=${PY:?set PY to a Python that has vLLM}; B=$(dirname $PY)
MODEL=${MODEL:?set MODEL to a model directory}; PORT=${PORT:-8231}; FWD=${FWD:-8377}
OUT=${OUT:-/tmp/paod-kvlend-e2e}; mkdir -p $OUT
u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $CARD)
n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] || { echo "card $CARD has $n processes: stopping"; exit 3; }
for p in $PORT $FWD; do if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "port $p in use: stopping"; exit 3; fi; done
R=/dev/shm/kvlend-e2e-$L; rm -rf $R; mkdir -p $R
export PAOD_SOCK=$R/run/sock CUDA_DEVICE_ORDER=PCI_BUS_ID
# NODE=1 (run by t_kvlend_node.sh): the libraries are installed for the node (ld.so.preload); the gate directory is the
# default one, the engine is started with its own command, and the lending directory is the card's
if [ "${NODE:-0}" = 1 ]; then
  unset PAOD_DIR; LEND=$u; export KVLEND_DIR=/dev/shm/paod-gate/kvlend-$u
else
  export PAOD_DIR=$R/gate; LEND=$PORT; export KVLEND_DIR=$R/run/kvlend-$PORT
fi
echo "== $(hostname) $(date '+%F %T') card $CARD label $L engine ${ENGINE:-vllm} guest ${GM} MiB ${GS} s burst $BN $NG chunk ${KV_VMM_CHUNK_MB:-8} MiB"
$PY "$C/paodd.py" --gpu $CARD --service $FWD:$PORT:interactive:$CARD --kv-lend $LEND --run-dir $R/run --python $PY --lend-cooldown-s 5 > $R/daemon.log 2>&1 &
DP=$!
for i in $(seq 1 100); do [ -S $R/run/sock ] && break; sleep 0.1; done
# the engine as an operator would start it (its default KV cache); ENGINE_ENV: settings of the test environment itself,
# the same for runs with and without lending; KV_VMM_CHUNK_MB reaches the library through the environment
# ENGINE=sglang: the same service on SGLang (its own environment, SPY)
if [ "${ENGINE:-vllm}" = sglang ]; then
  SPY=${SPY:?set SPY to a Python that has SGLang}
  export PATH="$(dirname $SPY):/usr/local/cuda/bin:$PATH"      # as with its environment activated (FlashInfer builds kernels with ninja)
  ELINE="$SPY -m sglang.launch_server --model-path $MODEL --served-model-name host --host 127.0.0.1 --port $PORT --mem-fraction-static 0.8 --context-length 16384 --random-seed 0"
else
  ELINE="$B/vllm serve $MODEL --served-model-name host --host 127.0.0.1 --port $PORT --gpu-memory-utilization 0.8 --max-model-len 16384 --seed 0"
fi
if [ "${NODE:-0}" = 1 ]; then              # the engine with its own command, as its user starts it
  ( export CUDA_VISIBLE_DEVICES=$CARD VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${ENGINE_ENV-VLLM_USE_FLASHINFER_SAMPLER=0}
    exec $ELINE ${ENGINE_ARGS-} ) > $R/engine.log 2>&1 &
else
  ( export CUDA_VISIBLE_DEVICES=$CARD VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${ENGINE_ENV-VLLM_USE_FLASHINFER_SAMPLER=0}
    exec $PY "$C/paod-run" --host --kv-lend $PORT -- $ELINE ${ENGINE_ARGS-} ) > $R/engine.log 2>&1 &
fi
HP=$!
ok=0
for i in $(seq 1 480); do
  kill -0 $HP 2>/dev/null || break
  if curl -s -o /dev/null -m 2 http://127.0.0.1:$PORT/health; then ok=1; break; fi
  sleep 1
done
echo "  engine ready=$ok after ${i} s; card: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i $CARD)"
grep -o -E 'Using [A-Z]+ KV cache layout|GPU KV cache size: [0-9,]+ tokens|Available KV cache memory: [0-9.]+ GiB|max_total_num_tokens=[0-9]+|KV Cache is allocated[^,]*' $R/engine.log | sort -u | sed 's/^/  /'
head -c 900 $KVLEND_DIR/adapter.log; echo
if [ $ok = 1 ]; then
  $PY "$K/t_kvlend_e2e.py" $R/run $PORT $CARD $GM $GS $BN $OUT/$L.json $NG 2>&1
fi
echo "== stopping $(date '+%T')"
kill -INT $HP 2>/dev/null
for i in $(seq 1 90); do kill -0 $HP 2>/dev/null || break; sleep 1; done
kill -0 $HP 2>/dev/null && { echo "  engine client still alive after 90 s: TERM"; kill -TERM $HP; sleep 10; }
kill -TERM $DP; wait $DP 2>/dev/null
for i in $(seq 1 30); do n=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u"); [ "$n" = 0 ] && break; sleep 1; done
echo "  after stop: $n processes on the card, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $CARD); CUDA errors in engine log: $(grep -c -i 'illegal memory\|CUDA error' $R/engine.log)"
grep -i "takes its memory\|error\|Traceback" $R/daemon.log | cut -c1-260 | head -8
cp -f $R/daemon.log $OUT/$L.daemon.log; cp -f $R/engine.log $OUT/$L.engine.log; cp -f $R/run/jobs.jsonl $OUT/$L.jobs.jsonl 2>/dev/null
cp -f $KVLEND_DIR/adapter.log $OUT/$L.adapter.log 2>/dev/null
rm -rf $R
