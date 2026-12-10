#!/bin/bash
# Start a serving engine (vLLM by default, Llama-3.1-8B-Instruct from $PAOD_ENV/models unless HOST_MODEL is set)
# in the background and wait until it answers.
#   host_up.sh CARD PORT RUNDIR [KEY=VALUE ...]      extra environment, e.g. LD_PRELOAD=/path/lib.so
#   CARD=2,3 starts a tensor-parallel host over those cards (one worker process per card)
#   HOST_WAIT_S=1800: how long to wait for the engine to answer (default 600)
#   HOST_PATH_PREPEND=/dir: put first on the engine's PATH (SGLang only; a newer host compiler for its kernel builds)
#   HOST_LAUNCHER="/path/paod-run --host --" host_up.sh ...   start it through the node daemon instead
# Another engine build, model or memory budget (e.g. an 11 GB card):
#   HOST_VLLM="/path/python -m vllm.entrypoints.cli.main"   HOST_MODEL=/path/model
#   HOST_MEM_ARGS="--gpu-memory-utilization 0.7 --max-model-len 4096"   HOST_EXTRA_ARGS="--dtype half"
# Another engine: HOST_ENGINE=sglang starts SGLang instead (same model, same OpenAI-compatible API, model name "host");
#   HOST_SGLANG="/path/python -m sglang.launch_server"   HOST_MEM_ARGS="--mem-fraction-static 0.74 --context-length 8192"
# Writes RUNDIR/vllm.log and RUNDIR/vllm.pid (process group leader). Stop it with host_down.sh RUNDIR.
set -u
CARD=$1
PORT=$2
RUN=$3
shift 3
B=${PAOD_ENV:?set PAOD_ENV, see core/tools/README.md}
mkdir -p "$RUN"
http_ok() {    # URL: does it answer? (curl where there is one, Python otherwise)
    if command -v curl > /dev/null 2>&1; then
        curl -s -o /dev/null -m 2 "$1"
    else
        python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)' "$1" 2> /dev/null
    fi
}
if http_ok "http://127.0.0.1:$PORT/health"; then
    echo "port $PORT already answers; refusing to start"
    exit 2
fi
# CARD may be a list ("2,3"): a tensor-parallel host with one worker process per card (HOST_TP overrides the size)
NCARDS=0
for c in $(echo "$CARD" | tr ',' ' '); do
    NCARDS=$((NCARDS + 1))
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$c" 2> /dev/null)
    case "$USED" in '' | *[!0-9]*) USED=0 ;; esac     # a card this account cannot see (restricted device node): no check
    if [ "$USED" -gt 500 ]; then
        echo "card $c is in use ($USED MiB); refusing to start"
        exit 2
    fi
done
TP=${HOST_TP:-$NCARDS}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for kv in "$@"; do
    export "$kv"
done
if [ -n "${HOST_PATH_PREPEND:-}" ]; then PREPEND=$HOST_PATH_PREPEND; else PREPEND=""; fi
# HOST_LAUNCHER, if set, is put in front of the command (e.g. "/path/paod-run --host --")
# shellcheck disable=SC2086
MODEL=${HOST_MODEL:-$B/models/Meta-Llama-3.1-8B-Instruct}
if [ "${HOST_ENGINE:-vllm}" = sglang ]; then
    SGLANG=${HOST_SGLANG:-$B/venv-sglang/bin/python -m sglang.launch_server}
    PATH=$(dirname "${SGLANG%% *}"):$PATH          # its environment's tools (ninja: FlashInfer builds kernels at first use)
    export PATH
    # ... and its own CUDA toolkit: an older system nvcc (12.5) does not know the options FlashInfer 0.7 passes
    CU=$("${SGLANG%% *}" -c 'import os, sysconfig; print(os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "cu13"))' 2> /dev/null)
    if [ -n "${HOST_CUDA_HOME:-}" ]; then CU=$HOST_CUDA_HOME; fi
    if [ -x "$CU/bin/nvcc" ]; then
        export CUDA_HOME=$CU CUDA_PATH=$CU PATH=$CU/bin:$PATH
    fi
    # SGLang 0.5 also builds kernels of its own with -std=c++20 (std::bit_cast: GCC 11 or newer). Where the default
    # g++ is older, HOST_PATH_PREPEND names a directory with links g++/gcc/c++/cc to a newer one.
    if [ -n "$PREPEND" ]; then export PATH=$PREPEND:$PATH; fi
    MEMARGS=${HOST_MEM_ARGS:---mem-fraction-static 0.74 --context-length 8192}
    nohup setsid ${HOST_LAUNCHER:-} $SGLANG --model-path "$MODEL" --served-model-name host \
        --host 127.0.0.1 --port "$PORT" --tp-size $TP --random-seed 0 $MEMARGS ${HOST_EXTRA_ARGS:-} \
        > "$RUN/vllm.log" 2>&1 < /dev/null &
else
    VLLM=${HOST_VLLM:-$B/venv/bin/vllm}
    MEMARGS=${HOST_MEM_ARGS:---gpu-memory-utilization 0.8 --max-model-len 8192 --kv-cache-memory-bytes 3221225472}
    nohup setsid ${HOST_LAUNCHER:-} $VLLM serve "$MODEL" --served-model-name host \
        --host 127.0.0.1 --port "$PORT" --tensor-parallel-size $TP --seed 0 $MEMARGS ${HOST_EXTRA_ARGS:-} \
        > "$RUN/vllm.log" 2>&1 < /dev/null &
fi
echo $! > "$RUN/vllm.pid"
for i in $(seq 1 $((${HOST_WAIT_S:-600} / 2))); do
    if http_ok "http://127.0.0.1:$PORT/health"; then
        echo "ready after $((i * 2)) s, pid $(cat "$RUN/vllm.pid")"
        exit 0
    fi
    if ! kill -0 "$(cat "$RUN/vllm.pid")" 2>/dev/null; then
        echo "the engine exited"
        tail -n 25 "$RUN/vllm.log"
        exit 1
    fi
    sleep 2
done
echo "timeout waiting for the engine"
exit 1
