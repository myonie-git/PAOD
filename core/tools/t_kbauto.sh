#!/bin/bash
# An unchanged KernelBench timing call (tools/t_kb.py) three ways on one card:
#   alone on the idle card; next to the serving engine, started plainly; next to it, started with paod-run.
# usage: t_kbauto.sh CARD LISTEN_PORT ENGINE_PORT RUNDIR RATE "OP1.py OP2.py"
set -u
CARD=$1
LPORT=$2
UPORT=$3
RUN=$4
RATE=$5
OPS=$6
HERE=$(cd "$(dirname "$0")/.." && pwd)
B=${PAOD_ENV:?set PAOD_ENV, see core/tools/README.md}
PY=${PAOD_PY:-$B/venv/bin/python}
KB=$B/ext/KernelBench/KernelBench/level1
FWD=${PAOD_FORWARDER:-$HERE/../forwarder.py}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate}
mkdir -p "$RUN"
S=$RUN/SUMMARY.txt
echo "card $CARD rate $RATE started $(date '+%F %T')" > "$S"
plain() { CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD "$PY" "$HERE/tools/t_kb.py" "$KB/$1" 2>> "$RUN/err.txt" | tail -1 >> "$S"; }
echo "== alone on the idle card (KernelBench's own function)" >> "$S"
for op in $OPS; do plain "$op"; done
"$PY" "$HERE/paodd.py" --gpu "$CARD" --service "$LPORT:$UPORT:interactive:$CARD" --clean-cpu "$CARD=auto" --run-dir "$RUN/d" \
    --python "$PY" --forwarder "$FWD" --arbiter-arg=--max-window-us --arbiter-arg=40000 > "$RUN/paodd.log" 2>&1 &
DPID=$!
export PAOD_SOCK=$RUN/d/sock
for _ in $(seq 1 50); do [ -S "$PAOD_SOCK" ] && break; sleep 0.2; done
HOST_LAUNCHER="$HERE/paod-run --host --" "$HERE/tools/host_up.sh" "$CARD" "$UPORT" "$RUN/host" >> "$RUN/log.txt" 2>&1 \
    || { echo "FAILED: host" >> "$S"; kill -TERM $DPID; exit 1; }
"$PY" "$HERE/tools/loadgen.py" run --url "http://127.0.0.1:$LPORT" --data "${PAOD_DATA:-$B/data-llama31}" --set first --rate "$RATE" \
    --duration 150 --warmup 15 --tail 5 --seed 1 --out "$RUN/req.jsonl" > "$RUN/loadgen.log" 2>&1 &
LG=$!
sleep 30
echo "== next to the engine at $RATE req/s, started plainly" >> "$S"
for op in $OPS; do plain "$op"; done
echo "== next to the engine, the same command started with paod-run" >> "$S"
for op in $OPS; do
    PAOD_SPIN_MS=40 "$HERE/paod-run" --gpu "$CARD" -- "$PY" "$HERE/tools/t_kb.py" "$KB/$op" 2>> "$RUN/err.txt" | tail -1 >> "$S"
done
kill -INT $LG 2>/dev/null
wait $LG 2>/dev/null
"$PY" "$HERE/tools/lg_sum.py" host "$RUN/req.jsonl.summary.json" >> "$S" 2>&1
"$HERE/tools/host_down.sh" "$RUN/host" >> "$RUN/log.txt" 2>&1
kill -TERM $DPID
wait $DPID 2>/dev/null
echo "DONE $(date '+%F %T')" >> "$S"
