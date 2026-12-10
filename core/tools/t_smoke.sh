#!/bin/bash
# Smoke test of the whole path on one idle card, with a stand-in host (t_hostloop.py).
#   t_smoke.sh CARD_INDEX [RUNDIR]
# 1. host under the library, no arbiter: must run as if nothing was there
# 2. arbiter (static policy) + host + paod-wintest: windows are granted, the host is held, counters agree
set -u
CARD=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
RUN=${2:-$HERE/runs/smoke-$(date +%H%M%S)}
PY=${PAOD_PY:-${PAOD_ENV:+$PAOD_ENV/venv/bin/python}}
PY=${PY:-python3}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate}
mkdir -p "$RUN"
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
echo "card $CARD = $UUID, run dir $RUN"

echo "--- 1a. host alone, no library"
$PY "$HERE/tools/t_hostloop.py" 5
echo "--- 1b. host under the library, no arbiter"
LD_PRELOAD=$HERE/build/libpaod_host.so PAOD_DEBUG=1 $PY "$HERE/tools/t_hostloop.py" 5 2>&1 | grep -v "^$"

echo "--- 2. arbiter + host + wintest (15 ms asked, 14 ms used, every 100 ms)"
"$HERE/build/paod-arbiter" --gpu "$UUID" --log "$RUN" > "$RUN/arbiter.log" 2>&1 &
ARB=$!
sleep 0.5
LD_PRELOAD=$HERE/build/libpaod_host.so PAOD_DEBUG=1 $PY "$HERE/tools/t_hostloop.py" 14 > "$RUN/host.log" 2>&1 &
HOST=$!
sleep 6
"$HERE/build/paod-wintest" --gpu "$UUID" --n 50 --want-us 15000 --hold-us 14000 --period-us 100000 --csv "$RUN/wintest.csv"
"$HERE/build/paod-stat" "$UUID" --wlog 8
wait $HOST
cat "$RUN/host.log"
"$HERE/build/paod-stat" "$UUID" | grep -E "^host|^guest|attempts"
kill -TERM $ARB
wait $ARB 2>/dev/null
cat "$RUN/arbiter.log"
