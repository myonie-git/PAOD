#!/bin/bash
# Processes that bypass the gate (PAOD_WF_FOREIGN): one idle card, the stand-in host (t_hostloop.py) under the host
# library, paod-wintest as the guest, and a plain CUDA process started without the library.
#   t_foreign.sh CARD_INDEX [RUNDIR]        PAOD_PY: a Python with PyTorch (default python3)
# 1. host and guest only: no window carries the flag
# 2. a process outside the gate holds a context on the card: every window carries it
# 3. that process has exited: no window carries it any more
# 4. as 2, with the arbiter's --no-foreign-check: no window carries it
# Ends with PASS or FAIL.
set -u
CARD=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
RUN=${2:-$(mktemp -d /tmp/paod-foreign.XXXXXX)}
PY=${PAOD_PY:-python3}
mkdir -p "$RUN"
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
echo "card $CARD = $UUID, run dir $RUN"
fail=0
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill -TERM "$p" 2> /dev/null; done; wait 2> /dev/null; }
trap cleanup EXIT

start() {    # GATE_DIR [ARBITER OPTIONS]: an arbiter and the stand-in host on that gate directory
    export PAOD_DIR=$1
    shift
    mkdir -p "$PAOD_DIR"
    "$HERE/build/paod-arbiter" --gpu "$UUID" "$@" > "$PAOD_DIR.arbiter.log" 2>&1 &
    ARB=$!
    PIDS+=($ARB)
    sleep 0.5
    LD_PRELOAD=$HERE/build/libpaod_host.so "$PY" "$HERE/tools/t_hostloop.py" 600 > "$PAOD_DIR.host.log" 2>&1 &
    HOST=$!
    PIDS+=($HOST)
    sleep 8
}
stop() {
    kill -TERM "$HOST" "$ARB" 2> /dev/null
    wait "$HOST" "$ARB" 2> /dev/null
}
foreign_up() {    # a CUDA process without the library; waits until the driver lists it on the card
    "$PY" -c 'import time, torch; x = torch.ones(1, device="cuda"); torch.cuda.synchronize(); time.sleep(600)' &
    FOREIGN=$!
    PIDS+=($FOREIGN)
    for _ in $(seq 60); do
        nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$CARD" | grep -qw "$FOREIGN" && return
        sleep 0.5
    done
    echo "the foreign process never showed up on the card"
    fail=1
}
foreign_down() {
    kill -TERM "$FOREIGN" 2> /dev/null
    wait "$FOREIGN" 2> /dev/null
    sleep 2
}
check() {    # NAME EXPECT(none|all): 30 windows of 10 ms every 50 ms
    "$HERE/build/paod-wintest" --gpu "$UUID" --n 30 --want-us 10000 --hold-us 9000 --period-us 50000 \
        --csv "$RUN/$1.csv" > "$RUN/$1.txt" 2>&1
    read -r granted flagged <<< "$(awk -F, 'NR > 1 && $2 == 0 && $3 != 0 { g++; if (int($9 / 4096) % 2) f++ }
                                            END { printf "%d %d\n", g, f }' "$RUN/$1.csv")"
    local ok=1
    [ "$granted" -ge 25 ] || ok=0
    if [ "$2" = none ]; then [ "$flagged" -eq 0 ] || ok=0; else [ "$flagged" -eq "$granted" ] || ok=0; fi
    printf "%-28s granted %2d, flagged %2d (expected %s) %s\n" "$1" "$granted" "$flagged" "$2" \
        "$([ $ok = 1 ] && echo ok || echo WRONG)"
    [ $ok = 1 ] || fail=1
}

start "/dev/shm/paod-foreign-$$"
check "1-host-and-guest" none
foreign_up
check "2-foreign-process" all
foreign_down
check "3-foreign-gone" none
stop
grep -E "process that did not come through" "/dev/shm/paod-foreign-$$.arbiter.log"

start "/dev/shm/paod-foreign-$$-off" --no-foreign-check
foreign_up
check "4-check-off" none
foreign_down
stop
rm -rf "/dev/shm/paod-foreign-$$" "/dev/shm/paod-foreign-$$-off"
mv /dev/shm/paod-foreign-$$*.log "$RUN/" 2> /dev/null
[ $fail = 0 ] && echo PASS || echo FAIL
