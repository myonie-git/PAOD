#!/bin/bash
# End to end through the node daemon with the slack policy.
#   paodd runs the arbiter and the forwarder; the engine is started with `paod-run --host`;
#   clients talk to the forwarder's port; guests are started with `paod-run`.
# Rows (120 s each, same seed):
#   A  no guest                         the service through the forwarder, library loaded
#   B  one guest measuring OP_LONG back to back for about 105 s (how much the guest gets, what it costs)
#   C  the operators in OPS, 100 trials each, one after the other; the last two are submitted at the
#      same moment to show the per-card queue
# usage: t_daemon.sh CARD LISTEN_PORT ENGINE_PORT RUNDIR RATE TIER OP_LONG "OPS" ["arbiter args"] ["bench args"]
# results: RUNDIR/SUMMARY.txt (ends with DONE or FAILED)
# Environment: PAOD_KB (operator directory; an operator given with a "/" is used as it is), PAOD_DATA (load
# prompts), the HOST_* settings of host_up.sh, and
#   DAEMON_SOCK=/path/sock DAEMON_DIR=/path   use a daemon that is already running (for example one started by
#                                             root) instead of starting one; it must already have the --service
#   CLEAN_CPU=16,36                           reserved core for the daemon started here (default: auto)
#   HOG_CPU=36                                add row D: OP_LONG measured quietly, then with a busy loop asked onto
#                                             that CPU by a process outside the managed ones
set -u
CARD=$1
LPORT=$2
UPORT=$3
RUN=$4
RATE=$5
TIER=$6
OPLONG=$7
OPS=$8
ARBARGS=${9:-}
BARGS=${10:---want-ms 30 --spin-ms 40}
HERE=$(cd "$(dirname "$0")/.." && pwd)
B=${PAOD_ENV:?set PAOD_ENV, see core/tools/README.md}
PY=${PAOD_PY:-$B/venv/bin/python}
KB=${PAOD_KB:-$B/ext/KernelBench/KernelBench/level1}
DATA=${PAOD_DATA:-$B/data-llama31}
FWD=${PAOD_FORWARDER:-$HERE/../forwarder.py}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate}
# CARD_UUID: needed when the card's device node is restricted, because then this script cannot see the card itself
UUID=${CARD_UUID:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")}
mkdir -p "$RUN"
S=$RUN/SUMMARY.txt
echo "card $CARD $UUID rate $RATE tier $TIER started $(date '+%F %T') arbiter '$ARBARGS' bench '$BARGS'" > "$S"
fail() {
    echo "FAILED: $1" >> "$S"
    [ -n "${DPID:-}" ] && kill -TERM "$DPID" 2>/dev/null
    exit 1
}
row() {     # name: one 120 s load row through the forwarder
    "$PY" "$HERE/tools/loadgen.py" run --url "http://127.0.0.1:$LPORT" --data "$DATA" --set first --rate "$RATE" \
        --duration 100 --warmup 15 --tail 5 --seed 1 --out "$RUN/req-$1.jsonl" > "$RUN/loadgen-$1.log" 2>&1
    "$PY" "$HERE/tools/lg_sum.py" "$1" "$RUN/req-$1.jsonl.summary.json" >> "$S" 2>&1
}
guest() {   # name op [bench options]: a guest through the daemon; one line into the summary
    local name=$1 op=$2
    shift 2
    case "$op" in */*) ;; *) op=$KB/$op ;; esac
    "$HERE/paod-run" --gpu "$CARD" -- "$PY" "$HERE/tools/paod_bench.py" "$op" --mode window --out "$RUN/$name.json" "$@" \
        >> "$S" 2>> "$RUN/bench.err" || echo "  ($name failed)" >> "$S"
}

http_ok() {    # URL: does it answer? (curl where there is one, Python otherwise)
    if command -v curl > /dev/null 2>&1; then
        curl -s -o /dev/null -m 2 "$1"
    else
        python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)' "$1" 2> /dev/null
    fi
}
DPID=""
DDIR=$RUN/d
if [ -n "${DAEMON_SOCK:-}" ]; then
    export PAOD_SOCK=$DAEMON_SOCK
    DDIR=${DAEMON_DIR:-$(dirname "$DAEMON_SOCK")}
    echo "using the daemon at $DAEMON_SOCK" >> "$S"
else
    DARGS=""
    for a in $ARBARGS; do DARGS="$DARGS --arbiter-arg=$a"; done
    # shellcheck disable=SC2086
    "$PY" "$HERE/paodd.py" --gpu "$CARD" --service "$LPORT:$UPORT:$TIER:$CARD" --clean-cpu "$CARD=${CLEAN_CPU:-auto}" \
        --run-dir "$RUN/d" --python "$PY" --forwarder "$FWD" $DARGS > "$RUN/paodd.log" 2>&1 &
    DPID=$!
    export PAOD_SOCK=$RUN/d/sock
fi
for _ in $(seq 1 50); do [ -S "$PAOD_SOCK" ] && break; sleep 0.2; done
[ -S "$PAOD_SOCK" ] || fail "daemon did not come up"
HOST_LAUNCHER="$HERE/paod-run --host --" "$HERE/tools/host_up.sh" "$CARD" "$UPORT" "$RUN/host" PAOD_DEBUG=1 \
    >> "$RUN/log.txt" 2>&1 || fail "host did not start"
for _ in $(seq 1 50); do http_ok "http://127.0.0.1:$LPORT/health" && break; sleep 0.2; done
http_ok "http://127.0.0.1:$LPORT/health" || fail "forwarder does not answer"

echo "== A: no guest" >> "$S"
row A

echo "== B: one guest, $OPLONG back to back" >> "$S"
# shellcheck disable=SC2086
(sleep 12; guest "B-long" "$OPLONG" --trials 1000000 --timeout-s 103 $BARGS) &
GP=$!
row B
wait $GP
"$PY" "$HERE/tools/win_csv.py" "$DDIR/windows-$UUID.csv" > "$RUN/windows-B.txt" 2>&1
NB=$(grep -v "^#" "$DDIR/windows-$UUID.csv" | tail -1 | cut -d, -f1)

echo "== C: operators one after the other, then two at once" >> "$S"
(
    sleep 12
    set -- $OPS
    n=$#
    i=0
    for op in "$@"; do
        i=$((i + 1))
        id=${op%%_*}
        if [ $i -ge $((n - 1)) ] && [ "$n" -ge 2 ]; then
            # shellcheck disable=SC2086
            guest "C-$id" "$op" $BARGS &
        else
            # shellcheck disable=SC2086
            guest "C-$id" "$op" $BARGS
        fi
    done
    wait
) &
GP=$!
row C
wait $GP
"$PY" "$HERE/tools/win_csv.py" "$DDIR/windows-$UUID.csv" --since-seq "$((NB + 1))" > "$RUN/windows-C.txt" 2>&1

if [ -n "${HOG_CPU:-}" ]; then
    # The reserved core: OP_LONG, 300 trials, first undisturbed, then while somebody outside the managed
    # processes tries to run a busy loop on HOG_CPU (the reserved core's other hyperthread).
    echo "== D: $(basename "$OPLONG"), 300 trials: quiet, then with a busy loop asked onto cpu $HOG_CPU" >> "$S"
    (
        sleep 12
        # shellcheck disable=SC2086
        guest "D-quiet" "$OPLONG" --trials 300 $BARGS
        taskset -c "$HOG_CPU" python3 -c "while True: pass" > "$RUN/hog.txt" 2>&1 &
        HP=$!
        sleep 1
        if kill -0 "$HP" 2> /dev/null; then
            echo "  busy loop pid $HP runs on cpu $(ps -o psr= -p "$HP" | tr -d ' ') (asked for $HOG_CPU)" >> "$S"
        else
            echo "  busy loop could not be put on cpu $HOG_CPU: $(head -1 "$RUN/hog.txt")" >> "$S"
            HP=""
        fi
        # shellcheck disable=SC2086
        guest "D-hog" "$OPLONG" --trials 300 $BARGS
        if [ -n "$HP" ]; then kill "$HP" 2> /dev/null; fi
    ) &
    GP=$!
    row D
    wait $GP
fi
"$HERE/paod-run" --status > "$RUN/status.json" 2>&1
"$HERE/build/paod-stat" "$UUID" > "$RUN/stat.txt"

"$HERE/tools/host_down.sh" "$RUN/host" >> "$RUN/log.txt" 2>&1
if [ -n "$DPID" ]; then
    kill -TERM "$DPID"
    wait "$DPID" 2>/dev/null
fi
echo "DONE $(date '+%F %T')" >> "$S"
