#!/bin/bash
# The node daemon keeps a card's reserved core awake while a guest job runs there, and only then.
#   t_keeper.sh CARD CPU RUNDIR        (no service needed; micro_mlp through paod-run, thread asleep while it waits)
set -u
CARD=$1; CPU=$2; RUN=$3
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PAOD_PY:-${PAOD_ENV:+$PAOD_ENV/venv/bin/python}}
PY=${PY:-python3}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate-micro}
mkdir -p "$RUN"
export PAOD_SOCK=$RUN/d/sock
for opt in "" "--no-keep-awake"; do
    "$PY" "$HERE/paodd.py" --gpu "$CARD" --clean-cpu "$CARD=$CPU" --run-dir "$RUN/d" --no-autopatch $opt > "$RUN/daemon.log" 2>&1 &
    DP=$!
    for _ in $(seq 1 50); do [ -S "$PAOD_SOCK" ] && break; sleep 0.1; done
    echo "daemon ${opt:-with the default}: keepers before the job: $(pgrep -c -x paod-awake)"
    "$HERE/paod-run" --gpu "$CARD" -- "$PY" -I "$HERE/tools/t_micro_mlp.py" --cpu "$CPU" --mode window --spin-ms 0 --n 3000 > "$RUN/job.json" 2> "$RUN/job.err" &
    JP=$!
    sleep 6
    echo "   during the job: $(pgrep -a -x paod-awake | tr '\n' ' ')"
    wait $JP
    sleep 0.5
    echo "   after the job: $(pgrep -c -x paod-awake) keeper(s); job result: $(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print("median %.1f us, core %s MHz, windows %s" % (r["median"]*1e3, r.get("core_mhz_median"), r["windows"]))' "$RUN/job.json" 2>&1 | tail -1)"
    kill -TERM $DP; wait $DP 2> /dev/null
    rm -f "$PAOD_SOCK"
done
echo "leftovers: $(pgrep -c -x paod-awake) keepers, $(pgrep -c -f paodd.py) daemons"
