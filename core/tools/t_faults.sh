#!/bin/bash
# What happens when a part fails. One idle card, the stand-in host (t_hostloop.py), a private gate directory.
#   F1  the host starts first, the arbiter later           -> the host attaches by itself, windows work
#   F2  the guest is killed while it holds a window        -> the arbiter takes the card back at once
#   F3  the arbiter is killed while a window is open       -> the host goes on by itself after the hard cap;
#                                                             a new arbiter takes over the same gate block
#   F4  a guest exceeds its time limit                     -> the daemon ends it and says why
#   F5  two guests on one card                             -> the second waits for the first
#   F6  a guest stays on the card after its window was taken back (one product that runs for seconds)
#                                                          -> the arbiter kills it 1 s later (--kill-overrun-us)
# usage: t_faults.sh CARD RUNDIR      results: RUNDIR/SUMMARY.txt (ends with DONE)
set -u
CARD=$1
RUN=$2
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PAOD_PY:-${PAOD_ENV:+$PAOD_ENV/venv/bin/python}}
PY=${PY:-python3}
mkdir -p "$RUN"
export PAOD_DIR=/dev/shm/paod-gate-faults-$$
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
S=$RUN/SUMMARY.txt
echo "card $CARD $UUID gate dir $PAOD_DIR started $(date '+%F %T')" > "$S"
stat1() { "$HERE/build/paod-stat" "$UUID" | grep -E "^host|^attempts" | cut -c1-260 >> "$S"; }
host() {   # seconds logfile
    LD_PRELOAD=$HERE/build/libpaod_host.so PAOD_DEBUG=1 "$PY" "$HERE/tools/t_hostloop.py" "$1" > "$2" 2>&1 &
    HOSTPID=$!
}

echo "== F1 host first, arbiter 5 s later" >> "$S"
host 16 "$RUN/f1-host.log"
sleep 5
"$HERE/build/paod-arbiter" --gpu "$UUID" --log "$RUN" > "$RUN/f1-arbiter.log" 2>&1 &
ARB=$!
sleep 1.5
"$HERE/build/paod-wintest" --gpu "$UUID" --n 40 --want-us 15000 --hold-us 14000 --period-us 100000 >> "$S" 2>&1
stat1
wait $HOSTPID
grep -E "managed|steps" "$RUN/f1-host.log" | cut -c1-200 >> "$S"

echo "== F2 guest killed inside a window (windows of 150 ms)" >> "$S"
kill -TERM $ARB; wait $ARB 2>/dev/null
"$HERE/build/paod-arbiter" --gpu "$UUID" --log "$RUN" --max-window-us 150000 > "$RUN/f2-arbiter.log" 2>&1 &
ARB=$!
sleep 0.5
host 12 "$RUN/f2-host.log"
sleep 5
"$HERE/build/paod-wintest" --gpu "$UUID" --n 1000 --want-us 150000 --hold-us 140000 --period-us 200000 > "$RUN/f2-wintest.txt" 2>&1 &
WT=$!
sleep 1.07
kill -KILL $WT
wait $WT 2>/dev/null
sleep 0.5
"$HERE/build/paod-stat" "$UUID" --wlog 3 | tail -3 | cut -c1-200 >> "$S"
stat1
wait $HOSTPID
grep -E "steps" "$RUN/f2-host.log" | cut -c1-200 >> "$S"
echo "   (a killed guest shows as flags 10 = guest died; the longest host step shows how long the card stayed taken)" >> "$S"

echo "== F3 arbiter killed while a window is open (hard cap 255 ms), then restarted" >> "$S"
host 16 "$RUN/f3-host.log"
sleep 5
"$HERE/build/paod-wintest" --gpu "$UUID" --n 1000 --want-us 150000 --hold-us 140000 --period-us 200000 > "$RUN/f3-wintest.txt" 2>&1 &
WT=$!
sleep 1
for _ in $(seq 1 400); do          # kill the arbiter at a moment when the gate is closed
    G=$("$HERE/build/paod-stat" "$UUID" | head -1 | sed 's/.* gate \([0-9]*\) .*/\1/')
    [ "$G" != "0" ] && break
done
kill -KILL $ARB
wait $ARB 2>/dev/null
echo "   arbiter killed while the gate word was $G" >> "$S"
sleep 1.0
echo "   after the kill:" >> "$S"
stat1
kill -KILL $WT 2>/dev/null
wait $WT 2>/dev/null
"$HERE/build/paod-arbiter" --gpu "$UUID" --log "$RUN" > "$RUN/f3-arbiter.log" 2>&1 &
ARB=$!
sleep 1
"$HERE/build/paod-wintest" --gpu "$UUID" --n 30 --want-us 15000 --hold-us 14000 --period-us 100000 >> "$S" 2>&1
echo "   after the restart:" >> "$S"
stat1
wait $HOSTPID
grep -E "steps" "$RUN/f3-host.log" | cut -c1-200 >> "$S"
kill -TERM $ARB; wait $ARB 2>/dev/null

echo "== F4 time limit and F5 queue, through the daemon" >> "$S"
"$PY" "$HERE/paodd.py" --gpu "$CARD" --run-dir "$RUN/d" --python "$PY" > "$RUN/paodd.log" 2>&1 &
DPID=$!
export PAOD_SOCK=$RUN/d/sock
for _ in $(seq 1 50); do [ -S "$PAOD_SOCK" ] && break; sleep 0.2; done
T0=$(date +%s.%N)
"$HERE/paod-run" --gpu "$CARD" --timeout 2 -- sleep 30 >> "$S" 2>&1
echo "   F4: exit status $? after $(echo "$(date +%s.%N) - $T0" | bc | cut -c1-5) s (asked for 30 s, limit 2 s)" >> "$S"
T0=$(date +%s.%N)
("$HERE/paod-run" --gpu "$CARD" -- bash -c 'sleep 2; echo "   F5: first guest done"' >> "$S" 2>&1) &
G1=$!
sleep 0.3
"$HERE/paod-run" --gpu "$CARD" -- bash -c 'echo "   F5: second guest runs, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES LD_PRELOAD=$(basename $LD_PRELOAD) cpus=$(taskset -cp $$ | sed "s/.*: //")"' >> "$S" 2>&1
echo "   F5: second guest finished $(echo "$(date +%s.%N) - $T0" | bc | cut -c1-5) s after the first was submitted" >> "$S"
wait $G1
"$HERE/paod-run" --status > "$RUN/status.json" 2>&1
grep -c '"ok": true' "$RUN/status.json" >> /dev/null
kill -TERM $DPID
wait $DPID 2>/dev/null
tail -n 3 "$RUN/d/jobs.jsonl" | cut -c1-230 >> "$S"
echo "== F6 a guest that stays on the card after its window (--kill-overrun-us 1000000)" >> "$S"
"$HERE/build/paod-arbiter" --gpu "$UUID" --log "$RUN" --kill-overrun-us 1000000 > "$RUN/f6-arbiter.log" 2>&1 &
ARB=$!
sleep 0.5
host 25 "$RUN/f6-host.log"
sleep 5
T0=$(date +%s.%N)
LD_PRELOAD=$HERE/build/libpaod_guest.so PAOD_GPU=$UUID "$PY" "$HERE/tools/t_fault_guest.py" long "${F6_N:-30000}" \
    > "$RUN/f6-guest.log" 2>&1
echo "   F6: guest exit status $? after $(echo "$(date +%s.%N) - $T0" | bc | cut -c1-5) s" >> "$S"
grep -E "killed" "$RUN/f6-arbiter.log" | cut -c1-200 >> "$S"
grep -E "product took" "$RUN/f6-guest.log" >> "$S"
wait $HOSTPID
grep -E "steps" "$RUN/f6-host.log" | cut -c1-200 >> "$S"
kill -TERM $ARB; wait $ARB 2>/dev/null
echo "   (killed: exit status 137 and an arbiter line; a guest that finishes its product prints how long it took)" >> "$S"
echo "DONE $(date '+%F %T')" >> "$S"
