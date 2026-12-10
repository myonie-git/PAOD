#!/bin/bash
# One data-parallel run on the cards in CARDS, with or without the bubble library and guests.
#
#   run_dp.sh NAME MODE [train_ddp2.py args...]
#
# MODE  ctl      plain DDP
#       probe    with libdp_probe.so (NCCL timeline per rank)
#       measure  with libppb2.so, measurement only (waits per site in stats.json)
#       slack    r9: harvest with PP2_SLACK=1 and the trace (tr.*.csv); slackm: the same library settings without guests
#                (measures, learns, never holds); gatet: the r8 gate with the trace
#       harvest  with libppb2.so, PP_BUBBLE_HARVEST=1 PP2_GATE=1, one guest per card (guest.py bubble, PPB_CYCLE=1);
#                guests ask for windows only while the duty file exists (pass --duty-file/--duty-period to the trainer;
#                this script adds --duty-file itself)
# Env:  W (this directory), RUNS (where run directories go, default $W/runs), PY (python with torch), LIB (libppb2.so,
#       default core/build), PROBE (libdp_probe.so, `make -C core build/libdp_probe.so`), CARDS (default 0,1,2,3),
#       RUN_TIMEOUT (s, default 900), GUEST_N (readings per operation and round, default 150), plus any PP2_* setting,
#       which is passed to the trainer (e.g. PP2_LEASE_US=6000).
# Guards: refuses to start if a process is on CARDS; stops its own run if a foreign process appears on CARDS or a card
#       passes 88 C.  Output in $RUNS/NAME: stdout.log, steps_rank*.csv, duty.txt, smi.csv, stats.json, g<slot>.json.
set -u
W=${W:-$(cd "$(dirname "$0")" && pwd)}
C=$(cd "$W/../../.." && pwd)
PY=${PY:-python3}; LIB=${LIB:-$C/build/libppb2.so}; PROBE=${PROBE:-$C/build/libdp_probe.so}; RUNS=${RUNS:-$W/runs}
CARDS=${CARDS:-0,1,2,3}; RUN_TIMEOUT=${RUN_TIMEOUT:-900}
NAME=$1; MODE=$2; shift 2
OUT=$RUNS/$NAME
[ -e "$OUT" ] && { echo "ABORT: $OUT exists"; exit 2; }
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
NC=$(echo "$CARDS" | tr ',' '\n' | wc -l)
UUIDS=$(nvidia-smi -i "$CARDS" --query-gpu=uuid --format=csv,noheader | paste -sd'|')
desc() { local out="" q="$1"; while [ -n "$q" ]; do out="$out $q"; q=$(for p in $q; do ps -o pid= --ppid $p; done | xargs); done; echo $out; }
apps() { nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -E "$UUIDS"; }
maxtemp() { nvidia-smi -i "$CARDS" --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
if [ -n "$(apps)" ]; then echo "ABORT: processes on cards $CARDS:"; apps; rmdir "$OUT"; exit 3; fi

SHM=/dpb_${NAME}_$$
PRE=""; ENVS=()
case $MODE in
  ctl) ;;
  probe) PRE=$PROBE ;;
  measure) PRE=$LIB; ENVS+=(PP_BUBBLE_SHM=$SHM) ;;
  harvest) PRE=$LIB; ENVS+=(PP_BUBBLE_SHM=$SHM PP_BUBBLE_HARVEST=1 PP2_GATE=${PP2_GATE:-1}) ;;
  slack) PRE=$LIB; ENVS+=(PP_BUBBLE_SHM=$SHM PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_SLACK=1 PP2_TRACE=$OUT/tr PP2_DEBUG=$OUT/dbg) ;;
  slackm) PRE=$LIB; ENVS+=(PP_BUBBLE_SHM=$SHM PP2_SLACK=1 PP2_TRACE=$OUT/tr PP2_DEBUG=$OUT/dbg) ;;
  gatet) PRE=$LIB; ENVS+=(PP_BUBBLE_SHM=$SHM PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_TRACE=$OUT/tr PP2_DEBUG=$OUT/dbg) ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
for v in $(env | grep -oE '^PP2_[A-Z_]+' | sort -u); do [ "$v" = PP2_GATE ] || ENVS+=("$v=${!v}"); done
DUTY_ARGS=()
GP=()
if [ "$MODE" = harvest ] || [ "$MODE" = slack ] || [ "$MODE" = gatet ]; then
  DUTY=$OUT/duty.flag; DUTY_ARGS=(--duty-file "$DUTY")
  i=0
  for c in $(echo "$CARDS" | tr ',' ' '); do
    env PPB_CYCLE=1 PPB_GC=off PPB_N=${GUEST_N:-150} PPB_DUTY_FILE="$DUTY" \
      setsid "$PY" "$W/guest.py" bubble "$c" "$OUT/g$i.json" "$i" "$SHM" "$OUT/ready$i" "$OUT/go" "$LIB" > "$OUT/guest$i.log" 2>&1 &
    GP+=($!); i=$((i + 1))
  done
  for k in $(seq 1 600); do n=$(ls "$OUT"/ready* 2>/dev/null | wc -l); [ "$n" -ge "$NC" ] && break; sleep 0.1; done
  touch "$OUT/go"
fi
echo "$(date +%s.%N) start name=$NAME mode=$MODE cards=$CARDS env=${ENVS[*]:-} args=$* max_temp=$(maxtemp)" > "$OUT/meta.txt"
uptime >> "$OUT/meta.txt"
PORT=$((29500 + RANDOM % 1000))
setsid env CUDA_VISIBLE_DEVICES="$CARDS" LD_PRELOAD="$PRE" "${ENVS[@]}" timeout -k 10 "$RUN_TIMEOUT" \
  "$PY" -m torch.distributed.run --standalone --nproc-per-node="$NC" --master-port=$PORT \
  "$W/train_ddp2.py" --out "$OUT" "${DUTY_ARGS[@]}" "$@" > "$OUT/stdout.log" 2>&1 &
TPID=$!
echo "time,idx,temp,sm_clock,power,util,mem" > "$OUT/smi.csv"
STATUS=ok; ALL=""
GPIDS=" ${GP[*]:-} "
while kill -0 $TPID 2>/dev/null; do
  nvidia-smi -i "$CARDS" --query-gpu=index,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used \
      --format=csv,noheader,nounits | sed "s/^/$(date +%s.%N),/" >> "$OUT/smi.csv"
  ALL="$ALL $(desc $TPID)"; for g in ${GP[@]:-}; do ALL="$ALL $(desc $g)"; done
  mine=$(echo $ALL | tr ' ' '\n' | sort -u | paste -sd'|')
  foreign=$(apps | awk -F', ' '{print $2}' | grep -vxE "${mine:-NONE}")
  if [ -n "$foreign" ]; then echo "FOREIGN process on cards $CARDS: $foreign -> stopping my run"; STATUS=foreign; kill -TERM -- -$TPID 2>/dev/null; kill -TERM $TPID; fi
  t=$(maxtemp); if [ "$t" -gt 88 ]; then echo "TEMP $t > 88 -> stopping my run"; STATUS=hot; kill -TERM -- -$TPID 2>/dev/null; kill -TERM $TPID; fi
  sleep 1
done
wait $TPID; RC=$?
for g in ${GP[@]:-}; do kill -TERM $g 2>/dev/null; done
for g in ${GP[@]:-}; do for k in $(seq 1 50); do kill -0 $g 2>/dev/null || break; sleep 0.1; done; kill -KILL $g 2>/dev/null; done
if [ "$MODE" != ctl ] && [ "$MODE" != probe ]; then
  PP_BUBBLE_SHM=$SHM "$PY" "$C/bubble/ppb2_stats.py" "$LIB" --hist > "$OUT/stats.json" 2> "$OUT/stats.err"
  rm -f "/dev/shm$SHM"
fi
sleep 1
left=$(for p in $(echo $ALL | tr ' ' '\n' | sort -u); do kill -0 $p 2>/dev/null && echo $p; done | xargs)
[ -n "$left" ] && echo "WARNING leftover pids of mine: $left"
echo "$(date +%s.%N) end rc=$RC status=$STATUS" >> "$OUT/meta.txt"
echo "rc=$RC status=$STATUS max_temp_seen=$(tail -n +2 "$OUT/smi.csv" | awk -F, '{print $3}' | sort -n | tail -1)"
grep -E "params=|stopping|Error|error|slow:" "$OUT/stdout.log" | head -8
