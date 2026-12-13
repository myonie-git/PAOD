#!/bin/bash
# One data-parallel run under the node daemon:  run_dp_daemon.sh NAME MODE [train_ddp2.py options]
#   MODE  ctl     the trainer alone: no daemon, no library (the same launch as run_dp.sh ctl)
#         host    the trainer started with  paod-run --host --bubble : gate library and bubble library, no guest
#         guests  the same plus one burst test per card, started with  paod-run --gpu N -- guest_paod.py  (it uses
#                 the ordinary window interface only). The trainer switches the tests on and off every --duty-period
#                 steps (train_ddp2.py --duty-file), so the run is its own control
#         node    as guests, but the trainer is started as always, without paod-run: only LD_PRELOAD (as /etc/ld.so.preload
#                 would give it) and no setting of the library in its environment, which then reads them from the file the
#                 daemon writes for each card (<gate dir>/bubble-<GPU UUID>)
#         ref     no trainer: the burst tests alone on the idle cards for REF_S seconds (60), the exclusive reference
#         gate, gateguests   as host and guests, but the daemon is started without --bubble and the trainer with
#                 paod-run --host  alone: an ordinary resident job with the gate library only. Every window of the
#                 tests then comes from the arbiter stopping the job (what the node does for this job without this library)
#   env   CARDS (0,1,2,3; nvidia-smi indices), PY (python3 with torch), RUNS (default: runs/ next to this file),
#         RULE (plain|slack), FALLBACK_MS (2000), RUN_TIMEOUT (s, 900), GUEST_N (150), GUEST_OPS (the tests' G_OPS),
#         DAEMON_ARGS (more paodd.py options, e.g. "--clean-cpu 4=auto"), plus any PP2_* setting, which reaches the
#         trainer and wins over the rule's.
# Stops by itself if a process that is not its own appears on its cards, or a card passes 88 C.
set -u
W=${W:-$(cd "$(dirname "$0")" && pwd)}
C=$(cd "$W/../../.." && pwd)
PY=${PY:-python3}; RUNS=${RUNS:-$W/runs}; CARDS=${CARDS:-0,1,2,3}; RUN_TIMEOUT=${RUN_TIMEOUT:-900}
RULE=${RULE:-plain}; FALLBACK_MS=${FALLBACK_MS:-2000}; REF_S=${REF_S:-60}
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

DPID=""; GP=(); TPID=""
RD=/dev/shm/paodd-bubble-$$; GD=/dev/shm/paod-gate-bubble-$$
cleanup() {
  for g in ${GP[@]:-}; do kill -TERM $g 2>/dev/null; done
  [ -n "$TPID" ] && kill -TERM $TPID 2>/dev/null
  if [ -n "$DPID" ]; then kill -TERM $DPID 2>/dev/null; for k in $(seq 1 150); do kill -0 $DPID 2>/dev/null || break; sleep 0.1; done; kill -KILL $DPID 2>/dev/null; fi
  rm -rf "$GD"
}
trap cleanup EXIT

if [ "$MODE" != ctl ]; then
  mkdir -p "$GD"
  export PAOD_DIR=$GD PAOD_SOCK=$RD/sock
  GA=(); for c in $(echo "$CARDS" | tr ',' ' '); do GA+=(--gpu "$c"); done
  # shellcheck disable=SC2086
  BA=(--bubble "${CARDS//,/+}=$RULE" --bubble-fallback-ms "$FALLBACK_MS"); HOSTOPT=(--host --bubble)
  case $MODE in gate*) BA=(); HOSTOPT=(--host) ;; esac
  setsid "$PY" "$C/paodd.py" "${GA[@]}" "${BA[@]}" --run-dir "$RD" \
      --guest-timeout "$RUN_TIMEOUT" ${DAEMON_ARGS:-} > "$OUT/daemon.log" 2>&1 &
  DPID=$!
  for k in $(seq 1 100); do [ -S "$RD/sock" ] && break; sleep 0.1; done
  [ -S "$RD/sock" ] || { echo "ABORT: the daemon did not start"; tail -5 "$OUT/daemon.log"; exit 4; }
fi

DUTY_ARGS=()
if [ "$MODE" = guests ] || [ "$MODE" = gateguests ] || [ "$MODE" = ref ] || [ "$MODE" = node ]; then
  GENV=(G_N="${GUEST_N:-150}" G_GO="$OUT/go" G_OPS="${GUEST_OPS:-}")
  if [ "$MODE" != ref ]; then DUTY=$OUT/duty.flag; DUTY_ARGS=(--duty-file "$DUTY"); GENV+=(G_DUTY_FILE="$DUTY"); else GENV+=(G_SECONDS="$REF_S"); fi
  i=0
  for c in $(echo "$CARDS" | tr ',' ' '); do
    env "${GENV[@]}" G_READY="$OUT/ready$i" "$PY" "$C/paod-run" --gpu "$c" --timeout "$RUN_TIMEOUT" -- \
        "$PY" "$W/guest_paod.py" "$OUT/g$i.json" > "$OUT/guest$i.log" 2>&1 &
    GP+=($!); i=$((i + 1))
  done
  for k in $(seq 1 900); do n=$(ls "$OUT"/ready* 2>/dev/null | wc -l); [ "$n" -ge "$NC" ] && break; sleep 0.1; done
  [ "$(ls "$OUT"/ready* 2>/dev/null | wc -l)" -ge "$NC" ] || { echo "ABORT: the guests did not get ready"; tail -3 "$OUT"/guest0.log; exit 5; }
  touch "$OUT/go"
fi
echo "$(date +%s.%N) start name=$NAME mode=$MODE cards=$CARDS rule=$RULE fallback_ms=$FALLBACK_MS args=$* max_temp=$(maxtemp)" > "$OUT/meta.txt"
uptime >> "$OUT/meta.txt"

STATUS=ok; ALL=""; RC=0
watch() {     # $1 = pid to wait for; stops everything of this run when a foreign process or heat shows up
  while kill -0 "$1" 2>/dev/null; do
    nvidia-smi -i "$CARDS" --query-gpu=index,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits | sed "s/^/$(date +%s.%N),/" >> "$OUT/smi.csv"
    ALL="$ALL $(desc $$)"; [ -n "$DPID" ] && ALL="$ALL $(desc $DPID)"
    mine=$(echo $ALL | tr ' ' '\n' | sort -u | paste -sd'|')
    foreign=$(apps | awk -F', ' '{print $2}' | grep -vxE "${mine:-NONE}")
    if [ -n "$foreign" ]; then echo "FOREIGN process on cards $CARDS: $foreign -> stopping my run"; STATUS=foreign; kill -TERM "$1"; fi
    t=$(maxtemp); if [ "$t" -gt 88 ]; then echo "TEMP $t > 88 -> stopping my run"; STATUS=hot; kill -TERM "$1"; fi
    sleep 1
  done
}
echo "time,idx,temp,sm_clock,power,util,mem" > "$OUT/smi.csv"
if [ "$MODE" = ref ]; then
  watch "${GP[0]}"
  for g in "${GP[@]}"; do wait "$g"; done
else
  PORT=$((29500 + RANDOM % 1000))
  TRAIN=("$PY" -m torch.distributed.run --standalone --nproc-per-node="$NC" --master-port=$PORT "$W/train_ddp2.py" --out "$OUT" "${DUTY_ARGS[@]}" "$@")
  if [ "$MODE" = ctl ]; then
    setsid env CUDA_VISIBLE_DEVICES="$CARDS" timeout -k 10 "$RUN_TIMEOUT" "${TRAIN[@]}" > "$OUT/stdout.log" 2>&1 &
  elif [ "$MODE" = node ]; then
    setsid env CUDA_VISIBLE_DEVICES="$CARDS" LD_PRELOAD="$C/build/libpaod_host.so:$C/build/libppb2.so" \
        timeout -k 10 "$RUN_TIMEOUT" "${TRAIN[@]}" > "$OUT/stdout.log" 2>&1 &
  else
    env CUDA_VISIBLE_DEVICES="$CARDS" "$PY" "$C/paod-run" "${HOSTOPT[@]}" --timeout "$RUN_TIMEOUT" -- "${TRAIN[@]}" > "$OUT/stdout.log" 2>&1 &
  fi
  TPID=$!
  watch $TPID
  wait $TPID; RC=$?
  TPID=""
fi
if [ "$MODE" != ctl ]; then "$PY" "$C/paod-run" --status > "$OUT/status.json" 2> "$OUT/status.err"; fi
for g in ${GP[@]:-}; do kill -TERM $g 2>/dev/null; done
for g in ${GP[@]:-}; do for k in $(seq 1 100); do kill -0 $g 2>/dev/null || break; sleep 0.1; done; done
GP=()
if [ -n "$DPID" ]; then
  kill -TERM $DPID; for k in $(seq 1 150); do kill -0 $DPID 2>/dev/null || break; sleep 0.1; done
  cp "$RD"/jobs.jsonl "$RD"/arbiter.log "$RD"/policy.json "$OUT"/ 2>/dev/null
  cp "$RD"/windows-*.csv "$OUT"/ 2>/dev/null
  rm -rf "$RD"
fi
sleep 1
left=$(for p in $(echo $ALL | tr ' ' '\n' | sort -u); do [ "$p" != $$ ] && kill -0 $p 2>/dev/null && echo $p; done | xargs)
[ -n "$left" ] && echo "WARNING leftover pids of mine: $left"
echo "$(date +%s.%N) end rc=$RC status=$STATUS" >> "$OUT/meta.txt"
echo "rc=$RC status=$STATUS max_temp_seen=$(tail -n +2 "$OUT/smi.csv" | awk -F, '{print $3}' | sort -n | tail -1)"
[ -f "$OUT/stdout.log" ] && grep -E "params=|stopping|Error|error|slow:|paod-run" "$OUT/stdout.log" | head -8
exit 0
