#!/bin/bash
# Page movement of a guest's pageable memory inside windows: an arbiter on an idle card (no service), t_paged.py as
# the guest. About one to two minutes.
#   t_paged.sh CARD_INDEX [RUNDIR]
# Environment: PAOD_PY (python with torch), JOB_GB, LEAVE_GB, TOO_BIG_GB (see t_paged.py).
set -u
CARD=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
RUN=${2:-$HERE/runs/paged-$(date +%H%M%S)}
PY=${PAOD_PY:-${PAOD_ENV:+$PAOD_ENV/venv/bin/python}}
PY=${PY:-python3}
export PAOD_DIR=${PAOD_DIR:-/dev/shm/paod-gate-paged$CARD}
mkdir -p "$RUN" "$PAOD_DIR"
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CARD")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
echo "card $CARD = $UUID, driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i "$CARD"), run dir $RUN"
"$HERE/build/paod-arbiter" --gpu "$UUID" --max-window-us 60000 --log "$RUN" > "$RUN/arbiter.log" 2>&1 &
ARB=$!
trap 'kill -TERM $ARB 2>/dev/null; wait $ARB 2>/dev/null' EXIT
sleep 0.5
LD_PRELOAD=$HERE/build/libpaod_guest.so PAOD_PAGEABLE=1 PAOD_GPU=$UUID PAOD_HOME=$HERE PAOD_DEBUG=${PAOD_DEBUG:-0} \
  PY=$PY $PY -I "$HERE/tools/t_paged.py" 2> "$RUN/guest.err" | tee "$RUN/guest.out"
echo "--- guest stderr (last lines)"
tail -5 "$RUN/guest.err"
