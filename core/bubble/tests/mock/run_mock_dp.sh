#!/bin/bash
# r8 data-parallel CPU-only scenarios of the ppb2 logic on the mock NCCL/CUDA (no GPU is touched).
#   run_mock_dp.sh OUT_DIR
# Each scenario: 4 mock rank processes (F=8 ms, B=16 ms, 12 steps), optional mock guests.
set -u
M="$(cd "$(dirname "$0")" && pwd)"; S="$(cd "$M/../.." && pwd)"; C="$(cd "$S/.." && pwd)"; O="$1"; REP="${2:-1}"
# The library and the mock driver come from core/build and are built here if needed; PPB2_LIB and PPB2_MOCK_DIR
# together name another build.
if [ -z "${PPB2_LIB:-}" ] || [ -z "${PPB2_MOCK_DIR:-}" ]; then make -s -C "$C" build/libppb2.so build/ppb2-mock/mock_gpu.so || exit 1; fi
export PPB2_LIB="${PPB2_LIB:-$C/build/libppb2.so}" PPB2_MOCK_DIR="${PPB2_MOCK_DIR:-$C/build/ppb2-mock}"
mkdir -p "$O"; export LD_LIBRARY_PATH="$PPB2_MOCK_DIR"
STEPS=12; F=8; B=16
one(){  # name, guest slots ("0 3" / ""), extra env..., [-- train flags]
  local name="$1" gslots="$2"; shift 2
  local envs=() flags=()
  while [ $# -gt 0 ]; do [ "$1" = "--" ] && { shift; flags=("$@"); break; }; envs+=("$1"); shift; done
  local shm="/ppb2m_$$_$name" mshm="/mk_$$_$name" gp=() kill_at=""
  rm -f "/dev/shm$shm" "/dev/shm$mshm"
  for s in $gslots; do
    local die=""; case "$name" in *kill*) [ "$s" = 0 ] && die="--die-after-windows 5";; esac
    local delay=0 dur=30; case "$name" in *late*) delay=0.8; dur=1.2;; esac
    ( sleep $delay; exec env PP_BUBBLE_SHM="$shm" python3 "$M/mock_pp.py" guest "$s" "$dur" "$O/${name}_g$s.json" $die ) & gp+=($!)
  done
  local t0=$(date +%s.%N)
  timeout 120 env MOCK_SHM="$mshm" LD_PRELOAD="$PPB2_LIB" PP_BUBBLE_SHM="$shm" PP2_DEBUG="$O/dbg_${name}" "${envs[@]}" \
      python3 "$M/mock_pp.py" train "$O/$name" $STEPS $F $B "${flags[@]}" > "$O/${name}_train.txt" 2>&1
  local rc=$?
  for p in "${gp[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for p in "${gp[@]}"; do wait "$p" 2>/dev/null; done
  PP_BUBBLE_SHM="$shm" python3 "$S/ppb2_stats.py" "$PPB2_LIB" > "$O/${name}_stats.json"
  rm -f "/dev/shm$shm" "/dev/shm$mshm"
  python3 - "$O" "$name" "$rc" <<'EOF'
import json, os, sys, statistics
O, name, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    st = json.load(open(f"{O}/{name}/rank0.json"))["step_ms"]; med = round(statistics.median(st[3:]), 1)
except Exception:
    med = None
d = json.load(open(f"{O}/{name}_stats.json"))
row = []
for s, v in sorted(d.items()):
    row.append(f"{s}: holds p/c/g={v['holds_pure']}/{v['holds_comb']}/{v['holds_gate']} to={v['timeouts_pure']}/{v['timeouts_comb']}/{v['timeouts_gate']}"
               f" win={v['v1']['windows']} lent r/sr/c={v['lent_ms_recv']:.0f}/{v['lent_ms_sr']:.0f}/{v['lent_ms_coll']:.0f}ms"
               f" late={v['late_after_sync']} revoked={v['revoked']} host_wait_guest={v['v1']['host_wait_guest_ms']:.1f}ms"
               f" meas_coll>=4ms={v['meas_n4_coll']}/{v['meas_ms4_coll']:.0f}ms dp_locks/breaks={v.get('dp_locks')}/{v.get('dp_breaks')} lease_ext={v.get('lease_ext')}")
dl = "DEADLOCK" if "DEADLOCK" in open(f"{O}/{name}_train.txt").read() else ""
print(f"== {name} rc={rc} {dl} step_median_ms={med}")
for r in row: print("   ", r)
EOF
}
# r8: data-parallel scenarios (MOCK_PATTERN=dp, no P2P).  F/B are the forward/backward ms of one step.
STEPS=${DP_STEPS:-40}; F=30; B=60
for sc in ${DP_SCEN:-harvest0 gate r7keys var var_lease var_harvest0}; do case $sc in
  harvest0) one dp_harvest0 "0 1 2" MOCK_PATTERN=dp PP_BUBBLE_HARVEST=0 PP2_GATE=1;;
  gate) one dp_gate "0 1 2" MOCK_PATTERN=dp PP_BUBBLE_HARVEST=1 PP2_GATE=1;;
  r7keys) one dp_gate_r7keys "0 1 2" MOCK_PATTERN=dp PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_DP_PERIOD=0;;
  var) one dp_var "0 1 2 3" MOCK_PATTERN=dp MOCK_DP_VAR=1 PP_BUBBLE_HARVEST=1 PP2_GATE=1;;
  var_lease) one dp_var_lease "0 1 2 3" MOCK_PATTERN=dp MOCK_DP_VAR=1 PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_LEASE_US=6000;;
  var_harvest0) one dp_var_harvest0 "0 1 2 3" MOCK_PATTERN=dp MOCK_DP_VAR=1 PP_BUBBLE_HARVEST=0 PP2_GATE=1;;
esac; done
[ -n "${DP_SCEN:-}" ] && exit 0
STEPS=${DP_STEPS_EXTRA:-40}
one dp_extra "0 1 2" MOCK_PATTERN=dp MOCK_DP_EXTRA=5 PP_BUBBLE_HARVEST=1 PP2_GATE=1
