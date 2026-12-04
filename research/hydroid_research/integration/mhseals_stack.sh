#!/usr/bin/env bash
# hydroid against the real mhseals stack (driver + mux, tether virtual board) with a test plant for the boat.
# Runs inside the astro dev container (ROS Jazzy + the built astro_dock workspace). Touches nothing outside
# $T: its own hardware.yaml, tether locks, ROS domain and data dirs.
#   docker exec astro_dev bash /home/lunarz/worktrees/hydroid-tool/research/hydroid_research/integration/mhseals_stack.sh
set -euo pipefail
W=${HYDROID_ROOT:-/home/lunarz/worktrees/hydroid-tool}
DOCK=${ASTRO_DOCK:-/home/lunarz/astro_dock}
VEH=${VEH:-$W/descriptions/omni_boat}
SEED=${SEED:-3}
PLAN=${PLAN:-quick}
T=${T:-/tmp/hyd-int}
# every process this script started carries MHSEALS_HARDWARE_CONFIG=$T/hardware.yaml: these are exactly ours
mine() { for p in $(pgrep -f "$1"); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "MHSEALS_HARDWARE_CONFIG=$T/hardware.yaml" && echo "$p"; done; return 0; }
rm -rf "$T"; mkdir -p "$T/locks"
set +u; source /opt/ros/jazzy/setup.bash; source "$HOME/roboboat_ws/install/setup.bash"; set -u
export ROS_DOMAIN_ID=${HYD_DOMAIN:-77} TETHER_LOCKS="$T/locks" MHSEALS_SIM=false   # own domain, always
export TETHER_MAP="$DOCK/profiles/blastoise/pins.yaml:$DOCK/profiles/sim/pins.yaml"
export ASTRO_NETWORK_ENV="$DOCK/profiles/sim/network.env"
export MHSEALS_HARDWARE_CONFIG="$T/hardware.yaml" PYTHONPATH="$W:$W/research:${PYTHONPATH:-}" HYDROID_DATA="$T/data"
unset ASTRO_DATA
echo 'hardware_epoch: 0' > "$T/hardware.yaml"
left=$(mine "thruster_pwm_node|command_mux|plant_node")
[ -n "$left" ] && { echo "leftover test nodes from an earlier run: $left (kill them first)"; exit 1; }
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; for p in $(mine "thruster_pwm_node|command_mux|plant_node|measure_leak|drive.launch"); do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
start_drive() { ros2 launch mhseals_hardware drive.launch.py config_file:="$T/hardware.yaml" > "$T/drive-$1.log" 2>&1 & pids+=($!); sleep 6; }
stop_drive() { for p in $(mine "thruster_pwm_node|command_mux|drive.launch"); do kill "$p" 2>/dev/null || true; done; sleep 3; }

python3 -m hydroid_research.integration.plant_node --vehicle "$VEH" --seed "$SEED" > "$T/plant.log" 2>&1 & pids+=($!)
start_drive before
echo "== mhseals config check (before)"; ros2 run mhseals_hardware config_check "$T/hardware.yaml" || true
echo "== leakage before (identity decoupling)"
python3 -m hydroid_research.integration.measure_leak --vehicle "$VEH" --seed "$SEED" | tee "$T/before.json"
echo "== hydroid run $PLAN (two-topic contract + /thrusters/pwm and /cmd_vel/applied taps)"
nice -n 10 python3 "$W/bin/hydroid" run "$PLAN" --vehicle "$VEH" | tail -25
RESULT=$(ls "$T"/data/*/*/*/results/hydroid-*.yaml | head -1)
echo "== astro apply $RESULT (astro's own apply, mhseals config_check as the gate)"
python3 - "$RESULT" <<PY
import sys, yaml
sys.path[:0] = ['$DOCK/tools', '$DOCK/src/mhseals_hardware']
from astro.engine import apply as A
from mhseals_hardware import configuration
res = yaml.safe_load(open(sys.argv[1]))
backup, diffs = A.apply('$T/hardware.yaml', res['changes'], defaults=configuration.load_defaults(),
                        check=['ros2', 'run', 'mhseals_hardware', 'config_check'], test=res['test'])
for label, old, new in diffs:
    print(f'  {label}: {old} -> {new}')
PY
stop_drive
start_drive after
echo "== mhseals config check (after)"; ros2 run mhseals_hardware config_check "$T/hardware.yaml"
echo "== leakage after (hydroid's correction in the real mixer)"
python3 -m hydroid_research.integration.measure_leak --vehicle "$VEH" --seed "$SEED" | tee "$T/after.json"
