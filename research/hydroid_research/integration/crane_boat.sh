#!/usr/bin/env bash
# hydroid against crane T1 (the blastoise twin with injected faults) through the real mhseals stack
# (command_mux + thruster_pwm_node from the mhseals_hardware hydroid-supersede branch). Needs a crane with the one
# vehicle card (crane.vehicle/1; CRANE_ML at the t1-unified branch until it merges). Run on the host:
#   research/hydroid_research/integration/crane_boat.sh            # everything; results in $R
# It starts exactly two things and removes exactly those: crane T1 instance $INST (crane sim up/down --instance) and
# one capped container $CT (the astro dev image) holding every ROS node of ours, on the instance's ROS domain.
# Steps: truth card -> crane T1 -> stack -> hydroid run quick -> verify --before -> export astro --auto-trim ->
# astro apply (astro's own apply, the branch's config_check as the gate) -> restart stack -> verify ->
# export crane -> 60 s open-loop sequence on the truth and on the identified profile -> compare.
set -euo pipefail
W=${HYDROID_ROOT:-/home/lunarz/worktrees/hydroid-tool}
MH=${MHSEALS_HW:-/home/lunarz/worktrees/mhseals_hardware-hydroid}
DOCK=${ASTRO_DOCK:-/home/lunarz/astro_dock}
CRANE=${CRANE_ML:-/home/lunarz/crane_ml}
INST=${INST:-7}
PLAN=${PLAN:-quick}
R=${R:-$HOME/.cache/hydroid-scratch/w8/run-$(date +%m%d-%H%M%S)}
CT=hydroid-w8-$INST
HERE=$W/research/hydroid_research/integration
ME=$HERE/crane_boat.sh

# ------------------------------------------------------------------------------------------- inside the container
if [ "${1:-}" = inner ]; then
  step=$2
  set +u; source /opt/ros/jazzy/setup.bash; source "$HOME/roboboat_ws/install/setup.bash"; set -u
  export PYTHONPATH="$MH:$W:$W/research:${PYTHONPATH:-}" HYDROID_DATA="$R/data" TETHER_LOCKS="$R/locks" MHSEALS_SIM=false
  export TETHER_MAP="$DOCK/profiles/blastoise/pins.yaml:$DOCK/profiles/sim/pins.yaml"
  export ASTRO_NETWORK_ENV="$DOCK/profiles/sim/network.env"
  unset ASTRO_DATA; export PYTHONDONTWRITEBYTECODE=1
  H="python3 $W/bin/hydroid"
  stack_up() {   # $1 config, $2 tag: the driver first (it holds neutral), then the mux
    export MHSEALS_HARDWARE_CONFIG=$1
    setsid python3 -m mhseals_hardware.thruster_pwm_node --ros-args -p config_file:="$1" -p use_sim_time:=false \
      > "$R/driver-$2.log" 2>&1 < /dev/null &
    sleep 3
    setsid python3 -m mhseals_hardware.command_mux --ros-args -p config_file:="$1" -p use_sim_time:=false \
      > "$R/mux-$2.log" 2>&1 < /dev/null &
    sleep 5
    pgrep -f 'mhseals_hardware.thruster_pwm_node' > /dev/null && pgrep -f 'mhseals_hardware.command_mux' > /dev/null \
      || { echo "stack did not start: $R/driver-$2.log $R/mux-$2.log"; tail -5 "$R/driver-$2.log" "$R/mux-$2.log"; exit 1; }
  }
  stack_down() { pkill -f 'mhseals_hardware\.(thruster_pwm_node|command_mux)' || true; sleep 2; }
  reset() { ros2 service call /crane/reset_to_start std_srvs/srv/Trigger '{}' | tail -1; sleep 2; }
  trap stack_down EXIT
  case $step in
    phase1)
      python3 -c 'import mhseals_hardware as m; print("mhseals_hardware from", m.__file__)'
      echo "== config_check (before)"; python3 -m mhseals_hardware.config_check "$R/hardware.yaml"
      stack_up "$R/hardware.yaml" before
      reset
      echo "== hydroid run $PLAN"
      nice -n 10 $H run "$PLAN" --vehicle "$R/veh" 2>&1 | tee "$R/run.log" | tail -30
      CARD=$(sed -n 's/^card: *//p' "$R/run.log"); echo "$CARD" > "$R/card_path"
      $H card show "$CARD" | tee "$R/card_show.txt"
      reset
      echo "== hydroid verify --before"
      nice -n 10 $H verify "$CARD" --vehicle "$R/veh" --before 2>&1 | tee "$R/verify_before.log" | tail -5
      echo "== hydroid export astro --auto-trim --current"
      $H export astro "$CARD" --auto-trim --current "$R/hardware.yaml" | tee "$R/export_astro.log"
      RESULT=$(grep -m1 '\.yaml$' "$R/export_astro.log"); echo "$RESULT" > "$R/result_path"
      cp "$R/hardware.yaml" "$R/hardware.orig.yaml"
      echo "== astro apply $RESULT (astro's own apply; the branch's config_check as the gate)"
      python3 - "$RESULT" "$R/hardware.yaml" "$DOCK" <<'PY'
import sys, yaml
result, hw, dock = sys.argv[1:4]
sys.path[:0] = [dock + '/tools']
from astro.engine import apply as A
from mhseals_hardware import configuration
res = yaml.safe_load(open(result))
backup, diffs = A.apply(hw, res['changes'], defaults=configuration.load_defaults(),
                        check=['python3', '-m', 'mhseals_hardware.config_check'], test=res['test'], result=result)
for label, old, new in diffs:
    print(f'  {label}: {old} -> {new}')
PY
      echo "== config_check (after)"; python3 -m mhseals_hardware.config_check "$R/hardware.yaml"
      stack_down
      stack_up "$R/hardware.yaml" after
      reset
      echo "== hydroid verify (with the correction)"
      nice -n 10 $H verify "$CARD" --vehicle "$R/veh" 2>&1 | tee "$R/verify_after.log" | tail -12 || true
      stack_down
      echo "== hydroid export crane"
      $H export crane "$CARD" --out "$R" | tee "$R/export_crane.log"
      IDENT=$(grep -m1 '\.json$' "$R/export_crane.log")
      cp "$IDENT" "$R/ident.t1.json"          # crane.vehicle/1: T1 reads the CG offset (rG) itself
      ;;
    seq)   # $3: output name; the stack with the original config, then the open-loop sequence
      stack_up "$R/hardware.orig.yaml" "seq-$3"
      python3 -m hydroid_research.integration.crane_boat seq "$R/seq-$3.json"
      ;;
    py) shift 2; python3 "$@" ;;
    *) echo "unknown inner step $step"; exit 2 ;;
  esac
  exit 0
fi

# ------------------------------------------------------------------------------------------- on the host
mkdir -p "$R/veh" "$R/locks" "$R/data"
echo "run dir $R"
free -m | head -2
avail=$(free -m | awk '/^Mem:/{print $7}')
[ "$avail" -gt 3000 ] || { echo "only ${avail} MB available: not starting"; exit 1; }
docker ps -a --format '{{.Names}}' | grep -qx "$CT" && { echo "container $CT exists (an earlier run?): remove it first"; exit 1; }
D=$(crane sim env --instance "$INST" | sed -n 's/^export ROS_DOMAIN_ID=//p')
[ -n "$D" ] || { echo "no ROS domain for crane instance $INST"; exit 1; }
echo "crane instance $INST, ROS_DOMAIN_ID $D"
IMG=$(docker inspect astro_dev --format '{{.Image}}')

started_crane=0
cleanup() {
  docker rm -f "$CT" > /dev/null 2>&1 || true
  [ "$started_crane" = 1 ] && crane sim down --instance "$INST" || true
}
trap cleanup EXIT
crane_up() {   # $1 card
  free -m | head -2
  crane sim up --tier T1 --stack bridge --instance "$INST" --card "$1" --odom truth --current 0 > "$R/crane-up-$(basename "$1" .json).log" 2>&1 \
    || { tail -20 "$R/crane-up-$(basename "$1" .json).log"; exit 1; }
  started_crane=1
  docker update --memory 512m --memory-swap 512m "crane_sim_ros_$INST" > /dev/null
  grep -h 'CRANE_T1_PLANT' "$HOME/.cache/sim_up/$INST/t1.log" | tail -1
}
crane_down() { crane sim down --instance "$INST"; started_crane=0; }

# 1. truth: blastoise-twin (a crane.vehicle/1 card: needs crane with the one vehicle card) + faults
cd "$W/research"
nice -n 15 python3 -m hydroid_research.integration.crane_boat truth "$CRANE/Tools/Characterization/profiles/blastoise-twin.json" "$R" > /dev/null
cp "$CRANE/Assets/Robot Descriptions/blastoise/blastoise.urdf" "$R/veh/blastoise.urdf"
cp "$HERE/crane_blastoise.hydroid.yaml" "$R/veh/hydroid.yaml"
# the temporary hardware.yaml: the 4-thruster X layout in crane's channel order (FL, FR, RR, RL)
cat > "$R/hardware.yaml" <<'EOF'
group: thrusters
pwm_topic: /thrusters/pwm
channel_map: [1, 2, 3, 4]
reversed: [false, false, false, false]
thruster_matrix: [-1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0]
decoupling: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
command_mux: {auto_trim: [0.0, 0.0, 0.0]}
hardware_epoch: 0
EOF

crane_up "$R/truth.t1.json"
docker run -d --name "$CT" --memory 1g --memory-swap 1g --init --network host --ipc host --user "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID="$D" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e R="$R" -e PLAN="$PLAN" \
  -v "$DOCK:/home/roboboat/roboboat_ws" -v "$DOCK:$DOCK" -v /home/lunarz/worktrees:/home/lunarz/worktrees \
  -v "$R:$R" --entrypoint sleep "$IMG" infinity > /dev/null
inner() { docker exec -e R="$R" -e PLAN="$PLAN" "$CT" bash "$ME" inner "$@"; }

inner phase1
free -m | head -2
inner seq truth
crane_down
crane_up "$R/ident.t1.json"
inner seq ident
crane_down
inner py -m hydroid_research.integration.crane_boat compare "$R/seq-truth.json" "$R/seq-ident.json" --out "$R/roundtrip.json"
inner py -m hydroid_research.integration.crane_boat report "$R" | tee "$R/report.md"
echo "done: $R"
