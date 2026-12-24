#!/bin/bash
# Closed-loop evaluation entrypoint for Bench2Drive/Leaderboard.
#
# This script is meant to be called by run_experiment.py (scheme B).
# It is parameterized (unlike run_evaluation_debug.sh) and does NOT override CARLA_ROOT.
#
# Usage:
#   bash leaderboard/scripts/run_closed_loop_eval.sh \
#     PORT TM_PORT IS_BENCH2DRIVE ROUTES_XML TEAM_AGENT TEAM_CONFIG CHECKPOINT_JSON SAVE_PATH PLANNER_TYPE GPU_RANK
#
# Requirements:
#   - Run inside your b2d_zoo conda env (so python deps are available)
#   - Export CARLA_ROOT=/path/to/CARLA
#
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash leaderboard/scripts/run_closed_loop_eval.sh \
    PORT TM_PORT IS_BENCH2DRIVE ROUTES_XML TEAM_AGENT TEAM_CONFIG CHECKPOINT_JSON SAVE_PATH PLANNER_TYPE GPU_RANK

Example:
  export CARLA_ROOT=/data/carla-0.9.15
  bash leaderboard/scripts/run_closed_loop_eval.sh 30000 50000 True \
    leaderboard/data/drivetransformer_bench2drive_dev10.xml \
    Bench2DriveZoo/team_code/vad_b2d_agent.py \
    Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py+<ckpt.pth> \
    /tmp/closed_loop_eval.json /tmp/closed_loop_eval only_traj 0
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if [ $# -ne 10 ]; then
  echo "ERROR: Expected 10 arguments, got $#." 1>&2
  usage
  exit 2
fi

PORT="$1"
TM_PORT="$2"
IS_BENCH2DRIVE="$3"
ROUTES="$4"
TEAM_AGENT="$5"
TEAM_CONFIG="$6"
CHECKPOINT_ENDPOINT="$7"
SAVE_PATH="$8"
PLANNER_TYPE="$9"
GPU_RANK="${10}"

if [ -z "${CARLA_ROOT:-}" ]; then
  echo "ERROR: CARLA_ROOT is not set. Please export CARLA_ROOT=/path/to/CARLA" 1>&2
  exit 1
fi

# If user accidentally set "home/..." (missing leading slash), normalize it.
if [[ "${CARLA_ROOT}" != /* ]]; then
  CARLA_ROOT="/${CARLA_ROOT}"
fi

# CARLA_ROOT must point to a full CARLA install that contains PythonAPI/carla/agents.
if [ ! -d "${CARLA_ROOT}/PythonAPI/carla" ]; then
  echo "ERROR: ${CARLA_ROOT}/PythonAPI/carla not found." 1>&2
  echo "  Your CARLA_ROOT is probably wrong (it must be the CARLA installation root)." 1>&2
  echo "  Expected to find: ${CARLA_ROOT}/CarlaUE4.sh and ${CARLA_ROOT}/PythonAPI/carla/agents/ ..." 1>&2
  exit 1
fi
if [ ! -d "${CARLA_ROOT}/PythonAPI/carla/agents" ]; then
  echo "ERROR: ${CARLA_ROOT}/PythonAPI/carla/agents not found (required for 'import agents.*')." 1>&2
  echo "  Fix: set CARLA_ROOT to a CARLA install that includes the PythonAPI source tree (not only the .egg)." 1>&2
  exit 1
fi

mkdir -p "$(dirname "${CHECKPOINT_ENDPOINT}")"
mkdir -p "${SAVE_PATH}"

# Repo root so `import Bench2DriveZoo` works (uniad_b2d_agent.py, vad_b2d_agent.py, ...).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export CARLA_SERVER="${CARLA_ROOT}/CarlaUE4.sh"
# Remove inherited CARLA PythonAPI / egg entries first.
# This avoids loading an ABI-incompatible egg such as py3.7 inside a Python 3.10 env.
PYTHONPATH="$(python3 - <<'PY'
import os
parts = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
filtered = []
for p in parts:
    lp = p.lower()
    if "/pythonapi" in lp or ("carla-" in lp and lp.endswith(".egg")):
        continue
    filtered.append(p)
print(":".join(filtered))
PY
)"
export PYTHONPATH
export PYTHONPATH=$PYTHONPATH:"${CARLA_ROOT}/PythonAPI"
export PYTHONPATH=$PYTHONPATH:"${CARLA_ROOT}/PythonAPI/carla"

# CARLA .egg ABI must match the Python that runs leaderboard_evaluator.py.
# Manual override: export CARLA_PY_EGG=/path/to/carla-0.9.15-py3.10-linux-x86_64.egg
if [ -n "${CARLA_PY_EGG:-}" ] && [ -f "$CARLA_PY_EGG" ]; then
  export PYTHONPATH=$PYTHONPATH:$CARLA_PY_EGG
else
  _PY="${PYTHON:-python}"
  _MM="$(command -v "$_PY" >/dev/null 2>&1 && "$_PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
  _MM="${_MM:-10}"
  _DIST="$CARLA_ROOT/PythonAPI/carla/dist"
  if [ "$_MM" = "3.8" ]; then
    _EGG_MM="3.7"
  else
    _EGG_MM="$_MM"
  fi
  _TRY="$_DIST/carla-0.9.15-py${_EGG_MM}-linux-x86_64.egg"
  if [ -f "$_TRY" ]; then
    export PYTHONPATH=$PYTHONPATH:$_TRY
  else
    _FIRST="$(ls "$_DIST"/carla-*-py3.*-linux-x86_64.egg 2>/dev/null | head -1)"
    if [ -n "$_FIRST" ] && [ -f "$_FIRST" ]; then
      export PYTHONPATH=$PYTHONPATH:$_FIRST
    else
      echo "WARNING: No CARLA egg in $_DIST for Python ${_MM}; set CARLA_PY_EGG. Expected: $_TRY" >&2
      export PYTHONPATH=$PYTHONPATH:$_TRY
    fi
  fi
fi
export PYTHONPATH=$PYTHONPATH:"${REPO_ROOT}"
export PYTHONPATH=$PYTHONPATH:"${REPO_ROOT}/Bench2DriveZoo"  # mmcv, adzoo (Bench2DriveZoo's own, not installed)
export PYTHONPATH=$PYTHONPATH:leaderboard
export PYTHONPATH=$PYTHONPATH:leaderboard/team_code
export PYTHONPATH=$PYTHONPATH:scenario_runner
export SCENARIO_RUNNER_ROOT=scenario_runner

export LEADERBOARD_ROOT=leaderboard
export CHALLENGE_TRACK_CODENAME=SENSORS

# Provide these to the agent (used for saving frames)
export ROUTES="${ROUTES}"
export SAVE_PATH="${SAVE_PATH}"
export IS_BENCH2DRIVE="${IS_BENCH2DRIVE}"
export PLANNER_TYPE="${PLANNER_TYPE}"

echo "PORT=${PORT}"
echo "TM_PORT=${TM_PORT}"
echo "ROUTES=${ROUTES}"
echo "TEAM_AGENT=${TEAM_AGENT}"
echo "TEAM_CONFIG=${TEAM_CONFIG}"
echo "CHECKPOINT=${CHECKPOINT_ENDPOINT}"
echo "SAVE_PATH=${SAVE_PATH}"
echo "PLANNER_TYPE=${PLANNER_TYPE}"
echo "GPU_RANK=${GPU_RANK}"

# Restart after a CARLA crash. A crashed CARLA either makes the evaluator exit or leaves it waiting
# forever; either way the evaluator prints one of the leaderboard's simulator time-out messages. Its
# output is checked every 30 s; on such a message the evaluator and its CARLA are killed and the
# evaluator is started again, which resumes from the checkpoint at the interrupted route (that route
# starts over). Some routes crash CARLA at the same game time on every run, so at every crash the
# route and the game time it had reached are recorded in route_time_limits.json next to the
# checkpoint; once two crashes of a route are at most 5 s of game time apart it gets a time limit 5 s before
# the earlier of the two, at which leaderboard_evaluator.py ends it (status 'Failed - Stopped at the time
# limit'). Crashes further apart, such as occasional hangs of the simulator, only restart the route.
# At most EVAL_MAX_RESTARTS (default 10) restarts.
# A route that starts over leaves the folder of its interrupted run (camera frames, ~50 MB) in SAVE_PATH.
# Before every restart and at the end, only the newest folder of each route is kept; the older ones belong
# to interrupted runs and are deleted (the score of a route is that of its last run).
# The evaluator can also hang without any message: when its main thread blocks in a C call, the
# watchdog's interrupt never takes effect. So the evaluator runs unbuffered (it prints a line every
# tick), and once its output has not grown for EVAL_STALL_S (default 900 s, longer than the
# leaderboard's longest time-out of 600 s) the Python stacks of all its threads (SIGUSR1, registered with
# faulthandler in leaderboard_evaluator.py), their C stacks (gdb), the CARLA process and the GPU are saved
# to stall_<time>.txt next to the checkpoint and the evaluator is restarted as after a crash.
TIMEOUT_MSGS='time-out of 600000ms while waiting for the simulator|The simulation took longer than 600.0s to update|Watchdog exception - Timeout of 601.0 seconds occured|No evaluator output for [0-9]+ s|crash, \[[0-9]+/[0-9]+\], please restart'
STALL_S="${EVAL_STALL_S:-900}"
export PYTHONUNBUFFERED=1
OUT=$(mktemp)
stall_dump() {  # $1: evaluator pid
  local carla
  carla=$(grep -oE 'Starting CARLA server pid=[0-9]+' "${OUT}" | tail -n 1 | cut -d= -f2 || true)
  {
    kill -USR1 "$1" 2>/dev/null || true; sleep 5
    date; echo "evaluator pid $1, CARLA pid ${carla:-unknown}; last output and Python stacks:"; tail -c 12000 "${OUT}"; echo
    ps -o pid,stat,etime,pcpu,rss,wchan:32,comm -p "$1" ${carla:+-p "${carla}"} || true
    echo "--- evaluator threads (gdb)"
    timeout 180 gdb -p "$1" -batch -ex 'thread apply all bt 25' 2>&1 | grep -E '^Thread|^#' || true
    echo "--- GPU"; nvidia-smi || true
  } > "$(dirname "${CHECKPOINT_ENDPOINT}")/stall_$(date +%Y%m%d_%H%M%S).txt" 2>&1
}
remove_interrupted_routes() {
  python - "${SAVE_PATH}" <<'PY'
import os, re, shutil, sys
root, runs = sys.argv[1], {}
for d in os.listdir(root) if os.path.isdir(root) else []:
    m = re.match(r'(RouteScenario_\d+_rep\d+)_', d)
    if m and os.path.isdir(os.path.join(root, d)):
        runs.setdefault(m[1], []).append(d)
for route, ds in runs.items():
    for d in sorted(ds, key=lambda d: os.path.getmtime(os.path.join(root, d)))[:-1]:
        shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        print(f"[cleanup] removed {d}, an interrupted run of {route}")
PY
}
# EVALUATOR: a drop-in replacement of leaderboard_evaluator.py, e.g. trel/closed_loop/shadow_route.py (logs the
# signals of the early-termination rule under SAVE_PATH/shadow without changing the run)
for n in $(seq 0 "${EVAL_MAX_RESTARTS:-10}"); do
  : > "${OUT}"
  CUDA_VISIBLE_DEVICES="${GPU_RANK}" setsid python "${EVALUATOR:-${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py}" \
    --routes="${ROUTES}" \
    --repetitions=1 \
    --track="${CHALLENGE_TRACK_CODENAME}" \
    --checkpoint="${CHECKPOINT_ENDPOINT}" \
    --debug-checkpoint="${SAVE_PATH}/live_results.txt" \
    --agent="${TEAM_AGENT}" \
    --agent-config="${TEAM_CONFIG}" \
    --debug=0 \
    --record="${RECORD_PATH:-}" \
    --resume=True \
    --port="${PORT}" \
    --traffic-manager-port="${TM_PORT}" \
    --gpu-rank="${GPU_RANK}" > >(tee "${OUT}") 2>&1 &
  PID=$!
  LAST_SIZE=-1; LAST_CHANGE=$(date +%s)
  while kill -0 "${PID}" 2>/dev/null; do
    sleep 30
    if grep -qE "${TIMEOUT_MSGS}" "${OUT}"; then kill -9 -- -"${PID}" || true; break; fi
    SIZE=$(stat -c %s "${OUT}")
    if [ "${SIZE}" != "${LAST_SIZE}" ]; then LAST_SIZE=${SIZE}; LAST_CHANGE=$(date +%s)
    elif [ $(( $(date +%s) - LAST_CHANGE )) -ge "${STALL_S}" ]; then
      stall_dump "${PID}"
      echo "No evaluator output for ${STALL_S} s; stacks saved next to the checkpoint" >> "${OUT}"
      kill -9 -- -"${PID}" || true; break
    fi
  done
  wait "${PID}" && CODE=0 || CODE=$?
  grep -qE "${TIMEOUT_MSGS}" "${OUT}" || break
  # this run's CARLA server (in its own process group; the evaluator may have moved it to another port)
  CARLA_PID=$(grep -oE 'Starting CARLA server pid=[0-9]+' "${OUT}" | tail -n 1 | cut -d= -f2 || true)
  if [ -n "${CARLA_PID}" ]; then kill -9 -- -"${CARLA_PID}" || true; fi
  sleep 5
  python - "${OUT}" "$(dirname "${CHECKPOINT_ENDPOINT}")/route_time_limits.json" <<'PY2'
import json, os, re, sys
out, path = sys.argv[1:]
text = open(out, errors='ignore').read()
runs = list(re.finditer(r'Preparing (\S+) \(repetition (\d+)\)', text))
times = re.findall(r'Game time = ([0-9.]+)', text[runs[-1].end():]) if runs else []
if not times:
    sys.exit()                                   # the crash came between two routes
route, t = f'{runs[-1][1]}_rep{runs[-1][2]}', float(times[-1])
d = json.load(open(path)) if os.path.exists(path) else {'crashes': {}, 'limits': {}}
crashes = d['crashes'].setdefault(route, [])
crashes.append(t)
d['limits'].pop(route, None)
c = sorted(crashes)
same = [a for a, b in zip(c, c[1:]) if b - a <= 5.0]
if same:
    d['limits'][route] = round(max(same[0] - 5.0, 0.0), 2)
json.dump(d, open(path, 'w'), indent=1)
print(f"[restart] {route} crashed at game time {t} s (crashes: {crashes})"
      + (f", time limit {d['limits'][route]} s" if route in d['limits'] else ''))
PY2
  remove_interrupted_routes
  echo "[restart] CARLA timed out; restart $((n + 1)), resuming from the checkpoint"
done
remove_interrupted_routes
rm -f "${OUT}"
exit "${CODE}"
