#!/usr/bin/env bash
set -Ee -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
WINDOWS_FSDS_EXE="${KHONSHU_FSDS_WINDOWS_EXE:-D:\\FSDS\\FSDS.exe}"
WSL_FSDS_EXE="${KHONSHU_FSDS_WSL_EXE:-/mnt/d/FSDS/FSDS.exe}"
FSDS_SETTINGS="${KHONSHU_FSDS_SETTINGS:-/mnt/d/FSDS/settings.json}"
FSDS_HOST="${KHONSHU_FSDS_HOST:-localhost}"
ROS_ENV_SCRIPT="${KHONSHU_ROS_ENV_SCRIPT:-${HOME}/fsds_ws/scripts/ros_env.sh}"
PYTHON_ENV="${KHONSHU_PYTHON_ENV:-${HOME}/.venvs/khonshu}"
RMW_IMPLEMENTATION="${KHONSHU_RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
CYCLONEDDS_CONFIG="${KHONSHU_CYCLONEDDS_CONFIG:-${SCRIPT_DIR}/cyclonedds_loopback.xml}"
FSDS_TRACK="${KHONSHU_FSDS_TRACK:-A}"
FSDS_MAP="${KHONSHU_FSDS_MAP:-/Game/TrainingMap?listen}"
FSDS_RES_X="${KHONSHU_FSDS_RES_X:-1280}"
FSDS_RES_Y="${KHONSHU_FSDS_RES_Y:-720}"
TARGET_SPEED_MPS="${KHONSHU_FSDS_TARGET_SPEED_MPS:-5.0}"
LAP_COUNT_TARGET="${KHONSHU_FSDS_LAP_COUNT:-1}"
if ! [[ "${LAP_COUNT_TARGET}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Lap count must be a positive integer: ${LAP_COUNT_TARGET}" >&2
  exit 2
fi
STAGE_C_ENABLED=false
STOP_AFTER_FINISH_GATE=false
if (( LAP_COUNT_TARGET >= 2 )); then
  STAGE_C_ENABLED=true
  STOP_AFTER_FINISH_GATE=true
fi
STAGE_B_MAXIMUM_SPEED_MPS="${KHONSHU_FSDS_STAGE_B_MAXIMUM_SPEED_MPS:-10.0}"
STAGE_B_SAFETY_FACTOR="${KHONSHU_FSDS_STAGE_B_SAFETY_FACTOR:-0.35}"
STAGE_B_BUDGET_MS="${KHONSHU_FSDS_STAGE_B_BUDGET_MS:-500.0}"
ROS_DOMAIN_ID="${KHONSHU_FSDS_ROS_DOMAIN_ID:-42}"
KEEP_SIMULATOR="${KHONSHU_FSDS_KEEP_SIMULATOR:-1}"
RESTART_SIMULATOR="${KHONSHU_FSDS_RESTART_SIMULATOR:-1}"
LAP_TIMEOUT_S="${KHONSHU_FSDS_LAP_TIMEOUT_S:-900}"
if ! [[ "${LAP_TIMEOUT_S}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Per-lap timeout must be a positive whole number of seconds: ${LAP_TIMEOUT_S}" >&2
  exit 2
fi
LAP_TIMEOUT_PARAMETER="${LAP_TIMEOUT_S}"
if [[ "${LAP_TIMEOUT_PARAMETER}" != *.* ]]; then
  LAP_TIMEOUT_PARAMETER="${LAP_TIMEOUT_PARAMETER}.0"
fi
BRIDGE_READY_TIMEOUT_S="${KHONSHU_FSDS_BRIDGE_READY_TIMEOUT_S:-360}"
ODOM_READY_TIMEOUT_S="${KHONSHU_FSDS_ODOM_READY_TIMEOUT_S:-30}"
FSDS_STARTUP_SETTLE_S="${KHONSHU_FSDS_STARTUP_SETTLE_S:-15}"
RUN_OUTPUT_ROOT="${KHONSHU_FSDS_OUTPUT_DIR:-${REPO_ROOT}/fsds_run_outputs}"
RUN_ID="${KHONSHU_FSDS_RUN_ID:-track_${FSDS_TRACK}_${LAP_COUNT_TARGET}laps_stage_a_then_c_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_OUTPUT_DIR="${RUN_OUTPUT_ROOT}/${RUN_ID}"
BRIDGE_PID=""
FOLLOWER_PID=""
LAP_COMPLETED=0
FSDS_STARTED=0

mkdir -p "${RUN_OUTPUT_DIR}"

for required_path in "${WSL_FSDS_EXE}" "${FSDS_SETTINGS}" "${ROS_ENV_SCRIPT}" "${PYTHON_ENV}/bin/activate"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required FSDS setup path does not exist: ${required_path}" >&2
    exit 1
  fi
done

rpc_ready() {
  timeout 1 bash -c "</dev/tcp/${FSDS_HOST}/41451" >/dev/null 2>&1
}

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM

  if [[ -n "${FOLLOWER_PID}" ]] && kill -0 "${FOLLOWER_PID}" 2>/dev/null; then
    kill -INT "${FOLLOWER_PID}" 2>/dev/null || true
    for _ in {1..40}; do
      kill -0 "${FOLLOWER_PID}" 2>/dev/null || break
      sleep 0.1
    done
    kill -TERM "${FOLLOWER_PID}" 2>/dev/null || true
    wait "${FOLLOWER_PID}" 2>/dev/null || true
  fi

  for pid in "${BRIDGE_PID}"; do
    if [[ -n "${pid}" ]]; then
      kill -INT -- "-${pid}" 2>/dev/null || kill -INT "${pid}" 2>/dev/null || true
    fi
  done
  sleep 1
  for pid in "${BRIDGE_PID}"; do
    if [[ -n "${pid}" ]]; then
      kill -TERM -- "-${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
    fi
  done
  if [[ "${KEEP_SIMULATOR}" == "1" ]]; then
    echo "The Windows FSDS window remains open; ROS run processes have been stopped."
  fi

  echo "Run data: ${RUN_OUTPUT_DIR}"
  exit "${exit_code}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "${RESTART_SIMULATOR}" == "1" ]]; then
  echo "Restarting FSDS to restore the track and cone state..."
  powershell.exe -NoProfile -NonInteractive -Command \
    'Get-Process -Name Blocks -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null; $_.WaitForExit(10000) | Out-Null }; Get-Process -Name FSDS -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null; $_.WaitForExit(5000) | Out-Null }; Get-Process -Name Blocks,FSDS -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }; exit 0' || true
  for _ in {1..20}; do
    if ! rpc_ready; then
      break
    fi
    sleep 1
  done
  if rpc_ready; then
    echo "The existing FSDS process did not stop; the track state was not reset." >&2
    exit 1
  fi
  sleep 2
fi

export ROS_DOMAIN_ID
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS="${KHONSHU_NUMBA_THREADS:-4}"
export NUMBA_THREADING_LAYER="${KHONSHU_NUMBA_THREADING_LAYER:-workqueue}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
source "${ROS_ENV_SCRIPT}"
source "${PYTHON_ENV}/bin/activate"
export ROS_DOMAIN_ID RMW_IMPLEMENTATION
echo "Numba planner workers: ${NUMBA_NUM_THREADS} (${NUMBA_THREADING_LAYER})"
if [[ "${RMW_IMPLEMENTATION}" == "rmw_cyclonedds_cpp" ]]; then
  if [[ ! -f "${CYCLONEDDS_CONFIG}" ]]; then
    echo "Cyclone DDS configuration does not exist: ${CYCLONEDDS_CONFIG}" >&2
    exit 1
  fi
  export CYCLONEDDS_URI="${CYCLONEDDS_CONFIG}"
fi

if ! rpc_ready; then
  echo "Starting visible Windows FSDS..."
  powershell.exe -NoProfile -NonInteractive -Command \
    "Start-Process -FilePath '${WINDOWS_FSDS_EXE}' -WorkingDirectory 'D:\\FSDS' -ArgumentList '${FSDS_MAP} -settings D:\\FSDS\\settings.json -windowed -ResX=${FSDS_RES_X} -ResY=${FSDS_RES_Y}'" \
    >"${RUN_OUTPUT_DIR}/fsds_launch.log" 2>&1
  FSDS_STARTED=1
  for _ in {1..120}; do
    if rpc_ready; then
      break
    fi
    sleep 1
  done
fi
if ! rpc_ready; then
  echo "FSDS RPC did not become ready on localhost:41451." >&2
  exit 1
fi
if [[ "${FSDS_STARTED}" == "1" && "${FSDS_STARTUP_SETTLE_S}" =~ ^[0-9]+$ ]] \
  && (( FSDS_STARTUP_SETTLE_S > 0 )); then
  echo "Waiting ${FSDS_STARTUP_SETTLE_S} seconds for the FSDS world to finish loading..."
  sleep "${FSDS_STARTUP_SETTLE_S}"
fi

BRIDGE_READY=0
topics="$(timeout 5s ros2 topic list --no-daemon 2>/dev/null || true)"
if printf '%s\n' "${topics}" | rg -qx '/fsds/testing_only/odom' \
  && printf '%s\n' "${topics}" | rg -qx '/fsds/testing_only/track'; then
  BRIDGE_READY=1
  echo "Reusing the connected FSDS ROS bridge in domain ${ROS_DOMAIN_ID}."
else
  echo "Starting FSDS ROS 2 bridge in domain ${ROS_DOMAIN_ID}..."
  setsid ros2 launch fsds_ros2_bridge fsds_ros2_bridge.launch.py \
    host:="${FSDS_HOST}" competition_mode:=false \
    track_name:="${FSDS_TRACK}" mission_name:=trackdrive \
    UDP_control:=false >"${RUN_OUTPUT_DIR}/bridge.log" 2>&1 &
  BRIDGE_PID=$!

  ready_deadline=$((SECONDS + BRIDGE_READY_TIMEOUT_S))
  while (( SECONDS < ready_deadline )); do
    topics="$(timeout 5s ros2 topic list --no-daemon 2>/dev/null || true)"
    if printf '%s\n' "${topics}" | rg -qx '/fsds/testing_only/odom' \
      && printf '%s\n' "${topics}" | rg -qx '/fsds/testing_only/track'; then
      BRIDGE_READY=1
      break
    fi
    if ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
      echo "FSDS ROS bridge exited during startup. See ${RUN_OUTPUT_DIR}/bridge.log" >&2
      exit 1
    fi
    sleep 1
  done
fi
if [[ "${BRIDGE_READY}" != "1" ]]; then
  echo "FSDS ground-truth topics did not become available within ${BRIDGE_READY_TIMEOUT_S} seconds." >&2
  exit 1
fi

echo "Resetting the FSDS car to its start location..."
if ! timeout 30s ros2 service call /fsds/reset fs_msgs/srv/Reset \
  "{wait_on_last_task: true}" >"${RUN_OUTPUT_DIR}/fsds_reset.log" 2>&1; then
  echo "FSDS reset service failed. See ${RUN_OUTPUT_DIR}/fsds_reset.log" >&2
  exit 1
fi

echo "Waiting for fresh FSDS odometry before starting the follower..."
ODOM_READY=0
odom_deadline=$((SECONDS + ODOM_READY_TIMEOUT_S))
while (( SECONDS < odom_deadline )); do
  if [[ -n "${BRIDGE_PID}" ]] && ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
    echo "FSDS ROS bridge exited before odometry became ready. See ${RUN_OUTPUT_DIR}/bridge.log" >&2
    exit 1
  fi
  if timeout 5s ros2 topic echo --once --no-daemon \
    /fsds/testing_only/odom nav_msgs/msg/Odometry \
    >"${RUN_OUTPUT_DIR}/odom_preflight.log" 2>&1; then
    ODOM_READY=1
    break
  fi
  sleep 1
done
if [[ "${ODOM_READY}" != "1" ]]; then
  echo "FSDS published no odometry within ${ODOM_READY_TIMEOUT_S} seconds; follower was not started." >&2
  exit 1
fi

echo "Starting Stage A follower at ${TARGET_SPEED_MPS} m/s on FSDS track ${FSDS_TRACK}..."
echo "Lap target: ${LAP_COUNT_TARGET}; Stage C after clean lap 1: ${STAGE_C_ENABLED}"
echo "Stage B profile speed ceiling: ${STAGE_B_MAXIMUM_SPEED_MPS} m/s; safety factor: ${STAGE_B_SAFETY_FACTOR}"
setsid python3 "${SCRIPT_DIR}/stage_a_follower.py" --ros-args \
  -p "target_speed_mps:=${TARGET_SPEED_MPS}" \
  -p "lap_timeout_s:=${LAP_TIMEOUT_PARAMETER}" \
  -p "lap_count_target:=${LAP_COUNT_TARGET}" \
  -p "enable_stage_c_after_clean_lap:=${STAGE_C_ENABLED}" \
  -p "stage_b_maximum_speed_mps:=${STAGE_B_MAXIMUM_SPEED_MPS}" \
  -p "stage_b_safety_factor:=${STAGE_B_SAFETY_FACTOR}" \
  -p "stage_b_maximum_cycle_time_ms:=${STAGE_B_BUDGET_MS}" \
  -p "stage_c_mppi_samples:=${KHONSHU_FSDS_MPPI_SAMPLES:-256}" \
  -p "stage_c_mppi_horizon_s:=${KHONSHU_FSDS_MPPI_HORIZON_S:-1.5}" \
  -p "stage_c_mppi_deadline_ms:=${KHONSHU_FSDS_MPPI_DEADLINE_MS:-150.0}" \
  -p "stage_c_setup_after_distance_m:=${KHONSHU_FSDS_STAGE_C_SETUP_AFTER_M:-0.0}" \
  -p "stage_c_stage_b_maximum_cycle_time_ms:=${KHONSHU_FSDS_STAGE_C_STAGE_B_BUDGET_MS:-250.0}" \
  -p "stage_c_reference_start_speed_mps:=${KHONSHU_FSDS_STAGE_C_REFERENCE_START_SPEED_MPS:-4.0}" \
  -p "stage_c_global_line_deadline_ms:=${KHONSHU_FSDS_STAGE_C_GLOBAL_LINE_DEADLINE_MS:-60000.0}" \
  -p "stage_c_clearance_margin_m:=${KHONSHU_FSDS_STAGE_C_CLEARANCE_MARGIN_M:-0.40}" \
  -p "speed_preview_time_s:=${KHONSHU_FSDS_SPEED_PREVIEW_TIME_S:-0.75}" \
  -p "stop_after_finish_gate:=${STOP_AFTER_FINISH_GATE}" \
  -p "run_output_dir:=${RUN_OUTPUT_DIR}" \
  >"${RUN_OUTPUT_DIR}/planner.log" 2>&1 &
FOLLOWER_PID=$!

elapsed=0
RUN_TIMEOUT_S=$((LAP_TIMEOUT_S * LAP_COUNT_TARGET + 120))
while (( elapsed <= RUN_TIMEOUT_S )); do
  if [[ -f "${RUN_OUTPUT_DIR}/metrics.csv" ]]; then
    outcome="$(tail -n 1 "${RUN_OUTPUT_DIR}/metrics.csv" | cut -d, -f1)"
    if [[ "${outcome}" == "lap_completed" ]]; then
      completed_laps="$(tail -n 1 "${RUN_OUTPUT_DIR}/metrics.csv" | cut -d, -f4)"
      all_clean="$(tail -n 1 "${RUN_OUTPUT_DIR}/metrics.csv" | cut -d, -f5)"
      if [[ "${completed_laps}" != "${LAP_COUNT_TARGET}" ]]; then
        echo "Run ended after ${completed_laps} laps; expected ${LAP_COUNT_TARGET}." >&2
        exit 1
      fi
      if [[ "${all_clean}" != "True" ]]; then
        echo "Run completed its laps but did not pass all clean-lap checks." >&2
        exit 1
      fi
      LAP_COMPLETED=1
      if (( LAP_COUNT_TARGET >= 2 )); then
        echo "The ${LAP_COUNT_TARGET}-lap Stage A -> B -> C FSDS run completed cleanly."
      else
        echo "The one-lap Stage A FSDS baseline completed cleanly."
      fi
      exit 0
    fi
    if [[ "${outcome}" == "stopped" ]]; then
      echo "FSDS run stopped before completion. See ${RUN_OUTPUT_DIR}/planner.log" >&2
      exit 1
    fi
  fi
  if ! kill -0 "${FOLLOWER_PID}" 2>/dev/null; then
    echo "Stage A follower exited before lap completion. See ${RUN_OUTPUT_DIR}/planner.log" >&2
    exit 1
  fi
  if [[ -n "${BRIDGE_PID}" ]] && ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
    echo "FSDS ROS bridge exited during the run. See ${RUN_OUTPUT_DIR}/bridge.log" >&2
    exit 1
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done

echo "FSDS run did not complete ${LAP_COUNT_TARGET} laps within ${RUN_TIMEOUT_S} seconds. Stopping the follower safely." >&2
exit 1
