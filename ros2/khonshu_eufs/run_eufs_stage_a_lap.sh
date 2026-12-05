#!/usr/bin/env bash
set -Ee -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SIM_PID=""
PREVIEW_PID=""
FOLLOWER_PID=""
RVIZ_PID=""
SHOW_RVIZ="${KHONSHU_SHOW_RVIZ:-1}"
KEEP_SIMULATOR="${KHONSHU_EUFS_KEEP_SIMULATOR:-0}"
REUSE_SIMULATOR="${KHONSHU_EUFS_REUSE_SIMULATOR:-0}"
RESET_WORLD="${KHONSHU_EUFS_RESET_WORLD:-0}"
PUBLISH_CONSTRUCTION=false
if [[ "${KHONSHU_PUBLISH_CONSTRUCTION_MARKERS:-false}" == "1" || \
      "${KHONSHU_PUBLISH_CONSTRUCTION_MARKERS:-false}" == "true" || \
      "${KHONSHU_PUBLISH_CONSTRUCTION_MARKERS:-false}" == "TRUE" ]]; then
  PUBLISH_CONSTRUCTION=true
fi
as_ros_double() {
  local value="$1"
  if [[ "${value}" =~ ^-?[0-9]+$ ]]; then
    printf '%s.0' "${value}"
  else
    printf '%s' "${value}"
  fi
}
ROS_ENV_SCRIPT="${KHONSHU_ROS_ENV_SCRIPT:-${HOME}/fsds_ws/scripts/ros_env.sh}"
EUFS_WORKSPACE="${KHONSHU_EUFS_WS:-${HOME}/eufs_ws}"
KHONSHU_PYTHON_ENV="${KHONSHU_PYTHON_ENV:-${HOME}/.venvs/khonshu}"
EUFS_LAUNCH_FILE="${EUFS_WORKSPACE}/src/eufs_sim/eufs_launcher/launch/simulation.launch.py"
EUFS_TRACK="${KHONSHU_EUFS_TRACK:-small_track}"
STAGE_A_BUDGET_MS="$(as_ros_double "${KHONSHU_STAGE_A_BUDGET_MS:-30000.0}")"
STAGE_B_BUDGET_MS="$(as_ros_double "${KHONSHU_STAGE_B_BUDGET_MS:-10000.0}")"
STAGE_B_MAXIMUM_SPEED_MPS="$(as_ros_double "${KHONSHU_STAGE_B_MAXIMUM_SPEED_MPS:-1.5}")"
STAGE_C_MAXIMUM_SPEED_MPS="$(as_ros_double "${KHONSHU_STAGE_C_MAXIMUM_SPEED_MPS:-10.0}")"
STAGE_C_REFERENCE_START_SPEED_MPS="$(as_ros_double "${KHONSHU_STAGE_C_REFERENCE_START_SPEED_MPS:-${STAGE_C_MAXIMUM_SPEED_MPS}}")"
STAGE_B_SAFETY_FACTOR="$(as_ros_double "${KHONSHU_STAGE_B_SAFETY_FACTOR:-0.25}")"
STAGE_C_STAGE_B_BUDGET_MS="$(as_ros_double "${KHONSHU_STAGE_C_STAGE_B_BUDGET_MS:-10000.0}")"
STAGE_C_MPPI_HORIZON_S="$(as_ros_double "${KHONSHU_STAGE_C_MPPI_HORIZON_S:-3.0}")"
STAGE_C_MPPI_DEADLINE_MS="$(as_ros_double "${KHONSHU_STAGE_C_MPPI_DEADLINE_MS:-10000.0}")"
STAGE_C_MINIMUM_LOCAL_PREVIEW_M="$(as_ros_double "${KHONSHU_STAGE_C_MINIMUM_LOCAL_PREVIEW_M:-3.0}")"
STAGE_C_CLEARANCE_MARGIN_M="$(as_ros_double "${KHONSHU_STAGE_C_CLEARANCE_MARGIN_M:-0.65}")"
EUFS_LOOKAHEAD_M="$(as_ros_double "${KHONSHU_EUFS_LOOKAHEAD_M:-1.0}")"
EUFS_LOOKAHEAD_TIME_S="$(as_ros_double "${KHONSHU_EUFS_LOOKAHEAD_TIME_S:-0.8}")"
EUFS_SPEED_PREVIEW_TIME_S="$(as_ros_double "${KHONSHU_EUFS_SPEED_PREVIEW_TIME_S:-0.3}")"
STAGE_A_MAP_RANGE_M="$(as_ros_double "${KHONSHU_STAGE_A_MAP_RANGE_M:-25.0}")"
STAGE_A_START_DISTANCE_M="$(as_ros_double "${KHONSHU_STAGE_A_START_DISTANCE_M:-8.0}")"
FOLLOWER_PATH_TIMEOUT_S="$(as_ros_double "${KHONSHU_EUFS_PATH_TIMEOUT_S:-60.0}")"
PLANNER_BACKEND="${KHONSHU_EUFS_PLANNER_BACKEND:-stage_a_then_c}"
DEFAULT_LAP_COUNT=1
ENABLE_STAGE_C_AFTER_CLEAN_LAP=false
if [[ "${PLANNER_BACKEND}" == "stage_a_then_c" ]]; then
  DEFAULT_LAP_COUNT=5
  ENABLE_STAGE_C_AFTER_CLEAN_LAP=true
fi
LAP_COUNT_TARGET="${KHONSHU_EUFS_LAP_COUNT:-${DEFAULT_LAP_COUNT}}"
case "${PLANNER_BACKEND}" in
  stage_a|stage_a_then_c|stage_c|fasttube) ;;
  *) echo "Unsupported planner backend: ${PLANNER_BACKEND}" >&2; exit 2 ;;
esac
if ! [[ "${LAP_COUNT_TARGET}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Lap count must be a positive integer: ${LAP_COUNT_TARGET}" >&2
  exit 2
fi
if [[ "${PLANNER_BACKEND}" == "stage_a_then_c" ]] && (( LAP_COUNT_TARGET < 2 )); then
  echo "stage_a_then_c requires at least two laps." >&2
  exit 2
fi
if [[ "${PLANNER_BACKEND}" != "stage_a_then_c" ]] && (( LAP_COUNT_TARGET > 1 )); then
  echo "Multiple laps require the stage_a_then_c clean-lap gate." >&2
  exit 2
fi
if (( LAP_COUNT_TARGET >= 2 )); then
  DEFAULT_LAP_TIMEOUT_S=900.0
else
  DEFAULT_LAP_TIMEOUT_S=160.0
fi
LAP_TIMEOUT_S="$(as_ros_double "${KHONSHU_EUFS_LAP_TIMEOUT_S:-${DEFAULT_LAP_TIMEOUT_S}}")"
LAP_START_RADIUS_M="$(as_ros_double "${KHONSHU_EUFS_LAP_START_RADIUS_M:-1.5}")"
RUN_OUTPUT_ROOT="${KHONSHU_EUFS_OUTPUT_DIR:-${REPO_ROOT}/eufs_run_outputs}"
RUN_ID="${KHONSHU_EUFS_RUN_ID:-${EUFS_TRACK}_${STAGE_B_MAXIMUM_SPEED_MPS}mps_${STAGE_B_SAFETY_FACTOR}sf_${PLANNER_BACKEND}_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_OUTPUT_DIR="${RUN_OUTPUT_ROOT}/${RUN_ID}"
mkdir -p "${RUN_OUTPUT_DIR}"
for required_path in \
  "${ROS_ENV_SCRIPT}" \
  "${KHONSHU_PYTHON_ENV}/bin/activate" \
  "${EUFS_LAUNCH_FILE}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required EUFS setup path does not exist: ${required_path}" >&2
    exit 1
  fi
done

cleanup() {
  local exit_code=$?
  local -a cleanup_pids=("${FOLLOWER_PID}" "${PREVIEW_PID}")
  if [[ "${KEEP_SIMULATOR}" != "1" ]]; then
    cleanup_pids+=("${RVIZ_PID}" "${SIM_PID}")
  fi
  trap - EXIT INT TERM
  for pid in "${cleanup_pids[@]}"; do
    if [[ -n "${pid}" ]]; then
      kill -INT -- "-${pid}" 2>/dev/null || kill -INT "${pid}" 2>/dev/null || true
    fi
  done
  sleep 1
  for pid in "${cleanup_pids[@]}"; do
    if [[ -n "${pid}" ]]; then
      kill -TERM -- "-${pid}" 2>/dev/null || true
    fi
  done
  sleep 1
  for pid in "${cleanup_pids[@]}"; do
    if [[ -n "${pid}" ]]; then
      kill -KILL -- "-${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
    fi
  done
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

source "${ROS_ENV_SCRIPT}"
source "${KHONSHU_PYTHON_ENV}/bin/activate"
export EUFS_MASTER="${EUFS_WORKSPACE}"
export GAZEBO_MASTER_URI="${KHONSHU_EUFS_GAZEBO_MASTER_URI:-http://127.0.0.1:11345}"
export GAZEBO_IP="${KHONSHU_EUFS_GAZEBO_IP:-127.0.0.1}"
export GZ_IP="${KHONSHU_EUFS_GZ_IP:-127.0.0.1}"
export IGN_IP="${KHONSHU_EUFS_IGN_IP:-${GZ_IP}}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export NUMBA_NUM_THREADS="${KHONSHU_NUMBA_THREADS:-4}"
export NUMBA_THREADING_LAYER="${KHONSHU_NUMBA_THREADING_LAYER:-workqueue}"

echo "Starting visible EUFS ${EUFS_TRACK} course in velocity command mode..."
echo "Planner backend: ${PLANNER_BACKEND}; lap target: ${LAP_COUNT_TARGET}"
echo "Numba rollout workers: ${NUMBA_NUM_THREADS}"
echo "Numba threading layer: ${NUMBA_THREADING_LAYER}"
if [[ "${PLANNER_BACKEND}" == "stage_a_then_c" ]]; then
  echo "Stage C will enable on lap 2 only after a clean Stage A lap 1."
fi
echo "Stage A planning allowance: ${STAGE_A_BUDGET_MS} ms"
echo "Stage B planning allowance: ${STAGE_B_BUDGET_MS} ms"
echo "Stage C MPPI planning allowance: ${STAGE_C_MPPI_DEADLINE_MS} ms"
echo "Stage B maximum speed: ${STAGE_B_MAXIMUM_SPEED_MPS} m/s"
echo "Stage C maximum speed: ${STAGE_C_MAXIMUM_SPEED_MPS} m/s"
echo "Stage C rolling seam speed: ${STAGE_C_REFERENCE_START_SPEED_MPS} m/s"
echo "Stage B safety factor: ${STAGE_B_SAFETY_FACTOR}"
if [[ "${REUSE_SIMULATOR}" == "1" ]]; then
  echo "Reusing the existing Gazebo session."
elif [[ "${KEEP_SIMULATOR}" == "1" ]]; then
  echo "Gazebo will stay open after this planner run."
fi
echo "EUFS run outputs: ${RUN_OUTPUT_DIR}"
if [[ "${REUSE_SIMULATOR}" == "1" ]]; then
  simulator_ready=false
  for _ in {1..30}; do
    if ros2 service list --no-daemon | grep -Fxq "/reset_world"; then
      simulator_ready=true
      break
    fi
    sleep 1
  done
  if [[ "${simulator_ready}" != "true" ]]; then
    echo "Could not find the running Gazebo ROS services."
    exit 1
  fi
  if [[ "${RESET_WORLD}" == "1" ]]; then
    echo "Resetting the Gazebo world, car, cones, and autonomous state..."
    if ! timeout --signal=INT --kill-after=2s 20s \
      ros2 service call /reset_world std_srvs/srv/Empty "{}"; then
      echo "Gazebo world reset did not complete within 20 seconds; refusing to start a lap." >&2
      exit 1
    fi
    for reset_service in /ros_can/reset /ros_can/reset_vehicle_pos /ros_can/reset_cone_pos; do
      if ! timeout --signal=INT --kill-after=2s 10s \
        ros2 service call "${reset_service}" std_srvs/srv/Trigger "{}"; then
        echo "Warning: ${reset_service} did not respond within 10 seconds; the follower will verify the reset pose and cone map before driving." >&2
      fi
    done
  fi
else
  if [[ "${KEEP_SIMULATOR}" == "1" ]]; then
    SIM_LOG="${RUN_OUTPUT_DIR}/gazebo.log"
    setsid ros2 launch "${EUFS_LAUNCH_FILE}" \
      track:="${EUFS_TRACK}" gazebo_gui:=true rviz:=false publish_gt_tf:=true \
      pub_ground_truth:=true commandMode:=velocity launch_group:=no_perception \
      show_rqt_gui:=false >"${SIM_LOG}" 2>&1 &
  else
    setsid ros2 launch "${EUFS_LAUNCH_FILE}" \
      track:="${EUFS_TRACK}" gazebo_gui:=true rviz:=false publish_gt_tf:=true \
      pub_ground_truth:=true commandMode:=velocity launch_group:=no_perception \
      show_rqt_gui:=false &
  fi
  SIM_PID=$!
  sleep 1
  if ! kill -0 "${SIM_PID}" 2>/dev/null; then
    set +e
    wait "${SIM_PID}"
    launch_status=$?
    set -e
    echo "EUFS launch exited during startup (status ${launch_status})."
    exit 1
  fi
fi

echo "Starting the selected Khonshu planner backend..."
setsid bash "${SCRIPT_DIR}/run_preview.sh" --ros-args \
  -p use_sim_time:=true \
  -p cones_topic:=/ground_truth/track \
  -p stage_c_map_topic:=/ground_truth/track \
  -p state_topic:=/ground_truth/odom \
  -p state_type:=nav_msgs/Odometry \
  -p map_frame:=map \
  -p base_frame:=base_footprint \
  -p planner_backend:="${PLANNER_BACKEND}" \
  -p stage_a_map_range_m:="${STAGE_A_MAP_RANGE_M}" \
  -p stage_a_maximum_start_distance_m:="${STAGE_A_START_DISTANCE_M}" \
  -p trajectory_topic:=/khonshu/trajectory \
  -p stage_b_maximum_speed_mps:="${STAGE_B_MAXIMUM_SPEED_MPS}" \
  -p stage_c_maximum_speed_mps:="${STAGE_C_MAXIMUM_SPEED_MPS}" \
  -p stage_c_reference_start_speed_mps:="${STAGE_C_REFERENCE_START_SPEED_MPS}" \
  -p stage_b_safety_factor:="${STAGE_B_SAFETY_FACTOR}" \
  -p stage_b_maximum_cycle_time_ms:="${STAGE_B_BUDGET_MS}" \
  -p stage_c_stage_b_maximum_cycle_time_ms:="${STAGE_C_STAGE_B_BUDGET_MS}" \
  -p stage_c_mppi_samples:="${KHONSHU_STAGE_C_MPPI_SAMPLES:-256}" \
  -p stage_c_mppi_horizon_s:="${STAGE_C_MPPI_HORIZON_S}" \
  -p stage_c_mppi_deadline_ms:="${STAGE_C_MPPI_DEADLINE_MS}" \
  -p stage_c_minimum_local_preview_m:="${STAGE_C_MINIMUM_LOCAL_PREVIEW_M}" \
  -p stage_c_max_tightening_rounds:="${KHONSHU_STAGE_C_MAX_TIGHTENING_ROUNDS:-8}" \
  -p stage_c_dense_spacing_m:="${KHONSHU_STAGE_C_DENSE_SPACING_M:-0.02}" \
  -p stage_c_clearance_margin_m:="${STAGE_C_CLEARANCE_MARGIN_M}" \
  -p warm_up:=false \
  -p publish_construction_markers:=${PUBLISH_CONSTRUCTION} \
  -p maximum_cycle_time_ms:="${STAGE_A_BUDGET_MS}" &
PREVIEW_PID=$!

if [[ "${SHOW_RVIZ}" == "1" ]]; then
  echo "Starting the Khonshu RViz path and cone view..."
  setsid rviz2 -d "${SCRIPT_DIR}/khonshu_preview.rviz" --ros-args \
    -p use_sim_time:=true &
  RVIZ_PID=$!
else
  echo "RViz disabled for this run; the visible Gazebo course remains open."
fi

echo "Starting profile-driven pure pursuit on /cmd for ${LAP_COUNT_TARGET} lap(s)..."
setsid python3 "${SCRIPT_DIR}/eufs_pure_pursuit.py" --ros-args \
  -p use_sim_time:=true \
  -p trajectory_topic:=/khonshu/trajectory \
  -p state_topic:=/ground_truth/odom \
  -p cones_topic:=/ground_truth/track \
  -p command_topic:=/cmd \
  -p lookahead_m:="${EUFS_LOOKAHEAD_M}" \
  -p lookahead_time_s:="${EUFS_LOOKAHEAD_TIME_S}" \
  -p speed_preview_m:=0.6 \
  -p speed_preview_time_s:="${EUFS_SPEED_PREVIEW_TIME_S}" \
  -p lap_detection_enabled:=true \
  -p lap_count_target:="${LAP_COUNT_TARGET}" \
  -p enable_stage_c_after_clean_lap:="${ENABLE_STAGE_C_AFTER_CLEAN_LAP}" \
  -p lap_start_radius_m:="${LAP_START_RADIUS_M}" \
  -p trajectory_start_tolerance_m:="${STAGE_A_START_DISTANCE_M}" \
  -p path_timeout_s:="${FOLLOWER_PATH_TIMEOUT_S}" \
  -p run_output_dir:="${RUN_OUTPUT_DIR}" \
  -p minimum_lap_distance_m:=20.0 \
  -p lap_timeout_s:="${LAP_TIMEOUT_S}" &
FOLLOWER_PID=$!

FOLLOWER_EXIT_CODE=0
if wait "${FOLLOWER_PID}"; then
  echo "Lap follower exited successfully."
else
  FOLLOWER_EXIT_CODE=$?
  echo "Lap follower exited with status ${FOLLOWER_EXIT_CODE}; keeping Gazebo open for inspection."
fi
echo "Keeping the Gazebo view open for ${KHONSHU_POST_LAP_HOLD_S:-10} seconds."
if [[ -s "${RUN_OUTPUT_DIR}/poses.csv" ]]; then
  python3 "${REPO_ROOT}/examples/plot_eufs_run.py" "${RUN_OUTPUT_DIR}" || \
    echo "Could not render the EUFS run plot; trace files are still saved."
fi
sleep "${KHONSHU_POST_LAP_HOLD_S:-10}"
exit "${FOLLOWER_EXIT_CODE}"
