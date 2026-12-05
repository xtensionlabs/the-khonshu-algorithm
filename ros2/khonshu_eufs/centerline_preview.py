"""EUFS ROS 2 preview node for testing Khonshu centerline generation.

This node is for visualization and diagnostics only. It does not publish a
control command or the EUFS controller's waypoint message.
"""

from __future__ import annotations

import math
from collections import deque
from threading import Lock
from time import perf_counter
from typing import TypeAlias

import numpy as np
import rclpy
from eufs_msgs.msg import CarState, ConeArrayWithCovariance
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA, Float64MultiArray, Header, MultiArrayDimension, String
from visualization_msgs.msg import Marker, MarkerArray

from khonshu import (
    Cone,
    ConeColor,
    GGEnvelope,
    LocalPlanner,
    PlannerConfig,
    StageAConfig,
    StageAPlanner,
    StageBConfig,
    StageBPlanner,
    VehicleState,
)
from khonshu.stage_c.ros_adapter import StageCAdapter

VehicleStateMessage: TypeAlias = CarState | Odometry


COLOR_GROUPS = (
    ("blue_cones", ConeColor.BLUE, (0.12, 0.35, 0.95)),
    ("yellow_cones", ConeColor.YELLOW, (0.95, 0.72, 0.08)),
    ("orange_cones", ConeColor.ORANGE_SMALL, (0.98, 0.38, 0.08)),
    ("big_orange_cones", ConeColor.ORANGE_BIG, (0.8, 0.08, 0.08)),
    ("unknown_color_cones", ConeColor.UNKNOWN, (0.45, 0.45, 0.5)),
)


def _rotate_vector(x: float, y: float, z: float, rotation) -> tuple[float, float, float]:
    """Apply a unit quaternion rotation without a tf2_geometry_msgs dependency."""

    qx, qy, qz, qw = rotation.x, rotation.y, rotation.z, rotation.w
    tx = 2.0 * (qy * z - qz * y)
    ty = 2.0 * (qz * x - qx * z)
    tz = 2.0 * (qx * y - qy * x)
    rx = x + qw * tx + (qy * tz - qz * ty)
    ry = y + qw * ty + (qz * tx - qx * tz)
    rz = z + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def _transform_xy_from_pose(x: float, y: float, pose) -> tuple[float, float]:
    rx, ry, _ = _rotate_vector(x, y, 0.0, pose.orientation)
    return rx + pose.position.x, ry + pose.position.y


def _yaw_from_quaternion(rotation) -> float:
    return math.atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
    )


class CenterlinePreview(Node):
    def __init__(self) -> None:
        super().__init__("khonshu_eufs_centerline_preview")
        self.declare_parameter("cones_topic", "/ground_truth/cones")
        self.declare_parameter("stage_c_map_topic", "/ground_truth/track")
        self.declare_parameter("stage_a_map_range_m", 25.0)
        self.declare_parameter("stage_a_maximum_start_distance_m", 8.0)
        self.declare_parameter("state_topic", "/ground_truth/odom")
        self.declare_parameter("state_type", "nav_msgs/Odometry")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("state_time_tolerance_s", 0.1)
        self.declare_parameter("planning_min_period_s", 0.25)
        self.declare_parameter("maximum_cycle_time_ms", 30.0)
        self.declare_parameter("marker_topic", "/khonshu/markers")
        self.declare_parameter("path_topic", "/khonshu/centerline")
        self.declare_parameter("trajectory_topic", "/khonshu/trajectory")
        self.declare_parameter("stage_c_racing_line_topic", "/khonshu/racing_line")
        self.declare_parameter("status_topic", "/khonshu/debug/status")
        self.declare_parameter("stage_c_enable_topic", "/khonshu/control/lap_event")
        self.declare_parameter("warm_up", True)
        self.declare_parameter("planner_backend", "stage_a")
        self.declare_parameter("stage_b_maximum_speed_mps", 1.5)
        self.declare_parameter("stage_c_maximum_speed_mps", 1.5)
        self.declare_parameter("stage_c_reference_start_speed_mps", 0.0)
        self.declare_parameter("stage_b_safety_factor", 0.5)
        self.declare_parameter("stage_b_maximum_cycle_time_ms", 100.0)
        self.declare_parameter("stage_c_stage_b_maximum_cycle_time_ms", 100.0)
        self.declare_parameter("stage_b_gg_speed_mps", [0.0, 30.0])
        self.declare_parameter(
            "stage_b_gg_max_lateral_accel_mps2", [15.696, 27.856]
        )
        self.declare_parameter("stage_b_gg_max_drive_accel_mps2", [3.0, 3.0])
        self.declare_parameter("stage_b_gg_max_braking_decel_mps2", [10.0, 10.0])
        self.declare_parameter("stage_c_wheelbase_m", 1.55)
        self.declare_parameter("stage_c_maximum_steering_angle_rad", 0.45)
        self.declare_parameter("stage_c_maximum_steering_rate_rad_s", 0.8)
        self.declare_parameter("stage_c_maximum_cone_gap_m", 6.0)
        self.declare_parameter("stage_c_clearance_margin_m", 0.65)
        self.declare_parameter("stage_c_max_tightening_rounds", 8)
        self.declare_parameter("stage_c_dense_spacing_m", 0.02)
        self.declare_parameter("stage_c_mppi_samples", 256)
        self.declare_parameter("stage_c_mppi_horizon_s", 1.5)
        self.declare_parameter("stage_c_mppi_deadline_ms", 180.0)
        self.declare_parameter("stage_c_minimum_local_preview_m", 3.0)
        self.declare_parameter("publish_construction_markers", False)
        self._publish_construction_markers = bool(
            self.get_parameter("publish_construction_markers").value
        )

        self._map_frame = self.get_parameter("map_frame").value
        self._base_frame = self.get_parameter("base_frame").value
        stage_a_maximum_start_distance_m = float(
            self.get_parameter("stage_a_maximum_start_distance_m").value
        )
        if (
            not math.isfinite(stage_a_maximum_start_distance_m)
            or stage_a_maximum_start_distance_m <= 0.0
        ):
            raise ValueError("stage_a_maximum_start_distance_m must be positive")
        self._stage_a_maximum_start_distance_m = (
            stage_a_maximum_start_distance_m
        )
        self._stage_a_map_range_m = float(
            self.get_parameter("stage_a_map_range_m").value
        )
        if (
            not math.isfinite(self._stage_a_map_range_m)
            or self._stage_a_map_range_m <= 0.0
        ):
            raise ValueError("stage_a_map_range_m must be finite and positive")
        self._state_time_tolerance_s = float(
            self.get_parameter("state_time_tolerance_s").value
        )
        if self._state_time_tolerance_s <= 0.0:
            raise ValueError("state_time_tolerance_s must be positive")
        self._planning_min_period_s = float(
            self.get_parameter("planning_min_period_s").value
        )
        if (
            not math.isfinite(self._planning_min_period_s)
            or self._planning_min_period_s <= 0.0
        ):
            raise ValueError("planning_min_period_s must be finite and positive")
        self._last_plan_wall_s = 0.0
        self._state_samples = deque(maxlen=100)
        self._state_lock = Lock()
        self._logged_first_state = False
        self._logged_first_cones = False
        self._logged_first_match = False
        self._logged_first_plan = False
        self._last_plan_stop_reason = ""
        self._stage_c_requested = False
        self._stage_c_active = False
        self._stage_c_init_attempted = False
        self._stage_c_adapter: StageCAdapter | None = None
        self._stage_c_setup_error = ""
        self._stage_c_map_cones: list[Cone] | None = None
        self._logged_stage_c_map = False
        self._stage_c_mppi_cycles_ms: list[float] = []
        self._stage_c_total_cycles_ms: list[float] = []
        self._stage_c_invalid_cycles = 0
        state_type_name = self.get_parameter("state_type").value
        if state_type_name in {"nav_msgs/Odometry", "odometry"}:
            self._state_message_type = Odometry
        elif state_type_name in {
            "eufs_msgs/CarState",
            "eufs_msgs/msg/CarState",
            "car_state",
        }:
            self._state_message_type = CarState
        else:
            raise ValueError(
                "state_type must be nav_msgs/Odometry or eufs_msgs/CarState"
            )
        maximum_cycle_time_ms = float(
            self.get_parameter("maximum_cycle_time_ms").value
        )
        planner_backend = self.get_parameter("planner_backend").value
        self._planner_backend = planner_backend
        self._stage_b_planner = None
        if planner_backend in {"stage_a", "stage_a_then_c", "stage_c"}:
            self._planner = StageAPlanner(
                StageAConfig(
                    maximum_cycle_time_ms=maximum_cycle_time_ms,
                    maximum_start_distance_m=(
                        self._stage_a_maximum_start_distance_m
                    ),
                )
            )
            envelope = GGEnvelope(
                speed_mps=tuple(
                    self.get_parameter("stage_b_gg_speed_mps").value
                ),
                max_lateral_accel_mps2=tuple(
                    self.get_parameter("stage_b_gg_max_lateral_accel_mps2").value
                ),
                max_drive_accel_mps2=tuple(
                    self.get_parameter("stage_b_gg_max_drive_accel_mps2").value
                ),
                max_braking_decel_mps2=tuple(
                    self.get_parameter("stage_b_gg_max_braking_decel_mps2").value
                ),
            )
            self._stage_b_planner = StageBPlanner(
                StageBConfig(
                    envelope=envelope,
                    maximum_speed_mps=float(
                        self.get_parameter("stage_b_maximum_speed_mps").value
                    ),
                    safety_factor=float(
                        self.get_parameter("stage_b_safety_factor").value
                    ),
                    maximum_cycle_time_ms=float(
                        self.get_parameter("stage_b_maximum_cycle_time_ms").value
                    ),
                )
            )
            self._stage_c_requested = planner_backend in {"stage_a_then_c", "stage_c"}
            self._stage_c_active = planner_backend == "stage_c"
        elif planner_backend == "fasttube":
            self._planner = LocalPlanner(
                PlannerConfig(maximum_cycle_time_ms=maximum_cycle_time_ms)
            )
        else:
            raise ValueError(
                "planner_backend must be stage_a, stage_a_then_c, stage_c, or fasttube"
            )
        self._markers_pub = self.create_publisher(
            MarkerArray, self.get_parameter("marker_topic").value, 10
        )
        self._path_pub = self.create_publisher(
            Path, self.get_parameter("path_topic").value, 10
        )
        self._trajectory_pub = self.create_publisher(
            Float64MultiArray,
            self.get_parameter("trajectory_topic").value,
            10,
        )
        self._stage_c_racing_line_pub = self.create_publisher(
            Path,
            self.get_parameter("stage_c_racing_line_topic").value,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._status_pub = self.create_publisher(
            String, self.get_parameter("status_topic").value, 10
        )
        self._state_sub = self.create_subscription(
            self._state_message_type,
            self.get_parameter("state_topic").value,
            self._on_state,
            1,
        )
        self._cones_sub = self.create_subscription(
            ConeArrayWithCovariance,
            self.get_parameter("cones_topic").value,
            self._on_cones,
            1,
        )
        self._stage_c_enable_sub = self.create_subscription(
            String,
            self.get_parameter("stage_c_enable_topic").value,
            self._on_stage_c_enable,
            10,
        )
        self._stage_c_map_sub = self.create_subscription(
            ConeArrayWithCovariance,
            self.get_parameter("stage_c_map_topic").value,
            self._on_stage_c_map,
            1,
        )

        if self.get_parameter("warm_up").value and hasattr(self._planner, "warm_up"):
            self.get_logger().info("Warming the path planner; first start can take a while")
            self._planner.warm_up()
            self.get_logger().info("Warm-up complete; waiting for cone observations")

    @staticmethod
    def _stamp_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _on_state(self, msg: VehicleStateMessage) -> None:
        with self._state_lock:
            self._state_samples.append(msg)
        if not self._logged_first_state:
            self._logged_first_state = True
            self.get_logger().info(
                "Received first vehicle state "
                f"frame={msg.header.frame_id or '<empty>'} "
                f"child={msg.child_frame_id or '<empty>'} "
                f"stamp={self._stamp_seconds(msg.header.stamp):.3f}"
            )

    def _state_for_stamp(self, stamp) -> VehicleStateMessage | None:
        target_s = self._stamp_seconds(stamp)
        with self._state_lock:
            samples = tuple(self._state_samples)
        if not samples:
            return None
        nearest = min(
            samples,
            key=lambda state: abs(self._stamp_seconds(state.header.stamp) - target_s),
        )
        offset_s = abs(self._stamp_seconds(nearest.header.stamp) - target_s)
        return nearest if offset_s <= self._state_time_tolerance_s else None

    def _latest_state(self) -> VehicleStateMessage | None:
        """Return the newest pose for a map-frame track update.

        EUFS republishes its static, map-frame track independently from the
        odometry stream. Their header stamps can differ by much more than a
        control cycle, even though the map points do not need transforming.
        Use the newest pose rather than dropping that planning update.
        """

        with self._state_lock:
            return self._state_samples[-1] if self._state_samples else None

    def _on_cones(self, msg: ConeArrayWithCovariance) -> None:
        stamp = msg.header.stamp
        cone_frame = msg.header.frame_id or self._map_frame
        if not self._logged_first_cones:
            self._logged_first_cones = True
            cone_count = sum(len(getattr(msg, field_name)) for field_name, _, _ in COLOR_GROUPS)
            self.get_logger().info(
                f"Received first cone batch count={cone_count} "
                f"frame={cone_frame} stamp={self._stamp_seconds(stamp):.3f}"
            )
        state_msg = (
            self._latest_state()
            if cone_frame == self._map_frame
            else self._state_for_stamp(stamp)
        )
        if state_msg is None:
            if not self._logged_first_match:
                self._logged_first_match = True
                self.get_logger().warning(
                    "No vehicle state matched the first cone batch within "
                    f"{self._state_time_tolerance_s:.3f} s"
                )
            # Cone and odometry streams are asynchronous. Keep the most recent
            # verified path for this single missed pairing; the follower's
            # path-age timeout still stops the car if fresh plans do not resume.
            return

        if not self._logged_first_match:
            self._logged_first_match = True
            offset_s = abs(
                self._stamp_seconds(state_msg.header.stamp) - self._stamp_seconds(stamp)
            )
            if cone_frame == self._map_frame:
                self.get_logger().info(
                    "Using newest vehicle state for map-frame cone updates; "
                    f"header offset={offset_s * 1000.0:.1f} ms"
                )
            else:
                self.get_logger().info(
                    f"Matched cone and state stamps; offset={offset_s * 1000.0:.1f} ms"
                )

        state_frame = state_msg.header.frame_id or self._map_frame
        state_base_frame = state_msg.child_frame_id or self._base_frame
        if state_frame != self._map_frame:
            self._publish_stop("unexpected_state_frame", stamp)
            return
        if cone_frame not in {self._map_frame, self._base_frame, state_base_frame}:
            self._publish_stop("unsupported_cone_frame", stamp)
            return

        wall_now_s = perf_counter()
        if wall_now_s - self._last_plan_wall_s < self._planning_min_period_s:
            return
        self._last_plan_wall_s = wall_now_s

        pose = state_msg.pose.pose

        cones = []
        for field_name, color, _ in COLOR_GROUPS:
            for cone_msg in getattr(msg, field_name):
                if cone_frame == self._map_frame:
                    x, y = cone_msg.point.x, cone_msg.point.y
                else:
                    x, y = _transform_xy_from_pose(cone_msg.point.x, cone_msg.point.y, pose)
                cones.append(Cone(x, y, color))

        timestamp_s = self._stamp_seconds(state_msg.header.stamp)
        linear_velocity = state_msg.twist.twist.linear
        state = VehicleState(
            x=pose.position.x,
            y=pose.position.y,
            yaw_rad=_yaw_from_quaternion(pose.orientation),
            speed_mps=math.hypot(linear_velocity.x, linear_velocity.y),
            timestamp_s=timestamp_s,
            frame_id=self._map_frame,
        )

        if self._stage_c_requested and not self._stage_c_init_attempted:
            if self._stage_c_map_cones is None:
                if self._planner_backend == "stage_a_then_c":
                    self._publish_stop("waiting_for_stage_c_map", stamp)
                    return
            else:
                self._initialize_stage_c(state)

        if self._stage_c_active:
            self._publish_stage_c_plan(msg, cones, state, state_msg)
            return

        log_plan_result = not self._logged_first_plan
        if log_plan_result:
            self._logged_first_plan = True
            self.get_logger().info(
                f"Planning centerline from {len(cones)} local cones"
            )
        planner_cones = cones
        if (
            self._planner_backend == "stage_a_then_c"
            and self._stage_c_map_cones is not None
        ):
            # Stage A's local sensor window can run out of connected forward
            # cones on small_track. Use a bounded rolling slice of the closed
            # map so connectivity is preserved without processing the full lap.
            planner_cones = [
                cone
                for cone in self._stage_c_map_cones
                if math.hypot(cone.x - state.x, cone.y - state.y)
                <= self._stage_a_map_range_m
            ]
        if log_plan_result:
            self.get_logger().info(
                f"Stage A input has {len(planner_cones)} cones "
                f"(map window={self._stage_a_map_range_m:.1f} m)"
            )
        trajectory = self._planner.plan(planner_cones, state)
        stage_a_fallback_reason = ""
        recoverable_stage_a_failures = {
            "no_connected_forward_route",
            "planning_deadline_exceeded",
        }
        if (
            trajectory.emergency_stop
            and trajectory.reason in recoverable_stage_a_failures
            and self._planner_backend == "stage_a_then_c"
            and self._stage_c_adapter is not None
        ):
            stage_a_fallback_reason = trajectory.reason
            fallback = self._stage_c_adapter.verified_global_fallback(
                state,
                f"stage_a_{trajectory.reason}",
                maximum_speed_mps=(
                    self._stage_b_planner.config.maximum_speed_mps
                    if self._stage_b_planner is not None
                    else None
                ),
            )
            trajectory = fallback.trajectory
            self.get_logger().warning(
                f"Stage A returned {stage_a_fallback_reason}; following the "
                "verified forward Stage C C1 segment for this cycle"
            )
        if (
            not trajectory.emergency_stop
            and trajectory.points
            and not stage_a_fallback_reason
            and self._planner_backend == "stage_a_then_c"
            and self._stage_c_adapter is not None
        ):
            nearest_path_distance_m = min(
                math.hypot(point.x - state.x, point.y - state.y)
                for point in trajectory.points
            )
            if nearest_path_distance_m > self._stage_a_maximum_start_distance_m:
                stage_a_fallback_reason = (
                    "path_too_far_from_vehicle_"
                    f"{nearest_path_distance_m:.2f}m"
                )
                fallback = self._stage_c_adapter.verified_global_fallback(
                    state,
                    f"stage_a_{stage_a_fallback_reason}",
                    maximum_speed_mps=(
                        self._stage_b_planner.config.maximum_speed_mps
                        if self._stage_b_planner is not None
                        else None
                    ),
                )
                trajectory = fallback.trajectory
                self.get_logger().warning(
                    "Stage A path starts "
                    f"{nearest_path_distance_m:.2f} m from the vehicle; "
                    "following the verified forward Stage C C1 segment"
                )
        if self._stage_b_planner is not None and not stage_a_fallback_reason:
            initial_speed_mps = state.speed_mps
            maximum_speed_mps = self._stage_b_planner.config.maximum_speed_mps
            # EUFS ground-truth odometry can report a few mm/s above the
            # commanded speed cap. Treat only that small measurement/float
            # overshoot as the cap itself; materially higher speeds still
            # reach Stage B and are rejected by its vehicle-limit check.
            if (
                maximum_speed_mps < initial_speed_mps <= maximum_speed_mps + 0.01
            ):
                initial_speed_mps = maximum_speed_mps
            trajectory = self._stage_b_planner.plan(
                trajectory, initial_speed_mps
            )
        if log_plan_result:
            diagnostics = getattr(self._planner, "last_diagnostics", {})
            stage_b_diagnostics = getattr(
                self._stage_b_planner, "last_diagnostics", {}
            )
            self.get_logger().info(
                f"Trajectory plan returned emergency_stop={trajectory.emergency_stop} "
                f"reason={trajectory.reason or '<none>'} "
                f"points={len(trajectory.points)} compute_ms={trajectory.compute_time_ms:.2f} "
                f"stage_a={diagnostics} stage_b={stage_b_diagnostics}"
            )
        if trajectory.emergency_stop:
            stop_reason = trajectory.reason or "unspecified"
            if stop_reason != self._last_plan_stop_reason:
                stage_b_diagnostics = getattr(
                    self._stage_b_planner, "last_diagnostics", {}
                )
                self.get_logger().warning(
                    f"Publishing stop trajectory: reason={stop_reason} "
                    f"stage_b={stage_b_diagnostics.get('result', 'not_run')} "
                    f"stage_b_compute_ms={stage_b_diagnostics.get('compute_ms', 'na')}"
                )
            self._last_plan_stop_reason = stop_reason
            self._publish_path_and_markers(msg.header, cones, state, trajectory)
            diagnostics = getattr(self._planner, "last_diagnostics", {})
            stage_b_diagnostics = getattr(
                self._stage_b_planner, "last_diagnostics", {}
            )
            self._publish_status(
                f"STOP {trajectory.reason} ({trajectory.compute_time_ms:.2f} ms) "
                f"tri={diagnostics.get('delaunay_edges', 0)} "
                f"vor={diagnostics.get('voronoi_vertices', 0)} "
                f"graph={diagnostics.get('graph_edges', 0)} "
                f"centers={diagnostics.get('center_candidates', 0)} "
                f"start_range={diagnostics.get('start_distance_candidates', 0)} "
                f"start_heading={diagnostics.get('start_heading_candidates', 0)} "
                f"starts={diagnostics.get('start_candidates', 0)} "
                f"reachable={diagnostics.get('reachable_states', 0)} "
                f"goals={diagnostics.get('goal_candidates', 0)} "
                f"selected={diagnostics.get('selected_nodes', 0)} "
                f"clearance_m={diagnostics.get('minimum_clearance_m', 'na')} "
                f"body_clearance_m={diagnostics.get('minimum_body_clearance_m', 'na')} "
                f"stage_b={stage_b_diagnostics.get('result', 'not_run')} "
                f"stage_b_compute_ms={stage_b_diagnostics.get('compute_ms', 'na')}"
            )
            return

        self._last_plan_stop_reason = ""
        self._publish_path_and_markers(msg.header, cones, state, trajectory)
        diagnostics = getattr(self._planner, "last_diagnostics", {})
        stage_b_diagnostics = getattr(
            self._stage_b_planner, "last_diagnostics", {}
        )
        if stage_a_fallback_reason:
            self._publish_status(
                f"STAGE_A_GLOBAL_FALLBACK points={len(trajectory.points)} "
                f"fallback_reason={stage_a_fallback_reason}"
            )
        else:
            self._publish_status(
                f"OK points={len(trajectory.points)} "
                f"compute_ms={trajectory.compute_time_ms:.2f} "
                f"tri={diagnostics.get('delaunay_edges', 0)} "
                f"vor={diagnostics.get('voronoi_vertices', 0)} "
                f"graph={diagnostics.get('graph_edges', 0)} "
                f"nodes={diagnostics.get('selected_nodes', 0)} "
                f"clearance_m={diagnostics.get('minimum_clearance_m', 'na')} "
                f"body_clearance_m={diagnostics.get('minimum_body_clearance_m', 'na')} "
                f"stage_b={stage_b_diagnostics.get('result', 'not_run')} "
                f"stage_b_compute_ms={stage_b_diagnostics.get('compute_ms', 'na')} "
                f"speed_min_mps={stage_b_diagnostics.get('minimum_speed_mps', 'na')} "
                f"speed_max_mps={stage_b_diagnostics.get('maximum_speed_mps', 'na')}"
            )

    def _on_stage_c_map(self, msg: ConeArrayWithCovariance) -> None:
        frame = msg.header.frame_id
        if frame != self._map_frame:
            self._stage_c_setup_error = (
                f"stage_c_map_frame_mismatch:{frame or '<empty>'}"
            )
            self.get_logger().error(
                f"Ignoring Stage C map in frame {frame or '<empty>'}; "
                f"expected {self._map_frame}"
            )
            return
        cones: list[Cone] = []
        for field_name, color, _ in COLOR_GROUPS:
            for cone_msg in getattr(msg, field_name):
                cones.append(
                    Cone(float(cone_msg.point.x), float(cone_msg.point.y), color)
                )
        self._stage_c_map_cones = cones
        self._stage_c_setup_error = ""
        if not self._logged_stage_c_map:
            self._logged_stage_c_map = True
            self.get_logger().info(
                f"Received Stage C closed-map input count={len(cones)} frame={frame}"
            )

    def _initialize_stage_c(self, state: VehicleState) -> None:
        """Build the closed map, C1 racing line, and MPPI reference once."""

        if self._stage_c_map_cones is None:
            return
        self._stage_c_init_attempted = True
        if self._stage_b_planner is None:
            self._stage_c_setup_error = "stage_b_configuration_unavailable"
            self.get_logger().error(self._stage_c_setup_error)
            return
        self.get_logger().info(
            f"Initializing Stage C from {len(self._stage_c_map_cones)} closed-map cones"
        )
        config = self._stage_b_planner.config
        try:
            # Keep a useful distance horizon at the conservative EUFS speed
            # cap. A 1.5 s rollout covers only 2.25 m at 1.5 m/s; occasional
            # slow planning cycles can let the follower consume that preview.
            requested_horizon_s = float(
                self.get_parameter("stage_c_mppi_horizon_s").value
            )
            stage_c_maximum_speed_mps = float(
                self.get_parameter("stage_c_maximum_speed_mps").value
            )
            if (
                not math.isfinite(stage_c_maximum_speed_mps)
                or stage_c_maximum_speed_mps <= 0.0
            ):
                raise ValueError("stage_c_maximum_speed_mps must be finite and positive")
            minimum_preview_m = float(
                self.get_parameter("stage_c_minimum_local_preview_m").value
            )
            effective_horizon_s = max(
                requested_horizon_s,
                minimum_preview_m / stage_c_maximum_speed_mps,
            )
            self._stage_c_adapter = StageCAdapter(
                self._stage_c_map_cones,
                state,
                envelope=config.envelope,
                maximum_speed_mps=stage_c_maximum_speed_mps,
                stage_b_safety_factor=config.safety_factor,
                wheelbase_m=float(self.get_parameter("stage_c_wheelbase_m").value),
                maximum_steering_angle_rad=float(
                    self.get_parameter("stage_c_maximum_steering_angle_rad").value
                ),
                maximum_steering_rate_rad_s=float(
                    self.get_parameter(
                        "stage_c_maximum_steering_rate_rad_s"
                    ).value
                ),
                maximum_cone_gap_m=float(
                    self.get_parameter("stage_c_maximum_cone_gap_m").value
                ),
                clearance_margin_m=float(
                    self.get_parameter("stage_c_clearance_margin_m").value
                ),
                max_tightening_rounds=int(
                    self.get_parameter("stage_c_max_tightening_rounds").value
                ),
                dense_spacing_m=float(
                    self.get_parameter("stage_c_dense_spacing_m").value
                ),
                mppi_samples=int(self.get_parameter("stage_c_mppi_samples").value),
                mppi_horizon_s=effective_horizon_s,
                minimum_local_preview_m=minimum_preview_m,
                mppi_deadline_ms=float(
                    self.get_parameter("stage_c_mppi_deadline_ms").value
                ),
                local_stage_b_maximum_cycle_time_ms=float(
                    self.get_parameter(
                        "stage_c_stage_b_maximum_cycle_time_ms"
                    ).value
                ),
                reference_start_speed_mps=float(
                    self.get_parameter(
                        "stage_c_reference_start_speed_mps"
                    ).value
                ),
            )
            racing_line = self._stage_c_adapter.stage_c.racing_line
            if racing_line is not None and racing_line.dense is not None:
                line_message = Path()
                line_message.header = Header(
                    stamp=self.get_clock().now().to_msg(), frame_id=self._map_frame
                )
                for x, y, yaw in zip(
                    racing_line.dense.xy[:, 0],
                    racing_line.dense.xy[:, 1],
                    racing_line.dense.heading_rad,
                ):
                    pose = PoseStamped()
                    pose.header = line_message.header
                    pose.pose.position.x = float(x)
                    pose.pose.position.y = float(y)
                    pose.pose.orientation.z = math.sin(0.5 * float(yaw))
                    pose.pose.orientation.w = math.cos(0.5 * float(yaw))
                    line_message.poses.append(pose)
                self._stage_c_racing_line_pub.publish(line_message)
            self.get_logger().info(
                f"Stage C ready: {self._stage_c_adapter.setup_diagnostics}"
            )
        except Exception as error:
            self._stage_c_setup_error = str(error)
            self.get_logger().error(f"Stage C setup failed: {self._stage_c_setup_error}")

    def _on_stage_c_enable(self, msg: String) -> None:
        if (
            self._planner_backend != "stage_a_then_c"
            or msg.data != "ENABLE_STAGE_C"
        ):
            return
        self._stage_c_active = True
        if self._stage_c_adapter is None:
            reason = self._stage_c_setup_error or "stage_c_setup_not_ready"
            self._publish_status(f"STOP stage_c_setup_failed:{reason}")
            self.get_logger().error(
                f"Cannot enable Stage C after lap 1: {reason}"
            )
            return
        self._stage_c_adapter.mppi.reset()
        self._last_plan_stop_reason = ""
        self.get_logger().info(
            "Lap 1 was clean; Stage C MPPI is active for lap 2"
        )

    @staticmethod
    def _steering_from_state(state_msg: VehicleStateMessage, wheelbase_m: float) -> float:
        velocity = state_msg.twist.twist.linear
        speed = math.hypot(float(velocity.x), float(velocity.y))
        yaw_rate = float(state_msg.twist.twist.angular.z)
        if speed < 0.2:
            return 0.0
        return math.atan(wheelbase_m * yaw_rate / speed)

    def _publish_stage_c_plan(
        self,
        msg: ConeArrayWithCovariance,
        cones: list[Cone],
        state: VehicleState,
        state_msg: VehicleStateMessage,
    ) -> None:
        if self._stage_c_adapter is None:
            reason = self._stage_c_setup_error or "stage_c_setup_unavailable"
            self._publish_stop(f"stage_c_setup_failed:{reason}", msg.header.stamp)
            return
        steering = self._steering_from_state(
            state_msg, float(self.get_parameter("stage_c_wheelbase_m").value)
        )
        started = perf_counter()
        result = self._stage_c_adapter.plan(state, steering, cones)
        total_compute_ms = (perf_counter() - started) * 1000.0
        trajectory = result.trajectory
        mppi_compute_ms = result.diagnostics.get("compute_ms")
        if isinstance(mppi_compute_ms, (int, float)):
            self._stage_c_mppi_cycles_ms.append(float(mppi_compute_ms))
            self._stage_c_total_cycles_ms.append(total_compute_ms)
            if not trajectory.valid:
                self._stage_c_invalid_cycles += 1
            if len(self._stage_c_mppi_cycles_ms) % 40 == 0:
                mppi_percentiles = np.percentile(
                    self._stage_c_mppi_cycles_ms, [50, 95]
                )
                total_percentiles = np.percentile(
                    self._stage_c_total_cycles_ms, [50, 95]
                )
                self.get_logger().info(
                    "Stage C latency "
                    f"cycles={len(self._stage_c_mppi_cycles_ms)} "
                    f"mppi_median_ms={mppi_percentiles[0]:.2f} "
                    f"mppi_p95_ms={mppi_percentiles[1]:.2f} "
                    f"mppi_max_ms={max(self._stage_c_mppi_cycles_ms):.2f} "
                    f"total_p95_ms={total_percentiles[1]:.2f} "
                    f"invalid_cycles={self._stage_c_invalid_cycles}"
                )
        if not trajectory.valid or trajectory.emergency_stop:
            reason = trajectory.reason or "stage_c_plan_invalid"
            if reason != self._last_plan_stop_reason:
                self.get_logger().warning(
                    f"Stage C stopped: reason={reason} diagnostics={result.diagnostics}"
                )
            self._last_plan_stop_reason = reason
            self._publish_path_and_markers(msg.header, cones, state, trajectory)
            self._publish_status(
                f"STOP stage_c_{reason} "
                f"mppi_compute_ms={result.diagnostics.get('compute_ms', 'na')}"
            )
            return

        self._last_plan_stop_reason = ""
        self._publish_path_and_markers(msg.header, cones, state, trajectory)
        status = (
            "STAGE_C_GLOBAL_FALLBACK"
            if result.diagnostics.get("mode") == "global_fallback"
            else "STAGE_C_OK"
        )
        fallback_reason = result.diagnostics.get("fallback_reason")
        fallback_status = f" fallback_reason={fallback_reason}" if fallback_reason else ""
        self._publish_status(
            f"{status} points={len(trajectory.points)} "
            f"mppi_compute_ms={result.diagnostics.get('compute_ms', 'na')} "
            f"mppi_samples={result.diagnostics.get('samples', 'na')} "
            f"min_clearance_m={result.diagnostics.get('min_footprint_clearance_m', 'na')} "
            f"total_compute_ms={total_compute_ms:.2f} "
            f"stage_b_compute_ms={result.diagnostics.get('stage_b_compute_ms', 'na')}"
            f"{fallback_status}"
        )

    @staticmethod
    def _trajectory_message(stamp, points) -> Float64MultiArray:
        """Encode XY and speed rows atomically with the source stamp."""

        message = Float64MultiArray()
        label = f"khonshu_stage_b_trajectory_v1:{stamp.sec}:{stamp.nanosec}"
        count = len(points)
        message.layout.dim = [
            MultiArrayDimension(label=label, size=count, stride=count * 3),
            MultiArrayDimension(
                label="x_m,y_m,target_speed_mps", size=3, stride=3
            ),
        ]
        message.data = [
            value
            for x, y, speed in points
            for value in (float(x), float(y), float(speed))
        ]
        return message

    def _publish_status(self, value: str) -> None:
        message = String()
        message.data = value
        self._status_pub.publish(message)

    def _publish_stop(self, reason: str, stamp) -> None:
        clear = Marker()
        clear.header = Header(stamp=stamp, frame_id=self._map_frame)
        clear.action = Marker.DELETEALL
        self._markers_pub.publish(MarkerArray(markers=[clear]))
        empty_path = Path()
        empty_path.header = Header(stamp=stamp, frame_id=self._map_frame)
        self._path_pub.publish(empty_path)
        self._trajectory_pub.publish(self._trajectory_message(stamp, []))
        self._publish_status(f"STOP {reason}")

    def _publish_path_and_markers(self, input_header, cones, state, trajectory) -> None:
        header = Header(stamp=input_header.stamp, frame_id=self._map_frame)
        path_msg = Path()
        path_msg.header = header
        for index, point in enumerate(trajectory.points):
            next_point = trajectory.points[min(index + 1, len(trajectory.points) - 1)]
            previous_point = trajectory.points[max(index - 1, 0)]
            yaw = math.atan2(next_point.y - previous_point.y, next_point.x - previous_point.x)
            pose = PoseStamped()
            pose.header = header
            pose.pose.position.x = point.x
            pose.pose.position.y = point.y
            pose.pose.orientation.z = math.sin(0.5 * yaw)
            pose.pose.orientation.w = math.cos(0.5 * yaw)
            path_msg.poses.append(pose)
        self._path_pub.publish(path_msg)
        self._trajectory_pub.publish(
            self._trajectory_message(
                input_header.stamp,
                [
                    (point.x, point.y, point.target_speed_mps)
                    for point in trajectory.points
                ],
            )
        )

        markers = []
        for marker_id, (field_name, color, rgb) in enumerate(COLOR_GROUPS):
            points = [Point(x=cone.x, y=cone.y, z=0.05) for cone in cones if cone.color == color]
            marker = Marker()
            marker.header = header
            marker.ns = field_name
            marker.id = marker_id
            marker.type = Marker.SPHERE_LIST
            marker.action = Marker.ADD if points else Marker.DELETE
            marker.scale.x = marker.scale.y = marker.scale.z = 0.28
            marker.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=1.0)
            marker.points = points
            markers.append(marker)

        if self._publish_construction_markers:
            markers.extend(self._construction_markers(header, state))

        line = Marker()
        line.header = header
        line.ns = "khonshu_centerline"
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD if trajectory.points else Marker.DELETE
        line.scale.x = 0.08
        line.color = ColorRGBA(r=0.1, g=0.85, b=0.25, a=1.0)
        line.points = [Point(x=point.x, y=point.y, z=0.12) for point in trajectory.points]
        markers.append(line)

        car = Marker()
        car.header = header
        car.ns = "vehicle_pose"
        car.id = 0
        car.type = Marker.ARROW
        car.action = Marker.ADD
        car.pose.position.x = state.x
        car.pose.position.y = state.y
        car.pose.orientation.z = math.sin(0.5 * state.yaw_rad)
        car.pose.orientation.w = math.cos(0.5 * state.yaw_rad)
        car.scale.x, car.scale.y, car.scale.z = 0.9, 0.16, 0.16
        car.color = ColorRGBA(r=0.08, g=0.08, b=0.08, a=1.0)
        markers.append(car)
        self._markers_pub.publish(MarkerArray(markers=markers))

    def _construction_markers(self, header, state: VehicleState) -> list[Marker]:
        """Render Stage A's live triangulation, Voronoi, sections, and search graph."""

        geometry = getattr(self._planner, "last_debug_geometry", {})
        cosine, sine = math.cos(state.yaw_rad), math.sin(state.yaw_rad)

        def point(local_xy, z: float) -> Point:
            x, y = float(local_xy[0]), float(local_xy[1])
            return Point(
                x=state.x + cosine * x - sine * y,
                y=state.y + sine * x + cosine * y,
                z=z,
            )

        markers: list[Marker] = []

        def line_list(
            namespace: str,
            marker_id: int,
            segments,
            color: ColorRGBA,
            width: float,
            z: float,
        ) -> None:
            marker = Marker()
            marker.header = header
            marker.ns = namespace
            marker.id = marker_id
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD if segments else Marker.DELETE
            marker.scale.x = width
            marker.color = color
            for first, second in segments:
                marker.points.extend((point(first, z), point(second, z)))
            markers.append(marker)

        def point_list(
            namespace: str,
            marker_id: int,
            locations,
            color: ColorRGBA,
            diameter: float,
            z: float,
        ) -> None:
            marker = Marker()
            marker.header = header
            marker.ns = namespace
            marker.id = marker_id
            marker.type = Marker.SPHERE_LIST
            marker.action = Marker.ADD if locations else Marker.DELETE
            marker.scale.x = marker.scale.y = marker.scale.z = diameter
            marker.color = color
            marker.points = [point(location, z) for location in locations]
            markers.append(marker)

        line_list(
            "stage_a_delaunay",
            10,
            geometry.get("delaunay_edges_local", []),
            ColorRGBA(r=0.2, g=0.65, b=1.0, a=0.48),
            0.025,
            0.04,
        )
        line_list(
            "stage_a_voronoi",
            11,
            geometry.get("voronoi_edges_local", []),
            ColorRGBA(r=0.8, g=0.35, b=1.0, a=0.75),
            0.045,
            0.06,
        )
        line_list(
            "stage_a_cross_sections",
            12,
            [section[:2] for section in geometry.get("cross_sections_local", [])],
            ColorRGBA(r=1.0, g=0.68, b=0.12, a=0.72),
            0.045,
            0.08,
        )
        line_list(
            "stage_a_candidate_graph",
            13,
            geometry.get("candidate_graph_edges_local", []),
            ColorRGBA(r=0.65, g=0.75, b=0.82, a=0.42),
            0.018,
            0.10,
        )
        point_list(
            "stage_a_midpoints",
            14,
            [section[2] for section in geometry.get("cross_sections_local", [])],
            ColorRGBA(r=1.0, g=0.82, b=0.12, a=0.95),
            0.12,
            0.13,
        )
        point_list(
            "stage_a_candidates",
            15,
            geometry.get("center_candidates_local", []),
            ColorRGBA(r=0.18, g=0.88, b=0.92, a=0.8),
            0.075,
            0.14,
        )

        route = geometry.get("selected_route_local", [])
        route_marker = Marker()
        route_marker.header = header
        route_marker.ns = "stage_a_dijkstra_route"
        route_marker.id = 16
        route_marker.type = Marker.LINE_STRIP
        route_marker.action = Marker.ADD if route else Marker.DELETE
        route_marker.scale.x = 0.075
        route_marker.color = ColorRGBA(r=1.0, g=0.22, b=0.72, a=0.95)
        route_marker.points = [point(location, 0.17) for location in route]
        markers.append(route_marker)
        return markers


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CenterlinePreview()
    try:
        rclpy.spin(node)
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
