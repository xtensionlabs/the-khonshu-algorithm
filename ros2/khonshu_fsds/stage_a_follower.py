"""Stage A FSDS adapter using the simulator's testing-only track and odometry.

The planning core receives the same REP-103 metre-based cones and vehicle
state used by the EUFS adapter. This adapter adds only FSDS message conversion,
pure pursuit, command scaling, and lap/run diagnostics. It is for simulator
validation with FSDS ground truth; it does not replace perception or mapping.
"""

from __future__ import annotations

import csv
import math
import os
import time
from threading import Lock, Thread
from typing import Any

import numpy as np
import rclpy
from fs_msgs.msg import ControlCommand, ExtraInfo, Track
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from khonshu import (
    Cone,
    ConeColor,
    GGEnvelope,
    StageAConfig,
    StageAPlanner,
    StageBConfig,
    StageBPlanner,
    VehicleState,
)
from khonshu.stage_c.ros_adapter import StageCAdapter

RCLError = rclpy_implementation.RCLError


def _yaw_from_quaternion(rotation: Any) -> float:
    return math.atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
    )


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class FsdsStageAFollower(Node):
    """Adapt FSDS state/controls to the shared Stage A/B/C planning pipeline."""

    def __init__(self) -> None:
        super().__init__("khonshu_fsds_stage_a")
        self.declare_parameter("track_topic", "/fsds/testing_only/track")
        self.declare_parameter("odom_topic", "/fsds/testing_only/odom")
        self.declare_parameter("extra_info_topic", "/fsds/testing_only/extra_info")
        self.declare_parameter("command_topic", "/fsds/control_command")
        self.declare_parameter("map_range_m", 25.0)
        self.declare_parameter("target_speed_mps", 2.0)
        self.declare_parameter("planning_frequency_hz", 10.0)
        self.declare_parameter("control_frequency_hz", 20.0)
        self.declare_parameter("planning_budget_ms", 500.0)
        self.declare_parameter("lookahead_m", 1.0)
        self.declare_parameter("lookahead_time_s", 0.4)
        self.declare_parameter("speed_preview_time_s", 0.75)
        self.declare_parameter("wheelbase_m", 1.53)
        self.declare_parameter("maximum_steering_angle_rad", 0.436)
        # FSDS uses negative control values for left steering and positive for right.
        self.declare_parameter("steering_sign", -1.0)
        self.declare_parameter("path_timeout_s", 1.5)
        self.declare_parameter("state_timeout_s", 1.5)
        self.declare_parameter("lap_minimum_distance_m", 50.0)
        self.declare_parameter("lap_start_radius_m", 5.0)
        self.declare_parameter("lap_timeout_s", 600.0)
        self.declare_parameter("lap_count_target", 1)
        self.declare_parameter("enable_stage_c_after_clean_lap", False)
        self.declare_parameter("stage_b_maximum_speed_mps", 10.0)
        self.declare_parameter("stage_b_safety_factor", 0.35)
        self.declare_parameter("stage_b_maximum_cycle_time_ms", 500.0)
        self.declare_parameter("stage_c_maximum_cone_gap_m", 6.0)
        self.declare_parameter("stage_c_max_tightening_rounds", 8)
        self.declare_parameter("stage_c_dense_spacing_m", 0.02)
        self.declare_parameter("stage_c_mppi_samples", 256)
        self.declare_parameter("stage_c_mppi_horizon_s", 1.5)
        self.declare_parameter("stage_c_mppi_deadline_ms", 150.0)
        self.declare_parameter("stage_c_stage_b_maximum_cycle_time_ms", 250.0)
        self.declare_parameter("stage_c_setup_after_distance_m", 0.0)
        self.declare_parameter("stage_c_reference_start_speed_mps", 4.0)
        self.declare_parameter("stage_c_global_line_deadline_ms", 60000.0)
        self.declare_parameter("stage_c_clearance_margin_m", 0.40)
        self.declare_parameter("stop_after_finish_gate", False)
        self.declare_parameter("vehicle_length_m", 2.4)
        self.declare_parameter("cone_radius_m", 0.15)
        self.declare_parameter("finish_clearance_m", 0.20)
        self.declare_parameter("finish_target_tracking_margin_m", 0.08)
        self.declare_parameter("finish_stop_tolerance_m", 0.15)
        self.declare_parameter("terminal_decel_mps2", 0.8)
        self.declare_parameter("run_output_dir", "")

        self._map_range = float(self.get_parameter("map_range_m").value)
        self._target_speed = float(self.get_parameter("target_speed_mps").value)
        self._planning_budget_ms = float(
            self.get_parameter("planning_budget_ms").value
        )
        self._lookahead = float(self.get_parameter("lookahead_m").value)
        self._lookahead_time_s = float(
            self.get_parameter("lookahead_time_s").value
        )
        self._speed_preview_time_s = float(
            self.get_parameter("speed_preview_time_s").value
        )
        self._stage_c_clearance_margin = float(
            self.get_parameter("stage_c_clearance_margin_m").value
        )
        self._wheelbase = float(self.get_parameter("wheelbase_m").value)
        self._maximum_steering = float(
            self.get_parameter("maximum_steering_angle_rad").value
        )
        self._steering_sign = float(self.get_parameter("steering_sign").value)
        self._path_timeout = float(self.get_parameter("path_timeout_s").value)
        self._state_timeout = float(self.get_parameter("state_timeout_s").value)
        self._lap_minimum_distance = float(
            self.get_parameter("lap_minimum_distance_m").value
        )
        self._lap_start_radius = float(self.get_parameter("lap_start_radius_m").value)
        self._lap_timeout = float(self.get_parameter("lap_timeout_s").value)
        self._lap_count_target = int(self.get_parameter("lap_count_target").value)
        self._enable_stage_c_after_clean_lap = bool(
            self.get_parameter("enable_stage_c_after_clean_lap").value
        )
        self._stage_b_maximum_speed = float(
            self.get_parameter("stage_b_maximum_speed_mps").value
        )
        self._stage_b_safety_factor = float(
            self.get_parameter("stage_b_safety_factor").value
        )
        self._stage_b_budget_ms = float(
            self.get_parameter("stage_b_maximum_cycle_time_ms").value
        )
        self._stage_c_setup_after_distance = float(
            self.get_parameter("stage_c_setup_after_distance_m").value
        )
        self._stage_c_reference_start_speed = float(
            self.get_parameter("stage_c_reference_start_speed_mps").value
        )
        self._stop_after_finish_gate = bool(
            self.get_parameter("stop_after_finish_gate").value
        )
        self._vehicle_length = float(self.get_parameter("vehicle_length_m").value)
        self._cone_radius = float(self.get_parameter("cone_radius_m").value)
        self._finish_clearance = float(self.get_parameter("finish_clearance_m").value)
        self._finish_target_tracking_margin = float(
            self.get_parameter("finish_target_tracking_margin_m").value
        )
        self._finish_stop_tolerance = float(
            self.get_parameter("finish_stop_tolerance_m").value
        )
        self._terminal_decel = float(self.get_parameter("terminal_decel_mps2").value)
        for name, value in (
            ("map_range_m", self._map_range),
            ("target_speed_mps", self._target_speed),
            ("planning_budget_ms", self._planning_budget_ms),
            ("lookahead_m", self._lookahead),
            ("lookahead_time_s", self._lookahead_time_s),
            ("speed_preview_time_s", self._speed_preview_time_s),
            ("stage_c_clearance_margin_m", self._stage_c_clearance_margin),
            ("wheelbase_m", self._wheelbase),
            ("maximum_steering_angle_rad", self._maximum_steering),
            ("path_timeout_s", self._path_timeout),
            ("state_timeout_s", self._state_timeout),
            ("lap_minimum_distance_m", self._lap_minimum_distance),
            ("lap_start_radius_m", self._lap_start_radius),
            ("lap_timeout_s", self._lap_timeout),
            ("stage_b_maximum_speed_mps", self._stage_b_maximum_speed),
            ("stage_b_maximum_cycle_time_ms", self._stage_b_budget_ms),
            ("stage_c_reference_start_speed_mps", self._stage_c_reference_start_speed),
            ("vehicle_length_m", self._vehicle_length),
            ("cone_radius_m", self._cone_radius),
            ("terminal_decel_mps2", self._terminal_decel),
            ("finish_stop_tolerance_m", self._finish_stop_tolerance),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not math.isfinite(self._stage_c_setup_after_distance)
            or self._stage_c_setup_after_distance < 0.0
        ):
            raise ValueError(
                "stage_c_setup_after_distance_m must be finite and non-negative"
            )
        if self._steering_sign not in (-1.0, 1.0):
            raise ValueError("steering_sign must be -1 or 1")
        if self._lap_count_target < 1:
            raise ValueError("lap_count_target must be at least 1")
        if self._enable_stage_c_after_clean_lap and self._lap_count_target < 2:
            raise ValueError("Stage C clean-lap handoff requires at least two laps")
        if not 0.0 < self._stage_b_safety_factor <= 1.0:
            raise ValueError("stage_b_safety_factor must be in (0, 1]")
        for name, value in (
            ("finish_clearance_m", self._finish_clearance),
            ("finish_target_tracking_margin_m", self._finish_target_tracking_margin),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        self._planner = StageAPlanner(
            StageAConfig(
                safe_speed_mps=self._target_speed,
                maximum_cycle_time_ms=self._planning_budget_ms,
                maximum_start_distance_m=8.0,
                maximum_observation_range_m=self._map_range,
            )
        )
        envelope = GGEnvelope(
            speed_mps=(0.0, 30.0),
            max_lateral_accel_mps2=(15.696, 27.856),
            max_drive_accel_mps2=(3.0, 3.0),
            max_braking_decel_mps2=(10.0, 10.0),
        )
        self._stage_b = StageBPlanner(
            StageBConfig(
                envelope=envelope,
                maximum_speed_mps=self._stage_b_maximum_speed,
                safety_factor=self._stage_b_safety_factor,
                maximum_cycle_time_ms=self._stage_b_budget_ms,
            )
        )
        self._lock = Lock()
        self._track: tuple[Cone, ...] = ()
        self._cone_doo_count: int | None = None
        self._cone_doo_total = 0
        self._cone_doo_offset = 0
        self._cone_doo_resets = 0
        self._state: tuple[float, float, float, float, float] | None = None
        self._state_wall_time = 0.0
        self._filtered_speed_mps: float | None = None
        self._speed_filter_wall_time = 0.0
        self._launch_assist_complete = False
        self._world_path: np.ndarray | None = None
        self._world_path_is_global = False
        self._stage_c_global_world_path: np.ndarray | None = None
        self._track_file = None
        self._track_writer = None
        self._global_path_file = None
        self._path_wall_time = 0.0
        self._path_stage = "stage_a_b"
        self._planning_lock = Lock()
        self._last_reason = ""
        self._last_steering_angle = 0.0
        self._lap_start: tuple[float, float, float] | None = None
        self._lap_cycle_start: tuple[float, float, float] | None = None
        self._last_position: tuple[float, float] | None = None
        self._lap_distance = 0.0
        self._lap_count = 0
        self._first_lap_clean: bool | None = None
        self._last_lap_distance: float | None = None
        self._run_started_wall_time = time.monotonic()
        self._lap_started_wall_time = time.monotonic()
        self._run_finished = False
        self._lap_event_pending = False
        self._finish_crossed = False
        self._stop_reason = ""
        self._last_stop_command_reason = ""
        self._plan_count = 0
        self._plan_failures = 0
        self._plan_times_ms: list[float] = []
        self._lap_plan_count = 0
        self._lap_plan_failures = 0
        self._lap_safety_stops = 0
        self._lap_speed_samples: list[float] = []
        self._lap_cone_start_count: int | None = None
        self._lap_records: list[dict[str, Any]] = []
        self._stage_c_adapter: StageCAdapter | None = None
        self._stage_c_setup_started = False
        self._stage_c_setup_error = ""
        self._stage_c_setup_time_ms: float | None = None
        self._stage_c_active = False
        self._stage_c_setup_thread: Thread | None = None
        self._finish_gate_center: tuple[float, float] | None = None
        self._finish_forward: tuple[float, float] | None = None
        self._finish_gate_span_m: float | None = None
        self._last_gate_signed_distance: float | None = None
        self._finish_target: tuple[float, float] | None = None
        self._finish_target_source = "unavailable"
        self._terminal_stop_commanded = False
        self._metrics_written = False
        self._last_report_wall_time = 0.0

        track_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Track,
            str(self.get_parameter("track_topic").value),
            self._on_track,
            track_qos,
        )
        self.create_subscription(
            ExtraInfo,
            str(self.get_parameter("extra_info_topic").value),
            self._on_extra_info,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._on_odometry,
            10,
        )
        self._command_pub = self.create_publisher(
            ControlCommand, str(self.get_parameter("command_topic").value), 10
        )
        self.create_timer(
            1.0 / float(self.get_parameter("planning_frequency_hz").value),
            self._plan_step,
        )
        self.create_timer(
            1.0 / float(self.get_parameter("control_frequency_hz").value),
            self._control_step,
        )

        self._poses_writer = None
        self._poses_file = None
        self._cone_events_writer = None
        self._cone_events_file = None
        output_dir = str(self.get_parameter("run_output_dir").value)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            self._track_file = open(
                os.path.join(output_dir, "track.csv"),
                "w",
                newline="",
                encoding="utf-8",
            )
            self._track_writer = csv.writer(self._track_file)
            self._track_writer.writerow(("x_m", "y_m", "color"))
            self._global_path_file = open(
                os.path.join(output_dir, "global_path.csv"),
                "w",
                encoding="utf-8",
            )
            self._global_path_file.write("x_m,y_m,target_speed_mps\n")
            self._poses_file = open(
                os.path.join(output_dir, "poses.csv"), "w", newline="", encoding="utf-8"
            )
            self._poses_writer = csv.writer(self._poses_file)
            self._poses_writer.writerow(
                (
                    "wall_time_s",
                    "lap",
                    "stage",
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "speed_mps",
                    "control_speed_mps",
                    "target_speed_mps",
                    "lap_distance_m",
                    "path_error_m",
                    "steering_normalized",
                    "throttle",
                    "brake",
                    "planner_status",
                )
            )
            self._cone_events_file = open(
                os.path.join(output_dir, "cone_events.csv"),
                "w",
                newline="",
                encoding="utf-8",
            )
            self._cone_events_writer = csv.writer(self._cone_events_file)
            self._cone_events_writer.writerow(
                (
                    "wall_time_s",
                    "lap",
                    "stage",
                    "lap_distance_m",
                    "previous_doo_counter",
                    "doo_counter",
                    "cumulative_doo_counter",
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "speed_mps",
                )
            )

        self.get_logger().info(
            "Stage A FSDS adapter ready: ground-truth map, "
            f"{self._target_speed:.1f} m/s target, "
            f"{self._lookahead:.1f} m base lookahead / "
            f"{self._lookahead_time_s:.1f} s speed horizon"
        )

    def _on_track(self, message: Track) -> None:
        color_map = {
            0: ConeColor.BLUE,
            1: ConeColor.YELLOW,
            2: ConeColor.ORANGE_BIG,
            3: ConeColor.ORANGE_SMALL,
            4: ConeColor.UNKNOWN,
        }
        cones = tuple(
            Cone(
                x=float(item.location.x),
                y=float(item.location.y),
                color=color_map.get(int(item.color), ConeColor.UNKNOWN),
            )
            for item in message.track
        )
        with self._lock:
            self._track = cones
        if self._track_writer is not None:
            self._track_writer.writerows(
                (f"{cone.x:.6f}", f"{cone.y:.6f}", cone.color.name)
                for cone in cones
            )
            self._track_file.flush()
        if cones:
            self.get_logger().info(f"Received FSDS ground-truth track: {len(cones)} cones")
            self._update_finish_gate()
        else:
            self._log_reason("empty_ground_truth_track")

    def _on_extra_info(self, message: ExtraInfo) -> None:
        count = int(message.doo_counter)
        with self._lock:
            previous = self._cone_doo_count
            reset = previous is not None and count < previous
            if reset:
                # FSDS can reset its reported run counter while the vehicle
                # is still moving. Preserve each observed increase so a reset
                # cannot make a later lap appear cone-free.
                self._cone_doo_offset += previous
                self._cone_doo_resets += 1
            self._cone_doo_count = count
            self._cone_doo_total = self._cone_doo_offset + count
            if self._lap_cone_start_count is None and self._lap_count == 0:
                self._lap_cone_start_count = self._cone_doo_total
            state = self._state
            lap = self._lap_count + 1
            stage = self._path_stage
            lap_distance = self._lap_distance
        if previous is not None and count != previous:
            self.get_logger().warn(
                f"Cone state changed {previous}->{count} "
                f"(cumulative={self._cone_doo_total}) at lap={lap} "
                f"distance={lap_distance:.2f}m"
            )
            if self._cone_events_writer is not None and state is not None:
                self._cone_events_writer.writerow(
                    (
                        f"{time.monotonic() - self._run_started_wall_time:.3f}",
                        lap,
                        stage,
                        f"{lap_distance:.3f}",
                        previous,
                        count,
                        self._cone_doo_total,
                        *(f"{value:.5f}" for value in state[:4]),
                    )
                )
                self._cone_events_file.flush()

    def _on_odometry(self, message: Odometry) -> None:
        pose = message.pose.pose
        yaw = _yaw_from_quaternion(pose.orientation)
        speed = math.hypot(
            float(message.twist.twist.linear.x), float(message.twist.twist.linear.y)
        )
        state = (
            float(pose.position.x),
            float(pose.position.y),
            yaw,
            speed,
            _stamp_seconds(message.header.stamp),
        )
        wall_time = time.monotonic()
        with self._lock:
            self._state = state
            filter_dt = wall_time - self._speed_filter_wall_time
            if self._filtered_speed_mps is None or filter_dt > self._state_timeout:
                self._filtered_speed_mps = speed
            else:
                # Smooth asynchronous odometry updates before they reach the
                # pedal controller. A 0.25 s time constant filters sample
                # jitter without adding a long delay to speed corrections.
                alpha = 1.0 - math.exp(-filter_dt / 0.25)
                self._filtered_speed_mps += alpha * (
                    speed - self._filtered_speed_mps
                )
            self._speed_filter_wall_time = wall_time
            self._state_wall_time = wall_time
            if self._lap_start is None:
                self._lap_start = (state[0], state[1], state[2])
                self._lap_cycle_start = self._lap_start
                self._lap_started_wall_time = time.monotonic()
                self._lap_cone_start_count = self._cone_doo_total
            position = (state[0], state[1])
            if self._last_position is not None and not self._lap_event_pending:
                self._lap_distance += math.hypot(
                    position[0] - self._last_position[0],
                    position[1] - self._last_position[1],
                )
            self._last_position = position
        self._update_finish_gate()
        self._check_lap_gate_crossing(state)
        self._maybe_start_stage_c_setup()

    def _update_finish_gate(self) -> None:
        """Find the FSDS start/finish gate and a short, clear stop point past it."""

        with self._lock:
            if self._finish_target is not None or self._lap_start is None or not self._track:
                return
            start_x, start_y, start_yaw = self._lap_start
            orange = [
                (cone.x, cone.y)
                for cone in self._track
                if cone.color is ConeColor.ORANGE_BIG
            ]

        # Ground-truth maps can repeat a large cone. Merge duplicate points,
        # then choose the plausible gate pair nearest the spawn pose.
        clusters: list[list[tuple[float, float]]] = []
        for point in orange:
            match = next(
                (
                    cluster
                    for cluster in clusters
                    if math.hypot(
                        point[0] - sum(p[0] for p in cluster) / len(cluster),
                        point[1] - sum(p[1] for p in cluster) / len(cluster),
                    )
                    <= 0.75
                ),
                None,
            )
            if match is None:
                clusters.append([point])
            else:
                match.append(point)
        centers = [
            (
                sum(point[0] for point in cluster) / len(cluster),
                sum(point[1] for point in cluster) / len(cluster),
            )
            for cluster in clusters
        ]

        start_xy = (start_x, start_y)
        course_forward = (math.cos(start_yaw), math.sin(start_yaw))
        best_pair = None
        best_score = math.inf
        for first_index, first in enumerate(centers):
            for second in centers[first_index + 1 :]:
                span = math.hypot(second[0] - first[0], second[1] - first[1])
                if not 2.0 <= span <= 8.0:
                    continue
                center = (0.5 * (first[0] + second[0]), 0.5 * (first[1] + second[1]))
                score = math.hypot(center[0] - start_x, center[1] - start_y)
                if score < best_score:
                    best_pair = (first, second, center, span)
                    best_score = score

        if best_pair is not None:
            first, second, center, span = best_pair
            normal = (-(second[1] - first[1]) / span, (second[0] - first[0]) / span)
            if normal[0] * course_forward[0] + normal[1] * course_forward[1] < 0.0:
                normal = (-normal[0], -normal[1])
            source = "orange_big_gate"
            gate_span = span
        else:
            center = start_xy
            normal = course_forward
            source = "start_pose_fallback_no_orange_gate"
            gate_span = None

        clearance = (
            0.5 * self._vehicle_length
            + self._cone_radius
            + self._finish_clearance
            + self._finish_target_tracking_margin
        )
        target = (center[0] + normal[0] * clearance, center[1] + normal[1] * clearance)
        start_projection = (
            (target[0] - start_x) * course_forward[0]
            + (target[1] - start_y) * course_forward[1]
        )
        if start_projection < -1.0:
            center = start_xy
            normal = course_forward
            target = (start_x + normal[0] * clearance, start_y + normal[1] * clearance)
            source = "start_pose_fallback_gate_behind_start"

        with self._lock:
            if self._finish_target is None:
                self._finish_gate_center = center
                self._finish_forward = normal
                self._finish_gate_span_m = gate_span
                self._finish_target = target
                self._finish_target_source = source
        self.get_logger().info(
            f"Finish stop target source={source} target=({target[0]:.2f},"
            f"{target[1]:.2f}) clearance_from_gate_m={self._finish_clearance:.2f}"
        )

    def _check_lap_gate_crossing(
        self, state: tuple[float, float, float, float, float]
    ) -> None:
        """Count laps at the fixed orange-gate plane, not within a drifting radius."""

        with self._lock:
            center = self._finish_gate_center
            forward = self._finish_forward
            gate_span = self._finish_gate_span_m
            lap_distance = self._lap_distance
            previous_signed_distance = self._last_gate_signed_distance
            active = (
                not self._run_finished
                and not self._lap_event_pending
                and not self._finish_crossed
                and self._lap_count < self._lap_count_target
            )
        if center is None or forward is None:
            return

        dx, dy = state[0] - center[0], state[1] - center[1]
        signed_distance = dx * forward[0] + dy * forward[1]
        lateral_distance = abs(-dx * forward[1] + dy * forward[0])
        with self._lock:
            self._last_gate_signed_distance = signed_distance
            if not active or previous_signed_distance is None:
                return
            if self._finish_target_source != "orange_big_gate":
                start = self._lap_start
                if start is None:
                    return
                crossed = (
                    lap_distance >= self._lap_minimum_distance
                    and math.hypot(state[0] - start[0], state[1] - start[1])
                    <= self._lap_start_radius
                    and abs(_wrap_angle(state[2] - start[2])) <= 0.9
                )
            else:
                lateral_limit = max(2.0, 0.5 * float(gate_span or 0.0) + 1.0)
                heading_aligned = (
                    math.cos(state[2]) * forward[0]
                    + math.sin(state[2]) * forward[1]
                    >= math.cos(0.9)
                )
                crossed = (
                    lap_distance >= self._lap_minimum_distance
                    and previous_signed_distance < 0.0 <= signed_distance
                    and lateral_distance <= lateral_limit
                    and heading_aligned
                )
            if crossed:
                self._lap_event_pending = True

    def _maybe_start_stage_c_setup(self) -> None:
        """Prepare Stage C at the start; activate it only after a clean lap."""

        if not self._enable_stage_c_after_clean_lap:
            return
        with self._lock:
            if (
                self._stage_c_setup_started
                or self._run_finished
                or self._lap_count != 0
                or self._lap_distance < self._stage_c_setup_after_distance
                or self._lap_start is None
                or self._state is None
                or not self._track
            ):
                return
            self._stage_c_setup_started = True
            start_x, start_y, start_yaw = self._lap_start
            _, _, _, _, stamp = self._state
            track = self._track
            seed = VehicleState(
                start_x,
                start_y,
                start_yaw,
                self._stage_c_reference_start_speed,
                stamp,
                "fsds_map",
            )
        self.get_logger().info(
            "Precomputing the Stage C map and racing line before lap 1; "
            "the car will hold at the start until setup completes."
        )
        self._stage_c_setup_thread = Thread(
            target=self._setup_stage_c,
            args=(track, seed),
            name="khonshu-stage-c-setup",
            daemon=True,
        )
        self._stage_c_setup_thread.start()

    def _setup_stage_c(self, track: tuple[Cone, ...], seed: VehicleState) -> None:
        started = time.perf_counter()
        config = self._stage_b.config
        try:
            adapter = StageCAdapter(
                list(track),
                seed,
                envelope=config.envelope,
                maximum_speed_mps=config.maximum_speed_mps,
                stage_b_safety_factor=config.safety_factor,
                wheelbase_m=self._wheelbase,
                maximum_steering_angle_rad=self._maximum_steering,
                maximum_cone_gap_m=float(
                    self.get_parameter("stage_c_maximum_cone_gap_m").value
                ),
                max_tightening_rounds=int(
                    self.get_parameter("stage_c_max_tightening_rounds").value
                ),
                dense_spacing_m=float(
                    self.get_parameter("stage_c_dense_spacing_m").value
                ),
                mppi_samples=int(self.get_parameter("stage_c_mppi_samples").value),
                mppi_horizon_s=float(
                    self.get_parameter("stage_c_mppi_horizon_s").value
                ),
                mppi_deadline_ms=float(
                    self.get_parameter("stage_c_mppi_deadline_ms").value
                ),
                local_stage_b_maximum_cycle_time_ms=float(
                    self.get_parameter("stage_c_stage_b_maximum_cycle_time_ms").value
                ),
                reference_start_speed_mps=self._stage_c_reference_start_speed,
                global_line_deadline_ms=float(
                    self.get_parameter("stage_c_global_line_deadline_ms").value
                ),
                clearance_margin_m=self._stage_c_clearance_margin,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            global_points = np.asarray(
                [
                    (point.x, point.y, point.target_speed_mps)
                    for point in adapter.global_result.trajectory.points
                ],
                dtype=np.float64,
            )
            extension_distance = 0.0
            extension_count = 1
            lookahead_buffer_m = max(
                self._lookahead,
                self._stage_b_maximum_speed * self._lookahead_time_s,
            ) + 1.0
            while extension_distance < lookahead_buffer_m and extension_count < len(
                global_points
            ):
                extension_distance += float(
                    np.linalg.norm(
                        global_points[extension_count, :2]
                        - global_points[extension_count - 1, :2]
                    )
                )
                extension_count += 1
            if len(global_points) > 1:
                global_points = np.vstack(
                    (global_points, global_points[:extension_count])
                )
            if self._global_path_file is not None:
                for point in global_points:
                    self._global_path_file.write(
                        f"{point[0]:.6f},{point[1]:.6f},{point[2]:.6f}\n"
                    )
                self._global_path_file.flush()
            with self._lock:
                self._stage_c_adapter = adapter
                self._stage_c_global_world_path = global_points
                self._stage_c_setup_time_ms = elapsed_ms
                self._lap_started_wall_time = time.monotonic()
            self.get_logger().info(
                "Stage C ready before lap 1; lap 1 remains on Stage A + B: "
                f"{adapter.setup_diagnostics} reference_start_speed_mps="
                f"{adapter.reference_start_speed_mps:.2f} setup_ms={elapsed_ms:.1f}"
            )
        except Exception as error:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self._stage_c_setup_error = str(error)
                self._stage_c_setup_time_ms = elapsed_ms
            self.get_logger().error(
                f"Stage C setup failed after {elapsed_ms:.1f} ms: {error}"
            )

    def _plan_step(self) -> None:
        if not self._planning_lock.acquire(blocking=False):
            return
        try:
            self._run_plan_step()
        finally:
            self._planning_lock.release()

    def _run_plan_step(self) -> None:
        with self._lock:
            if self._run_finished or self._finish_crossed:
                return
            if (
                self._enable_stage_c_after_clean_lap
                and self._lap_count == 0
                and self._stage_c_adapter is None
            ):
                return
            track = self._track
            state = self._state
            state_age = time.monotonic() - self._state_wall_time
            stage_c_adapter = self._stage_c_adapter if self._stage_c_active else None
        if not track or state is None or state_age > self._state_timeout:
            return

        plan_started = time.perf_counter()
        x, y, yaw, speed, stamp = state
        if stage_c_adapter is not None:
            map_state = VehicleState(
                x=x,
                y=y,
                yaw_rad=yaw,
                speed_mps=max(0.0, speed),
                timestamp_s=stamp,
                frame_id="fsds_map",
            )
            result = stage_c_adapter.plan(
                map_state,
                self._last_steering_angle,
                [
                    cone
                    for cone in track
                    if math.hypot(cone.x - x, cone.y - y) <= self._map_range
                ],
            )
            trajectory = result.trajectory
            stage = "stage_c"
            diagnostics: dict[str, Any] = result.diagnostics
        else:
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            local_cones: list[Cone] = []
            for cone in track:
                dx, dy = cone.x - x, cone.y - y
                local_x = cos_yaw * dx + sin_yaw * dy
                local_y = -sin_yaw * dx + cos_yaw * dy
                if math.hypot(local_x, local_y) <= self._map_range:
                    local_cones.append(Cone(local_x, local_y, cone.color))
            local_state = VehicleState(
                x=0.0,
                y=0.0,
                yaw_rad=0.0,
                speed_mps=max(0.0, speed),
                timestamp_s=stamp,
                frame_id="fsds_base_link",
            )
            trajectory = self._planner.plan(local_cones, local_state)
            stage = "stage_a"
            diagnostics = self._planner.last_diagnostics
        plan_compute_ms = (time.perf_counter() - plan_started) * 1000.0
        now = time.monotonic()
        with self._lock:
            self._plan_count += 1
            self._lap_plan_count += 1
            self._plan_times_ms.append(plan_compute_ms)
        if not trajectory.valid:
            with self._lock:
                self._plan_failures += 1
                self._lap_plan_failures += 1
            self._log_reason(f"planner_{trajectory.reason}")
            return

        if stage == "stage_a":
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            world_path = np.asarray(
                [
                    (
                        x + cos_yaw * point.x - sin_yaw * point.y,
                        y + sin_yaw * point.x + cos_yaw * point.y,
                        self._target_speed,
                    )
                    for point in trajectory.points
                ],
                dtype=np.float64,
            )
        else:
            world_path = np.asarray(
                [
                    (point.x, point.y, point.target_speed_mps)
                    for point in trajectory.points
                ],
                dtype=np.float64,
            )
            if (
                stage_c_adapter is not None
                and trajectory is stage_c_adapter.global_result.trajectory
            ):
                with self._lock:
                    global_world_path = self._stage_c_global_world_path
                if global_world_path is not None:
                    world_path = global_world_path.copy()
        with self._lock:
            self._world_path = world_path
            self._world_path_is_global = (
                stage == "stage_c"
                and stage_c_adapter is not None
                and trajectory is stage_c_adapter.global_result.trajectory
            )
            self._path_wall_time = now
            self._path_stage = stage
        if self._last_reason:
            self.get_logger().info(
                f"{stage} planner recovered after {self._last_reason}; "
                f"points={len(world_path)} compute_ms={plan_compute_ms:.1f}"
            )
            self._last_reason = ""
        if self._plan_count == 1 or self._plan_count % 100 == 0:
            self.get_logger().info(
                f"{stage} plan points={len(world_path)} "
                f"compute_ms={plan_compute_ms:.1f} diagnostics={diagnostics}"
            )

    def _control_step(self) -> None:
        now = time.monotonic()
        with self._lock:
            state = self._state
            control_speed = self._filtered_speed_mps
            state_age = now - self._state_wall_time
            world_path = None if self._world_path is None else self._world_path.copy()
            world_path_is_global = self._world_path_is_global
            global_stage_c_path = (
                None
                if self._stage_c_global_world_path is None
                else self._stage_c_global_world_path.copy()
            )
            path_age = now - self._path_wall_time
            path_stage = self._path_stage
            lap_distance = self._lap_distance
            lap_count = self._lap_count
            lap_event_pending = self._lap_event_pending
            finish_crossed = self._finish_crossed
            run_finished = self._run_finished
            elapsed = now - self._lap_started_wall_time
            stage_c_preflight = (
                self._enable_stage_c_after_clean_lap
                and lap_count == 0
                and self._stage_c_adapter is None
            )
            stage_c_setup_error = self._stage_c_setup_error

        if run_finished:
            self._publish_command(0.0, 0.0, 1.0)
            return
        if stage_c_preflight:
            if stage_c_setup_error:
                self._finish_run(False, f"stage_c_setup_failed:{stage_c_setup_error}")
                self._publish_command(0.0, 0.0, 1.0)
                return
            self._publish_command(0.0, 0.0, 1.0)
            self._record_pose(
                state,
                lap_distance,
                math.nan,
                0.0,
                0.0,
                1.0,
                "stage_c_preflight_wait",
                control_speed,
                0.0,
                "stage_c_preflight",
                lap_count + 1,
            )
            return
        if lap_event_pending:
            self._handle_lap_event(state)
            with self._lock:
                if self._run_finished:
                    self._publish_command(0.0, 0.0, 1.0)
                    return
                lap_count = self._lap_count
                lap_distance = self._lap_distance
                finish_crossed = self._finish_crossed
                path_stage = self._path_stage
                global_stage_c_path = (
                    None
                    if self._stage_c_global_world_path is None
                    else self._stage_c_global_world_path.copy()
                )
        if elapsed > self._lap_timeout:
            self._finish_run(False, "lap_timeout")
            self._publish_command(0.0, 0.0, 1.0)
            return
        if state is None or state_age > self._state_timeout:
            self._stop("stale_odometry")
            return
        if finish_crossed:
            self._control_finish_target(state, control_speed, lap_distance)
            return
        if world_path is None or path_age > self._path_timeout:
            if path_stage == "stage_c" and global_stage_c_path is not None:
                # C1 was prevalidated for the full lap. Continue that verified
                # reference while a short C2 horizon is being replanned.
                world_path = global_stage_c_path
                world_path_is_global = True
            else:
                self._stop("no_fresh_valid_stage_a_path")
                return

        x, y, yaw, speed, _ = state
        if control_speed is None:
            control_speed = speed
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        lookahead_m = max(
            self._lookahead, max(0.0, control_speed) * self._lookahead_time_s
        )

        def find_target(
            path: np.ndarray, prefer_latest_seam: bool = False
        ) -> tuple[np.ndarray, np.ndarray, int, int, float, bool]:
            dx, dy = path[:, 0] - x, path[:, 1] - y
            local_x = cos_yaw * dx + sin_yaw * dy
            local_y = -sin_yaw * dx + cos_yaw * dy
            distances = np.hypot(local_x, local_y)
            nearest = int(np.argmin(distances))
            if prefer_latest_seam and len(path) > 1:
                # C1 is a closed route, so crossings and its repeated seam
                # can have several equally near points. Choose the nearest
                # point whose route tangent agrees with the car's heading,
                # then prefer the later copy when the seam ties.
                tangent = np.roll(path[:, :2], -1, axis=0) - np.roll(
                    path[:, :2], 1, axis=0
                )
                tangent_yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
                aligned = (
                    (np.cos(tangent_yaw - yaw) >= 0.35)
                    & (local_x >= -0.25)
                    & (
                        distances
                        <= max(
                            5.0,
                            min(15.0, float(distances[nearest]) + 2.0 * lookahead_m),
                        )
                    )
                )
                candidates = np.flatnonzero(aligned)
                if candidates.size:
                    candidate_distances = distances[candidates]
                    best_distance = float(np.min(candidate_distances))
                    near_best = candidates[candidate_distances <= best_distance + 0.05]
                    nearest = int(near_best[-1])
            target_index = nearest
            accumulated = 0.0
            lookahead_found = False
            for index in range(nearest + 1, len(path)):
                accumulated += float(
                    np.linalg.norm(path[index, :2] - path[index - 1, :2])
                )
                target_index = index
                if accumulated >= lookahead_m:
                    lookahead_found = True
                    break
            target_x = float(local_x[target_index])
            target_y = float(local_y[target_index])
            return (
                local_x,
                local_y,
                nearest,
                target_index,
                math.hypot(target_x, target_y),
                lookahead_found,
            )

        local_x, local_y, nearest, target_index, target_distance, lookahead_found = (
            find_target(world_path, world_path_is_global)
        )
        target_x, target_y = float(local_x[target_index]), float(local_y[target_index])
        if (
            path_stage == "stage_c"
            and global_stage_c_path is not None
            and (not lookahead_found or target_distance < 0.1 or target_x <= 0.0)
        ):
            world_path = global_stage_c_path
            world_path_is_global = True
            local_x, local_y, nearest, target_index, target_distance, lookahead_found = (
                find_target(world_path, True)
            )
            target_x, target_y = float(local_x[target_index]), float(local_y[target_index])
        if target_distance < 0.1 or target_x <= 0.0:
            self._stop("invalid_pure_pursuit_target")
            return

        steering_angle = math.atan2(
            2.0 * self._wheelbase * target_y,
            target_distance * target_distance,
        )
        steering_angle = max(
            -self._maximum_steering,
            min(self._maximum_steering, steering_angle),
        )
        max_steering_step = 1.2 / float(
            self.get_parameter("control_frequency_hz").value
        )
        steering_angle = max(
            self._last_steering_angle - max_steering_step,
            min(self._last_steering_angle + max_steering_step, steering_angle),
        )
        self._last_steering_angle = steering_angle
        steering = self._steering_sign * steering_angle / self._maximum_steering

        speed_preview_m = max(
            0.6, max(0.0, control_speed) * self._speed_preview_time_s
        )
        speed_target_index = nearest
        speed_accumulated = 0.0
        for index in range(nearest + 1, len(world_path)):
            speed_accumulated += float(
                np.linalg.norm(world_path[index, :2] - world_path[index - 1, :2])
            )
            speed_target_index = index
            if speed_accumulated >= speed_preview_m:
                break
        target_speed = float(world_path[speed_target_index, 2])
        with self._lock:
            path_stage = self._path_stage
        if path_stage == "stage_a":
            target_speed = self._target_speed
        with self._lock:
            lap_start = self._lap_cycle_start
            prior_laps = tuple(self._lap_records)
            current_lap = self._lap_count + 1
        if (
            self._stop_after_finish_gate
            and current_lap == self._lap_count_target
            and lap_start is not None
            and prior_laps
        ):
            lap_length = sum(float(row["distance_m"]) for row in prior_laps) / len(prior_laps)
            finish_remaining = self._finish_remaining_m(
                lap_distance, lap_length, lap_start
            )
            terminal_speed = math.sqrt(
                max(0.0, 2.0 * self._terminal_decel * finish_remaining)
            )
            target_speed = min(target_speed, terminal_speed)
        observed_speed = max(speed, control_speed)
        # A broad deadband plus a purely proportional pedal command let the
        # car settle well below Stage B's target when the profile was around
        # walking speed. Keep the command smooth, but provide enough minimum
        # throttle to overcome FSDS drivetrain drag and climb back onto the
        # safe profile instead of cruising permanently under it.
        speed_deadband = 0.20
        if speed >= 0.6:
            self._launch_assist_complete = True
        if not self._launch_assist_complete:
            # FSDS needs a brief breakaway push from rest; keep it limited to
            # the launch so the normal speed loop can avoid the initial surge.
            throttle = 0.25
            brake = 0.0
        elif observed_speed < target_speed - speed_deadband:
            speed_error = target_speed - observed_speed - speed_deadband
            throttle = min(0.14, 0.04 + 0.20 * speed_error)
            brake = 0.0
        elif observed_speed > target_speed + speed_deadband:
            throttle = 0.0
            brake = min(0.25, 0.25 * (observed_speed - target_speed - speed_deadband))
        else:
            throttle = 0.0
            brake = 0.0
        self._publish_command(throttle, steering, brake)
        path_error = math.hypot(float(local_x[nearest]), float(local_y[nearest]))
        with self._lock:
            self._lap_speed_samples.append(float(speed))
            stage = self._path_stage
            self._last_stop_command_reason = ""
        self._record_pose(
            state,
            lap_distance,
            path_error,
            steering,
            throttle,
            brake,
            "tracking",
            control_speed,
            target_speed,
            stage,
            lap_count + 1,
        )

        if now - self._last_report_wall_time >= 2.0:
            self.get_logger().info(
                f"TRACKING lap={lap_count + 1}/{self._lap_count_target} "
                f"stage={stage} lap_distance={lap_distance:.1f}m "
                f"speed={speed:.2f}m/s filtered={control_speed:.2f}m/s "
                f"target={target_speed:.2f}m/s cap={self._stage_b_maximum_speed:.1f}m/s "
                f"path_error={path_error:.2f}m lookahead={lookahead_m:.2f}m "
                f"steering={steering:.3f} "
                f"planner_age={path_age:.2f}s"
            )
            self._last_report_wall_time = now

    def _handle_lap_event(
        self, state: tuple[float, float, float, float, float] | None
    ) -> None:
        with self._lock:
            if not self._lap_event_pending:
                return
            lap_number = self._lap_count + 1
            lap_distance = self._lap_distance
            lap_elapsed = time.monotonic() - self._lap_started_wall_time
            cone_start = self._lap_cone_start_count
            cone_end = self._cone_doo_total
            cone_delta = (
                None if cone_start is None or cone_end is None else cone_end - cone_start
            )
            safety_stops = self._lap_safety_stops
            plan_count = self._lap_plan_count
            plan_failures = self._lap_plan_failures
            speeds = tuple(self._lap_speed_samples)
            stage = "stage_c" if self._stage_c_active else "stage_a"
            self._lap_event_pending = False
        clean = (
            lap_distance >= self._lap_minimum_distance
            and safety_stops == 0
            and cone_delta == 0
        )
        reasons = []
        if lap_distance < self._lap_minimum_distance:
            reasons.append("lap_too_short")
        if safety_stops:
            reasons.append(f"safety_stops={safety_stops}")
        if cone_delta is None:
            reasons.append("cone_counter_unavailable")
        elif cone_delta != 0:
            reasons.append(f"cone_doo_delta={cone_delta}")
        speed_mean = float(np.mean(speeds)) if speeds else math.nan
        speed_std = float(np.std(speeds)) if speeds else math.nan
        speed_p90 = float(np.percentile(speeds, 90)) if speeds else math.nan
        speed_max = float(np.max(speeds)) if speeds else math.nan
        lap_record = {
            "lap": lap_number,
            "stage": stage,
            "clean": clean,
            "reasons": ";".join(reasons),
            "distance_m": lap_distance,
            "elapsed_s": lap_elapsed,
            "mean_speed_mps": speed_mean,
            "speed_std_mps": speed_std,
            "p90_speed_mps": speed_p90,
            "max_speed_mps": speed_max,
            "plans": plan_count,
            "plan_failures": plan_failures,
            "safety_stops": safety_stops,
            "cone_doo_start": "" if cone_start is None else cone_start,
            "cone_doo_end": "" if cone_end is None else cone_end,
            "cone_doo_delta": "" if cone_delta is None else cone_delta,
            "finish_stop_offset_m": "",
            "finish_clearance_after_gate_m": "",
        }
        with self._lock:
            self._lap_records.append(lap_record)
            self._lap_count = lap_number
            self._last_lap_distance = lap_distance

        self.get_logger().info(
            f"LAP_COMPLETE lap={lap_number}/{self._lap_count_target} clean={clean} "
            f"stage={stage} distance_m={lap_distance:.2f} elapsed_s={lap_elapsed:.2f} "
            f"mean_speed_mps={speed_mean:.2f} speed_std_mps={speed_std:.2f} "
            f"p90_speed_mps={speed_p90:.2f} max_speed_mps={speed_max:.2f} "
            f"cone_doo_delta={cone_delta} plan_failures={plan_failures} "
            f"reasons={'|'.join(reasons) or 'none'}"
        )

        if lap_number == 1 and self._enable_stage_c_after_clean_lap:
            if not clean:
                self._finish_run(False, "lap_1_not_clean:" + ("|".join(reasons) or "unknown"))
                return
            if self._stage_c_adapter is None:
                setup_reason = self._stage_c_setup_error or "stage_c_setup_not_ready"
                self._finish_run(False, f"stage_c_setup_failed:{setup_reason}")
                return
            self._stage_c_adapter.mppi.reset()
            with self._lock:
                self._stage_c_active = True
                self._first_lap_clean = True
            self.get_logger().info(
                "Lap 1 passed the clean-lap gate; Stage C global racing line and "
                "reactive MPPI with Stage B speed profiles are active for lap 2."
            )
        elif lap_number == 1:
            with self._lock:
                self._first_lap_clean = clean

        if lap_number >= self._lap_count_target:
            if self._stop_after_finish_gate:
                with self._lock:
                    self._finish_crossed = True
                if self._finish_target is None:
                    self._finish_run(False, "finish_gate_target_unavailable")
                else:
                    self.get_logger().info(
                        f"Final lap gate reached; continuing to stop target "
                        f"({self._finish_target[0]:.2f}, {self._finish_target[1]:.2f})"
                    )
                return
            self._finish_run(True, "lap_completed")
            return

        if state is None:
            self._finish_run(False, "lap_transition_missing_state")
            return
        with self._lock:
            # Keep the original start/finish anchor fixed. Re-anchoring to the
            # first point inside the radius accumulates up to 5 m of drift on
            # every lap and moves the final stop away from the orange gate.
            self._lap_cycle_start = (state[0], state[1], state[2])
            self._lap_distance = 0.0
            self._lap_started_wall_time = time.monotonic()
            self._lap_plan_count = 0
            self._lap_plan_failures = 0
            self._lap_safety_stops = 0
            self._lap_speed_samples.clear()
            self._lap_cone_start_count = self._cone_doo_total
        self._update_finish_gate()

    def _finish_remaining_m(
        self,
        lap_distance: float,
        lap_length_m: float,
        lap_start: tuple[float, float, float],
    ) -> float:
        with self._lock:
            target = self._finish_target
            forward = self._finish_forward
        if target is None or forward is None:
            return math.inf
        offset = (target[0] - lap_start[0]) * forward[0] + (
            target[1] - lap_start[1]
        ) * forward[1]
        return max(0.0, lap_length_m - lap_distance + offset)

    def _control_finish_target(
        self,
        state: tuple[float, float, float, float, float],
        control_speed: float | None,
        lap_distance: float,
    ) -> None:
        with self._lock:
            target = self._finish_target
            center = self._finish_gate_center
            forward = self._finish_forward
            lap_count = self._lap_count
        if target is None or forward is None:
            self._finish_run(False, "finish_gate_target_unavailable")
            self._publish_command(0.0, 0.0, 1.0)
            return

        x, y, yaw, speed, _ = state
        measured = max(speed, speed if control_speed is None else control_speed)
        dx, dy = target[0] - x, target[1] - y
        remaining = dx * forward[0] + dy * forward[1]
        target_distance = math.hypot(dx, dy)
        if target_distance < self._finish_stop_tolerance and measured <= 0.25:
            self._terminal_stop_commanded = True
            self._publish_command(0.0, 0.0, 1.0)
            self._record_pose(
                state, lap_distance, target_distance, 0.0, 0.0, 1.0,
                "finish_stopped", measured, 0.0, "finish_stop", lap_count,
            )
            with self._lock:
                self._lap_speed_samples.append(float(speed))
                if self._lap_records:
                    final_lap = self._lap_records[-1]
                    final_lap["distance_m"] = lap_distance
                    final_lap["elapsed_s"] = time.monotonic() - self._lap_started_wall_time
                    samples = self._lap_speed_samples
                    if samples:
                        final_lap["mean_speed_mps"] = float(np.mean(samples))
                        final_lap["speed_std_mps"] = float(np.std(samples))
                        final_lap["p90_speed_mps"] = float(np.percentile(samples, 90))
                        final_lap["max_speed_mps"] = float(np.max(samples))
                    final_lap["finish_stop_offset_m"] = target_distance
                    finish_projection = (
                        (x - center[0]) * forward[0]
                        + (y - center[1]) * forward[1]
                    ) if center is not None else math.nan
                    clearance = (
                        finish_projection
                        - 0.5 * self._vehicle_length
                        - self._cone_radius
                        if math.isfinite(finish_projection)
                        else math.nan
                    )
                    final_lap["finish_clearance_after_gate_m"] = clearance
                    if (
                        self._finish_target_source != "orange_big_gate"
                        or not math.isfinite(clearance)
                        or clearance < self._finish_clearance - 0.05
                        or target_distance > 0.35
                    ):
                        final_lap["clean"] = False
                        final_lap["reasons"] = (
                            str(final_lap["reasons"]) + ";finish_gate_stop_not_verified"
                        ).strip(";")
                    cone_end = self._cone_doo_total
                    cone_start = final_lap["cone_doo_start"]
                    if cone_start != "" and cone_end is not None:
                        final_lap["cone_doo_end"] = cone_end
                        final_lap["cone_doo_delta"] = cone_end - int(cone_start)
                        if cone_end != int(cone_start):
                            final_lap["clean"] = False
                            final_lap["reasons"] = (
                                str(final_lap["reasons"]) + ";cone_doo_delta_changed_at_stop"
                            ).strip(";")
                    self._last_lap_distance = lap_distance
            self._finish_run(True, "finish_gate_stop")
            return

        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        steering_angle = math.atan2(
            2.0 * self._wheelbase * local_y,
            max(target_distance * target_distance, 0.01),
        )
        steering_angle = max(
            -self._maximum_steering,
            min(self._maximum_steering, steering_angle),
        )
        max_steering_step = 1.2 / float(
            self.get_parameter("control_frequency_hz").value
        )
        steering_angle = max(
            self._last_steering_angle - max_steering_step,
            min(self._last_steering_angle + max_steering_step, steering_angle),
        )
        self._last_steering_angle = steering_angle
        steering = self._steering_sign * steering_angle / self._maximum_steering
        target_speed = min(
            self._stage_b_maximum_speed,
            math.sqrt(
                max(0.0, 2.0 * self._terminal_decel * max(remaining, 0.0))
            ),
        )
        if remaining <= 0.0:
            throttle, brake = 0.0, 1.0
        elif measured > target_speed + 0.25:
            throttle, brake = 0.0, min(0.25, 0.25 * (measured - target_speed))
        elif measured < target_speed - 0.15:
            # The finish target can be several meters beyond the lap seam.
            # Maintain a low, bounded drive command so drag does not strand
            # the car before it reaches the requested gate clearance.
            throttle = min(0.10, 0.35 * (target_speed - measured - 0.15))
            brake = 0.0
        else:
            throttle, brake = 0.0, 0.0
        self._publish_command(throttle, steering, brake)
        with self._lock:
            self._lap_speed_samples.append(float(speed))
        self._record_pose(
            state,
            lap_distance,
            target_distance,
            steering,
            throttle,
            brake,
            "finish_approach",
            measured,
            target_speed,
            "finish_stop",
            lap_count,
        )
        if time.monotonic() - self._last_report_wall_time >= 2.0:
            self.get_logger().info(
                f"FINISH_APPROACH remaining_m={remaining:.2f} "
                f"distance_to_target_m={target_distance:.2f} "
                f"speed={speed:.2f}m/s target={target_speed:.2f}m/s"
            )
            self._last_report_wall_time = time.monotonic()

    def _publish_command(self, throttle: float, steering: float, brake: float) -> None:
        command = ControlCommand()
        command.header.stamp = self.get_clock().now().to_msg()
        command.throttle = float(throttle)
        command.steering = float(steering)
        command.brake = float(brake)
        self._command_pub.publish(command)

    def _stop(self, reason: str) -> None:
        self._publish_command(0.0, 0.0, 1.0)
        with self._lock:
            self._stop_reason = reason
            if (
                reason != self._last_stop_command_reason
                and (self._lap_distance >= 5.0 or (self._state is not None and self._state[3] >= 0.5))
            ):
                self._lap_safety_stops += 1
                self._last_stop_command_reason = reason
            state = self._state
            lap_distance = self._lap_distance
            lap = self._lap_count + 1
            stage = self._path_stage
        self._log_reason(reason)
        self._record_pose(
            state, lap_distance, math.nan, 0.0, 0.0, 1.0,
            reason, stage=stage, lap=lap,
        )

    def _finish_run(self, completed: bool, reason: str) -> None:
        with self._lock:
            if self._run_finished:
                return
            self._run_finished = True
            self._stop_reason = reason
        self.get_logger().info(
            f"RUN_FINISHED completed={completed} laps={self._lap_count}/"
            f"{self._lap_count_target} reason={reason}"
        )
        self._write_metrics()

    def _log_reason(self, reason: str) -> None:
        if reason != self._last_reason:
            self.get_logger().warn(reason)
            self._last_reason = reason

    def _record_pose(
        self,
        state: tuple[float, float, float, float, float] | None,
        lap_distance: float,
        path_error: float,
        steering: float,
        throttle: float,
        brake: float,
        status: str,
        control_speed: float | None = None,
        target_speed: float | None = None,
        stage: str = "",
        lap: int | None = None,
    ) -> None:
        if self._poses_writer is None or state is None:
            return
        self._poses_writer.writerow(
            (
                f"{time.monotonic() - self._run_started_wall_time:.3f}",
                "" if lap is None else lap,
                stage,
                *(f"{value:.5f}" for value in state[:4]),
                f"{(state[3] if control_speed is None else control_speed):.5f}",
                "" if target_speed is None else f"{target_speed:.5f}",
                f"{lap_distance:.3f}",
                f"{path_error:.4f}" if math.isfinite(path_error) else "",
                f"{steering:.5f}",
                f"{throttle:.4f}",
                f"{brake:.4f}",
                status,
            )
        )
        if int(time.monotonic()) % 2 == 0:
            self._poses_file.flush()

    def close_run(self) -> None:
        if rclpy.ok():
            try:
                self._publish_command(0.0, 0.0, 1.0)
                time.sleep(0.05)
                self._publish_command(0.0, 0.0, 1.0)
            except rclpy.exceptions.RCLError:
                pass
        if self._poses_file is not None and not self._poses_file.closed:
            self._poses_file.flush()
            self._poses_file.close()
        if self._cone_events_file is not None and not self._cone_events_file.closed:
            self._cone_events_file.flush()
            self._cone_events_file.close()
        if self._track_file is not None and not self._track_file.closed:
            self._track_file.flush()
            self._track_file.close()
        if self._global_path_file is not None and not self._global_path_file.closed:
            self._global_path_file.flush()
            self._global_path_file.close()
        self._write_metrics()

    def _write_metrics(self) -> None:
        if self._metrics_written:
            return
        output_dir = str(self.get_parameter("run_output_dir").value)
        if not output_dir:
            self._metrics_written = True
            return
        with self._lock:
            cone_doo_count = (
                None if self._cone_doo_count is None else self._cone_doo_total
            )
            cone_doo_resets = self._cone_doo_resets
            records = [dict(record) for record in self._lap_records]
            run_finished = self._run_finished
            stop_reason = self._stop_reason
            lap_count = self._lap_count
            lap_distance = self._lap_distance
            stage_c_error = self._stage_c_setup_error
            stage_c_setup_ms = self._stage_c_setup_time_ms
            finish_center = self._finish_gate_center
            finish_forward = self._finish_forward
            finish_target = self._finish_target
            finish_source = self._finish_target_source
            state = self._state
            safety_stops = self._lap_safety_stops
            last_lap_distance = self._last_lap_distance
        elapsed = time.monotonic() - self._run_started_wall_time
        average_ms = (
            sum(self._plan_times_ms) / len(self._plan_times_ms)
            if self._plan_times_ms
            else math.nan
        )
        maximum_ms = max(self._plan_times_ms) if self._plan_times_ms else math.nan
        outcome = "lap_completed" if run_finished and stop_reason in {
            "lap_completed", "finish_gate_stop"
        } else "stopped"
        later_means = [
            float(record["mean_speed_mps"])
            for record in records
            if int(record["lap"]) in range(2, max(2, self._lap_count_target))
            and math.isfinite(float(record["mean_speed_mps"]))
        ]
        lap_speed_spread = (
            max(later_means) - min(later_means) if len(later_means) >= 2 else math.nan
        )
        finish_offset = math.nan
        finish_clearance = math.nan
        if (
            self._stop_after_finish_gate
            and stop_reason == "finish_gate_stop"
            and state is not None
            and finish_center is not None
            and finish_forward is not None
        ):
            finish_projection = (state[0] - finish_center[0]) * finish_forward[0] + (
                state[1] - finish_center[1]
            ) * finish_forward[1]
            finish_clearance = (
                finish_projection - 0.5 * self._vehicle_length - self._cone_radius
            )
        if (
            self._stop_after_finish_gate
            and stop_reason == "finish_gate_stop"
            and state is not None
            and finish_target is not None
        ):
            finish_offset = math.hypot(
                state[0] - finish_target[0], state[1] - finish_target[1]
            )
        run_clean = (
            outcome == "lap_completed"
            and len(records) >= self._lap_count_target
            and all(bool(record["clean"]) for record in records[: self._lap_count_target])
        )
        if self._stop_after_finish_gate:
            run_clean = (
                run_clean
                and finish_source == "orange_big_gate"
                and math.isfinite(finish_clearance)
                and finish_clearance >= self._finish_clearance - 0.05
                and math.isfinite(finish_offset)
                and finish_offset <= 0.35
            )
        with open(
            os.path.join(output_dir, "metrics.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as metrics_file:
            writer = csv.writer(metrics_file)
            writer.writerow(
                (
                    "outcome",
                    "stop_reason",
                    "target_laps",
                    "completed_laps",
                    "all_laps_clean",
                    "elapsed_s",
                    "lap_distance_m",
                    "last_lap_distance_m",
                    "cone_count",
                    "cone_doo_counter",
                    "cone_counter_resets",
                    "plans",
                    "plan_failures",
                    "mean_plan_ms",
                    "max_plan_ms",
                    "stage_c_setup_ms",
                    "stage_c_setup_error",
                    "safety_stops_current_lap",
                    "finish_target_source",
                    "finish_gate_target_x_m",
                    "finish_gate_target_y_m",
                    "finish_stop_offset_m",
                    "finish_clearance_after_gate_m",
                    "lap2_to_penultimate_mean_speed_spread_mps",
                )
            )
            writer.writerow(
                (
                    outcome,
                    stop_reason,
                    self._lap_count_target,
                    lap_count,
                    run_clean,
                    f"{elapsed:.2f}",
                    f"{lap_distance:.2f}",
                    "" if last_lap_distance is None else f"{last_lap_distance:.2f}",
                    len(self._track),
                    "" if cone_doo_count is None else cone_doo_count,
                    cone_doo_resets,
                    self._plan_count,
                    self._plan_failures,
                    f"{average_ms:.3f}" if math.isfinite(average_ms) else "",
                    f"{maximum_ms:.3f}" if math.isfinite(maximum_ms) else "",
                    "" if stage_c_setup_ms is None else f"{stage_c_setup_ms:.3f}",
                    stage_c_error,
                    safety_stops,
                    finish_source,
                    "" if finish_target is None else f"{finish_target[0]:.3f}",
                    "" if finish_target is None else f"{finish_target[1]:.3f}",
                    f"{finish_offset:.3f}" if math.isfinite(finish_offset) else "",
                    f"{finish_clearance:.3f}" if math.isfinite(finish_clearance) else "",
                    f"{lap_speed_spread:.3f}" if math.isfinite(lap_speed_spread) else "",
                )
            )
        with open(
            os.path.join(output_dir, "laps.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as laps_file:
            if records:
                fields = tuple(records[0])
                writer = csv.DictWriter(laps_file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        self._metrics_written = True


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = FsdsStageAFollower()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        executor.shutdown()
        node.close_run()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
