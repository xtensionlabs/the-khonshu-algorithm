"""Profile-driven EUFS follower with lap monitoring and trace capture."""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path as FilePath

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from eufs_msgs.msg import CanState, ConeArrayWithCovariance
from eufs_msgs.srv import SetCanState
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray, String


def _yaw_from_quaternion(rotation) -> float:
    return math.atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
    )


def _stamp_seconds(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class EufsPurePursuit(Node):
    """Follow the Stage B path and stop on stale or invalid input."""

    def __init__(self) -> None:
        super().__init__("khonshu_eufs_stage_b_follower")
        self.declare_parameter("trajectory_topic", "/khonshu/trajectory")
        self.declare_parameter("state_topic", "/ground_truth/odom")
        self.declare_parameter("command_topic", "/cmd")
        self.declare_parameter("status_topic", "/khonshu/control/status")
        self.declare_parameter("wheelbase_m", 1.55)
        self.declare_parameter("lookahead_m", 1.6)
        self.declare_parameter("lookahead_time_s", 0.4)
        self.declare_parameter("speed_preview_m", 0.6)
        self.declare_parameter("speed_preview_time_s", 0.3)
        self.declare_parameter("maximum_steering_angle_rad", 0.45)
        self.declare_parameter("path_timeout_s", 0.8)
        self.declare_parameter("state_timeout_s", 0.5)
        self.declare_parameter("lap_detection_enabled", True)
        self.declare_parameter("lap_start_radius_m", 1.5)
        self.declare_parameter("trajectory_start_tolerance_m", 8.0)
        self.declare_parameter("minimum_lap_distance_m", 20.0)
        self.declare_parameter("lap_timeout_s", 120.0)
        self.declare_parameter("lap_count_target", 1)
        self.declare_parameter("enable_stage_c_after_clean_lap", False)
        self.declare_parameter("lap_event_topic", "/khonshu/control/lap_event")
        self.declare_parameter("cones_topic", "/ground_truth/cones")
        self.declare_parameter("vehicle_length_m", 2.4)
        self.declare_parameter("vehicle_width_m", 1.4)
        self.declare_parameter("cone_radius_m", 0.15)
        self.declare_parameter("control_frequency_hz", 20.0)
        self.declare_parameter("run_output_dir", "")

        self._wheelbase = float(self.get_parameter("wheelbase_m").value)
        self._lookahead = float(self.get_parameter("lookahead_m").value)
        self._lookahead_time_s = float(self.get_parameter("lookahead_time_s").value)
        self._speed_preview = float(self.get_parameter("speed_preview_m").value)
        self._speed_preview_time_s = float(
            self.get_parameter("speed_preview_time_s").value
        )
        self._maximum_steering = float(
            self.get_parameter("maximum_steering_angle_rad").value
        )
        self._path_timeout = float(self.get_parameter("path_timeout_s").value)
        self._state_timeout = float(self.get_parameter("state_timeout_s").value)
        self._lap_enabled = bool(self.get_parameter("lap_detection_enabled").value)
        self._lap_radius = float(self.get_parameter("lap_start_radius_m").value)
        self._trajectory_start_tolerance = float(
            self.get_parameter("trajectory_start_tolerance_m").value
        )
        self._minimum_lap_distance = float(
            self.get_parameter("minimum_lap_distance_m").value
        )
        self._lap_timeout = float(self.get_parameter("lap_timeout_s").value)
        self._lap_count_target = int(self.get_parameter("lap_count_target").value)
        self._enable_stage_c_after_clean_lap = bool(
            self.get_parameter("enable_stage_c_after_clean_lap").value
        )
        self._vehicle_length = float(self.get_parameter("vehicle_length_m").value)
        self._vehicle_width = float(self.get_parameter("vehicle_width_m").value)
        self._cone_radius = float(self.get_parameter("cone_radius_m").value)
        frequency = float(self.get_parameter("control_frequency_hz").value)
        for name, value in (
            ("wheelbase_m", self._wheelbase),
            ("lookahead_m", self._lookahead),
            ("lookahead_time_s", self._lookahead_time_s),
            ("speed_preview_m", self._speed_preview),
            ("speed_preview_time_s", self._speed_preview_time_s),
            ("maximum_steering_angle_rad", self._maximum_steering),
            ("path_timeout_s", self._path_timeout),
            ("state_timeout_s", self._state_timeout),
            ("lap_start_radius_m", self._lap_radius),
            ("trajectory_start_tolerance_m", self._trajectory_start_tolerance),
            ("minimum_lap_distance_m", self._minimum_lap_distance),
            ("lap_timeout_s", self._lap_timeout),
            ("control_frequency_hz", frequency),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self._lap_count_target < 1:
            raise ValueError("lap_count_target must be at least 1")
        for name, value in (
            ("vehicle_length_m", self._vehicle_length),
            ("vehicle_width_m", self._vehicle_width),
            ("cone_radius_m", self._cone_radius),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        self._trajectory_xy: list[tuple[float, float]] | None = None
        self._trajectory_speeds_mps: list[float] | None = None
        self._trajectory_stamp_s: float | None = None
        self._state: tuple[float, float, float] | None = None
        self._state_stamp_s: float | None = None
        self._start_xy: tuple[float, float] | None = None
        self._start_yaw: float | None = None
        self._last_xy: tuple[float, float] | None = None
        self._distance_m = 0.0
        self._lap_distance_m = 0.0
        self._lap_start_xy: tuple[float, float] | None = None
        self._lap_start_yaw: float | None = None
        self._lap_count = 0
        self._lap_clean = True
        self._lap_unclean_reasons: set[str] = set()
        self._lap_started = False
        self._first_lap_clean: bool | None = None
        self._awaiting_stage_c = False
        self._stage_c_ready = False
        self._stage_c_transition_failed = ""
        self._stage_c_active = False
        self._stage_c_run_failed = ""
        self._cone_xy: list[tuple[float, float]] = []
        self._collision_reported = False
        self._run_start_wall_s: float | None = None
        self._measured_speed_mps = 0.0
        self._mission_active = False
        self._mission_request_sent = False
        self._mission_request_failed = False
        self._last_stop_reason = ""
        self._last_report_wall_s = 0.0
        self._planner_status = "waiting_for_planner"
        self._finished = False
        self.lap_completed = False
        self._trace_file = None
        self._trace_writer = None
        self._trace_samples = 0
        self._track_map_written = False
        self._racing_line_written = False
        run_output_dir = str(self.get_parameter("run_output_dir").value).strip()
        self._run_output_dir = FilePath(run_output_dir) if run_output_dir else None
        if self._run_output_dir is not None:
            self._run_output_dir.mkdir(parents=True, exist_ok=True)
            self._trace_file = (self._run_output_dir / "poses.csv").open(
                "w", newline="", encoding="utf-8"
            )
            self._trace_writer = csv.writer(self._trace_file)
            self._trace_writer.writerow(
                ("sim_time_s", "lap", "stage", "x_m", "y_m", "yaw_rad", "speed_mps")
            )

        self._command_pub = self.create_publisher(
            AckermannDriveStamped,
            self.get_parameter("command_topic").value,
            10,
        )
        self._status_pub = self.create_publisher(
            String,
            self.get_parameter("status_topic").value,
            10,
        )
        self._lap_event_pub = self.create_publisher(
            String,
            self.get_parameter("lap_event_topic").value,
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            self.get_parameter("trajectory_topic").value,
            self._on_trajectory,
            10,
        )
        self.create_subscription(
            Odometry,
            self.get_parameter("state_topic").value,
            self._on_state,
            10,
        )
        self.create_subscription(
            CanState,
            "/ros_can/state",
            self._on_can_state,
            10,
        )
        self.create_subscription(
            String,
            "/khonshu/debug/status",
            self._on_planner_status,
            10,
        )
        self.create_subscription(
            ConeArrayWithCovariance,
            self.get_parameter("cones_topic").value,
            self._on_cones,
            10,
        )
        self.create_subscription(
            ConeArrayWithCovariance,
            "/ground_truth/track",
            self._on_track_map,
            1,
        )
        self.create_subscription(
            Path,
            "/khonshu/racing_line",
            self._on_stage_c_racing_line,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._mission_client = self.create_client(SetCanState, "/ros_can/set_mission")
        self.create_timer(1.0 / frequency, self._control_tick)
        self.get_logger().info(
            "Stage B follower armed: path-profile velocity commands, stale input stops, "
            f"lap detection={'on' if self._lap_enabled else 'off'}"
        )

    @property
    def finished(self) -> bool:
        return self._finished

    def _on_trajectory(self, msg: Float64MultiArray) -> None:
        self._trajectory_xy = None
        self._trajectory_speeds_mps = None
        self._trajectory_stamp_s = None
        if len(msg.layout.dim) != 2:
            return
        point_dimension, field_dimension = msg.layout.dim
        fields = point_dimension.label.split(":")
        if (
            len(fields) != 3
            or fields[0] != "khonshu_stage_b_trajectory_v1"
            or field_dimension.label != "x_m,y_m,target_speed_mps"
        ):
            return
        try:
            stamp_s = float(int(fields[1])) + float(int(fields[2])) * 1e-9
            values = [float(value) for value in msg.data]
        except (TypeError, ValueError, OverflowError):
            return
        if (
            not math.isfinite(stamp_s)
            or point_dimension.size < 0
            or point_dimension.stride != point_dimension.size * 3
            or field_dimension.size != 3
            or field_dimension.stride != 3
            or msg.layout.data_offset != 0
            or len(values) != point_dimension.size * 3
            or not all(math.isfinite(value) for value in values)
        ):
            return
        rows = [values[index : index + 3] for index in range(0, len(values), 3)]
        points = [(row[0], row[1]) for row in rows]
        speeds = [row[2] for row in rows]
        if not all(speed >= 0.0 for speed in speeds):
            return
        self._trajectory_xy = points
        self._trajectory_speeds_mps = speeds
        self._trajectory_stamp_s = stamp_s

    def _on_state(self, msg: Odometry) -> None:
        stamp_s = _stamp_seconds(msg.header.stamp)
        position = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))
        yaw = _yaw_from_quaternion(msg.pose.pose.orientation)
        self._state = (position[0], position[1], yaw)
        self._state_stamp_s = stamp_s
        velocity = msg.twist.twist.linear
        self._measured_speed_mps = math.hypot(float(velocity.x), float(velocity.y))
        if self._trace_writer is not None:
            stage = "stage_c" if self._stage_c_active else "stage_a"
            lap = min(self._lap_count + 1, self._lap_count_target)
            self._trace_writer.writerow(
                (
                    f"{stamp_s:.9f}",
                    lap,
                    stage,
                    f"{position[0]:.6f}",
                    f"{position[1]:.6f}",
                    f"{yaw:.6f}",
                    f"{self._measured_speed_mps:.6f}",
                )
            )
            self._trace_samples += 1
            if self._trace_samples % 50 == 0:
                self._trace_file.flush()

        if self._start_xy is None:
            self._start_xy = position
            self._start_yaw = yaw
            self._lap_start_xy = position
            self._lap_start_yaw = yaw
            self._last_xy = position
            self._run_start_wall_s = time.monotonic()
            self.get_logger().info(
                f"Lap monitor start x={position[0]:.2f} y={position[1]:.2f} yaw={yaw:.2f}"
            )
        elif self._last_xy is not None:
            moved = math.hypot(
                position[0] - self._last_xy[0],
                position[1] - self._last_xy[1],
            )
            self._distance_m += moved
            self._lap_distance_m += moved
            self._last_xy = position
        if self._lap_started:
            self._check_cone_clearance(position, yaw)

    def _on_can_state(self, msg: CanState) -> None:
        was_active = self._mission_active
        self._mission_active = msg.as_state == CanState.AS_DRIVING
        if self._mission_active and not was_active:
            self.get_logger().info("EUFS state machine enabled trackdrive control")
        elif msg.as_state in (CanState.AS_EMERGENCY_BRAKE, CanState.AS_FINISHED):
            self._mission_request_failed = True
            self._mark_lap_unclean(f"eufs_state_{msg.as_state}")
            self.get_logger().error(f"EUFS state machine stopped the car: AS state={msg.as_state}")

    def _on_planner_status(self, msg: String) -> None:
        self._planner_status = msg.data
        if msg.data.startswith(("STAGE_C_OK", "STAGE_C_GLOBAL_FALLBACK")):
            self._stage_c_ready = True
            self._stage_c_active = True
            if self._awaiting_stage_c:
                self._awaiting_stage_c = False
                self.get_logger().info("Stage C path ready; starting lap 2")
        elif self._awaiting_stage_c and msg.data.startswith("STOP stage_c"):
            self._stage_c_transition_failed = msg.data
        elif self._stage_c_active and msg.data.startswith("STOP stage_c"):
            self._stage_c_run_failed = msg.data
        if self._lap_started and msg.data.startswith("STOP"):
            self._mark_lap_unclean(f"planner_status:{msg.data}")

    def _on_cones(self, msg: ConeArrayWithCovariance) -> None:
        frame_id = msg.header.frame_id
        if frame_id and frame_id != "map":
            self._cone_xy = []
            return
        self._cone_xy = [
            (float(cone.point.x), float(cone.point.y))
            for field_name in (
                "blue_cones",
                "yellow_cones",
                "orange_cones",
                "big_orange_cones",
                "unknown_color_cones",
            )
            for cone in getattr(msg, field_name)
        ]

    def _on_track_map(self, msg: ConeArrayWithCovariance) -> None:
        if self._run_output_dir is None or self._track_map_written:
            return
        rows = []
        for field_name, color in (
            ("blue_cones", "blue"),
            ("yellow_cones", "yellow"),
            ("orange_cones", "orange"),
            ("big_orange_cones", "big_orange"),
            ("unknown_color_cones", "unknown"),
        ):
            rows.extend(
                (color, float(cone.point.x), float(cone.point.y))
                for cone in getattr(msg, field_name)
            )
        if not rows:
            return
        with (self._run_output_dir / "track_cones.csv").open(
            "w", newline="", encoding="utf-8"
        ) as output:
            writer = csv.writer(output)
            writer.writerow(("color", "x_m", "y_m"))
            writer.writerows(rows)
        self._track_map_written = True

    def _on_stage_c_racing_line(self, msg: Path) -> None:
        if self._run_output_dir is None or self._racing_line_written or not msg.poses:
            return
        with (self._run_output_dir / "stage_c_racing_line.csv").open(
            "w", newline="", encoding="utf-8"
        ) as output:
            writer = csv.writer(output)
            writer.writerow(("x_m", "y_m"))
            writer.writerows(
                (float(pose.pose.position.x), float(pose.pose.position.y))
                for pose in msg.poses
            )
        self._racing_line_written = True

    def _check_cone_clearance(self, position: tuple[float, float], yaw: float) -> None:
        if not self._cone_xy:
            return
        cosine, sine = math.cos(yaw), math.sin(yaw)
        half_length = 0.5 * self._vehicle_length
        half_width = 0.5 * self._vehicle_width
        minimum = math.inf
        for cone_x, cone_y in self._cone_xy:
            dx, dy = cone_x - position[0], cone_y - position[1]
            along = dx * cosine + dy * sine
            lateral = -dx * sine + dy * cosine
            outside = math.hypot(
                max(abs(along) - half_length, 0.0),
                max(abs(lateral) - half_width, 0.0),
            )
            minimum = min(minimum, outside - self._cone_radius)
        if minimum < 0.0:
            self._mark_lap_unclean(f"cone_footprint_intersection:{minimum:.3f}m")
            if not self._collision_reported:
                self.get_logger().error(
                    f"Lap marked unclean: cone intersects vehicle footprint "
                    f"(clearance_m={minimum:.3f})"
                )
                self._collision_reported = True

    def _request_trackdrive(self) -> bool:
        if self._mission_active:
            return True
        if self._mission_request_failed:
            self._stop("trackdrive_enable_failed")
            return False
        if not self._mission_request_sent:
            if not self._mission_client.service_is_ready():
                self._stop("waiting_for_trackdrive_service")
                return False
            request = SetCanState.Request()
            request.ami_state = CanState.AMI_TRACK_DRIVE
            future = self._mission_client.call_async(request)
            future.add_done_callback(self._on_mission_response)
            self._mission_request_sent = True
            self.get_logger().info("Requested EUFS AMI_TRACK_DRIVE mission")
        self._stop("waiting_for_trackdrive_enable")
        return False

    def _on_mission_response(self, future) -> None:
        try:
            response = future.result()
        except Exception as error:  # service errors keep the car stopped
            self._mission_request_failed = True
            self.get_logger().error(f"EUFS trackdrive service failed: {error}")
            return
        if not response.success:
            self._mission_request_failed = True
            self.get_logger().error("EUFS rejected the trackdrive mission request")
        else:
            self.get_logger().info("EUFS accepted trackdrive; waiting for AS_DRIVING")

    def _publish_command(self, speed_mps: float, steering_rad: float = 0.0) -> None:
        command = AckermannDriveStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = "base_footprint"
        command.drive.speed = float(speed_mps)
        command.drive.steering_angle = float(steering_rad)
        self._command_pub.publish(command)

    def _publish_status(self, text: str) -> None:
        message = String()
        message.data = text
        self._status_pub.publish(message)

    def _mark_lap_unclean(self, reason: str) -> None:
        # Startup command/status transients before the vehicle has moved are
        # not lap failures. Once it has moved, any planner or follower stop
        # still makes the lap ineligible for Stage C handoff.
        if self._lap_started and self._lap_distance_m >= 0.25:
            self._lap_clean = False
            self._lap_unclean_reasons.add(reason)

    def _stop(self, reason: str) -> None:
        self._mark_lap_unclean(f"follower_stop:{reason}")
        self._publish_command(0.0)
        self._publish_status(f"STOP {reason} distance_m={self._distance_m:.2f}")
        if reason != self._last_stop_reason:
            self.get_logger().warning(
                f"Follower stopped: {reason}; planner_status='{self._planner_status}'"
            )
            self._last_stop_reason = reason

    def _control_tick(self) -> None:
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if self._finished:
            self._publish_command(0.0)
            return
        if self._state is None or self._state_stamp_s is None:
            self._stop("waiting_for_odometry")
            return
        if now_s - self._state_stamp_s > self._state_timeout:
            self._stop("stale_odometry")
            return
        if self._awaiting_stage_c:
            if self._stage_c_transition_failed:
                self._finish(False, f"STAGE_C_ACTIVATION_FAILED {self._stage_c_transition_failed}")
            else:
                self._stop("waiting_for_stage_c_activation")
            return
        if self._lap_started and not self._lap_clean and (
            self._enable_stage_c_after_clean_lap or self._stage_c_active
        ):
            self._finish(
                False,
                f"LAP{self._lap_count + 1}_NOT_CLEAN "
                f"distance_m={self._distance_m:.2f} "
                f"reasons='{','.join(sorted(self._lap_unclean_reasons)) or 'none'}' "
                f"planner_status='{self._planner_status}'",
            )
            return
        if self._stage_c_run_failed:
            self._finish(False, f"STAGE_C_PLAN_FAILED {self._stage_c_run_failed}")
            return
        if (
            not self._trajectory_xy
            or self._trajectory_speeds_mps is None
            or self._trajectory_stamp_s is None
        ):
            self._stop("waiting_for_valid_trajectory")
            return
        if now_s - self._trajectory_stamp_s > self._path_timeout:
            self._stop("stale_trajectory")
            return

        if self._lap_enabled and self._run_start_wall_s is not None:
            elapsed = time.monotonic() - self._run_start_wall_s
            if elapsed > self._lap_timeout:
                self._finish(False, f"LAP_TIMEOUT elapsed_s={elapsed:.1f}")
                return
            if (
                self._lap_distance_m >= self._minimum_lap_distance
                and self._lap_start_xy is not None
                and self._lap_start_yaw is not None
            ):
                distance_to_start = math.hypot(
                    self._state[0] - self._lap_start_xy[0],
                    self._state[1] - self._lap_start_xy[1],
                )
                yaw_error = abs(
                    (self._state[2] - self._lap_start_yaw + math.pi) % (2.0 * math.pi)
                    - math.pi
                )
                if distance_to_start <= self._lap_radius and yaw_error <= 1.0:
                    self._complete_lap(elapsed)
                    return

        if not self._request_trackdrive():
            return

        x, y, yaw = self._state
        points = self._trajectory_xy
        nearest_index = min(
            range(len(points)),
            key=lambda index: math.hypot(points[index][0] - x, points[index][1] - y),
        )
        nearest_distance = math.hypot(
            points[nearest_index][0] - x,
            points[nearest_index][1] - y,
        )
        if nearest_distance > self._trajectory_start_tolerance:
            self._stop("path_too_far_from_vehicle")
            return

        lookahead_m = max(
            self._lookahead,
            self._measured_speed_mps * self._lookahead_time_s,
        )
        target_index = nearest_index
        target = points[target_index]
        accumulated = 0.0
        for index in range(nearest_index + 1, len(points)):
            previous = points[index - 1]
            current = points[index]
            accumulated += math.hypot(
                current[0] - previous[0], current[1] - previous[1]
            )
            target_index = index
            target = current
            if accumulated >= lookahead_m:
                break

        speed_target_index = nearest_index
        speed_preview_distance = 0.0
        speed_preview_m = max(
            self._speed_preview,
            self._measured_speed_mps * self._speed_preview_time_s,
        )
        for index in range(nearest_index + 1, len(points)):
            previous = points[index - 1]
            current = points[index]
            speed_preview_distance += math.hypot(
                current[0] - previous[0], current[1] - previous[1]
            )
            speed_target_index = index
            if speed_preview_distance >= speed_preview_m:
                break

        dx, dy = target[0] - x, target[1] - y
        target_distance = math.hypot(dx, dy)
        if target_distance < 0.1:
            self._stop("lookahead_target_too_close")
            return
        alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2.0 * math.pi) - math.pi
        if math.cos(alpha) <= 0.0:
            self._stop("lookahead_target_behind_vehicle")
            return
        steering = math.atan2(
            2.0 * self._wheelbase * math.sin(alpha),
            max(target_distance, lookahead_m * 0.5),
        )
        steering = max(-self._maximum_steering, min(self._maximum_steering, steering))
        # The Stage B profile starts at measured speed, so command a short
        # distance ahead to allow acceleration from rest. Keep this preview
        # shorter than the steering lookahead to avoid early corner-exit speed.
        target_speed_mps = self._trajectory_speeds_mps[speed_target_index]
        if target_speed_mps > 0.0:
            self._lap_started = True
        self._publish_command(target_speed_mps, steering)
        self._last_stop_reason = ""
        self._publish_status(
            f"TRACKING target_speed_mps={target_speed_mps:.2f} "
            f"steering_rad={steering:.3f} "
            f"target_distance_m={target_distance:.3f} "
            f"distance_m={self._distance_m:.2f}"
        )
        wall_now = time.monotonic()
        if wall_now - self._last_report_wall_s >= 2.0:
            self.get_logger().info(
                f"TRACKING x={x:.2f} y={y:.2f} yaw={yaw:.2f} "
                f"measured_speed_mps={self._measured_speed_mps:.2f} "
                f"commanded_speed_mps={target_speed_mps:.2f} "
                f"steering_rad={steering:.3f} "
                f"target_distance_m={target_distance:.3f} "
                f"distance_m={self._distance_m:.2f} points={len(points)} "
                f"planner_status='{self._planner_status}'"
            )
            self._last_report_wall_s = wall_now

    def _complete_lap(self, elapsed_s: float) -> None:
        planner_ok = self._planner_status.startswith(
            ("OK", "STAGE_C_OK", "STAGE_C_GLOBAL_FALLBACK")
        )
        lap_clean = self._lap_clean and planner_ok and not self._mission_request_failed
        lap_unclean_reasons = ",".join(sorted(self._lap_unclean_reasons)) or "none"
        completed_lap = self._lap_count + 1
        self._lap_count = completed_lap
        self._lap_start_xy = (self._state[0], self._state[1])
        self._lap_start_yaw = self._state[2]
        self._lap_distance_m = 0.0
        self._lap_started = False
        self._lap_clean = True
        self._lap_unclean_reasons.clear()
        self._collision_reported = False

        if completed_lap == 1:
            self._first_lap_clean = lap_clean
            if self._enable_stage_c_after_clean_lap:
                if not lap_clean:
                    self._finish(
                        False,
                        "LAP1_NOT_CLEAN; Stage C was not enabled "
                        f"reasons='{lap_unclean_reasons}' "
                        f"planner_status='{self._planner_status}'",
                    )
                    return
                if self._lap_count_target < 2:
                    self._finish(False, "LAP_COUNT_TARGET_TOO_LOW_FOR_STAGE_C")
                    return
                self._awaiting_stage_c = True
                self._stage_c_ready = False
                event = String()
                event.data = "ENABLE_STAGE_C"
                self._lap_event_pub.publish(event)
                self._stop(
                    f"lap_1_clean_waiting_for_stage_c distance_m={self._distance_m:.2f}"
                )
                self.get_logger().info(
                    "Lap 1 was clean; requesting Stage C for lap 2"
                )
                return
            if self._lap_count_target == 1:
                self._finish(
                    lap_clean,
                    f"LAP_COMPLETE laps=1 clean={lap_clean} "
                    f"distance_m={self._distance_m:.2f} elapsed_s={elapsed_s:.2f}",
                )
                return
            self._finish(False, "LAP_COUNT_TARGET_REQUIRES_STAGE_C_GATE")
            return

        if completed_lap >= self._lap_count_target:
            if not lap_clean:
                self._finish(
                    False,
                    f"LAP{completed_lap}_NOT_CLEAN distance_m={self._distance_m:.2f} "
                    f"reasons='{lap_unclean_reasons}' "
                    f"planner_status='{self._planner_status}'",
                )
                return
            self._finish(
                lap_clean,
                f"LAP_COMPLETE laps={completed_lap} clean={lap_clean} "
                f"lap1_clean={self._first_lap_clean} "
                f"distance_m={self._distance_m:.2f} elapsed_s={elapsed_s:.2f}",
            )

    def _finish(self, completed: bool, message: str) -> None:
        self.lap_completed = completed
        self._finished = True
        self._publish_command(0.0)
        self._publish_status(message)
        if completed:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

    def close_output_files(self) -> None:
        if self._trace_file is not None and not self._trace_file.closed:
            self._trace_file.flush()
            self._trace_file.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EufsPurePursuit()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.close_output_files()
        node.destroy_node()
        rclpy.shutdown()
    if not node.lap_completed:
        sys.exit(2)


if __name__ == "__main__":
    main()
