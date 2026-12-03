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
from threading import Lock
from typing import Any

import numpy as np
import rclpy
from fs_msgs.msg import ControlCommand, ExtraInfo, Track
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from khonshu import Cone, ConeColor, StageAConfig, StageAPlanner, VehicleState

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
    """Plan a local Stage A path from FSDS ground truth and drive one lap."""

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
        self.declare_parameter("wheelbase_m", 1.53)
        self.declare_parameter("maximum_steering_angle_rad", 0.436)
        # FSDS uses negative control values for left steering and positive for right.
        self.declare_parameter("steering_sign", -1.0)
        self.declare_parameter("path_timeout_s", 1.0)
        self.declare_parameter("state_timeout_s", 0.5)
        self.declare_parameter("lap_minimum_distance_m", 50.0)
        self.declare_parameter("lap_start_radius_m", 5.0)
        self.declare_parameter("lap_timeout_s", 600.0)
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
        for name, value in (
            ("map_range_m", self._map_range),
            ("target_speed_mps", self._target_speed),
            ("planning_budget_ms", self._planning_budget_ms),
            ("lookahead_m", self._lookahead),
            ("lookahead_time_s", self._lookahead_time_s),
            ("wheelbase_m", self._wheelbase),
            ("maximum_steering_angle_rad", self._maximum_steering),
            ("path_timeout_s", self._path_timeout),
            ("state_timeout_s", self._state_timeout),
            ("lap_minimum_distance_m", self._lap_minimum_distance),
            ("lap_start_radius_m", self._lap_start_radius),
            ("lap_timeout_s", self._lap_timeout),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self._steering_sign not in (-1.0, 1.0):
            raise ValueError("steering_sign must be -1 or 1")

        self._planner = StageAPlanner(
            StageAConfig(
                safe_speed_mps=self._target_speed,
                maximum_cycle_time_ms=self._planning_budget_ms,
                maximum_start_distance_m=8.0,
                maximum_observation_range_m=self._map_range,
            )
        )
        self._lock = Lock()
        self._track: tuple[Cone, ...] = ()
        self._cone_doo_count: int | None = None
        self._state: tuple[float, float, float, float, float] | None = None
        self._state_wall_time = 0.0
        self._filtered_speed_mps: float | None = None
        self._speed_filter_wall_time = 0.0
        self._launch_assist_complete = False
        self._world_path: np.ndarray | None = None
        self._path_wall_time = 0.0
        self._planning_lock = Lock()
        self._last_reason = ""
        self._last_steering_angle = 0.0
        self._lap_start: tuple[float, float, float] | None = None
        self._last_position: tuple[float, float] | None = None
        self._lap_distance = 0.0
        self._lap_started_wall_time = time.monotonic()
        self._lap_completed = False
        self._stop_reason = ""
        self._plan_count = 0
        self._plan_failures = 0
        self._plan_times_ms: list[float] = []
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
        output_dir = str(self.get_parameter("run_output_dir").value)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            self._poses_file = open(
                os.path.join(output_dir, "poses.csv"), "w", newline="", encoding="utf-8"
            )
            self._poses_writer = csv.writer(self._poses_file)
            self._poses_writer.writerow(
                (
                    "wall_time_s",
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "speed_mps",
                    "control_speed_mps",
                    "lap_distance_m",
                    "path_error_m",
                    "steering_normalized",
                    "throttle",
                    "brake",
                    "planner_status",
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
        if cones:
            self.get_logger().info(f"Received FSDS ground-truth track: {len(cones)} cones")
        else:
            self._log_reason("empty_ground_truth_track")

    def _on_extra_info(self, message: ExtraInfo) -> None:
        with self._lock:
            self._cone_doo_count = int(message.doo_counter)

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
                self._lap_started_wall_time = time.monotonic()
            position = (state[0], state[1])
            if self._last_position is not None:
                self._lap_distance += math.hypot(
                    position[0] - self._last_position[0],
                    position[1] - self._last_position[1],
                )
            self._last_position = position
            start = self._lap_start
            if (
                not self._lap_completed
                and start is not None
                and self._lap_distance >= self._lap_minimum_distance
                and math.hypot(state[0] - start[0], state[1] - start[1])
                <= self._lap_start_radius
                and abs(_wrap_angle(state[2] - start[2])) <= 0.9
            ):
                self._lap_completed = True
                self._stop_reason = "lap_completed"
        if self._lap_completed:
            self._log_reason("lap_completed")

    def _plan_step(self) -> None:
        if not self._planning_lock.acquire(blocking=False):
            return
        try:
            self._run_plan_step()
        finally:
            self._planning_lock.release()

    def _run_plan_step(self) -> None:
        with self._lock:
            if self._lap_completed:
                return
            track = self._track
            state = self._state
            state_age = time.monotonic() - self._state_wall_time
        if not track or state is None or state_age > self._state_timeout:
            return

        x, y, yaw, speed, stamp = state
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
        now = time.monotonic()
        self._plan_count += 1
        self._plan_times_ms.append(trajectory.compute_time_ms)
        if not trajectory.valid:
            self._plan_failures += 1
            self._log_reason(f"planner_{trajectory.reason}")
            return

        world_path = np.asarray(
            [
                (
                    x + cos_yaw * point.x - sin_yaw * point.y,
                    y + sin_yaw * point.x + cos_yaw * point.y,
                )
                for point in trajectory.points
            ],
            dtype=np.float64,
        )
        with self._lock:
            self._world_path = world_path
            self._path_wall_time = now
        if self._last_reason:
            self.get_logger().info(
                f"planner recovered after {self._last_reason}; "
                f"points={len(world_path)} compute_ms={trajectory.compute_time_ms:.1f}"
            )
            self._last_reason = ""

    def _control_step(self) -> None:
        now = time.monotonic()
        with self._lock:
            state = self._state
            control_speed = self._filtered_speed_mps
            state_age = now - self._state_wall_time
            world_path = None if self._world_path is None else self._world_path.copy()
            path_age = now - self._path_wall_time
            lap_distance = self._lap_distance
            lap_completed = self._lap_completed
            elapsed = now - self._lap_started_wall_time

        if lap_completed:
            self._publish_command(0.0, 0.0, 1.0)
            self._record_pose(state, lap_distance, math.nan, 0.0, 0.0, 1.0, "lap_completed")
            self._write_metrics()
            return
        if elapsed > self._lap_timeout:
            self._stop("lap_timeout")
            return
        if state is None or state_age > self._state_timeout:
            self._stop("stale_odometry")
            return
        if world_path is None or path_age > self._path_timeout:
            self._stop("no_fresh_valid_stage_a_path")
            return

        x, y, yaw, speed, _ = state
        if control_speed is None:
            control_speed = speed
        dx, dy = world_path[:, 0] - x, world_path[:, 1] - y
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        distances = np.hypot(local_x, local_y)
        nearest = int(np.argmin(distances))
        lookahead_m = max(
            self._lookahead, max(0.0, control_speed) * self._lookahead_time_s
        )
        target_index = nearest
        accumulated = 0.0
        for index in range(nearest + 1, len(world_path)):
            accumulated += float(np.linalg.norm(world_path[index] - world_path[index - 1]))
            target_index = index
            if accumulated >= lookahead_m:
                break
        target_x, target_y = float(local_x[target_index]), float(local_y[target_index])
        target_distance = math.hypot(target_x, target_y)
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

        target_speed = self._target_speed
        speed_error = target_speed - control_speed
        speed_deadband = 0.35
        if speed >= 0.6:
            self._launch_assist_complete = True
        if not self._launch_assist_complete:
            # FSDS needs a brief breakaway push from rest; keep it limited to
            # the launch so the normal speed loop can avoid the initial surge.
            throttle = 0.25
            brake = 0.0
        elif speed_error > speed_deadband:
            throttle = min(0.10, 0.35 * (speed_error - speed_deadband))
            brake = 0.0
        elif speed_error < -speed_deadband:
            throttle = 0.0
            brake = min(0.25, 0.25 * (-speed_error - speed_deadband))
        else:
            throttle = 0.0
            brake = 0.0
        self._publish_command(throttle, steering, brake)
        path_error = float(distances[nearest])
        self._record_pose(
            state,
            lap_distance,
            path_error,
            steering,
            throttle,
            brake,
            "tracking",
            control_speed,
        )

        if now - self._last_report_wall_time >= 2.0:
            self.get_logger().info(
                f"TRACKING lap_distance={lap_distance:.1f}m "
                f"speed={speed:.2f}m/s filtered={control_speed:.2f}m/s "
                f"target={target_speed:.2f}m/s "
                f"path_error={path_error:.2f}m lookahead={lookahead_m:.2f}m "
                f"steering={steering:.3f} "
                f"planner_age={path_age:.2f}s"
            )
            self._last_report_wall_time = now

    def _publish_command(self, throttle: float, steering: float, brake: float) -> None:
        command = ControlCommand()
        command.header.stamp = self.get_clock().now().to_msg()
        command.throttle = float(throttle)
        command.steering = float(steering)
        command.brake = float(brake)
        self._command_pub.publish(command)

    def _stop(self, reason: str) -> None:
        self._publish_command(0.0, 0.0, 1.0)
        self._stop_reason = reason
        self._log_reason(reason)
        self._record_pose(
            self._state, self._lap_distance, math.nan, 0.0, 0.0, 1.0, reason
        )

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
    ) -> None:
        if self._poses_writer is None or state is None:
            return
        self._poses_writer.writerow(
            (
                f"{time.monotonic() - self._lap_started_wall_time:.3f}",
                *(f"{value:.5f}" for value in state[:4]),
                f"{(state[3] if control_speed is None else control_speed):.5f}",
                f"{lap_distance:.3f}",
                f"{path_error:.4f}" if math.isfinite(path_error) else "",
                f"{steering:.5f}",
                f"{throttle:.4f}",
                f"{brake:.4f}",
                status,
            )
        )
        if int(time.monotonic() * 2) % 10 == 0:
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
        self._write_metrics()

    def _write_metrics(self) -> None:
        if self._metrics_written:
            return
        output_dir = str(self.get_parameter("run_output_dir").value)
        if not output_dir:
            self._metrics_written = True
            return
        elapsed = time.monotonic() - self._lap_started_wall_time
        with self._lock:
            cone_doo_count = self._cone_doo_count
        average_ms = (
            sum(self._plan_times_ms) / len(self._plan_times_ms)
            if self._plan_times_ms
            else math.nan
        )
        maximum_ms = max(self._plan_times_ms) if self._plan_times_ms else math.nan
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
                    "elapsed_s",
                    "lap_distance_m",
                    "cone_count",
                    "cone_doo_counter",
                    "plans",
                    "plan_failures",
                    "mean_plan_ms",
                    "max_plan_ms",
                )
            )
            writer.writerow(
                (
                    "lap_completed" if self._lap_completed else "stopped",
                    self._stop_reason,
                    f"{elapsed:.2f}",
                    f"{self._lap_distance:.2f}",
                    len(self._track),
                    "" if cone_doo_count is None else cone_doo_count,
                    self._plan_count,
                    self._plan_failures,
                    f"{average_ms:.3f}" if math.isfinite(average_ms) else "",
                    f"{maximum_ms:.3f}" if math.isfinite(maximum_ms) else "",
                )
            )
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
