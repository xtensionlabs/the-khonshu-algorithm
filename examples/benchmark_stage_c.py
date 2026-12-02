"""Measure Stage C runtimes offline (no ROS, no simulator).

Reports, for the deterministic synthetic circuit:
  * closed-map corridor build and global racing-line solve;
  * Stage B profiling of the unrolled lap;
  * closed-loop MPPI cycle time for several sample counts / horizons.

Nothing here is a claim about a target computer: numbers are for the machine
printed in the header. Compare ``p95``/``max`` against the cycle budget
(50 ms for 20 Hz) before claiming a rate.

    python examples/benchmark_stage_c.py [--cycles 120] [--samples 256 512 1024]
"""

from __future__ import annotations

import argparse
import math
import platform
import time

import numpy as np

from khonshu import GGEnvelope, StageBConfig, StageBPlanner, VehicleState
from khonshu.scenarios import synthetic_full_circuit
from khonshu.stage_c import (
    MPPIConfig,
    MPPIPlanner,
    ReferenceLine,
    StageCConfig,
    StageCPlanner,
    build_corridor,
    build_track_map,
)


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - start) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=120)
    parser.add_argument("--samples", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--horizons", type=float, nargs="+", default=[1.5, 2.0, 2.5])
    parser.add_argument("--dt", type=float, default=0.05)
    args = parser.parse_args()

    print(f"machine: {platform.platform()} | python {platform.python_version()} "
          f"| numpy {np.__version__}")

    cones, _poses, _ref = synthetic_full_circuit()
    corridor, ms = timed(lambda: build_corridor(build_track_map(cones)))
    print(f"circuit: {corridor.node_count} nodes, {corridor.length_m:.1f} m; "
          f"map+corridor build {ms:.1f} ms")

    envelope = GGEnvelope((0.0, 30.0), (10.0, 10.0), (4.0, 4.0), (8.0, 8.0))
    stage_b = StageBPlanner(StageBConfig(envelope, 12.0, 0.8, maximum_cycle_time_ms=60000.0))
    planner = StageCPlanner(StageCConfig(max_curvature_per_m=0.5), stage_b)
    line, ms = timed(lambda: planner.update_map(corridor))
    d = line.diagnostics
    print(f"global racing line: valid={line.valid} {ms:.0f} ms | SQP iters {d.get('sqp_iterations')} "
          f"| QP solve {d.get('qp_solve_ms')} ms | integral k^2 "
          f"{d.get('centerline_integral_k2'):.3f} -> {d.get('racing_line_integral_k2', float('nan')):.3f} "
          f"({100 * d.get('curvature_reduction_ratio', 0.0):.1f}% lower) "
          f"| min clearance {d.get('min_clearance_m', float('nan')):.3f} m")
    if not line.valid:
        raise SystemExit(f"racing line failed: {line.reason}")

    dense = line.dense
    state = VehicleState(float(dense.xy[0, 0]), float(dense.xy[0, 1]),
                         float(dense.heading_rad[0]), 3.0, 0.0)
    result, ms = timed(lambda: planner.plan(state))
    print(f"Stage B profile of unrolled lap: source={result.source} {ms:.0f} ms "
          f"({len(result.trajectory.points)} points)")
    reference = ReferenceLine.from_racing_line(line, corridor, result)
    boundary = np.vstack([corridor.left_boundary_xy, corridor.right_boundary_xy])

    print(f"\nMPPI closed loop, {args.cycles} cycles, dt={args.dt}s, "
          f"{len(boundary)} obstacle cones (filtered ahead/within range)")
    print("horizon_s  steps  samples  median_ms   p95_ms    max_ms   invalid  max|e|_m")
    for horizon in args.horizons:
        for samples in args.samples:
            cfg = MPPIConfig(
                wheelbase_m=1.6, max_steer_rad=0.5, max_steer_rate_rad_s=2.0,
                max_accel_mps2=3.0, max_decel_mps2=6.0, max_speed_mps=12.0,
                max_lateral_accel_mps2=10.0, horizon_s=horizon, dt_s=args.dt,
                samples=samples, enforce_deadline=False,
            )
            mppi = MPPIPlanner(cfg)
            x, y, psi, v, steer = state.x, state.y, state.yaw_rad, state.speed_mps, 0.0
            times, invalid, worst = [], 0, 0.0
            for k in range(args.cycles):
                began = time.perf_counter()
                out = mppi.plan(VehicleState(x, y, psi, v, k * args.dt), steer, reference, boundary)
                times.append((time.perf_counter() - began) * 1000.0)
                accel, rate = (out.controls[0] if out.valid else (-2.0, 0.0))
                invalid += not out.valid
                steer = float(np.clip(steer + rate * args.dt, -cfg.max_steer_rad, cfg.max_steer_rad))
                v = float(np.clip(v + accel * args.dt, 0.0, cfg.max_speed_mps))
                x += v * math.cos(psi) * args.dt
                y += v * math.sin(psi) * args.dt
                psi += v * math.tan(steer) / cfg.wheelbase_m * args.dt
                worst = max(worst, float(np.min(np.linalg.norm(reference.xy - [x, y], axis=1))))
            t = np.asarray(times[5:])  # skip warm-up
            print(f"{horizon:9.1f}  {cfg.steps:5d}  {samples:7d}  {np.median(t):9.1f}  "
                  f"{np.percentile(t, 95):8.1f}  {t.max():8.1f}  {invalid:7d}  {worst:8.2f}")
    print("\n20 Hz needs p95 and max well under 50 ms on the target computer; "
          "this table is a measurement on the machine above only.")


if __name__ == "__main__":
    main()
