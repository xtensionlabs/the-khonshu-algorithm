# Stage A and Stage B validation

## Deterministic core checks

Run the planner geometry cases without ROS or Gazebo:

```powershell
python -m pytest tests/test_stage_a.py tests/test_stage_b.py -q
python examples/visualize_synthetic.py --planner stage_a --scenario left_turn
python examples/visualize_synthetic.py --planner stage_a --scenario false_positives
python examples/benchmark_synthetic.py --planner stage_a --iterations 50
```

The Stage A cases cover straight and turning tracks, a missing boundary, unknown cone colors, false positives, frame transforms, vehicle-footprint clearance, route evidence, and explicit stop behavior. The Stage B suite covers trajectory validation, curvature speed limits, acceleration/braking passes, G-G feasibility, and Stage A stop propagation. The six focused Stage B tests passed during v0.2 implementation.

## Stage C offline checks

```powershell
python -m pytest tests/test_stage_c.py tests/test_stage_c_mppi.py -q
python examples/benchmark_stage_c.py --cycles 80
```

`test_stage_c.py` covers the corridor contract (closure gate, malformed/inconsistent data), spline operators and the analytic curvature Jacobian, circle and stadium racing lines, C2 seam continuity, an independent 0.02 m footprint re-check, narrow-corridor / impossible-curvature / solver-failure / bound-ignoring-solver / deadline failures, solver adapters, and the Stage C → Stage B chain with explicit stops. `test_stage_c_mppi.py` covers determinism, line tracking, avoiding an injected cone (the same scenario without the obstacle collides), disturbance recovery, an unstoppable wall being reported rather than published, deadline expiry, and Stage B re-profiling of local geometry. The benchmark prints measured runtimes for the machine it runs on; no simulator is involved.

## Full-circuit geometry view

Install the optional visualization dependency with `python -m pip install -e "[visualize]"`, then run:

```powershell
python examples/visualize_full_circuit_3d.py
```

This creates `artifacts/full-circuit-3d.png` and a self-contained, rotatable `artifacts/full-circuit-3d.html` from a deterministic closed course. Stage A is replayed at poses around the course with an 18 m observation window, keeping far-side cones out of each local triangulation. The output overlays safety-validated centerline segments and Delaunay edges on the dummy cones. The track remains planar and triangulation is computed in XY; cone height is shown for perspective. This is a geometry visualization, not a full-lap vehicle simulation.

## EUFS integration in WSL

The WSL environment needs ROS 2 with Gazebo/RViz GUI support (WSLg or an X server), the built EUFS workspace, and a Python environment with the project and ROS message dependencies. The launcher defaults to:

- ROS setup script: `~/fsds_ws/scripts/ros_env.sh`
- EUFS workspace: `~/eufs_ws`
- Python environment: `~/.venvs/khonshu`
- EUFS track: `small_track`
- default backend: `stage_a_then_c` (two laps)
- Stage A cycle deadline: `500 ms`
- Stage C MPPI: 256 samples, 1.5 s horizon, 50 ms hard deadline

Override paths with `KHONSHU_ROS_ENV_SCRIPT`, `KHONSHU_EUFS_WS`, and `KHONSHU_PYTHON_ENV`. Choose a track with `KHONSHU_EUFS_TRACK`; use `rectangle` for the conservative baseline. The default `stage_a_then_c` strategy runs Stage A on lap one and requests Stage C on lap two only if lap one completes without planner/follower stops or sampled cone contact. Select `stage_a`, `stage_c`, or `fasttube` with `KHONSHU_EUFS_PLANNER_BACKEND` for a one-lap run. Set `KHONSHU_STAGE_A_BUDGET_MS` to tune the Stage A deadline; it is not a simulator or controller cycle cap. Set `KHONSHU_STAGE_C_MPPI_SAMPLES`, `KHONSHU_STAGE_C_MPPI_HORIZON_S`, and `KHONSHU_STAGE_C_MPPI_DEADLINE_MS` to tune C2. RViz can be disabled with `KHONSHU_SHOW_RVIZ=0`; `KHONSHU_POST_LAP_HOLD_S=0` skips the final display hold.

From the repository root in WSL, launch the visible simulator run with:

```bash
bash ros2/khonshu_eufs/run_eufs_stage_a_lap.sh
```

The helper starts EUFS in velocity-command mode, RViz, the selected planner, and a profile-driven pure-pursuit follower. In the default two-lap mode, the follower requests Stage C at the lap-one seam only when the lap was clean, then waits for a valid Stage C trajectory before moving again. The conservative profile cap is 1.5 m/s with a 0.25 G-G safety factor. The follower uses a 1.0 m base steering lookahead, extended with measured speed, and samples target speed 0.6 m along the path. It stops on an empty or stale trajectory, stale odometry, invalid input, planner deadline, sampled cone contact, or infeasible plan. A stop reason is a safety decision to inspect, not a successful lap. The MPPI deadline is 50 ms by default; the selected settings do not establish 20 Hz timing.

For repeated tuning runs, set `KHONSHU_EUFS_KEEP_SIMULATOR=1` on the first invocation so the runner stops only the planner and leaves Gazebo open. Start later attempts with `KHONSHU_EUFS_REUSE_SIMULATOR=1`; add `KHONSHU_EUFS_RESET_WORLD=1` to reset the car and world before restarting the planner. Lap timeouts use wall time so Gazebo's accelerated simulation clock during global line setup does not consume the driving timeout. The simulator log for a kept session is saved in that run's output folder.

Useful topics:

- `/khonshu/debug/status` — planner result, point count, compute time, topology counts, and selected route length.
- `/khonshu/control/status` — follower state, stop reason, travelled distance, and lap result.
- `/khonshu/centerline` — map-frame `nav_msgs/Path` for visualization.
- `/khonshu/trajectory` — atomic stamped `(x_m, y_m, target_speed_mps)` profile consumed by the follower.
- `/ground_truth/odom` and `/ground_truth/cones` — EUFS development inputs.

## FSDS Stage A integration in WSL

The FSDS run requires the Windows simulator at `D:\FSDS\FSDS.exe`, its ROS 2 bridge at `~/fsds/ros2`, the built `~/fsds_ws`, and the project Python environment at `~/.venvs/khonshu`. The ROS setup script defaults to `~/fsds_ws/scripts/ros_env.sh`; the bridge reads `D:\FSDS\settings.json` through `/mnt/d/FSDS/settings.json`.

From the repository root in WSL, run:

```bash
bash ros2/khonshu_fsds/run_fsds_stage_a.sh
```

The runner restarts the Windows FSDS `TrainingMap` visibly before each attempt to restore hit cones and other track state, starts the ROS 2 bridge with `competition_mode:=false`, resets the car to the start using `/fsds/reset`, and launches the Stage A follower on an isolated ROS domain (42 by default) so an EUFS session can stay open. The adapter consumes `/fsds/testing_only/track` and `/fsds/testing_only/odom`, publishes `/fsds/control_command`, plans at 10 Hz with a 500 ms budget, and controls at 20 Hz. Defaults are track A, 5 m/s, and a 1.0 m base pure-pursuit lookahead extended by a 0.4 s speed horizon. Set `KHONSHU_FSDS_TARGET_SPEED_MPS` or `KHONSHU_FSDS_TRACK` to change those values. After a completed lap, the runner stops its follower and any bridge it started; the Windows FSDS window stays open. Run data and logs go to the ignored `fsds_run_outputs/` directory.

This uses FSDS ground truth to isolate planner and coordinate-frame portability. It does not validate the LiDAR/camera perception path, the FSDS mapping stack, or real-car handling. A lap only counts when the adapter returns within 5 m of its start position, with heading difference at most 0.9 rad, after covering at least 50 m; inspect `metrics.csv`, `poses.csv`, and `planner.log` in the run folder.

The first recorded FSDS run (`fsds_run_outputs/track_A_stage_a_20261203T180417Z`) completed the lap detector's 379.24 m circuit in 233.40 s with 196 ground-truth cones, 1,070 planner cycles, and no invalid plans. Mean and maximum planning times were 41.711 ms and 95.534 ms against the 500 ms budget. The driver observed consistent centerline following for the full lap with no visible cone contacts. Speed regulation was the observed issue: measured speed peaked at 7.76 m/s against the 2.0 m/s target. The logged path-error field has a 3.37 m median (6.22 m at the 90th percentile), which does not match the driver's visual assessment and needs metric/frame reconciliation before it is used to judge line quality. Stale-odometry/path warnings also occurred and recovered. This confirms a full-lap FSDS integration path, but not competitive-speed handling or an instrumented collision check.

A fresh-world Stage A run at the new 5.0 m/s target completed 377.41 m in 98.85 s with 196 cones present, 991 planning cycles, and 28 rejected plans. Mean/max planning times were 24.872/66.071 ms. Speed averaged 5.52 m/s and peaked at 7.69 m/s; the speed controller needs tighter tracking. This run did not record FSDS's cone down/out counter, so it is not a collision-verified result. The adapter now records `/fsds/testing_only/extra_info` in `metrics.csv` for future attempts.

Run `track_A_stage_a_20261203T195553Z` completed 372.43 m in 111.84 s with 196 cones, `cone_doo_counter=0`, 1,119 planning cycles, and 21 rejected plans. It used a 0.25 s speed filter, a 0.35 m/s deadband, a one-time 0.25 launch assist through 0.6 m/s, and a 0.10 cruise throttle cap. Mean speed was 4.78 m/s, the 90th percentile was 5.28 m/s, and peak speed was 6.40 m/s during launch; after the first 3 s, peak speed was 5.68 m/s and no tracking samples fell below 2 m/s. One-second mean speeds after launch ranged from 4.47 to 5.35 m/s. This removed the repeated high-speed bursts seen with the 0.20 cruise cap while keeping a full lap and zero recorded cone contacts. A 0.15 throttle cap from rest did not get the car moving, so the short launch assist is required by this FSDS setup. Stale-state and disconnected-route warnings recovered during the lap and remain a planner diagnostic to follow up. The ROS run logs remain in the ignored `fsds_run_outputs/` directory.

### FSDS speed surges and near-stops

For a repeated slow-then-surge trace, inspect `poses.csv` over the affected `lap_distance_m`: compare raw `speed_mps` with filtered `control_speed_mps` and the `throttle`/`brake` commands. Check `planner.log` at the same time for `stale_odometry`, `no_fresh_valid_stage_a_path`, or `planner_no_connected_forward_route`; those trigger fail-safe braking and should be diagnosed separately from a speed-loop surge. Check `metrics.csv` for the lap result and `cone_doo_counter`.

The tested FSDS speed-loop settings are a 0.25 s speed filter, 0.35 m/s deadband, 0.25 throttle launch assist until measured speed reaches 0.6 m/s, 0.10 cruise throttle limit, and 0.25 brake limit. Do not use 0.15 as the launch throttle: the car did not break away from rest. A 0.20 cruise limit caused a corner slowdown to 1.1 m/s followed by an 8.6 m/s surge; lowering the cruise limit to 0.10 completed a lap with no post-launch samples below 2 m/s and no recorded cone contacts. Start each comparison with the runner's fresh-world reset so prior cone damage cannot confound the run.

## Recorded v0.2 results and open gates

- The conservative EUFS rectangle run completed a clean lap, which the driver observed as a perfect lap. Configuration: 1.5 m/s cap, 0.25 G-G safety factor, 1.0 m steering lookahead, and 0.6 m speed preview. An earlier 3 m/s trial caused cone strikes and steering saturation.
- The smaller curved `small_track` run stopped around 19 m. Logged reasons included Stage B `initial_speed_exceeds_vehicle_limit`, Stage A `no_connected_forward_route`, and intermittent `state_timestamp_mismatch`. It did not complete a clean curved lap.
- Earlier planner samples were 927 ms for a 55-cone `comp_2021` plan and 349 ms for a 51-cone `peanut` plan. Those results motivated the track-configurable planning deadline; they are not a universal cycle-time guarantee.

The Stage B speed-profile core and adapter are implemented, but curved-course integration and vehicle-envelope calibration remain open. Stage C also requires a complete closed color-resolved cone map and remains subject to EUFS validation. Record cone contacts, stop reasons, Stage C compute latency, lap outcomes, and tracking error. A simulator result does not establish FSDS or real-car compatibility.
