# Algorithm and simulator validation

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
- default backend: `stage_a_then_c` (five laps; Stage A lap 1, Stage C laps 2-5)
- EUFS Stage A planning allowance: `30000 ms`
- EUFS Stage B planning allowance: `10000 ms`
- EUFS Stage C: 10 m/s profile ceiling, 256 MPPI samples, 3.0 s base horizon, 3 m minimum local preview, 10000 ms planning allowance

Override paths with `KHONSHU_ROS_ENV_SCRIPT`, `KHONSHU_EUFS_WS`, and `KHONSHU_PYTHON_ENV`. Choose a simulator track with `KHONSHU_EUFS_TRACK`. Stage C requires a complete, closed, color-resolved map on the configured map frame; this is supplied by EUFS ground truth in the validated setup. For a new course, first run Stage A at its conservative 1.5 m/s cap and inspect one full lap and the saved cone map. Then run the five-lap pipeline with `KHONSHU_STAGE_C_MAXIMUM_SPEED_MPS=5.0`; increase the Stage C ceiling to 10 only after the new course completes cleanly. The default `stage_a_then_c` strategy gates Stage C on a clean Stage A lap. Select `stage_a`, `stage_c`, or `fasttube` with `KHONSHU_EUFS_PLANNER_BACKEND` for a one-lap run. Stage A and Stage B planning allowances default to 30 s and 10 s; Stage C has a 10 s planning allowance. These are not controller-cycle targets. Set `KHONSHU_STAGE_C_MPPI_SAMPLES`, `KHONSHU_STAGE_C_MPPI_HORIZON_S`, and `KHONSHU_STAGE_C_MPPI_DEADLINE_MS` to tune C2. RViz can be disabled with `KHONSHU_SHOW_RVIZ=0`; `KHONSHU_POST_LAP_HOLD_S=0` skips the final display hold.

From the repository root in WSL, launch the visible simulator run with:

```bash
bash ros2/khonshu_eufs/run_eufs_stage_a_lap.sh
```

The helper starts EUFS in velocity-command mode, Gazebo, RViz, the selected planner, and a profile-driven pure-pursuit follower. On lap one it runs Stage A at 1.5 m/s. After a clean first lap it prepares and runs Stage C on laps two through five; Stage C uses a 10 m/s ceiling while the curvature/G-G profile determines each target. The C1 speed profile is seeded with `KHONSHU_STAGE_C_REFERENCE_START_SPEED_MPS` so repeated laps do not inherit a zero-speed launch point. With the orange start/finish gate available, lap detection counts a forward crossing of its fixed plane after the minimum lap distance; a start-radius detector remains a fallback if gate geometry is unavailable. The follower uses a 1.0 m base steering lookahead, extended by measured speed over 0.8 s, and samples target speed 0.6 m along the path. On the final lap it starts braking from the preceding lap's measured length, then steers to a finish point whose footprint allowance includes the approach-yaw envelope. During `stage_a_then_c`, the EUFS adapter uses the verified C1 line when Stage A reports `no_connected_forward_route`, `planning_deadline_exceeded`, or a valid path whose nearest point is more than 8 m from the vehicle; other Stage A failures remain stops. Stage C uses a 0.65 m footprint-clearance margin and falls back to its verified C1 line if MPPI fails or returns less than 3 m of local preview. EUFS simulation allowances are 30 s for Stage A, 10 s for Stage B and MPPI, and 60 s without a refreshed path. Construction markers are off by default to keep RViz responsive; enable them with `KHONSHU_PUBLISH_CONSTRUCTION_MARKERS=1` when debugging planner geometry. The follower stops on an empty or stale trajectory, stale odometry, invalid input, sampled cone contact, or infeasible plan. A stop reason is a safety decision to inspect, not a successful lap.

For repeated tuning runs, set `KHONSHU_EUFS_KEEP_SIMULATOR=1` on the first invocation so the runner stops only the planner and leaves Gazebo open. Start later attempts with `KHONSHU_EUFS_REUSE_SIMULATOR=1`; add `KHONSHU_EUFS_RESET_WORLD=1` to reset the car, cones, and autonomous state before restarting the planner. The reset services for the car and cones can return `success=False` even though their reset side effects occur, so verify the follower reports the expected start pose and inspect `track_cones.csv` before counting the run. A reset in the corrected five-lap validation restored the reference 71-cone map exactly; the preceding damaged-world map had 53 cones displaced by more than 0.05 m, with a maximum displacement of 0.151 m. Lap timeouts use wall time; multi-lap runs allow 900 seconds per lap so EUFS physics slowdown cannot cut off an otherwise progressing lap. The simulator log for a kept session is saved in that run's output folder.

Useful topics:

- `/khonshu/debug/status` — planner result, point count, compute time, topology counts, and selected route length.
- `/khonshu/control/status` — follower state, stop reason, travelled distance, and lap result.
- `/khonshu/centerline` — map-frame `nav_msgs/Path` for visualization.
- `/khonshu/trajectory` — atomic stamped `(x_m, y_m, target_speed_mps)` profile consumed by the follower.
- `/ground_truth/odom` and `/ground_truth/cones` — EUFS development inputs.

### Five-lap EUFS validation (2026-12-05)

Run data: `eufs_run_outputs/small_track_full_a_c_5laps_10mps_lookahead08_20261205`. Stage A lap 1 and Stage C laps 2-5 all completed cleanly on the 71-cone `small_track` map, with no cone intersections or follower stops. Stage A averaged 1.488 m/s over 104.234 m. Stage C lap means were 5.772, 6.244, 6.061, and 5.430 m/s; the last lap includes the finish taper. Laps 2-4 had a 0.473 m/s mean-speed range. The 10 m/s profile ceiling was not reached: measured peaks were 8.17-8.32 m/s as curvature limited the line. Minimum measured cone clearances by lap were 0.310, 0.353, 0.296, 0.387, and 0.367 m. MPPI had zero invalid cycles (p95 43.5 ms, maximum 151.9 ms against a 10 s planning allowance). The final `finish_gate_stop` left 0.355 m rear clearance and 0.062 m lateral offset.

This run verifies the pipeline on this EUFS course and map source. Track selection is configurable, but another course still needs its own clean low-speed Stage A lap and five-lap Stage A-to-C validation before using the 10 m/s ceiling. Keep the `track_cones.csv`, `laps.csv`, `finish.csv`, and `stage_c_racing_line.csv` from accepted runs; generated run folders are ignored by Git.

## FSDS Stage A through C validation in WSL

The FSDS run requires the Windows simulator at `D:\FSDS\FSDS.exe`, its ROS 2 bridge at `~/fsds/ros2`, the built `~/fsds_ws`, and the project Python environment at `~/.venvs/khonshu`. The ROS setup script defaults to `~/fsds_ws/scripts/ros_env.sh`; the bridge reads `D:\FSDS\settings.json` through `/mnt/d/FSDS/settings.json`.

From the repository root in WSL, run the one-lap Stage A baseline:

```bash
bash ros2/khonshu_fsds/run_fsds_stage_a.sh
```

Run the five-lap A→B→C validation with:

```bash
KHONSHU_FSDS_LAP_COUNT=5 \
KHONSHU_FSDS_TARGET_SPEED_MPS=5.0 \
KHONSHU_FSDS_STAGE_B_MAXIMUM_SPEED_MPS=10.0 \
bash ros2/khonshu_fsds/run_fsds_stage_a.sh
```

The runner restarts the visible Windows FSDS `TrainingMap` before each attempt to restore car and cone state, starts the ROS 2 bridge with `competition_mode:=false`, resets the car using `/fsds/reset`, and uses ROS domain 42 so another simulator session can remain isolated. The FSDS adapter converts `/fsds/testing_only/track` and `/fsds/testing_only/odom` into the shared Khonshu types and publishes `/fsds/control_command`. Stage A runs locally at 10 Hz with a 500 ms planning budget; control runs at 20 Hz. The validated first-lap baseline is 5 m/s with a 1.0 m base steering lookahead and a 0.4 s speed horizon.

In five-lap mode, the car waits at the start while the simulator-independent Stage C adapter prepares a verified closed-map line. Stage A drives lap 1 after setup, and Stage C stays inactive until that lap completes with zero cone down/out increments and no fail-safe control stops. Laps 2-5 use Stage C's global minimum-curvature line and reactive MPPI path, with Stage B recalculating a curvature/G-G speed profile. The 10 m/s setting is a profile target ceiling, not a guaranteed physical speed limit; the 0.35 G-G safety factor and path curvature set each target. FSDS uses a 0.4 m Stage C footprint-clearance margin and a 0.75 s speed-profile preview, while the steering lookahead remains 1.0 m plus the 0.4 s speed horizon. The C1 global-line setup budget is 60 seconds, MPPI receives 150 ms, and local Stage B receives 250 ms. Stage A planning is paused during this preflight so the C1 solve does not compete with real-time driving.

The last lap tapers speed using the preceding lap length, crosses the orange start/finish gate, and stops with the vehicle front 0.2 m past its plane. The runner allows 900 seconds per lap plus transition time so an ordinary planning cycle does not cancel a full lap. It stops the follower and any bridge it started after completion; the Windows simulator remains open. Run data goes to the ignored `fsds_run_outputs/` directory. Inspect `metrics.csv` for overall outcome, lap count, cone counter, and finish clearance; `laps.csv` for per-lap speed mean/variation and stage; `poses.csv` for speed and control traces; `cone_events.csv` for each counter change and vehicle pose; `track.csv` and `global_path.csv` for the ground-truth map and C1 line; and `planner.log` for stage setup and planning diagnostics. A valid five-lap result requires `all_laps_clean=True`, `completed_laps=5`, `cone_doo_counter=0`, all lap rows clean, Stage C active from lap 2, and finish clearance at least 0.2 m. The follower preserves observed cone-counter increases across FSDS counter resets so a reset cannot make a later lap appear clean.

This integration uses FSDS ground truth to test that the same Stage A/B/C core works through another simulator adapter. It does not validate FSDS perception, SLAM/map building, or real-car handling. Stage A can report recoverable `no_connected_forward_route` plans as its local window changes; a run is disqualified only if those failures cause stale-path fail-safe stops or cone contacts. The path-error column includes the distance to the first forward path point because Stage A does not anchor every path at the current pose, so use the visual trace, cone counter, and validated clearances together.

The one-lap Stage A baseline `track_A_stage_a_baseline_5mps_20261204T001000Z` completed 372.41 m in 105.71 s with 196 cones, `cone_doo_counter=0`, zero fail-safe stops, and 1,043 plans. Mean speed was 4.59 m/s (0.38 m/s standard deviation), p90 was 4.91 m/s, and peak speed was 5.25 m/s. Sixteen local plans were rejected and recovered; Stage A still completed a clean lap. This confirmed the corrected stale-data handling and raw-speed overshoot guard before attempting the multistage handoff.

The first five-lap attempt completed a clean Stage A lap (372.49 m, mean 4.61 m/s, zero cone contacts), but Stage C's global line solve exceeded its former 20-second budget by 1.73 seconds even though the QP solver had returned `solved`; the C1 deadline is now 60 seconds. A later attempt started the global-line solve after 100 m while the car was moving. The 34.57-second setup coincided with Stage A plan ages reaching 0.69 seconds, speed briefly exceeding 11 m/s despite the 5 m/s target, path error reaching 8.61 m, and three cone contacts. The follower stopped at 206.79 m. The adapter now holds the car stationary and pauses Stage A planning during setup at the start line.

### Full five-lap FSDS findings

Earlier run data: `fsds_run_outputs/track_A_5laps_stage_a_then_c_20261203T212804Z`. All five lap rows were marked clean with zero cone contacts and zero safety stops. Stage A averaged 4.60 m/s. Stage C laps 3-5 averaged 1.33 m/s; the lap 2-to-4 mean-speed spread was 0.039 m/s. This confirmed safe but noncompetitive low-speed behavior before the speed-profile, fallback, and finish fixes.

The earlier final gate stop did not complete. The lap detector re-anchored `_lap_start` to the first point inside a 5 m radius, accumulating roughly 5 m of start-line drift per lap. By lap 5 the car was about 21 m from the fixed orange-gate target. The finish controller only coasted or braked, so it stopped short. The detector now counts forward crossings of the fixed orange-gate plane, retains the original map anchor, tracks a separate per-lap distance origin, and applies low, bounded throttle while approaching the target. Completion requires a stop within 0.35 m of the target with at least 0.15 m of front clearance.

Stage C setup now runs as a stationary preflight before lap 1. The short MPPI path-curvature estimate uses rollout heading versus distance instead of differentiating resampled XY twice. Stage C falls back to its verified C1 profile when a local C2 or Stage B cycle is invalid, and the follower chooses a forward-aligned point on that closed route to avoid seam and crossing ambiguity. The speed-profile, footprint-margin, cone-counter, and finish changes have passed a fresh five-lap FSDS validation below.

### Latest five-lap FSDS validation (2026-12-04)

Run data: `fsds_run_outputs/track_A_5laps_safe_envelope_20261204T0245`. Stage A drove lap 1 and Stage C with Stage B profiles drove laps 2-5. All five lap rows were clean: zero cone-counter increases, zero safety stops, and zero Stage C plan failures. Stage A completed 383.49 m in 104.69 s at 4.81 m/s mean. Stage C laps 2-4 averaged 8.78, 8.80, and 8.75 m/s in 57.12, 55.23, and 55.99 s; their mean-speed spread was 0.056 m/s. Lap 5 averaged 7.79 m/s as the finish taper engaged. The final stop was 0.052 m from the orange-gate target, with 0.228 m of front clearance beyond the gate. Stage C setup took 25.48 s against its 60 s budget.

The 10 m/s value is a Stage B profile ceiling, not a hard vehicle-speed limiter. FSDS momentum produced measured peaks of 11.04-11.38 m/s on Stage C laps 2-4. The clean laps, small path error, and 0.056 m/s mean-speed spread show stable repeated pace, while peak overshoot remains a control-calibration item. In this run, `metrics.csv` `mean_plan_ms` and `max_plan_ms` include the precomputed C1 profile time when fallback is selected, so they overstate per-cycle latency; the follower now records elapsed planner-call time for future runs.

### FSDS speed surges and near-stops

For a repeated slow-then-surge trace, inspect `poses.csv` over the affected `lap_distance_m`: compare raw `speed_mps` with filtered `control_speed_mps` and the `throttle`/`brake` commands. Check `planner.log` at the same time for `stale_odometry`, `no_fresh_valid_stage_a_path`, or `planner_no_connected_forward_route`; those trigger fail-safe braking and should be diagnosed separately from a speed-loop surge. Check `metrics.csv` for the lap result and `cone_doo_counter`.

The tested FSDS speed-loop settings are a 0.25 s speed filter, 0.35 m/s deadband, 0.25 throttle launch assist until measured speed reaches 0.6 m/s, 0.10 cruise throttle limit, and 0.25 brake limit. Do not use 0.15 as the launch throttle: the car did not break away from rest. A 0.20 cruise limit caused a corner slowdown to 1.1 m/s followed by an 8.6 m/s surge; lowering the cruise limit to 0.10 completed a lap with no post-launch samples below 2 m/s and no recorded cone contacts. Start each comparison with the runner's fresh-world reset so prior cone damage cannot confound the run.

## Recorded v0.2 results and open gates

- The conservative EUFS rectangle run completed a clean lap, which the driver observed as a perfect lap. Configuration: 1.5 m/s cap, 0.25 G-G safety factor, 1.0 m steering lookahead, and 0.6 m speed preview. An earlier 3 m/s trial caused cone strikes and steering saturation.
- A historical curved `small_track` run stopped around 19 m with speed-limit, route-connectivity, and state-timestamp errors. The five-lap EUFS validation above supersedes that result after the fallback speed cap, track-map recovery, and lookahead settings were corrected.
- Earlier planner samples were 927 ms for a 55-cone `comp_2021` plan and 349 ms for a 51-cone `peanut` plan. Those results motivated the track-configurable planning deadline; they are not a universal cycle-time guarantee.

The Stage B speed-profile core and Stage C adapter are simulator-independent. The FSDS ground-truth integration tests the planning chain against a second simulator, while perception/map quality and the real-vehicle acceleration envelope still need independent validation. Record cone contacts, stop reasons, Stage C compute latency, lap outcomes, speed consistency, and final-gate stop clearance.
