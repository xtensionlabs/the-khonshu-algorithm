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

## Full-circuit geometry view

Install the optional visualization dependency with `python -m pip install -e "[visualize]"`, then run:

```powershell
python examples/visualize_full_circuit_3d.py
```

This creates `artifacts/full-circuit-3d.png` and a self-contained, rotatable `artifacts/full-circuit-3d.html` from a deterministic closed course. Stage A is replayed at poses around the course with an 18 m observation window, keeping far-side cones out of each local triangulation. The output overlays safety-validated centerline segments and Delaunay edges on the dummy cones. The track remains planar and triangulation is computed in XY; cone height is shown for perspective. This is a geometry visualization, not a full-lap vehicle simulation.

## EUFS Stage A + B integration in WSL

The WSL environment needs ROS 2 with Gazebo/RViz GUI support (WSLg or an X server), the built EUFS workspace, and a Python environment with the project and ROS message dependencies. The launcher defaults to:

- ROS setup script: `~/fsds_ws/scripts/ros_env.sh`
- EUFS workspace: `~/eufs_ws`
- Python environment: `~/.venvs/khonshu`
- EUFS track: `small_track`
- Stage A cycle deadline: `500 ms`

Override paths with `KHONSHU_ROS_ENV_SCRIPT`, `KHONSHU_EUFS_WS`, and `KHONSHU_PYTHON_ENV`. Choose a track with `KHONSHU_EUFS_TRACK`; use `rectangle` for the conservative clean-lap baseline. Set `KHONSHU_STAGE_A_BUDGET_MS` to tune the planner deadline for that track. This value is a planning deadline, not a fixed simulator or controller cycle cap. Set `KHONSHU_SHOW_RVIZ=0` to skip RViz, and `KHONSHU_POST_LAP_HOLD_S=0` to skip the post-lap display hold.

From the repository root in WSL, launch the visible simulator run with:

```bash
bash ros2/khonshu_eufs/run_eufs_stage_a_lap.sh
```

The helper starts EUFS in velocity-command mode, the Stage A planner followed by the Stage B speed profiler, RViz construction markers, and a profile-driven pure-pursuit follower. The conservative profile cap is 1.5 m/s with a 0.25 G-G safety factor. The follower uses a 1.0 m steering lookahead and samples target speed 0.6 m along the path. It stops on an empty or stale trajectory, stale odometry, invalid input, or infeasible plan. A stop reason is a safety decision to inspect, not a successful lap.

Useful topics:

- `/khonshu/debug/status` — planner result, point count, compute time, topology counts, and selected route length.
- `/khonshu/control/status` — follower state, stop reason, travelled distance, and lap result.
- `/khonshu/centerline` — map-frame `nav_msgs/Path` for visualization.
- `/khonshu/trajectory` — atomic stamped `(x_m, y_m, target_speed_mps)` profile consumed by the follower.
- `/ground_truth/odom` and `/ground_truth/cones` — EUFS development inputs.

## Recorded v0.2 results and open gates

- The conservative EUFS rectangle run completed a clean lap, which the driver observed as a perfect lap. Configuration: 1.5 m/s cap, 0.25 G-G safety factor, 1.0 m steering lookahead, and 0.6 m speed preview. An earlier 3 m/s trial caused cone strikes and steering saturation.
- The smaller curved `small_track` run stopped around 19 m. Logged reasons included Stage B `initial_speed_exceeds_vehicle_limit`, Stage A `no_connected_forward_route`, and intermittent `state_timestamp_mismatch`. It did not complete a clean curved lap.
- Earlier planner samples were 927 ms for a 55-cone `comp_2021` plan and 349 ms for a 51-cone `peanut` plan. Those results motivated the track-configurable planning deadline; they are not a universal cycle-time guarantee.

The Stage B speed-profile core and adapter are implemented, but curved-course integration and vehicle-envelope calibration remain open. Keep the explicit stop behavior while Stage C work proceeds. Resume EUFS validation after offline corridor, curvature, and stop-behavior checks; record cone contacts, stop reasons, planner latency, and tracking error. A simulator result does not establish FSDS or real-car compatibility.
