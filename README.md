# Khonshu Algorithm

Portable path planning for Strathmore Racing Club's Formula Student autonomous car. The core maps partial cone observations and vehicle state to a checked trajectory; ROS adapters connect it to simulators and, later, the real vehicle.

## Stage A v0.1

The active Stage A planner combines Delaunay-supported cone topology, a 5 m bounded-radius cone-pair graph, cross-track midpoint and supported Voronoi candidates, cost-based Dijkstra route selection, cubic-spline smoothing, and cone/cross-section validation. Blue/yellow colors are soft hints, unknown cones may contribute geometrically, and orange cones are treated as interior obstacles by default. The retained FaSTTUBe planner is available as an independent comparison backend.

The ROS-independent Python core is in `src/khonshu`. The EUFS adapter uses timestamp-matched cone and odometry data. The FSDS Stage A adapter uses the simulator's testing-only ground-truth map and odometry for a repeatable cross-simulator lap; it does not validate FSDS perception. Real-car adapters are not implemented yet.

## Setup

Use Python 3.9 or newer in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test,visualize]"
```

On Linux, activate with `source .venv/bin/activate` instead.

## Minimal use

```python
from khonshu import Cone, ConeColor, StageAPlanner, VehicleState

planner = StageAPlanner()
cones = [
    *[Cone(x, 2.0, ConeColor.BLUE) for x in (3.0, 6.0, 9.0, 12.0)],
    *[Cone(x, -2.0, ConeColor.YELLOW) for x in (3.0, 6.0, 9.0, 12.0)],
]
state = VehicleState(x=0.0, y=0.0, yaw_rad=0.0, speed_mps=0.0, timestamp_s=0.0)
trajectory = planner.plan(cones, state)

if trajectory.emergency_stop:
    print("Stop requested:", trajectory.reason)
else:
    print("Waypoints:", len(trajectory.points))
```

Positions are meters in a right-handed frame (`x` forward, `y` left); yaw is radians counter-clockwise from +x. The planner searches in a vehicle-aligned frame and returns the accepted path in the input frame. Stage A supplies a safety-checked centerline; the ROS-independent Stage B module assigns curvature- and G-G-limited target speeds. The conservative EUFS integration uses a 1.5 m/s cap. See [Stage B design and status](docs/stage_b.md).

## Run and compare

```powershell
python -m pytest tests/test_stage_a.py tests/test_stage_b.py -q
python examples/visualize_synthetic.py --planner stage_a --scenario false_positives
python examples/visualize_full_circuit_3d.py
python examples/benchmark_synthetic.py --planner stage_a --iterations 50
```

The full-circuit visualization replays the local Stage A planner at poses around a synthetic closed course and saves `artifacts/full-circuit-3d.png` plus a self-contained, rotatable `artifacts/full-circuit-3d.html`. Cone height is shown for perspective; track geometry and Delaunay triangulation remain in the XY plane.

For the visible EUFS run, execute `bash ros2/khonshu_eufs/run_eufs_stage_a_lap.sh` from the repository root in WSL. It defaults to `small_track` and the `stage_a_then_c` strategy: Stage A + Stage B run lap one; after a clean lap, Stage C's verified racing line and MPPI local planner run lap two. A lap is clean only if the follower and planner report no stop and the measured vehicle footprint does not intersect a cone. Select `stage_a`, `stage_c`, or `fasttube` directly with `KHONSHU_EUFS_PLANNER_BACKEND`; direct modes run one lap by default. Set `KHONSHU_EUFS_TRACK=rectangle` to replay the conservative baseline, `KHONSHU_STAGE_A_BUDGET_MS` to tune the Stage A deadline, `KHONSHU_STAGE_C_MPPI_SAMPLES` to change the MPPI sample count (default 256), or `KHONSHU_SHOW_RVIZ=0` to disable RViz. See [testing instructions](docs/testing.md), [architecture and limits](docs/architecture.md), the [Stage B status](docs/stage_b.md), and the [Stage C design and status](docs/stage_c.md).

For a visible FSDS Stage A run in WSL, execute `bash ros2/khonshu_fsds/run_fsds_stage_a.sh`. It restarts FSDS to restore the track state, resets the car to the start, uses ground-truth track and odometry, targets 5 m/s by default, and leaves the simulator open after completion. This checks planner and coordinate-frame integration; it does not validate FSDS perception or real-car performance.

The local FaSTTUBe source provenance and license are recorded in `third_party/ft-fsd-path-planning/UPSTREAM.md`. Its output is not a silent fallback: Stage A rejects an invalid plan by returning an empty trajectory and an explicit stop reason.

## Repository map

```text
src/khonshu/
  types.py                 shared ROS-independent inputs and trajectory types
  planner.py               retained FaSTTUBe comparison backend
  stage_a/
    config.py              Stage A tuning and vehicle geometry parameters
    topology.py            cone filtering, Delaunay, cross-sections, Voronoi
    search.py              collision-checked candidate graph and Dijkstra
    safety.py              vehicle footprint and track-section checks
    smoothing.py           cubic spline and checked polyline sampling
    planner.py             Stage A pipeline orchestration
  stage_b/
    config.py              vehicle envelope and profile settings
    geometry.py            trajectory validation and distance parameterization
    velocity_profile.py    curvature and G-G constrained speed profile
    planner.py             Stage B pipeline orchestration
ros2/khonshu_eufs/         EUFS adapters, follower, launch scripts, RViz config
ros2/khonshu_fsds/         FSDS Stage A ground-truth adapter and run script
tests/                     deterministic planner and geometry checks
examples/                  synthetic visualizations and benchmarks
docs/                      architecture, setup, validation, and references
```

Import stable core types and planners from `khonshu`. Keep ROS message handling in `ros2/`; keep algorithm stages ROS-independent under `src/khonshu/`. Stage C (`src/khonshu/stage_c/`) provides the closed-track corridor contract, a verified minimum-curvature racing line, and a reactive MPPI layer, all verified offline only; see [docs/stage_c.md](docs/stage_c.md) for architecture, measured runtime, and open work.
