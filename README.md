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

For the visible EUFS run, execute `bash ros2/khonshu_eufs/run_eufs_stage_a_lap.sh` from the repository root in WSL. The default is a five-lap A→C run on `small_track`: Stage A explores on lap one, then Stage C's verified racing line and MPPI local planner run laps two through five if lap one is clean. Stage A is capped at 1.5 m/s; Stage C has a 10 m/s ceiling, with curvature and the 0.25 G-G profile setting each target. The validated follower uses a 1.0 m base lookahead plus 0.8 s of speed scaling. Change tracks with `KHONSHU_EUFS_TRACK=<track_name>`; Stage C expects a complete, closed, color-resolved track map. For a new course, first use a conservative Stage C cap such as `KHONSHU_STAGE_C_MAXIMUM_SPEED_MPS=5.0`, inspect a full clean lap and cone clearances, then raise the ceiling. Direct `stage_a`, `stage_c`, or `fasttube` modes run one lap. See [testing instructions](docs/testing.md), [architecture and limits](docs/architecture.md), the [Stage B status](docs/stage_b.md), and the [Stage C design and status](docs/stage_c.md).

For a visible FSDS run in WSL, execute `bash ros2/khonshu_fsds/run_fsds_stage_a.sh`. It restarts FSDS to restore the track state, resets the car, and leaves the simulator open after the run. The one-lap default exercises Stage A at 5 m/s. Set `KHONSHU_FSDS_LAP_COUNT=5` to run Stage A on lap 1 and activate the shared Stage C and Stage B profile chain from lap 2 only after a clean first lap. In five-lap mode the car waits at the start while Stage C's map and racing line are precomputed, keeping that CPU-heavy setup out of lap 1. The later-lap speed profile has a 10 m/s ceiling by default; curvature and the configured G-G envelope set each target. The validated FSDS settings use a 0.35 G-G safety factor and 0.4 m footprint-clearance margin. The five-lap mode finishes with a controlled stop at least 0.2 m past the orange start/finish gate. This validates planner and coordinate adaptation with FSDS ground truth; it does not validate FSDS perception or real-car performance. See [FSDS run and metrics details](docs/testing.md#fsds-stage-a-through-c-validation-in-wsl).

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
