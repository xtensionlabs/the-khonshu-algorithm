# Khonshu v0.1 architecture

## Planning pipeline

```text
EUFS / FSDS / real-car adapter
              |
      Cone[] + VehicleState
              |
    StageAPlanner (core)
  local geometry in vehicle frame
  Delaunay + bounded-radius cone graph
  cross-track midpoint candidates
  Voronoi medial-axis support
  cost-based Dijkstra route search
  spline + cone, vehicle-footprint, and boundary checks
              |
 Validated centerline trajectory
             |
   StageBPlanner (core)
 curvature + speed-dependent G-G
 forward braking / acceleration passes
             |
 Trajectory (global-frame x/y, s,
        curvature, target speed)
              |
   simulator or vehicle controller
```

The core has no ROS dependency. It accepts cone locations and vehicle pose in a common frame, converts the observations into a vehicle-aligned planning frame, then converts the accepted trajectory back to the input frame. Adapters own timestamps, ROS messages, TF, and command topics. EUFS and FSDS Stage A adapters currently use simulator ground truth for development. The FSDS adapter uses its testing-only full track and odometry topics, so it checks planner and frame integration but not perception. Real-car integration remains future work.

## Repository topology and extension points

The `khonshu` package keeps shared data types and planning algorithms independent from ROS. Stages A and B are split by responsibility so a change to one planning step has a narrow home:

| Module | Responsibility |
|---|---|
| `src/khonshu/types.py` | Shared cone, vehicle-state, and trajectory contracts |
| `src/khonshu/stage_a/config.py` | Geometry, vehicle footprint, and runtime settings |
| `src/khonshu/stage_a/topology.py` | Observation filtering, Delaunay evidence, cross-sections, and Voronoi candidates |
| `src/khonshu/stage_a/search.py` | Candidate graph construction, edge safety, and Dijkstra route selection |
| `src/khonshu/stage_a/safety.py` | Swept-footprint clearance and track-section checks |
| `src/khonshu/stage_a/smoothing.py` | Cubic spline and checked polyline sampling |
| `src/khonshu/stage_a/planner.py` | Stage A orchestration and the public `StageAPlanner` API |
| `src/khonshu/stage_b/config.py` | Vehicle envelope and Stage B runtime settings |
| `src/khonshu/stage_b/geometry.py` | Validated trajectory checks and geometric distance parameterization |
| `src/khonshu/stage_b/velocity_profile.py` | Curvature caps and G-G constrained forward/backward passes |
| `src/khonshu/stage_b/planner.py` | Stage B orchestration and public `StageBPlanner` API |
| `src/khonshu/stage_c/` | Closed `TrackMap`/`TrackCorridor` contract, periodic-spline QP racing line (Clarabel/OSQP), dense verification, Stage B chaining, MPPI local planner |
| `ros2/khonshu_eufs/` | ROS message conversion, live diagnostics, pure-pursuit validation, and RViz setup |
| `ros2/khonshu_fsds/` | FSDS ground-truth message conversion, Stage A follower, lap runner, and run diagnostics |

Import `StageAConfig` and `StageAPlanner` from `khonshu` or `khonshu.stage_a`; both remain stable public entry points. Stage B's `GGEnvelope`, `StageBConfig`, and `StageBPlanner` are available from `khonshu` or `khonshu.stage_b`. Add new topology proposals in `stage_a/topology.py`, search policies in `stage_a/search.py`, safety rules in `stage_a/safety.py`, and interpolation methods in `stage_a/smoothing.py`. Keep shared trajectory types in `types.py` and ROS-specific code in the adapter directory.

Stage B is a separate ROS-independent module that consumes a validated Stage A trajectory and measured vehicle speed, then returns a feasible curvature- and G-G-limited speed profile. It preserves Stage A's path geometry and stop behavior. See the [Stage B v0.2 design and implementation contract](stage_b.md). The Stage C racing-line optimizer uses the same portable trajectory boundary without coupling optimization code to ROS.

## Stage A — track geometry and centerline

`StageAPlanner` is the default ROS preview planner and has an independent `LocalPlanner`/FaSTTUBe comparison path.

1. **Build cone topology.** SciPy Delaunay edges identify locally supported cone neighbors. The planner also considers geometrically plausible cone pairs inside a 5 m radius. It does not use Delaunay as a hard gate: the CLC lane-detection paper describes how false-positive cones can remove a correct boundary edge from a Delaunay-only graph.
2. **Propose cross-track sections.** Opposite blue/yellow colors are a soft hint. Unknown and mislabeled cones are eligible when their geometry supports a cross-track pair. Pairs are filtered by plausible track width, distance, and orientation; their midpoints are centerline candidates.
3. **Add Voronoi support.** Finite Voronoi vertices near supported cross-track midpoints add between-section medial-axis candidates. Unbounded regions and vertices unsupported by cone pairs are excluded.
4. **Choose a continuous route.** A directed candidate graph connects nearby points. Dijkstra minimizes distance, candidate-quality, and heading-change costs, then selects the best reachable observation horizon. This is a center-candidate search; it is not a claim to reproduce CLC's two-boundary backtracking search or its learned candidate ranker.
5. **Smooth and validate.** A chord-length parameterized cubic spline is sampled at fixed spacing. The planner checks centerline clearance and sweeps a configurable rectangular vehicle footprint along candidate edges and the final path. The default footprint is 2.4 m by 1.4 m, inflated by a 0.15 m cone radius and 0.25 m tracking margin. It also rejects paths that leave supported cross-sections, insufficient evidence, and over-budget cycles. An invalid result is an empty trajectory with `emergency_stop=True`.

The KIT winning-team paper supports Delaunay filtering, boundary inference, cross-track midpoint control points, and spline smoothing. Voronoi support and explicit cost-based centerline search are additions in our branch, not methods attributed to that paper. See the [reference index](REFERENCES.md).

## Stage A v0.1 limits and simulator integration

- Stage A retains a constant baseline target speed. Stage B replaces it with a curvature- and G-G-constrained profile in the EUFS adapter; the conservative integration cap is 1.5 m/s.
- The planner enforces a configurable 0.8 m centerline clearance and a rectangular swept-footprint check. The footprint dimensions are a conservative v0.1 model and should be matched to the EUFS collision mesh and measured car before hardware use; these checks are not a complete vehicle safety case.
- The default planning deadline is 30 ms. The check runs after computation, so a consumer must stop on an empty or stale path. The EUFS follower does this and also stops on stale odometry.
- `run_eufs_stage_a_lap.sh` defaults to `stage_a_then_c`: Stage A and Stage B drive lap one, then Stage C's verified closed-track line and MPPI local path are enabled for lap two only if lap one has no planner/follower stop or measured cone contact. Set `KHONSHU_EUFS_PLANNER_BACKEND=stage_a`, `stage_c`, or `fasttube` to select a one-lap mode. It defaults to the smaller `small_track`; set `KHONSHU_EUFS_TRACK=rectangle` to replay the clean baseline. The Stage C adapter requires the complete closed, color-resolved ground-truth cone map. RViz opens by default; set `KHONSHU_SHOW_RVIZ=0` to disable it. MPPI uses a 50 ms hard deadline and 256 samples by default; this setting does not establish a 20 Hz guarantee. The EUFS run is a simulator integration result only.
- `run_fsds_stage_a.sh` restarts FSDS to restore cones, resets the car to the start location, connects Stage A to testing-only ground-truth track and odometry topics, and publishes the simulator's `ControlCommand`. It defaults to track A, a 5 m/s target, a 1.0 m base lookahead extended by a 0.4 s speed horizon, a 10 Hz planning rate, and a 500 ms planning budget. It isolates ROS traffic in domain 42 and leaves FSDS open after a lap. The run validates Stage A portability and the coordinate conversion, not FSDS perception or real-car performance.
- `LocalPlanner` retains the MIT-licensed FaSTTUBe pipeline for branch comparison. It is not silently used as a fallback when Stage A rejects a plan.

## Later stages

1. **Robust topology:** add deterministic boundary-pair/backtracking search with explicit lane-width and turn constraints; replay real perception logs with false positives, missing boundaries, and color errors. Compare with the current radius/Delaunay graph and FaSTTUBe.
2. **Dynamics and speed:** Stage B v0.2 implements curvature limits and a configurable speed-indexed G-G forward/backward velocity pass. It passed focused core tests and a clean conservative EUFS rectangle lap. Curved-course stops and envelope calibration remain recorded in [Stage B](stage_b.md).
3. **Racing line and reactive planning:** Stage C v0.3 has a ROS adapter for a complete EUFS ground-truth map: a global minimum-curvature line on a validated closed `TrackCorridor` (C1) feeds a vectorized MPPI local path (C2), with Stage B recomputing the speed profile. See [Stage C](stage_c.md). SLAM / loop closure itself and EUFS performance validation remain open.
4. **Portability:** compare Stage A path geometry, stop decisions, latency, and collision outcomes across EUFS and FSDS, then add a real-car adapter after its sensors and vehicle frame are calibrated.

The winning-team report describes a larger stack that includes mapping, G-G-aware velocity profiling, and minimum-curvature trajectory optimization. Stage B implements the first speed-profile baseline; mapping and corridor-constrained minimum-curvature optimization remain later work. These capabilities are not claimed for the Stage A v0.1 planner.
