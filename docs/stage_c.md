# Khonshu v0.3 — Stage C: global racing line and reactive local planning

## Goal

Stage C turns Stage A's exploratory centerline into an aggressive, boundary-constrained racing line for repeated laps, and adds a separate reactive layer for local disturbances. It is ROS-independent. Whatever path Stage C accepts is passed to Stage B, which recomputes the speed profile for that geometry.

This replaces the earlier handoff, which described a local, receding-horizon shaper that needed no map and fell back to Stage A's line. The chosen architecture splits Stage C into two layers with different timescales:

| Layer | Role | Timescale | Requires |
|---|---|---|---|
| **C1 — global racing line** | Minimum-curvature line on a closed track | once per map / lap boundary | validated closed `TrackCorridor` |
| **C2 — reactive MPPI** | Local trajectory optimization around the C1 line | every control cycle | `ReferenceLine` from C1 + Stage B profile, obstacle cones |

```text
lap 1 (exploration):  Stage A -> Stage B -> follower        (unchanged)
mapping / loop closure (GraphSLAM etc., not in this repo)
                         |  TrackMap (closed blue/yellow rings)
                         v
              build_corridor -> TrackCorridor        (validated)
                         v
        C1 GlobalRacingLinePlanner  (SQP of QPs, dense verification)
                         v
      lap geometry, zero placeholder speeds -> Stage B (fresh G-G profile)
                         v
                 StageCResult  ---------> ReferenceLine
                                              v
 C2 MPPIPlanner (each cycle, cones, state) -> local path -> Stage B -> follower
```

Stage A keeps ownership of cone classification, route choice, local centerline generation, and its stop behavior. Stage C does not modify Stage A. Stage C never silently substitutes a different path: failure returns an explicit stop with a reason, and the *adapter* decides whether to keep following Stage A's validated centerline and must log that decision.

## Handoff status from Stage B (diagnostic evidence, not design limits)

The Stage B rectangle lap was clean. The curved `small_track` run stopped on `initial_speed_exceeds_vehicle_limit` (Stage B), `no_connected_forward_route` and intermittent `state_timestamp_mismatch` (Stage A / adapter). These are recorded gates owned by those layers. Stage C does not cap speed to hide them, and does not weaken those checks. Stage C's only speed-related behavior is that it hands Stage B better (lower-curvature) geometry.

## Closed-track map and corridor contract (`stage_c/corridor.py`)

The repository had **no** map, loop-closure, or corridor support: Stage A is local and the only closed course was a test scenario. Stage C therefore defines the portable contract:

* **`TrackMap`** — what a mapping back end supplies: left and right boundary cone rings, ordered in the direction of travel, plus a frame id. Validated for finite values, ≥ 6 cones per ring, same winding, and left/right consistent with travel direction (left is the inner ring when driving counter-clockwise).
* **`build_track_map(cones)`** — builds a `TrackMap` from color-resolved blue (left) / yellow (right) cones with a nearest-neighbor chain per color. This is the **loop-closure gate**: it raises `CorridorError` if the chain skips a cone (`boundary_chain_gap_exceeds_limit`) or the ring does not close (`boundary_ring_not_closed`). It does not perform SLAM loop closure; it checks that a closed, color-resolved map exists.
* **`TrackCorridor`** — closed, uniformly spaced reference line (`xy`, `s_m`, perimeter `length_m`) with `left_m` / `right_m`, the distances along the left/right normals to the boundary *cone line* (raw: no vehicle or cone allowance). It also carries the boundary rings for dense verification. Construction validates finiteness, monotone `s_m`, positive widths, a minimum width, consistency between `s_m` and node geometry, and that the stated widths actually land on the boundary rings (default 5 cm). Open corridors are rejected (`closed=False` is unsupported by the global optimizer).
* **`build_corridor(track_map)`** — derives the reference by arc-fraction midpoint of the two rings, then re-centers it by ray casting along normals and moving each node to the midpoint (5 iterations), resampling with a periodic spline. A normal that misses a boundary is rejected.

## C1 — global minimum-curvature racing line (`stage_c/racing_line.py`)

### Formulation

Following the minimum-curvature method of Heilmeier et al. (2020) as implemented in TUMFTM's `global_racetrajectory_optimization`, the line is a closed **periodic cubic spline** through nodes

```text
p_i = r_i + d_i * n_i        r_i: corridor reference, n_i: left unit normal, d_i: lateral offset
```

For a periodic cubic spline with chord-length parameter spacing `h_i`, the first and second node derivatives are linear in the node coordinates (`D1 x`, `D2 x`; `stage_c/spline.py`). Curvature is

```text
kappa_i = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)
```

and the objective is the discretized integral of squared curvature plus small regularizers:

```text
minimize  sum_i ds_i * [ w_k kappa_i^2 + w_o d_i^2 + w_s ((d_{i+1} - 2 d_i + d_{i-1}) / h^2)^2 ] + w_slack * sum_i ds_i * slack_i
```

subject to

* `lo_i <= d_i <= hi_i`, with `hi_i = left_i - clearance`, `lo_i = -(right_i - clearance)`, `clearance = cone_radius + vehicle_width/2 + clearance_margin + dense_spacing/2` (the last term is an allowance for sampling the swept footprint; the dense validator uses the same one);
* a curvature limit `|kappa_i| <= utilization * kappa_max + slack_i`, `slack_i >= 0` (soft in the QP so an over-tight limit is reported, not silently infeasible; the dense check is hard);
* a bound on offset slope `|d_{i+1} - d_i| <= max_offset_slope * h_i`;
* a trust region `|d_i - d_i^k| <= trust_radius`.

`kappa_max` is a required configuration value (`tan(delta_max) / wheelbase`), with no default.

### Closed-loop continuity

Periodic cubic-spline interpolation gives C2 closure **by construction**: position, tangent (heading) and second derivative (curvature) match at the seam. This is not assumed: the dense reconstruction measures the seam gaps and rejects `closure_position_discontinuity`, `closure_heading_discontinuity` or `closure_curvature_discontinuity` (tolerances in `StageCConfig`).

### When the QP is linearized — and what that means

Curvature is nonlinear in `d` (numerator bilinear in the first/second derivatives, denominator a 3/2 power). Each QP is therefore built from a **full first-order Taylor expansion** of the nodal curvature about the current line (analytic Jacobian, verified against finite differences in the tests):

```text
kappa(d) ~= kappa(d_k) + J (d - d_k)
```

This is a sequential QP / Gauss-Newton scheme. TUMFTM's iterative minimum-curvature variant also re-solves around the previous solution; ours differs in using the exact Jacobian and in how steps are controlled. After every QP the **nonlinear** merit (true node curvature at the new line, with the new chord spacing) is evaluated. A step that does not decrease it is rejected and re-solved with a larger Levenberg-Marquardt proximal term (`damping_*`). The loop stops on a small step, a relative merit gain below `relative_gain_tolerance`, or exhausted damping.

The result is a **locally optimal minimum-curvature line under a node-based curvature model**. It is **not** an exact nonlinear minimum-time trajectory: minimum-curvature lines are known to be near-optimal for lap time, not time-optimal, and they can be slightly longer than the centerline (our stadium test line is 2.4 % longer than its centerline; on the synthetic circuit the line has 75 % lower integrated curvature). Speed comes only from Stage B's forward/backward G-G pass on the accepted geometry.

### Solver, status and conditioning

* Interface: `QPSolver` (`stage_c/qp.py`) over `lower <= A x <= upper`. **Clarabel** (interior point; Goulart & Chen, 2024) is the default. **OSQP** (ADMM; Stellato et al., 2020) is provided as an alternative adapter.
* Why Clarabel is the default: the minimum-curvature Hessian is ill-conditioned (curvature has a near-null space on straights). On the 157-node synthetic circuit OSQP at 1e-7 tolerance hit its iteration limit; at 1e-4 it converged only after ≈ 90 k ADMM iterations (≈ 9 s), whereas Clarabel converged in ≈ 0.7 s of solver time. The OSQP adapter is kept and unit-tested against Clarabel on a known QP; it is not recommended for the full problem.
* Only status `solved` is accepted. `solved inaccurate`, `primal infeasible`, iteration limits, and a missing solver package each return `valid=False` with `qp_<status>` / `qp_solver_unavailable`. There is no fallback solver.
* Reported conditioning: `spline_system_condition` (the cyclic spline matrix, ≈ 3), `jacobian_density`, QP iteration counts and solve time.
* Linear algebra note: the spline solves use SciPy's Cholesky; NumPy's `linalg.solve` was ≈ 40× slower on the development machine.

### Reconstruction and verification

The accepted nodes are reconstructed as a dense (default 0.1 m) periodic spline and **never published until verified**, at dense spacing and with the rectangular footprint (default 2.4 m × 1.4 m, cone radius 0.15 m, margin 0.20 m):

1. footprint-to-cone clearance for every boundary cone: `distance(rectangle, cone) - cone_radius - sampling_allowance >= clearance_margin`;
2. footprint corners and edge midpoints inside the track polygon (inside the outer ring, outside the inner ring);
3. dense `|kappa| <= kappa_max` (not the QP utilization);
4. C2 seam closure.

If a check fails, nodes bracketing the failing dense points have their bounds **tightened** by the measured deficit (cumulatively) and the QP is re-solved, up to `max_tightening_rounds`; a curvature violation also lowers the curvature utilization. This is the same idea as TUMFTM's iterative bound shrinking. If rounds are exhausted the result is `dense_validation_failed` with the failing reasons, and no path. A corridor with insufficient room is rejected before solving: `corridor_too_narrow` (stations listed in diagnostics) or `corridor_too_narrow_after_clearance_tightening`. The compute deadline is checked between QPs: `stage_c_deadline_exceeded`.

### Handing the line to Stage B (`stage_c/pipeline.py`)

`RacingLine.lap_trajectory()` unrolls a window of the closed line (default one lap + 20 m, so Stage B's braking pass sees the next corner) into the shared `Trajectory`, with **all target speeds zero by construction**. `StageCPlanner.plan(state)` locates the vehicle on the line, rejects `vehicle_far_from_racing_line` (> 2 m by default) or `vehicle_heading_opposes_racing_line`, and calls `StageBPlanner.plan`. Stage B's own failures (for example `initial_speed_exceeds_vehicle_limit`) propagate as the result's `reason`. Stage B's deadline must be sized for a lap-boundary computation: ≈ 0.2–0.3 s for 350 points on the development machine, versus the 30 ms Stage A-local default.

## C2 — reactive MPPI (`stage_c/mppi.py`)

Model Predictive Path Integral control (Williams et al.) samples perturbed control sequences, rolls each through a vehicle model, and moves the nominal sequence toward the exponentially cost-weighted average of the perturbations. It needs no gradients, which suits non-smooth cone and wall costs.

* **Independent of C1.** It consumes only a `ReferenceLine` (dense racing line, Stage B target speed per node, left/right boundary room), built by `ReferenceLine.from_racing_line(line, corridor, stage_c_result)`, plus an `(C, 2)` array of obstacle cones per cycle. It never calls the QP.
* **Model:** kinematic bicycle; state `[x, y, yaw, v, steering]`, controls `[accel, steering_rate]`, so steering is rate-limited by construction. A lateral-acceleration cost keeps rollouts within `max_lateral_accel_mps2`. This is not a dynamic tire model and is appropriate below the tire limit.
* **Rollout implementation:** the batched sample/time loop is Numba-compiled and warmed during planner construction; the first live cycle excludes JIT compilation.
* **Cost:** lateral deviation and heading error from the global line, speed error to the Stage B target, **track-boundary** penalty (footprint extent against the corridor walls, hard penalty on violation), **cone** soft margin plus hard collision penalty (three-disc footprint, matmul distance search), control effort, steering/accel smoothness, lateral-acceleration excess.
* **Update:** `exp(-(S - S_min) / lambda)` weighting. `lambda` is chosen by bisection so the effective sample size is a fixed fraction (default 3 %) of the samples. A fixed temperature failed in testing because hard-collision penalties make costs heavy-tailed (ESS ≈ 90 % ⇒ near-uniform weights ⇒ no optimization). The importance-sampling control-cost term of the information-theoretic formulation is replaced by explicit effort and smoothness costs. This is a simplification, stated here to avoid over-attributing it to the papers.
* **Verification:** the updated nominal is re-simulated and checked with the **exact rectangle** clearance and boundary extent. A failing result returns `valid=False` (`mppi_cone_clearance_below_margin`, `mppi_track_boundary_violation`, `mppi_deadline_exceeded`) with no states or controls. The caller keeps following the global line or stops; MPPI does not hide the failure.
* **Stage B:** `MPPIResult.geometry_trajectory()` resamples the rollout by arc length with zero speeds so Stage B can profile the local path; MPPI's own rollout speeds are not reused.
* **Warm start and determinism:** the nominal sequence shifts one step per cycle; sample 0 is the unperturbed previous nominal. A seeded generator makes identical input sequences give identical outputs.
* **Horizon / rate:** default 2.0 s at 0.05 s steps (40 steps); 1.5–2.5 s is supported. Runtime is measured by `examples/benchmark_stage_c.py`. See "Measured runtime" below; **no 20 Hz claim is made beyond those measurements**. GPU acceleration is not used or needed to meet the measured numbers on the development machine, and remains optional future work.

## EUFS ROS adapter and multi-lap mode

`src/khonshu/stage_c/ros_adapter.py` connects the portable planner to the EUFS node. It requires the complete, color-resolved `/ground_truth/track` map on the `map` frame; `/ground_truth/cones` remains the local observation used by Stage A. SLAM or partial perception maps are not supported by this adapter. C1 and its Stage B reference profile are built once before the follower receives a launchable path. The EUFS line uses 2 cm dense footprint verification with a 0.65 m clearance margin to allow for follower tracking error. C2 runs on each cone update, verifies its local path, and hands that geometry to Stage B for a fresh speed profile. The configured rollout horizon is extended as needed to cover at least 3 m at the speed cap. If MPPI is invalid or its verified local preview is shorter than 3 m, the adapter reports `STAGE_C_GLOBAL_FALLBACK` and publishes a forward 12 m segment of the already-verified C1 line. A deadline miss therefore uses the verified C1 path rather than publishing a short or empty path. The existing pure-pursuit follower follows the profiled path; MPPI controls are not sent directly to the simulator.

The runner accepts `stage_a`, `stage_c`, `stage_a_then_c`, and `fasttube` through `KHONSHU_EUFS_PLANNER_BACKEND`. Its default is a five-lap `stage_a_then_c` run: Stage A drives lap one; Stage C starts on lap two only after a clean first lap. Clean means the planner and follower reported no stop after motion began, the state machine did not enter an emergency state, the sampled ground-truth vehicle rectangle did not intersect a cone, and the last planner status is valid at the lap boundary. If any gate fails, the follower stops and Stage C is not enabled. It remains stopped while the Stage C planner prepares the next path.

In EUFS `stage_a_then_c` mode, Stage A's specific `no_connected_forward_route` result uses the verified forward C1 segment as a recovery path. This handles the small-track section where every local start segment is rejected for cone clearance. Other Stage A failures still publish an explicit stop. The recovery path keeps lap one eligible for the clean-lap gate only if the follower completes without a stop or cone contact.

The EUFS runner defaults to 256 MPPI samples, a 3.0 s base horizon, a 3 m minimum local preview, and a 10 s planning allowance. Its Stage C profile ceiling defaults to 10 m/s; curvature and the 0.25 G-G safety factor lower targets where needed. The follower uses a 1.0 m base lookahead extended by measured speed over 0.8 s. These settings completed the five-lap `small_track` validation documented in `docs/testing.md`; they do not establish a 20 Hz rate or guarantee that an unvalidated course is safe at the same speed.

## Acceptance criteria and status

| # | Criterion | Status |
|---|---|---|
| 1 | Core imports no ROS; deterministic for identical input | Done — tests `test_planning_is_deterministic`, `test_same_seed_gives_identical_plans_and_different_seed_differs` |
| 2 | Corridor contract validated (closure, finiteness, widths, ring consistency) | Done — 5 corridor tests |
| 3 | Closed-loop position/heading/curvature continuity | Done — dense seam check |
| 4 | Feasible curved cases lower integrated κ² without dropping below the configured margin | Done — circle and stadium (75 % reduction on the synthetic circuit); independent 0.02 m re-check |
| 5 | Infeasible / failure cases never publish a path | Done — narrow corridor, impossible curvature, solver failure ×3, bound-ignoring solver, deadline |
| 6 | Stage B receives zero-speed geometry and recomputes | Done — `test_stage_c_feeds_stage_b...`, `test_a_changed_line_gets_a_changed_profile` |
| 7 | MPPI deterministic, bounded, avoids injected cone, reports infeasibility | Done — 10 tests |
| 8 | Runtime benchmarked, not assumed | Done on the development machine only |
| 9 | Simulator integration | Five-lap Stage A-to-C runs completed cleanly in EUFS `small_track` and FSDS track A. The EUFS 10 m/s ceiling was curvature-limited to a measured 8.32 m/s peak. Other courses, perception maps, and real-vehicle behavior still need validation. |

## Measured runtime (development machine)

Windows 11, Python 3.12, NumPy 2.4.6, `examples/benchmark_stage_c.py`, synthetic 156 m circuit (157 nodes), closed-loop MPPI, first 5 cycles dropped. Re-run on the target computer before relying on any number.

* Global line: ≈ 1.0–2.3 s end to end over several runs (4 SQP iterations, ≈ 0.7–1.3 s in the QP solver). Lap-boundary cost, not per cycle. Larger tracks are not yet measured; dense spline operators grow roughly with `N^2`–`N^3`.
* Stage B profile of the unrolled lap: ≈ 0.2 s for 352 points.
* MPPI closed loop, 80 cycles, 98 map cones, 0 invalid cycles in every row:

| horizon (s) | samples | median (ms) | p95 (ms) | max (ms) |
|---|---|---|---|---|
| 1.5 | 256 | 17.7 | 21.1 | 23.9 |
| 1.5 | 512 | 27.1 | 33.1 | 67.9 |
| 1.5 | 1024 | 47.7 | 70.8 | 213.3 |
| 2.0 | 256 | 29.3 | 54.0 | 133.4 |
| 2.0 | 512 | 38.5 | 48.4 | 55.8 |
| 2.0 | 1024 | 67.5 | 193.2 | 471.9 |
| 2.5 | 256 | 27.1 | 32.1 | 34.1 |
| 2.5 | 512 | 40.7 | 47.6 | 59.4 |
| 2.5 | 1024 | 65.3 | 78.4 | 146.3 |

**Reading:** on this machine timings are noisy (an earlier run of the same code gave 12.9 ms median / 16.9 ms p95 for 2.0 s × 256). Medians are under the 50 ms budget for 256–512 samples, but several rows have p95 or maximum above 50 ms. **20 Hz is therefore not demonstrated**: it is plausible at 256 samples with a 1.5–2.5 s horizon, but needs a quieter run or the target computer, and a decision on whether to drop late cycles. Per-cycle cost is dominated by NumPy call overhead, not arithmetic (256 vs 512 samples differ by < 2×). Next steps are float32 rollouts, a precomputed static-cone distance field, or Numba (already a dependency) for the rollout loop.

## Out of scope / later

* **Mission-specific Acceleration and Skidpad trajectory generators** (the repository already vendors skidpad/acceleration relocalization from FaSTTUBe). Recorded as a later extension: they would be mission planners feeding Stage B, not part of the racing-line or MPPI layers.
* **Online / open-corridor optimization**, as the winning-team paper adapts the method to unclosed tracks: needs non-periodic spline end conditions and a Stage A corridor extraction. Not implemented.
* SLAM / loop closure itself, multi-lap map refinement, minimum-time (time-weighted) optimization, tire/powertrain/aero models, variable friction, dynamic-model MPPI, learned racing-line selection, real-car deployment before a measured corridor, G-G envelope, controller tracking and braking validation exist.
* SLAM, loop closure, map refinement, and support for partially observed or open corridors. The EUFS adapter consumes a complete ground-truth cone map and is not a mapping solution.

## Implementation map

```text
src/khonshu/stage_c/
  config.py      StageCConfig (vehicle, clearance, QP, closure settings)
  corridor.py    TrackMap, build_track_map, TrackCorridor, build_corridor, ray casting
  spline.py      periodic cubic-spline operators, curvature, analytic Jacobian
  qp.py          QPSolver protocol, ClarabelSolver (default), OSQPSolver
  validation.py  dense reconstruction, footprint/polygon/curvature/closure checks
  racing_line.py GlobalRacingLinePlanner, RacingLine (SQP + bound tightening)
  pipeline.py    StageCPlanner: racing line -> Stage B, explicit stops
  mppi.py        ReferenceLine, MPPIConfig, MPPIPlanner, MPPIResult
  ros_adapter.py simulator-neutral bridge: closed map -> C1 -> C2 -> Stage B local path
tests/test_stage_c.py        corridor, spline, QP, failure, clearance, Stage B chain
tests/test_stage_c_mppi.py   deterministic MPPI behavior
examples/benchmark_stage_c.py  measured runtimes
```
