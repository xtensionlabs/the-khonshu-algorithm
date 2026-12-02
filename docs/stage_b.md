# Khonshu v0.2 - Stage B trajectory generation

## Purpose

Stage B consumes a valid, safety-checked Stage A trajectory and assigns a physically feasible target-speed profile. It remains a pure Python planning component with no ROS imports. ROS adapters provide the current vehicle speed and vehicle limits, then translate the result for a simulator or controller.

Stage A remains the authority for route selection, centerline construction, collision checks, and its existing stop behavior. Stage B does not silently repair or replace a rejected Stage A path.

## Current baseline

- Stage A returns a sampled path with `s_m`, `x`, `y`, signed curvature, and a constant `target_speed_mps`.
- Stage A currently creates the path with a natural cubic spline and validates the sampled path against cone clearance, vehicle footprint, and supported cross-sections.
- A rejected Stage A plan has no points, `valid=False`, `emergency_stop=True`, and a reason.
- The shared trajectory has no current-speed field. Stage B therefore receives measured speed as an explicit input rather than inferring it from the trajectory.
- The EUFS adapter publishes `nav_msgs/Path` for visualization and one stamped trajectory array containing each point's x/y/speed for the follower.

## Progress

- [x] Document the Stage B contract and safety decisions.
- [x] Implement the ROS-independent trajectory validation and configurable G-G speed profiler.
- [x] Carry the stamped per-point speed profile through the EUFS adapter to the follower.
- [x] Add and run focused Stage B acceptance tests.
- [x] Complete a clean conservative EUFS rectangle lap and inspect the speed profile.
- [x] Evaluate the installed `comp_2021`, `peanut`, and `small_track` courses and record their planner/runtime stop behavior.
- [ ] Complete a cone-free lap on a curved EUFS course; carry this integration check into Stage C work.
- [ ] Calibrate the envelope against repeated EUFS and real-car data.

The Stage B v0.2 implementation scope is complete as a ROS-independent speed-profile core and EUFS profile adapter. Curved-course integration is not yet closed. A conservative rectangle lap completed cleanly at a 1.5 m/s cap, 0.25 G-G safety scale, 1.0 m steering lookahead, and separate 0.6 m speed preview. The initial 3 m/s run caused cone strikes and steering saturation; the lower-speed setup removed those on the rectangle. On the smaller curved `small_track`, the follower stopped safely after Stage B reported `initial_speed_exceeds_vehicle_limit`; Stage A also reported `no_connected_forward_route`, and the adapter observed occasional `state_timestamp_mismatch`. Preserve these as integration gates. Earlier EUFS timing samples measured 927 ms for a first 55-cone `comp_2021` plan and 349 ms for a 51-cone `peanut` plan. The runner exposes `KHONSHU_STAGE_A_BUDGET_MS` (500 ms default) to tune Stage A's planning deadline per track. The real-car envelope still requires calibration.

### Stage B v0.2 closure

The core acceptance suite passed six focused tests, and the profile-driven EUFS adapter completed a clean conservative rectangle lap. The curved `small_track` attempt stopped on an explicit Stage B feasibility failure and Stage A route/timestamp decisions; it did not establish a clean curved lap. This closes the Stage B implementation milestone with known limitations, not the curved-course validation gate. No more Stage B simulator runs are planned in this iteration. Stage C and its offline checks can proceed while retaining `initial_speed_exceeds_vehicle_limit`, `no_connected_forward_route`, and `state_timestamp_mismatch` as visible integration gates. Do not hide these stops by weakening the checks.

## Stage B v0.2 scope

### Included

1. Validate the incoming trajectory before doing dynamics calculations.
2. Preserve the Stage A x/y path and curvature. Recompute cumulative distance from consecutive x/y samples for the dynamics passes, so acceleration calculations use geometric distance.
3. Compute a local speed ceiling from the curvature and the configured lateral-acceleration capability.
4. Apply braking limits in a backward pass and acceleration limits in a forward pass.
5. Check the resulting lateral and longitudinal demand against a configurable speed-dependent G-G envelope.
6. Return the same trajectory contract with the measured speed profile in `target_speed_mps`, preserving frame and timestamp.
7. Propagate Stage A stops unchanged. Return an empty emergency-stop trajectory if Stage B input is malformed or a feasible profile cannot be produced.
8. Keep timing and feasibility diagnostics available from the Stage B planner.

### Deferred

- Lateral racing-line optimization or centerline offsets. Stage B does not move the line; Stage C (global racing line on a closed corridor, see [Stage C](stage_c.md)) owns this and hands zero-speed geometry back to Stage B for a fresh profile.
- A second smoothing pass. Stage A already outputs a C2 cubic-spline path. An unconstrained second fit could leave the checked corridor.
- Full minimum-time, aerodynamic, powertrain, thermal, tire-load-transfer, and friction-map optimization. These require vehicle data and more model validation than v0.2 has.
- A generated ROS interface package. The current adapter uses one stamped, two-dimensional `Float64MultiArray` for atomic x/y/speed delivery alongside the visualization-only `nav_msgs/Path`.

## Geometry and spline policy

Stage B uses the validated Stage A path as its geometric reference. Stage A's cubic interpolation is already C2 smooth, and each Stage A sample includes curvature. Stage B may reparameterize distance but does not move x/y coordinates in v0.2.

Cubic B-spline fitting remains a candidate for a later geometry-refinement feature. It should have a bounded deviation from the Stage A path, preserve endpoint behavior, and be checked against the track corridor after fitting. That requires corridor constraints to be part of the Stage B input contract. B-spline fitting by itself does not make a trajectory safe or dynamically feasible.

## Vehicle envelope and speed model

Stage B requires explicit `StageBConfig` vehicle limits. There are no guessed friction or acceleration defaults. A configuration contains:

- maximum speed;
- a safety scale in `(0, 1]`;
- a speed-indexed G-G envelope with peak lateral acceleration, peak drive acceleration, and peak braking deceleration;
- a Stage B compute-time budget.

The first envelope representation is a speed-dependent friction ellipse. At speed `v`, the available lateral acceleration is `ay_max(v)`. For lateral demand `ay`, the longitudinal acceleration magnitude is reduced by the combined-grip factor:

```text
utilization = abs(ay) / ay_max(v)
ax_available = ax_peak(v) * sqrt(max(0, 1 - utilization**2))
```

Drive and braking peaks are separate. The safety scale reduces all envelope limits before use. This supports conservative speed-dependent limits, while leaving the public envelope boundary suitable for later replacement by measured G-G slices that are asymmetric or non-elliptical. Speed limits must not exceed the configured envelope range unless the envelope explicitly supports that range.

The EUFS lap helper supplies an explicit conservative envelope from the installed dry `DynamicBicycle` model: mass 225 kg, gravity 9.81 m/s², tire peak factor `D=1.60`, downforce coefficient 1.9, input acceleration range -10 to +3 m/s², and model speed ceiling 30 m/s. Lateral peak is derived from `D * (g + C_down * v² / mass)` at 0 and 30 m/s. After cone strikes at a 3 m/s test cap, the current integration uses a 0.25 safety factor and 1.5 m/s cap while validating follower tracking. These are simulator limits for the dry model, not validated real-car limits.

At each path point, curvature imposes:

```text
ay_required = speed**2 * abs(curvature)
speed <= sqrt(ay_available / abs(curvature))
```

The implementation solves the speed-dependent lateral limit numerically, then performs a backward braking pass and forward acceleration pass using geometric segment distance. At each segment it checks combined lateral and longitudinal demand against the envelope. The initial condition is measured vehicle speed. If that speed is already outside the path's feasible envelope, or braking distance exceeds the available path, Stage B fails closed with an emergency stop.

The end of a local observation horizon is not a stop line. Stage B does not force a zero terminal speed unless a future explicit terminal-speed constraint is supplied.

## Public API and module boundaries

```text
khonshu.stage_b
  config.py            StageBConfig and speed-indexed G-G envelope
  geometry.py          trajectory validation and geometric distance
  velocity_profile.py  curvature caps and forward/backward passes
  planner.py           StageBPlanner orchestration and diagnostics
```

The public call is `StageBPlanner(config).plan(trajectory, initial_speed_mps)`. It returns a `Trajectory` using the shared portable data types. Stage A's public API and planner algorithm remain unchanged.

## Failure behavior

- Stage A `valid=False` or `emergency_stop=True`: propagate the original stop trajectory and reason.
- A supposedly valid path with fewer than two distinct points, non-finite values, or non-increasing source distance: return an empty Stage B stop with a specific reason.
- A speed or G-G feasibility failure: return an empty Stage B stop with a specific reason; never publish an unverified partial speed profile as valid.
- Deadline exceeded: return an empty Stage B stop.

## EUFS integration boundary

The EUFS adapter publishes geometry on `nav_msgs/Path` for RViz and a single `/khonshu/trajectory` `Float64MultiArray` for control. Its rows contain `(x_m, y_m, target_speed_mps)`; the first dimension label carries a protocol version and the ROS stamp. The follower validates the layout and finite, non-negative speeds, then commands the Stage B speed from a short, configurable preview distance. This allows acceleration from rest while the Stage B forward/backward profile controls acceleration and braking along the path. Steering uses a separate, longer pure-pursuit lookahead. A single control message prevents path/profile delivery races. It stops on empty or stale trajectories and stale odometry. Speed is not encoded in pose z.

The EUFS model envelope is a conservative first simulator setting. Before hardware use, replace it with a measured, vehicle-specific G-G envelope and validate command tracking, braking distance, and timing on repeated runs.

## Acceptance checks for implementation

- Valid straight and curved paths retain their Stage A x/y geometry and receive finite, non-negative target speeds.
- Every point satisfies the configured lateral-acceleration and speed limits.
- Every segment satisfies forward drive and backward braking limits, including combined G-G demand.
- Lower friction or a lower safety scale cannot increase the resulting speed profile.
- Invalid Stage A trajectories preserve the stop decision and reason.
- Malformed input, impossible initial speed, insufficient braking distance, and deadline overruns produce an empty emergency-stop trajectory.
- The numerical passes are deterministic and remain within the configured planning budget for the Stage A local horizon.

## Later trajectory-planning stages

Once track-corridor bounds are exposed and vehicle limits are calibrated, add constrained B-spline or minimum-curvature lateral refinement. Minimum-time optimization, aerodynamic drag/lift, drivetrain power limits, and variable friction maps remain later extensions. These should be evaluated against the v0.2 baseline rather than folded into an uncalibrated first speed profiler.
