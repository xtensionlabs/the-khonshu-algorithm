# Khonshu v0.3 — Stage C corridor-constrained trajectory shaping

## Goal

Stage C takes Stage A's validated centerline and creates a smoother, lower-curvature racing line while staying inside the cone-defined track corridor. It remains ROS-independent. Stage B then recomputes the speed profile for the shaped path.

The first Stage C version is local and receding-horizon. It does not require global mapping or loop closure. It preserves Stage A's stop decision and keeps its centerline as a known-valid baseline.

## Handoff from Stage B

Stage B v0.2 implementation is closed as a core speed-profile baseline, with curved-course validation still open. Its focused tests passed, and the EUFS profile adapter completed a clean conservative rectangle lap. A curved `small_track` attempt stopped safely when Stage B found the measured speed infeasible for the available path curvature; Stage A also reported a disconnected forward route, with occasional cone/state timestamp mismatch. Keep these as explicit integration gates.

The initial Stage C work should define the geometry contract and offline acceptance cases. It should not start with another EUFS run.

## Required input contract

Stage A currently returns a path and diagnostics, but not a reusable left/right corridor at each path station. Stage C needs that corridor. Add a separate portable corridor value type aligned to centerline stations:

- centerline station `s_m` and `(x, y)`;
- local tangent and normal, or enough data to compute them;
- available left and right displacement after cone and swept-vehicle clearance;
- validity/source metadata for each supported section.

The Stage C adapter should reject inconsistent, non-finite, or unsupported corridor data. Stage A continues to own cone classification, route choice, centerline generation, and its existing stop behavior. The Stage A algorithm only changes if exposing its already-computed cross-sections requires a narrow output-contract extension.

## Candidate optimization

Parameterize the shaped path by lateral offsets `d_i` along the Stage A centerline normals. Keep the initial optimization deterministic and convex:

```text
minimize  w_curvature * sum(curvature_i^2)
        + w_offset    * sum(d_i^2)
        + w_smooth    * sum((d[i+1] - 2*d[i] + d[i-1])^2)
```

Subject to:

- `-right_bound_i <= d_i <= left_bound_i`, with bounds reduced by the vehicle footprint and a configurable safety margin;
- fixed or tightly bounded start/end offsets and heading behavior;
- bounded lateral-offset changes and curvature, preventing sharp kinks or infeasible steering;
- dense-sample swept-footprint clearance against every cone and corridor section after reconstruction.

The objective balances lower curvature with a preference for the checked centerline. Weights and limits must be explicit configuration, with no guessed vehicle friction values. Use a solver interface so an optional sparse QP solver can be added without coupling the planner core to ROS.

## Pipeline and failure behavior

1. Validate the Stage A path and corridor contract.
2. Build a local offset optimization problem over a bounded horizon.
3. Solve for offsets and reconstruct `(x, y)` samples with consistent station and curvature.
4. Recheck dense geometry, corridor bounds, cone clearance, endpoint continuity, and compute deadline.
5. Pass the accepted path to Stage B for a new G-G speed profile.

If Stage A rejected its plan, propagate that stop unchanged. If Stage A supplied a valid path but Stage C data or optimization is unavailable, retain the validated Stage A centerline as the baseline and report a fallback diagnostic. Never publish a partially solved or geometrically unverified racing line.

## Acceptance criteria

- The Stage C core imports no ROS modules and gives deterministic results for identical inputs.
- Every output sample stays inside its corridor and satisfies the vehicle-footprint clearance check at dense spacing.
- Start/end position and heading remain continuous with the Stage A baseline.
- For feasible curved cases, integrated squared curvature decreases relative to the centerline without reducing minimum clearance below its configured margin.
- Straight and infeasible cases preserve the Stage A line or its stop decision as specified.
- Deadline expiry, malformed bounds, solver failure, and post-fit collision checks never produce an unverified path.
- Stage B receives the shaped curvature and recomputes a feasible speed profile; no Stage B speed values are reused from the unshaped line.
- EUFS validation resumes only after the offline corridor, curvature, and stop-behavior checks pass. Record cone contacts, stop reasons, planner latency, and tracking error on the smaller curved course.

## Suggested implementation slices

1. Define `TrackCorridor` and Stage C result/diagnostic types; document the minimal Stage A adapter extension.
2. Add a ROS-independent baseline corridor validator and analytic offset reconstruction.
3. Add the constrained curvature/smoothness optimizer behind a solver interface.
4. Add tests for straights, constant-radius bends, asymmetric bounds, endpoint constraints, infeasible corridors, and injected cone clearance failures.
5. Chain Stage A → Stage C → Stage B in the EUFS adapter, retaining the validated Stage A fallback and stop behavior.

## Deferred

- Global mapping, loop closure, and multi-lap map refinement.
- Minimum-time optimization and detailed tire, powertrain, thermal, and aerodynamic models.
- Learning-based racing-line selection.
- Real-car deployment before a measured corridor, G-G envelope, controller tracking, and braking validation are available.
