# Path-planning references

This index keeps the team's source material in one place. Open a title to visit the original paper, documentation, or repository.

## System and engineering workflow

- [The Software Stack That Won the Formula Student Driverless Competition](https://arxiv.org/abs/2210.10933) — GraphSLAM, Delaunay lane-boundary detection, spline trajectories, and a G-G-aware minimum-curvature racing line.
- [Python `src/` layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) — package layout used for the Khonshu core.
- [pytest parametrized tests](https://docs.pytest.org/en/stable/how-to/parametrize.html) — repeatable scenarios for geometry, sensor loss, and planner failures.

## Track estimation and centerline

- [SciPy Voronoi diagrams](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Voronoi.html) - finite vertices and ridge data used to add supported medial-axis candidates.

- [ROS REP-103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst) — coordinate conventions and SI units used by the shared types.
- [ROS 2 TF2 listener tutorial](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/Tf2/Writing-A-Tf2-Listener-Py.html) — transform cone detections at the correct timestamp in simulator and vehicle adapters.
- [SciPy Delaunay triangulation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Delaunay.html) — reference for the team's alternate triangulation implementation and degeneracy handling.
- [Lane Detection using Graph Search and Geometric Constraints for Formula Student Driverless](https://arxiv.org/abs/2405.16369) — deterministic CLC search for noisy cone boundaries; compare against the v0.1 baseline.
- [Formula Trinity path-planning theory](https://docs.formulatrinity.ie/departments/path_planning/theory/) — Arc Centre Cone Virtualisation for missing boundaries.
- [FaSTTUBe Formula Student path planner](https://github.com/papalotis/ft-fsd-path-planning) — MIT-licensed baseline vendored in `src/fsd_path_planning`; upstream identifies it as the 2021/22 and 2022/23 planner and describes unknown-color cone handling.

## Smoothing, speed, and racing line

- [SciPy `CubicSpline`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html) — C2 spline interpolation and derivative API.
- [TUMFTM global race-trajectory optimization](https://github.com/TUMFTM/global_racetrajectory_optimization) — minimum-curvature/minimum-time formulations, G-G diagrams, and velocity-profile references for later stages.
- [OSQP Python interface](https://osqp.org/docs/interfaces/python.html) — sparse quadratic-programming API; Stage C provides an OSQP adapter (ADMM; Stellato et al., "OSQP: an operator splitting solver for quadratic programs", Mathematical Programming Computation, 2020). It did not converge reliably on the ill-conditioned minimum-curvature QP at tight tolerances, so it is not the default.
- [Clarabel](https://clarabel.org/) — interior-point conic solver (Goulart & Chen, "Clarabel: An interior-point solver for conic programs with quadratic objectives", 2024). Stage C's default QP solver.

## Stage C: minimum-curvature racing line (primary sources)

- A. Heilmeier, A. Wischnewski, L. Hermansdorfer, J. Betz, M. Lienkamp, B. Lohmann, "Minimum curvature trajectory planning and control for an autonomous race car", *Vehicle System Dynamics* 58(10), 1497–1527, 2020, DOI 10.1080/00423114.2019.1631455 ([TUM record](https://portal.fis.tum.de/en/publications/minimum-curvature-trajectory-planning-and-control-for-an-autonomo/)). Original method: lateral offsets along reference normals, spline-based curvature, QP, iterative re-linearization, and the forward/backward speed profile. Stage C's offset parameterization, periodic-spline curvature and bound tightening follow this method; our SQP step control (exact Jacobian, Levenberg-Marquardt damping, nonlinear merit check) and dense footprint verification are our own choices and are not attributed to it.
- [TUMFTM global_racetrajectory_optimization](https://github.com/TUMFTM/global_racetrajectory_optimization) — reference implementation (listed above).
- The winning-team paper cites Heilmeier et al. and reports adapting the method to unclosed tracks online; that online variant is not implemented in Stage C.

## Stage C: MPPI (primary sources)

- G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Aggressive driving with model predictive path integral control", *IEEE ICRA* 2016, pp. 1433–1440 — introduces MPPI.
- G. Williams, N. Wagener, B. Goldfain, P. Drews, J. M. Rehg, B. Boots, E. A. Theodorou, "Information theoretic MPC for model-based reinforcement learning", *IEEE ICRA* 2017 — non-affine dynamics (venue per the [Georgia Tech MPPI page](https://sites.gatech.edu/acds/mppi)).
- G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Information-theoretic model predictive control: Theory and applications to autonomous driving", *IEEE Transactions on Robotics* 34(6), 1603–1622, 2018 ([arXiv:1707.02342](https://arxiv.org/abs/1707.02342)) — fuller theory and importance-sampling formulation. Our implementation uses the exponentiated-cost update with an ESS-targeted temperature and explicit effort costs instead of the control-cost correction term; see `docs/stage_c.md`.

## Mapping and path following

- [Graph-Based SLAM for Formula Student Autonomous Racing](https://leonce-m.github.io/projects/slam/) — cone data association, keyframes, map optimization, and loop closure context for global planning.
- [F1TENTH Lab 5 Pure Pursuit template](https://github.com/f1tenth/f1tenth_lab5_template) — path-following example for a lightweight secondary simulator workflow.

## Autonomous racing leagues

- [Indy Autonomous Challenge](https://www.indyautonomouschallenge.com/) — university-led high-speed autonomy competition; useful reference for real-time operation and validation across simulated and physical vehicles.
- [Abu Dhabi Autonomous Racing League (A2RL)](https://a2rl.io/) — high-speed autonomous car and drone competition; use its public competition material as a source of robustness and performance-testing ideas.
- [A2RL autonomous racing technology overview](https://a2rl.io/pdf/A2RL%20Race%20Tech.pdf) — organizer's overview of the race-car autonomy system.

## Simulator and ROS 2 integration

- [EUFS simulator](https://gitlab.com/eufs/public/eufs_sim) — primary ROS 2 and Gazebo integration target.
- [EUFS message definitions](https://gitlab.com/eufs/public/eufs_msgs) — simulator-native message types for the EUFS adapter.
- [Formula Trinity ROS path-planning tutorial](https://docs.formulatrinity.ie/tutorials/path_planning_tutorial/) — EUFS `/cones` and `ConeArrayWithCovariance` subscriber example plus RViz marker workflow; page is marked as partly deprecated, so verify against the installed EUFS release.
- [Formula Student Driverless Simulator (FSDS)](https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/) — secondary simulator for cross-environment replay.
