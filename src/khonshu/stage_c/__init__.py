"""ROS-independent Stage C: global racing line and reactive local planning.

* C1 - :class:`GlobalRacingLinePlanner`: minimum-curvature line on a closed
  :class:`TrackCorridor`, verified densely, then profiled by Stage B through
  :class:`StageCPlanner`.
* C2 - :class:`MPPIPlanner`: receding-horizon sampling-based local planner
  around a :class:`ReferenceLine` built from the verified global line.
"""

from .config import StageCConfig
from .corridor import (
    CorridorError,
    TrackCorridor,
    TrackMap,
    build_corridor,
    build_track_map,
    order_ring,
)
from .mppi import MPPIConfig, MPPIPlanner, MPPIResult, ReferenceLine
from .pipeline import StageCPlanner, StageCResult
from .qp import ClarabelSolver, OSQPSolver, QPSolver, SolverUnavailable
from .racing_line import GlobalRacingLinePlanner, RacingLine

__all__ = [
    "ClarabelSolver",
    "CorridorError",
    "GlobalRacingLinePlanner",
    "MPPIConfig",
    "MPPIPlanner",
    "MPPIResult",
    "OSQPSolver",
    "QPSolver",
    "RacingLine",
    "ReferenceLine",
    "SolverUnavailable",
    "StageCConfig",
    "StageCPlanner",
    "StageCResult",
    "TrackCorridor",
    "TrackMap",
    "build_corridor",
    "build_track_map",
    "order_ring",
]
