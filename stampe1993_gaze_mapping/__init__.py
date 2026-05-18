"""Stampe (1993) gaze-mapping polynomial — generalised to arbitrary degree.

Polynomial with no cross-terms (1, x, y, x², y², ..., xᵈ, yᵈ) plus optional
per-quadrant corner correction supplying the xy cross-term on outer points.

Reference: Stampe, D. M. (1993). "Heuristic filtering and reliable calibration
methods for video-based pupil-tracking systems." Behavior Research Methods,
25(2), 137-142.

Public surface re-exported here for convenience::

    from stampe1993_gaze_mapping import (
        StampeModel,
        design_row,
        quadrant_code,
        angular_error,
    )
"""

from .angular import angular_error
from .core import (
    StampeModel,
    design_row,
    quadrant_code,
)

__all__ = [
    "StampeModel",
    "angular_error",
    "design_row",
    "quadrant_code",
]
