"""Pixel-to-angular-error conversion utility.

Independent of the Stampe core — provided as a convenience for callers that
report calibration error in degrees of visual angle.
"""

import numpy as np


def angular_error(
    err_px: np.ndarray,
    pitch_x_mm: float,
    pitch_y_mm: float,
    viewing_dist_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert pixel error into visual-angle error.

    err_px is an (N, 2) array of per-target pixel errors. Returns
    (deg_x, deg_y, mag_deg) — per-axis signed degrees plus the magnitude
    (planar angle to the eye), with pitch_x_mm / pitch_y_mm the screen
    pixel pitch in mm and viewing_dist_mm the eye-to-screen distance in mm.
    """
    err_mm_x = err_px[..., 0] * pitch_x_mm
    err_mm_y = err_px[..., 1] * pitch_y_mm
    deg_x = np.degrees(np.arctan2(err_mm_x, viewing_dist_mm))
    deg_y = np.degrees(np.arctan2(err_mm_y, viewing_dist_mm))
    mag = np.degrees(np.arctan2(np.hypot(err_mm_x, err_mm_y), viewing_dist_mm))
    return deg_x, deg_y, mag
