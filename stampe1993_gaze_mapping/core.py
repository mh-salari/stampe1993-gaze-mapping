r"""Stampe (1993) gaze-mapping polynomial — generalised to arbitrary degree.

Fits a per-eye polynomial with no cross-terms (1, x, y, x², y², ..., xᵈ, yᵈ)
plus an optional per-quadrant corner correction that supplies the missing xy
cross-term coefficient on the outer points. The two stages run separately on
the inner and outer point sets.

Polynomial degree d:
  d = 1  — bilinear   (HV3-style)             — 3 coefficients, min 3 inner points
  d = 2  — biquadratic (HV5 / HV9)            — 5 coefficients, min 5 inner points  ← Stampe 1993 canonical
  d = 3  — bicubic    (HV13-style extension)  — 7 coefficients, min 7 inner points

Corner correction is independent of d, adds one xy coefficient per quadrant
using exactly 4 outer points (one per quadrant relative to the centroid).

For HV13 you may also pass all 13 points as inner with ``outer=None`` — the
model then acts as a pure polynomial fitter (degree 3, 7 coefficients, 13
data → 6 redundant equations for least-squares) and never recovers any cross
terms. Cross terms above ``xy`` (``x²y``, ``xy²``, etc.) are never modelled
in any configuration; the Stampe-style polynomial drops them and corner
correction only puts back ``xy`` per quadrant. If you need a full bicubic
with all cross terms, use a different fitter.

The staged inner/outer fit matches what the EyeLink 1000 Plus does at
calibration and has been verified against EyeLink HREF P-CR data.

Reference: Stampe, D. M. (1993). "Heuristic filtering and reliable calibration
methods for video-based pupil-tracking systems." Behavior Research Methods,
25(2), 137-142.

Public API:

  - :class:`StampeModel` — ``StampeModel(degree=2)``, then
    ``fit(inner_pcr, inner_targets, outer_pcr=None, outer_targets=None)``,
    then ``predict(pcr_xy)``.
  - :func:`design_row` / :func:`quadrant_code` — exposed for callers that want
    to inspect the design matrix or quadrant binning directly.
"""

import numpy as np


def design_row(pcr: tuple[float, float], degree: int = 2) -> np.ndarray:
    """Design row [1, x, y, x², y², ..., xᵈ, yᵈ] — no cross terms."""
    x, y = pcr
    row = [1.0]
    for k in range(1, degree + 1):
        row.extend((x**k, y**k))
    return np.array(row)


def quadrant_code(dx: float, dy: float) -> int:
    """Quadrant index (0..3) from the sign of (dx, dy).

    Returns:
        0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right
        in image-y-down coordinates (dy >= 0 is the bottom half).

    """
    q = 0 if dx < 0 else 1
    if dy >= 0:
        q += 2
    return q


class StampeModel:
    """Polynomial + optional per-quadrant corner-correction gaze mapping.

    See module docstring for the polynomial form and which EyeLink layouts
    map to which degree.
    """

    def __init__(self, degree: int = 2) -> None:
        """Polynomial degree (1 = bilinear, 2 = biquadratic Stampe default, 3 = bicubic)."""
        if degree < 1:
            raise ValueError(f"degree must be >= 1; got {degree}")
        self.degree: int = degree
        self.coef_x: np.ndarray | None = None  # (1 + 2*degree,)
        self.coef_y: np.ndarray | None = None  # (1 + 2*degree,)
        self.centroid: np.ndarray | None = None  # (2,) — mean of inner+outer targets
        self.corner: np.ndarray | None = None  # (4, 2) per-quadrant [cx, cy]; all-zero if no outer fit

    def fit(
        self,
        inner_pcr: np.ndarray,
        inner_targets: np.ndarray,
        outer_pcr: np.ndarray | None = None,
        outer_targets: np.ndarray | None = None,
    ) -> None:
        """Fit polynomial on inner, then per-quadrant corner correction if outer is given.

        Args:
            inner_pcr: (M, 2) P-CR feature vectors for the polynomial fit.
            inner_targets: (M, 2) target positions in output units (typically screen px).
            outer_pcr: optional (4, 2) P-CR vectors of corner points, one per quadrant.
            outer_targets: optional (4, 2) target positions corresponding to outer_pcr.

        Raises:
            ValueError: shape mismatch; fewer than 1+2*degree inner points; outer
                partially provided (one None, one not); outer length != 4; outer
                points don't span all 4 quadrants; outer-predicted point on a
                cardinal axis through the centroid (cross-term undefined).

        """
        inner_pcr = np.asarray(inner_pcr, dtype=float)
        inner_targets = np.asarray(inner_targets, dtype=float)
        if inner_pcr.shape != inner_targets.shape:
            raise ValueError(
                f"inner_pcr and inner_targets must have the same shape; "
                f"got {inner_pcr.shape} and {inner_targets.shape}"
            )
        min_inner = 1 + 2 * self.degree
        if len(inner_pcr) < min_inner:
            raise ValueError(f"degree-{self.degree} fit needs at least {min_inner} inner points; got {len(inner_pcr)}")

        if (outer_pcr is None) != (outer_targets is None):
            raise ValueError("outer_pcr and outer_targets must both be provided or both be None")

        # Centroid is the mean of all calibration targets (inner + outer combined).
        if outer_targets is None:
            self.centroid = inner_targets.mean(axis=0)
        else:
            self.centroid = np.vstack([inner_targets, np.asarray(outer_targets, dtype=float)]).mean(axis=0)

        # Stage 1: polynomial least-squares on inner points only.
        feat_inner = np.stack([design_row(p, self.degree) for p in inner_pcr])
        self.coef_x, *_ = np.linalg.lstsq(feat_inner, inner_targets[:, 0], rcond=None)
        self.coef_y, *_ = np.linalg.lstsq(feat_inner, inner_targets[:, 1], rcond=None)

        # Stage 2: per-quadrant corner correction (only if outer was provided).
        self.corner = np.zeros((4, 2))
        if outer_pcr is None:
            return

        outer_pcr = np.asarray(outer_pcr, dtype=float)
        outer_targets = np.asarray(outer_targets, dtype=float)
        if outer_pcr.shape != outer_targets.shape:
            raise ValueError(
                f"outer_pcr and outer_targets must have the same shape; "
                f"got {outer_pcr.shape} and {outer_targets.shape}"
            )
        if len(outer_pcr) != 4:
            raise ValueError(
                f"corner correction requires exactly 4 outer points (one per quadrant); got {len(outer_pcr)}"
            )

        feat_outer = np.stack([design_row(p, self.degree) for p in outer_pcr])
        poly_outer = feat_outer @ np.stack([self.coef_x, self.coef_y]).T  # (4, 2)
        residual = outer_targets - poly_outer

        xc, yc = self.centroid
        seen_quadrants: set[int] = set()
        for i in range(4):
            px, py = poly_outer[i]
            q = quadrant_code(px - xc, py - yc)
            if q in seen_quadrants:
                raise ValueError(
                    f"outer points must span all 4 quadrants around centroid; got duplicate in quadrant {q}"
                )
            seen_quadrants.add(q)
            product = (px - xc) * (py - yc)
            if abs(product) < 1e-12:
                raise ValueError(
                    f"outer point {i} predicted on a cardinal axis through the centroid; "
                    f"per-quadrant xy correction is undefined"
                )
            self.corner[q, 0] = float(residual[i, 0] / product)
            self.corner[q, 1] = float(residual[i, 1] / product)

    def predict(self, pcr_xy: np.ndarray) -> np.ndarray:
        """Predict target-frame coordinates for a (2,) or (N, 2) array of P-CR vectors."""
        if self.coef_x is None or self.coef_y is None or self.centroid is None or self.corner is None:
            raise RuntimeError("call fit() before predict()")
        pcr = np.asarray(pcr_xy, dtype=float)
        single = pcr.ndim == 1
        if single:
            pcr = pcr[None, :]

        feat = np.stack([design_row(p, self.degree) for p in pcr])
        poly = feat @ np.stack([self.coef_x, self.coef_y]).T

        xc, yc = self.centroid
        out = poly.copy()
        for i, (px, py) in enumerate(poly):
            q = quadrant_code(px - xc, py - yc)
            product = (px - xc) * (py - yc)
            out[i, 0] += self.corner[q, 0] * product
            out[i, 1] += self.corner[q, 1] * product
        return out[0] if single else out
