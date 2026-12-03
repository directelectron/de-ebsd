"""Sample <-> detector frame geometry.

Shared by the forward projection (:mod:`de_ebsd.sim.detector`) and the
back-projection (:mod:`de_ebsd.index.backproject`) so both use one frame
convention. Port of kikuchipy's ``_sample_to_detector_matrix``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

__all__ = [
    "detector_rays",
    "pattern_center_after_move",
    "pixels_from_rays",
    "sample_to_detector_matrix",
    "sample_to_detector_tensor",
]

#: The sign of the screen's turn, per way its face turns as the sensor tilt grows.
_SCREEN_TURN_SIGN = {"up": 1.0, "down": -1.0}


def _rodrigues_step(basis: np.ndarray, axis_row: int, angle: float) -> np.ndarray:
    u = basis[axis_row]
    u = u / np.linalg.norm(u)
    c, s = np.cos(angle), np.sin(angle)
    new = np.empty_like(basis)
    for j in range(3):
        v = basis[j]
        new[j] = v * c + np.cross(u, v) * s + u * np.dot(u, v) * (1.0 - c)
    return new


def sample_to_detector_matrix(
    sample_tilt: float, tilt: float, azimuthal: float, twist: float
) -> np.ndarray:
    """Rows are the detector basis (X_d, Y_d, Z_d) in sample coordinates.

    Angles in degrees. Depends on the tilt geometry only, not the pattern center.
    """
    basis = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    sigma, theta, omega, gamma = np.deg2rad([sample_tilt, tilt, azimuthal, twist])
    for axis_row, angle in zip([0, 0, 1, 2], [-sigma, theta, -omega, -gamma], strict=True):
        basis = _rodrigues_step(basis, axis_row, angle)
    return basis


def sample_to_detector_tensor(detector, device, dtype: torch.dtype) -> torch.Tensor:
    """:func:`sample_to_detector_matrix` for a detector, as a torch tensor."""
    om = sample_to_detector_matrix(
        detector.sample_tilt, detector.tilt, detector.azimuthal, detector.twist
    )
    return torch.as_tensor(om, device=device, dtype=dtype)


def detector_rays(detector, pattern_center: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor):
    """Detector-frame rays ``(..., K, 3)`` through fractional pixels, for a pattern center.

    The un-normalized ray is

        ``x_d = aspect * ((col + 0.5) / ncols - pcx)``,
        ``y_d = pcy - (row + 0.5) / nrows``,
        ``z_d = pcz``,

    in pure torch arithmetic, so it differentiates in ``pattern_center`` (unlike the
    ``grid_sample`` back-projection). ``pattern_center`` is ``(..., 3)`` and broadcasts against
    the ``(..., K)`` ``rows`` and ``cols``.
    """
    aspect = detector.ncols / detector.nrows
    pcx, pcy, pcz = pattern_center[..., 0:1], pattern_center[..., 1:2], pattern_center[..., 2:3]
    x_d = aspect * ((cols + 0.5) / detector.ncols - pcx)
    y_d = pcy - (rows + 0.5) / detector.nrows
    z_d = pcz + torch.zeros_like(x_d)
    return torch.stack([x_d, y_d, z_d], dim=-1)


def pixels_from_rays(detector, pattern_center, ray):
    """The fractional ``(row, col)`` a detector-frame ray lands on: the inverse of
    :func:`detector_rays`, pixel centers on integers.

    ``col + 0.5 = ncols * pcx + nrows * pcz * (r1 / r3)`` and
    ``row + 0.5 = nrows * pcy - nrows * pcz * (r2 / r3)``. Both gnomonic axes scale
    by ``nrows``, so a pattern-center change is a pure scale-and-shift of the pattern
    in pixel coordinates -- the magnification-about-the-pattern-center that the
    moving-screen method exploits.
    """
    pcx, pcy, pcz = pattern_center[..., 0:1], pattern_center[..., 1:2], pattern_center[..., 2:3]
    inv_z = 1.0 / ray[..., 2]
    col = detector.ncols * pcx + detector.nrows * pcz * (ray[..., 0] * inv_z) - 0.5
    row = detector.nrows * pcy - detector.nrows * pcz * (ray[..., 1] * inv_z) - 0.5
    return row, col


def pattern_center_after_move(
    pattern_center: tuple[float, float, float],
    *,
    detector_distance: float,
    sensor_tilt: float,
    new_detector_distance: float,
    new_sensor_tilt: float,
    tilt_turns_screen: Literal["up", "down"],
) -> tuple[float, float, float]:
    """The pattern center after the detector moves, from one calibrated before it.

    For a detector that slides along a horizontal arm and tilts its screen about a
    horizontal axis through the screen's center. ``detector_distance`` is the
    horizontal distance, in mm, from the beam axis to the center of the screen, and
    ``sensor_tilt`` is the screen's tilt from vertical, in degrees: the two values a
    detector reports for where it stands. Both pairs are absolute positions -- where
    the detector was when ``pattern_center`` was calibrated, and where it is now --
    so predicting the same move again gives the same answer, never a doubled one.

    ``pattern_center`` is (PCx, PCy, PCz) in the Bruker convention
    (:class:`~de_ebsd.sim.EBSDDetector`'s). The beam spot is the origin; in the
    vertical plane through the arm, the screen's center sits at
    ``(detector_distance, height)``, ``height`` above the beam spot, and the screen
    turns by the sensor tilt about it. Rotated into the screen's own frame, that
    point gives
    ``PCz * L = distance * cos(tilt) - s * height * sin(tilt)`` and
    ``(PCy - 0.5) * L = s * distance * sin(tilt) + height * cos(tilt)``, where ``L``
    is the length the pattern center is normalized by and ``s`` is the sign of
    ``tilt_turns_screen``. The calibration fixes ``L`` and the height; the move only
    changes the distance and the tilt. So:

    * at a fixed tilt of 0, PCz scales with the distance, and PCx and PCy stay put;
    * a tilt moves PCy, and PCz with it;
    * PCx never moves: the arm and the tilt axis keep the screen's columns in place.

    Taking ``L`` from the calibration rather than from the screen's size keeps the
    prediction in the calibrated pattern's own units, whatever its binning, and
    makes a distance-only move at zero tilt the plain ratio
    ``PCz_new / PCz = new_detector_distance / detector_distance``.

    Parameters
    ----------
    pattern_center
        The calibrated (PCx, PCy, PCz), Bruker convention.
    detector_distance, sensor_tilt
        Where the detector stood when ``pattern_center`` was calibrated: mm from the
        beam axis to the screen's center, and degrees from vertical.
    new_detector_distance, new_sensor_tilt
        Where it stands now, in the same units.
    tilt_turns_screen
        Which way the screen's face turns as the sensor tilt grows: ``"up"``, towards
        the top edge of the pattern (row 0, de-ebsd's ``+Y_d``, the pole piece's
        side), or ``"down"``. With ``"up"`` a growing sensor tilt is a growing
        :attr:`~de_ebsd.sim.EBSDDetector.tilt`; with ``"down"``, a shrinking one.
        There is no default: the wrong one moves PCy the wrong way.

    Returns
    -------
    tuple of float
        The predicted (PCx, PCy, PCz), Bruker convention.

    Notes
    -----
    The screen's center is held at one height through every move. A detector whose
    tilt mechanism also raises or lowers the screen's center needs that height
    change added, which this model does not know.
    """
    if tilt_turns_screen not in _SCREEN_TURN_SIGN:
        raise ValueError(f"tilt_turns_screen must be 'up' or 'down', not {tilt_turns_screen!r}")
    sign = _SCREEN_TURN_SIGN[tilt_turns_screen]
    if detector_distance <= 0.0 or new_detector_distance <= 0.0:
        raise ValueError("a detector distance must be positive")
    pattern_x, pattern_y, pattern_z = (float(value) for value in pattern_center)
    angle = np.deg2rad(sensor_tilt)
    new_angle = np.deg2rad(new_sensor_tilt)
    # The inverse of the rotation above: the screen's center in the arm's plane,
    # with the normalizing length taken from the calibrated distance.
    offset_y = pattern_y - 0.5
    normalized_distance = pattern_z * np.cos(angle) + sign * offset_y * np.sin(angle)
    if normalized_distance <= 0.0:
        raise ValueError(
            "the calibrated pattern center puts the screen's center behind the beam axis"
        )
    length = detector_distance / normalized_distance
    height = length * (offset_y * np.cos(angle) - sign * pattern_z * np.sin(angle))
    new_pattern_z = (
        new_detector_distance * np.cos(new_angle) - sign * height * np.sin(new_angle)
    ) / length
    new_offset_y = (
        sign * new_detector_distance * np.sin(new_angle) + height * np.cos(new_angle)
    ) / length
    if new_pattern_z <= 0.0:
        raise ValueError("after this move the screen no longer faces the beam spot")
    return pattern_x, float(0.5 + new_offset_y), float(new_pattern_z)
