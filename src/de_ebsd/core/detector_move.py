"""The pattern center after the detector moves.

A detector on a horizontal arm reports where it stands as a distance and a sensor
tilt. :func:`pattern_center_after_move` carries a calibrated pattern center from
one such position to another, so indexing after a move starts near the answer.
"""

from __future__ import annotations

import math
from typing import Literal

__all__ = ["pattern_center_after_move"]

#: The sign of the screen's turn, per way its face turns as the sensor tilt grows.
_FACE_TURN_SIGN = {"up": 1.0, "down": -1.0}


def pattern_center_after_move(
    pattern_center: tuple[float, float, float],
    *,
    detector_distance: float,
    sensor_tilt: float,
    new_detector_distance: float,
    new_sensor_tilt: float,
    screen_face_turns: Literal["up", "down"],
    screen_height_mm: float | None = None,
) -> tuple[float, float, float]:
    """The pattern center after the detector moves, from one calibrated before it.

    For a detector that slides along a horizontal arm and tilts its screen about a
    horizontal axis through the screen's own center, so the center's height does
    not change with the tilt: that is the instrument's geometry, not an
    approximation. ``detector_distance`` is the horizontal distance, in mm, from the
    beam axis to the screen's center, and ``sensor_tilt`` the screen's tilt from
    vertical, in degrees. Both pairs are absolute positions -- where the detector
    stood when ``pattern_center`` was calibrated, and where it stands now -- so
    predicting the same move again gives the same answer, never a doubled one.

    The beam spot is the origin. In the vertical plane through the arm the screen's
    center sits at ``(x, height)``, and the screen turns by the tilt about it, so in
    the screen's own frame

    ``PCz * L = x * cos(tilt) - s * height * sin(tilt)`` and
    ``(PCy - 0.5) * L = s * x * sin(tilt) + height * cos(tilt)``,

    where ``L`` is the length the pattern center is normalized by (the height of
    the pattern's rows on the screen) and ``s`` is the sign of
    ``screen_face_turns``. The calibration gives ``x`` and ``height``; the move
    adds ``new_detector_distance - detector_distance`` to ``x`` and sets the tilt.
    PCx never moves: the arm and the tilt axis keep the screen's columns in place.

    **Which length.** With ``screen_height_mm`` given, ``L`` is that height and
    only the *change* in distance enters, so a constant offset in the reported
    distances (a beam axis calibrated slightly off) cancels exactly. Without it,
    ``L`` is taken from the calibration as if the reported distance were exact,
    which makes a distance move at zero tilt the plain ratio
    ``PCz_new / PCz = new_detector_distance / detector_distance``; an offset of
    ``delta`` mm then puts PCz off by about ``delta * (D_new - D) / (D * L)``:
    0.006 for 0.5 mm from 18.2 to 24 mm on a 26.6 mm screen. Pass the height
    whenever it is known.

    Parameters
    ----------
    pattern_center
        The calibrated (PCx, PCy, PCz) in the Bruker convention
        (:class:`~de_ebsd.sim.EBSDDetector`'s): PCx from the left edge over the
        width, PCy from the top edge over the height, PCz the distance over the
        height. A camera that reports EDAX/TSL ``x*``, ``y*``, ``z*`` (``y*`` from
        the bottom edge) is converted first; for a square pattern
        ``(PCx, PCy, PCz) = (x*, 1 - y*, z*)``, and for a pattern ``W`` wide and
        ``H`` high, a ``y*`` or ``z*`` over the width is multiplied by ``W / H``
        first. A ``z*`` that is only the reported distance over the screen's width is
        a nominal value, not a calibration, and away from zero tilt it is not even
        the perpendicular distance: calibrate before predicting from it.
    detector_distance, sensor_tilt
        Where the detector stood when ``pattern_center`` was calibrated: mm from the
        beam axis to the screen's center, and degrees from vertical.
    new_detector_distance, new_sensor_tilt
        Where it stands now, in the same units.
    screen_face_turns
        Which way the screen's face turns as the sensor tilt grows: ``"up"``,
        towards the top edge of the pattern (row 0, de-ebsd's ``+Y_d``) and the pole
        piece, or ``"down"``, towards the sample. With ``"up"`` a growing sensor tilt
        is a growing :attr:`~de_ebsd.sim.EBSDDetector.tilt`; with ``"down"`` a
        shrinking one. There is no default: the wrong one moves PCy the wrong way.
    screen_height_mm
        The physical height of the pattern's rows on the screen, in mm: the
        sensor's height times the fraction of its rows the pattern reads out.

    Returns
    -------
    tuple of float
        The predicted (PCx, PCy, PCz), Bruker convention.

    Notes
    -----
    A tilt given in radians where degrees are meant is not refused: every value
    a radian tilt can take is also a valid tilt in degrees.
    """
    if screen_face_turns not in _FACE_TURN_SIGN:
        raise ValueError(f"screen_face_turns must be 'up' or 'down', not {screen_face_turns!r}")
    sign = _FACE_TURN_SIGN[screen_face_turns]
    if len(pattern_center) != 3:
        raise ValueError("a pattern center is (PCx, PCy, PCz)")
    pattern_x, pattern_y, pattern_z = (float(value) for value in pattern_center)
    numbers = {
        "pattern_center": (pattern_x, pattern_y, pattern_z),
        "detector_distance": (detector_distance,),
        "sensor_tilt": (sensor_tilt,),
        "new_detector_distance": (new_detector_distance,),
        "new_sensor_tilt": (new_sensor_tilt,),
        "screen_height_mm": () if screen_height_mm is None else (screen_height_mm,),
    }
    for name, values in numbers.items():
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name} must be finite")
    if detector_distance <= 0.0 or new_detector_distance <= 0.0:
        raise ValueError("a detector distance must be positive")
    if abs(sensor_tilt) >= 90.0 or abs(new_sensor_tilt) >= 90.0:
        raise ValueError("a sensor tilt must be less than 90 degrees from vertical")
    if screen_height_mm is not None and screen_height_mm <= 0.0:
        raise ValueError("screen_height_mm must be positive")

    angle = math.radians(sensor_tilt)
    new_angle = math.radians(new_sensor_tilt)
    offset_y = pattern_y - 0.5
    # The screen's center in the arm's plane, in units of L: the inverse of the
    # rotation in the docstring.
    normalized_x = pattern_z * math.cos(angle) + sign * offset_y * math.sin(angle)
    normalized_height = offset_y * math.cos(angle) - sign * pattern_z * math.sin(angle)
    if normalized_x <= 0.0:
        raise ValueError(
            "the calibrated pattern center puts the screen's center behind the beam axis"
        )
    length = detector_distance / normalized_x if screen_height_mm is None else screen_height_mm
    new_x = normalized_x * length + (new_detector_distance - detector_distance)
    height = normalized_height * length
    new_pattern_z = (new_x * math.cos(new_angle) - sign * height * math.sin(new_angle)) / length
    new_offset_y = (sign * new_x * math.sin(new_angle) + height * math.cos(new_angle)) / length
    if new_pattern_z <= 0.0:
        raise ValueError("after this move the screen no longer faces the beam spot")
    return pattern_x, 0.5 + new_offset_y, new_pattern_z
