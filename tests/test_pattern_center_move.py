"""The pattern center after a detector move: distance along the arm and sensor tilt."""

import numpy as np
import pytest

from de_ebsd.core.geometry import pattern_center_after_move, sample_to_detector_matrix
from de_ebsd.sim.detector import EBSDDetector

#: A square screen 26.624 mm wide, read out at 1024 x 1024.
SCREEN_MM = 26.624
SHAPE = (1024, 1024)
SAMPLE_TILT = 70.0
SIGN = {"up": 1.0, "down": -1.0}


def _detector(pattern_center, sensor_tilt, turns, shape=SHAPE):
    """The screen at a sensor tilt, as de-ebsd's own detector draws it in the sample frame."""
    return EBSDDetector(
        shape=shape,
        pattern_center=tuple(pattern_center),
        sample_tilt=SAMPLE_TILT,
        tilt=SIGN[turns] * sensor_tilt,
        px_size=SCREEN_MM / shape[0] * 1000.0,
    )


def _moved_corners(start, new_distance, new_sensor_tilt, turns):
    """Move the screen as the hardware does, as rigid 3-D motion of its corners.

    The arm slides the screen's center along the horizontal towards the screen; the
    tilt turns the screen about its own center. Nothing here uses a pattern center:
    the corners come from where the screen was, and the moved screen's orientation
    from de-ebsd's frame matrix at the new tilt.
    """
    vertical_screen = sample_to_detector_matrix(SAMPLE_TILT, 0.0, 0.0, 0.0)
    horizontal = vertical_screen[2]
    center = start.corners_sample_mm.mean(axis=0)
    distance = center @ horizontal
    new_center = center + (new_distance - distance) * horizontal
    basis = sample_to_detector_matrix(SAMPLE_TILT, SIGN[turns] * new_sensor_tilt, 0.0, 0.0)
    height = start.nrows * start.px_size / 1000.0
    width = start.ncols * start.px_size / 1000.0
    offsets = np.array(
        [
            [-width / 2, height / 2, 0.0],
            [width / 2, height / 2, 0.0],
            [width / 2, -height / 2, 0.0],
            [-width / 2, -height / 2, 0.0],
        ]
    )
    return new_center + offsets @ basis, distance


@pytest.mark.parametrize("turns", ["up", "down"])
@pytest.mark.parametrize("new_distance", [18.2, 24.0])
@pytest.mark.parametrize(("sensor_tilt", "new_sensor_tilt"), [(0.0, 0.0), (0.0, 8.0), (8.0, 20.0)])
@pytest.mark.parametrize("shape", [SHAPE, (768, 1024)])
def test_the_prediction_lands_where_the_moved_screen_is(
    turns, new_distance, sensor_tilt, new_sensor_tilt, shape
):
    """A detector built at the predicted center has the corners of the physically moved
    screen. The plan asks for 0.005 of a calibrated center; a geometric world is exact."""
    calibrated = (0.47, 0.38, 0.71)
    start = _detector(calibrated, sensor_tilt, turns, shape)
    corners, distance = _moved_corners(start, new_distance, new_sensor_tilt, turns)
    predicted = pattern_center_after_move(
        calibrated,
        detector_distance=distance,
        sensor_tilt=sensor_tilt,
        new_detector_distance=new_distance,
        new_sensor_tilt=new_sensor_tilt,
        tilt_turns_screen=turns,
    )
    moved = _detector(predicted, new_sensor_tilt, turns, shape)
    screen_height = shape[0] * moved.px_size / 1000.0
    assert np.abs(moved.corners_sample_mm - corners).max() / screen_height < 1e-9


def test_a_distance_move_scales_pcz_as_the_server_reports_it():
    """At zero tilt a camera server reports z* as the distance over the screen's width;
    a distance-only move reproduces its ratio exactly and leaves PCx and PCy alone."""
    for distance, new_distance in [(18.2, 24.0), (24.0, 12.5), (15.0, 15.5)]:
        calibrated = (0.52, 0.41, distance / SCREEN_MM)
        predicted = pattern_center_after_move(
            calibrated,
            detector_distance=distance,
            sensor_tilt=0.0,
            new_detector_distance=new_distance,
            new_sensor_tilt=0.0,
            tilt_turns_screen="up",
        )
        assert predicted[2] == pytest.approx(new_distance / SCREEN_MM, rel=1e-14)
        assert predicted[2] / calibrated[2] == pytest.approx(new_distance / distance, rel=1e-14)
        assert predicted[:2] == pytest.approx(calibrated[:2], abs=1e-15)


def test_the_tilt_sign_decides_which_way_pcy_moves():
    """Turning the face up moves the pattern center down the pattern (PCy grows), turning
    it down moves it up, by the same amount; the wrong convention misses the moved screen."""
    calibrated = (0.5, 0.5, 18.2 / SCREEN_MM)

    def tilted(turns):
        return pattern_center_after_move(
            calibrated,
            detector_distance=18.2,
            sensor_tilt=0.0,
            new_detector_distance=18.2,
            new_sensor_tilt=8.0,
            tilt_turns_screen=turns,
        )

    up, down = tilted("up"), tilted("down")
    assert up[1] > 0.5 > down[1]
    assert up[1] - 0.5 == pytest.approx(0.5 - down[1], rel=1e-12)
    assert up[1] - 0.5 == pytest.approx(18.2 * np.sin(np.radians(8.0)) / SCREEN_MM, rel=1e-12)
    assert up[2] < calibrated[2]

    start = _detector(calibrated, 0.0, "up")
    corners, _ = _moved_corners(start, 18.2, 8.0, "up")
    wrong = _detector(down, 8.0, "up")
    assert np.abs(wrong.corners_sample_mm - corners).max() / SCREEN_MM > 0.05


def test_flipping_the_convention_is_flipping_the_tilt():
    calibrated = (0.48, 0.36, 0.7)
    moves = {"detector_distance": 17.0, "new_detector_distance": 21.0}
    down = pattern_center_after_move(
        calibrated, sensor_tilt=5.0, new_sensor_tilt=12.0, tilt_turns_screen="down", **moves
    )
    up = pattern_center_after_move(
        calibrated, sensor_tilt=-5.0, new_sensor_tilt=-12.0, tilt_turns_screen="up", **moves
    )
    assert down == pytest.approx(up, abs=1e-14)


def test_the_tilt_convention_is_never_assumed():
    with pytest.raises(TypeError):
        pattern_center_after_move(
            (0.5, 0.5, 0.7),
            detector_distance=18.0,
            sensor_tilt=0.0,
            new_detector_distance=18.0,
            new_sensor_tilt=8.0,
        )
    with pytest.raises(ValueError, match="'up' or 'down'"):
        pattern_center_after_move(
            (0.5, 0.5, 0.7),
            detector_distance=18.0,
            sensor_tilt=0.0,
            new_detector_distance=18.0,
            new_sensor_tilt=8.0,
            tilt_turns_screen=1,
        )


def _move(pattern_center, start, end):
    return pattern_center_after_move(
        pattern_center,
        detector_distance=start[0],
        sensor_tilt=start[1],
        new_detector_distance=end[0],
        new_sensor_tilt=end[1],
        tilt_turns_screen="up",
    )


def test_applying_the_prediction_twice_does_not_double_count():
    """Positions are absolute: the same move twice is the move once, and a move there
    and back, or by way of a third position, ends where a direct one does."""
    calibrated = (0.49, 0.42, 0.68)
    here, there, elsewhere = (18.2, 8.0), (23.5, 14.0), (13.0, 0.0)
    once = _move(calibrated, here, there)
    assert _move(calibrated, here, there) == once
    assert _move(once, there, there) == pytest.approx(once, abs=1e-14)
    assert _move(calibrated, here, here) == pytest.approx(calibrated, abs=1e-14)
    assert _move(once, there, here) == pytest.approx(calibrated, abs=1e-14)
    assert _move(once, there, elsewhere) == pytest.approx(
        _move(calibrated, here, elsewhere), abs=1e-14
    )


def test_an_impossible_geometry_is_refused():
    with pytest.raises(ValueError, match="positive"):
        _move((0.5, 0.5, 0.7), (0.0, 0.0), (18.0, 0.0))
    with pytest.raises(ValueError, match="behind the beam axis"):
        _move((0.5, 0.5, -0.1), (18.0, 0.0), (18.0, 0.0))
