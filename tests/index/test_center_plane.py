"""The pattern center across a scan from the geometry alone
(:func:`~de_ebsd.index.live.calibration.geometric_plane`), against kikuchipy's
``EBSDDetector.extrapolate_pc``, and the beam positions it is evaluated at."""

from __future__ import annotations

import numpy as np
import pytest

from de_ebsd.index.live.calibration import geometric_plane, scan_positions


def test_positions_run_along_a_row_then_down_from_the_middle():
    positions = scan_positions((3, 4), step=0.025)
    assert positions.shape == (12, 2)
    np.testing.assert_allclose(positions[0], [-1.5 * 0.025, -1.0 * 0.025])
    np.testing.assert_allclose(positions[1] - positions[0], [0.025, 0.0])
    np.testing.assert_allclose(positions[4] - positions[0], [0.0, 0.025])
    np.testing.assert_allclose(positions.mean(0), [0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(scan_positions((3, 4), 0.025, points=[5]), positions[[5]])


@pytest.mark.parametrize(
    ("sample_tilt", "detector_tilt"), [(70.0, 0.0), (70.0, 10.0), (60.0, -5.0)]
)
def test_the_plane_is_kikuchipys_extrapolation(sample_tilt, detector_tilt):
    """Every coordinate, its sign included, as kikuchipy extrapolates a
    Bruker center over a map from its middle (Singh et al. 2017, appendix A)."""
    kikuchipy = pytest.importorskip("kikuchipy")
    scan, step_um = (5, 7), 0.5
    rows, columns, pixel_um = 120, 160, 60.0
    center = (0.48, 0.31, 0.62)
    detector = kikuchipy.detectors.EBSDDetector(
        shape=(rows, columns),
        pc=center,
        px_size=pixel_um,
        binning=1,
        tilt=detector_tilt,
        sample_tilt=sample_tilt,
    )
    middle = np.array([(scan[0] - 1) / 2.0, (scan[1] - 1) / 2.0])
    expected = detector.extrapolate_pc(middle, scan, (step_um, step_um)).pc.reshape(-1, 3)

    plane = geometric_plane(
        center,
        (columns * pixel_um, rows * pixel_um),
        sample_tilt=sample_tilt,
        detector_tilt=detector_tilt,
    )
    np.testing.assert_allclose(plane.at(scan_positions(scan, step_um)), expected, atol=1e-12)
