"""A synthetic EBSD scan with exactly known orientations, for the pipeline tests.

Rendered by :mod:`de_ebsd.pipeline.ebsd.bands` itself, the module the dictionary
and the band overlay are built on, so an indexing test scores against the numbers
the data was made from rather than a golden file. Ported from SpyDE's
``spyde.data.synthetic.ebsd_patterns``; it returns plain arrays and a truth dict
instead of a hyperspy signal, because the tests only ever read the two.

The orientation field is deliberately asymmetric: a rotated wedge in the
lower-right against a background grain whose orientation drifts along x, so a
transposed or mirrored map cannot pass.
"""

from __future__ import annotations

import numpy as np

from de_ebsd.pipeline.ebsd.bands import (
    cubic_reflectors,
    euler_to_matrix,
    normals_to_sample,
    sample_directions,
)


def ebsd_patterns(nav=(16, 16), detector=(60, 60), *, pc=(0.5, 0.5, 0.55), seed=0, noise=0.06):
    """Synthetic EBSD patterns, ``(ny, nx, dy, dx)`` uint8, and their ground truth.

    The truth dict holds ``euler`` (``(ny, nx, 3)`` Bunge radians), ``pc``,
    ``n_bands`` and ``grain2_mask`` (the wedge grain, a single orientation).
    """
    ny, nx = int(nav[0]), int(nav[1])
    dy, dx = int(detector[0]), int(detector[1])
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    fraction_y, fraction_x = yy / max(ny - 1, 1), xx / max(nx - 1, 1)
    phi1 = np.deg2rad(10.0 + 35.0 * fraction_x)
    Phi = np.full((ny, nx), np.deg2rad(30.0))
    phi2 = np.full((ny, nx), np.deg2rad(15.0))
    grain2 = (fraction_x + fraction_y) > 1.15
    phi1[grain2] = np.deg2rad(70.0)
    Phi[grain2] = np.deg2rad(55.0)
    phi2[grain2] = np.deg2rad(40.0)
    rotation = euler_to_matrix(phi1, Phi, phi2)

    gy, gx = np.mgrid[0:dy, 0:dx].astype(float)
    directions = sample_directions(detector, pc).reshape(-1, 3)
    reflectors = cubic_reflectors()

    data = np.empty((ny, nx, dy, dx), dtype=np.float32)
    for iy in range(ny):
        for ix in range(nx):
            normals = normals_to_sample(reflectors.normals, rotation[iy, ix])
            distance = directions @ normals.T
            band = np.exp(-0.5 * (distance / reflectors.widths) ** 2) * reflectors.weights
            data[iy, ix] = band.sum(1).reshape(dy, dx)

    # A smooth, off-centre detector background, which background correction removes.
    background = 0.35 + 0.30 * ((gy / dy) * 0.6 + (gx / dx) * 0.4)
    data = data / max(data.max(), 1e-9) + background.astype(np.float32)
    if noise:
        data += rng.normal(0.0, noise, data.shape).astype(np.float32)
    data = np.clip(data, 0, None)
    data = (data / data.max() * 255.0).astype(np.uint8)

    truth = {
        "euler": np.stack([phi1, Phi, phi2], -1),
        "pc": np.asarray(pc, float),
        "n_bands": len(reflectors),
        "grain2_mask": grain2,
    }
    return data, truth
