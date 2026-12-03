"""The live fit against a reference (:mod:`de_ebsd.index.live.reference`).

Test patterns are rendered straight from a band master with the lattice
deformed (``test_hrebsd._render``), so the ground truth does not share the
fit's projection. The fit is the fused CUDA kernel's: these need a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from test_hrebsd import _BETA, _render, _rotation
from test_reference_fit import _deviatoric_stretch

from band_master import make_band_master
from de_ebsd import EBSDDetector
from de_ebsd.core.geometry import sample_to_detector_tensor
from de_ebsd.index import _kernels
from de_ebsd.index.live import reference as reference_module
from de_ebsd.index.live.reference import StrainReference, fit_shape, level_shapes

pytestmark = pytest.mark.skipif(not _kernels.available("cuda"), reason="needs CUDA and CuPy")

DT = torch.float64
SIDE = 256


@pytest.fixture(scope="module")
def master():
    return make_band_master(npx=600, width=0.03, n_bands=24, seed=11)


@pytest.fixture(scope="module")
def detector():
    return EBSDDetector(
        shape=(SIDE, SIDE), pattern_center=(0.5, 0.5, 0.6), sample_tilt=70.0, tilt=0.0
    )


def _envelope(dx=0.0):
    """A backscatter envelope, as the camera's: the fit divides it out."""
    y, x = torch.meshgrid(torch.arange(SIDE, dtype=DT), torch.arange(SIDE, dtype=DT), indexing="ij")
    return 1 + torch.exp(-((x - 140 - dx) ** 2 + (y - 90) ** 2) / (2 * 120.0**2))


def _in_sample_frame(turn, detector):
    om = sample_to_detector_tensor(detector, "cpu", DT)
    return om.T @ turn @ om


@pytest.mark.parametrize(("deg", "tolerance"), [(0.0, 1e-4), (2.0, 4e-4)])
def test_a_strain_comes_back_seeded_from_the_orientations(master, detector, deg, tolerance):
    """A 2e-3 strain on a lattice turned by *deg*, seeded with the turn the
    two points' orientations give: the strain and the turn come back. Each
    pattern is flattened by its own blur, which moves a little with the
    lattice: measured, 0.4e-4 off with no turn and 2.7e-4 at 2 degrees."""
    turn = _rotation([0.2, 0.9, -0.4], np.deg2rad(deg))
    f = turn @ (torch.eye(3, dtype=DT) + 2e-3 * _BETA)
    ref = _envelope() * (4 + _render(master, detector))
    test = _envelope(6) * (4 + _render(master, detector, f))
    # orientations take sample to crystal: the reference's the identity, the
    # test's the inverse of its lattice's turn in the sample frame
    turned = _in_sample_frame(turn, detector)
    reference = StrainReference(ref.float(), detector, rotation=np.eye(3), symmetry=np.eye(3)[None])
    found = reference.fit(test.float()[None], rotations=turned.T[None].numpy())
    want = _deviatoric_stretch(f, detector)
    assert want.abs().max() > 1e-3
    error = (found.strain[0].double().cpu() - want).abs().max()
    assert error < tolerance, error
    # the deformation's own rotation, its polar part, in the sample frame
    u, _, vt = torch.linalg.svd(f)
    om = sample_to_detector_tensor(detector, "cpu", DT)
    rotation_vector = Rotation.from_matrix((om.T @ u @ vt @ om).numpy()).as_rotvec()
    error = np.abs(found.rotation_vector[0].cpu().numpy() - rotation_vector).max()
    assert error < 2e-4, error
    assert found.score[0] > 0.9


def test_unstrained_patterns_at_another_center_have_no_strain(master, detector):
    """The test's pattern center differs from the reference's: told so, the fit
    finds the geometry, not a strain; not told, it finds a strain."""
    center = (0.506, 0.495, 0.604)
    ref = 4 + _render(master, detector)
    test = 4 + _render(master, detector, pattern_center=center)
    reference = StrainReference(ref.float(), detector)
    told = reference.fit(test.float()[None], pattern_centers=[center])
    assert told.strain.abs().max() < 3e-4, told.strain.abs().max()
    assert told.rotation_vector.abs().max() < 3e-4
    untold = reference.fit(test.float()[None])
    assert untold.strain.abs().max() > 1e-3


def test_frames_are_binned_to_the_fit_shape():
    assert fit_shape((2048, 2048)) == (1024, 1024)
    assert fit_shape((1024, 1024)) == (1024, 1024)
    assert fit_shape((512, 640)) == (512, 640)
    assert fit_shape((2048, 2048), most=500) == (256, 256)


def test_the_fit_starts_coarse_and_doubles():
    assert level_shapes((1024, 1024)) == [(256, 256), (512, 512), (1024, 1024)]
    assert level_shapes((256, 256)) == [(256, 256)]
    assert level_shapes((128, 128)) == [(128, 128)]
    assert level_shapes((600, 640)) == [(300, 320), (600, 640)]


def test_a_large_strain_comes_back_from_coarse_to_fine(master):
    """A 0.8% strain at 1024, fitted at 256, 512 and 1024, each from the last:
    the strain comes back. (Band patterns do not trap the fit at 1024 alone as
    real patterns did; this pins that the sizes chain, not the trap.)"""
    detector = EBSDDetector(
        shape=(1024, 1024), pattern_center=(0.5, 0.5, 0.6), sample_tilt=70.0, tilt=0.0
    )
    f = torch.eye(3, dtype=DT) + 8e-3 * _BETA / _BETA.abs().max()
    ref = 4 + _render(master, detector)
    test = 4 + _render(master, detector, f)
    reference = StrainReference(ref.float(), detector)
    assert [level.shape for level in reference.levels] == [(256, 256), (512, 512), (1024, 1024)]
    found = reference.fit(test.float()[None])
    want = _deviatoric_stretch(f, detector)
    error = (found.strain[0].double().cpu() - want).abs().max()
    assert error < 3e-4, error


def test_the_fit_stops_where_more_passes_would_not_move_it(master, detector, monkeypatch):
    """With the line search the fit converges and stops: allowed four times the
    passes, it returns the same strain to the bit."""
    f = torch.eye(3, dtype=DT) + 3e-3 * _BETA / _BETA.abs().max()
    ref = (4 + _render(master, detector)).float()
    test = (4 + _render(master, detector, f)).float()[None]
    found = []
    for passes in (reference_module.PASSES, 4 * reference_module.PASSES):
        monkeypatch.setattr(reference_module, "PASSES", passes)
        found.append(StrainReference(ref, detector).fit(test).strain)
    assert torch.equal(found[0], found[1])
    assert (found[0][0].double().cpu() - _deviatoric_stretch(f, detector)).abs().max() < 3e-4


def test_a_texture_in_a_freed_ones_memory_gets_its_own_gradients():
    """The gradients are kept per texture, not per address: a texture of the
    same size allocated where a freed one was does not get the freed one's."""
    from de_ebsd.index.live.deformation import _texture_gradients, texture_gradients

    for value in (1.0, 3.0):
        texture = torch.arange(64.0, device="cuda").reshape(1, 2, 4, 8) * value
        assert torch.equal(_texture_gradients(texture)[0], texture_gradients(texture)[0])
        del texture


_BOTH_TEXTURES = r"""
extern "C" __global__ void both_textures(
    const float* flat, unsigned long long array, int n, const int* bases,
    const float* directions, int count, float* out)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    const float* d = directions + 3 * q;
    const FlatTexture a{flat, n};
    const TextureArray b{(cudaTextureObject_t)array, n};
    float* o = out + 8 * q;
    o[0] = sample_texture(a, bases[q], d[0], d[1], d[2]);
    o[1] = sample_texture(b, bases[q], d[0], d[1], d[2]);
    sample_gradient(a, (const float*)0, (const float*)0, bases[q], d[0], d[1], d[2], o + 2);
    sample_gradient(b, (const float*)0, (const float*)0, bases[q], d[0], d[1], d[2], o + 5);
}
"""


def test_the_texture_array_reads_exactly_what_the_flat_texture_does():
    """Every direction, the poles and the square's edges and corners included,
    on both hemispheres of two phases' channels: the same sample and the same
    facet slope, to the bit."""
    import cupy

    n = 33
    texture = torch.rand(2, 2, n, n, device="cuda")
    rng = np.random.default_rng(3)
    v = rng.normal(size=(4000, 3))
    edges = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 1, 0], [-1, 1, 1e-7], [0, 0, 1],
             [0, 0, -1], [1, -1, 0], [1e-9, 1, 0]]  # fmt: skip
    v = np.concatenate([v, edges]).astype(np.float32)
    bases = rng.choice([0, 2], size=len(v)).astype(np.int32)
    module = cupy.RawModule(code=_kernels._SOURCE + _BOTH_TEXTURES, options=("--use_fast_math",))
    out = cupy.zeros((len(v), 8), cupy.float32)
    array = _kernels.texture_array(texture)
    module.get_function("both_textures")(
        ((len(v) + 127) // 128,),
        (128,),
        (
            cupy.from_dlpack(texture),
            array.handle,
            cupy.int32(n),
            cupy.asarray(bases),
            cupy.asarray(v),
            cupy.int32(len(v)),
            out,
        ),
    )
    out = out.get()
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    np.testing.assert_array_equal(out[:, 2:5], out[:, 5:8])
    assert np.ptp(out[:, 0]) > 0.5


def test_a_texture_gets_one_array_while_it_lives():
    texture = torch.rand(1, 2, 9, 9, device="cuda")
    assert _kernels.texture_array(texture) is _kernels.texture_array(texture)
    other = texture.clone()
    assert _kernels.texture_array(other) is not _kernels.texture_array(texture)


def test_a_seed_without_the_reference_orientation_is_refused(master, detector):
    reference = StrainReference((4 + _render(master, detector)).float(), detector)
    with pytest.raises(ValueError, match="rotation and symmetry"):
        reference.fit(torch.ones(1, SIDE, SIDE), rotations=np.eye(3)[None])


def _turned(deg, axis=(0.3, -0.8, 0.5)):
    """An orientation (sample to crystal) turned *deg* from the identity."""
    return Rotation.from_rotvec(
        np.deg2rad(deg) * np.asarray(axis) / np.linalg.norm(axis)
    ).as_matrix()


def test_the_grain_is_the_references_phase_within_its_turn(master, detector):
    reference = StrainReference(
        (4 + _render(master, detector)).float(),
        detector,
        rotation=np.eye(3),
        symmetry=np.eye(3)[None],
        phase=1,
    )
    rotations = np.stack(
        [np.eye(3), _turned(1.0), _turned(1.0), _turned(2.0), np.full((3, 3), np.nan)]
    )
    inside = reference.in_grain([1, 1, 0, 1, 1], rotations)
    np.testing.assert_array_equal(inside, [True, True, False, False, False])
    np.testing.assert_array_equal(
        reference.in_grain([1, 1, 0, 1, 1], rotations, grain_deg=2.5),
        [True, True, False, True, False],
    )


def test_points_outside_the_grain_are_nan_and_the_rest_are_fitted(master, detector):
    """A batch of four, two outside the grain: those two are NaN, score too,
    and the two inside come back as :meth:`fit` gives them alone."""
    f = torch.eye(3, dtype=DT) + 2e-3 * _BETA
    reference = StrainReference(
        (4 + _render(master, detector)).float(),
        detector,
        rotation=np.eye(3),
        symmetry=np.eye(3)[None],
        phase=0,
    )
    test = (4 + _render(master, detector, f)).float()
    frames = torch.stack([test, test, test, test])
    rotations = np.stack([np.eye(3), _turned(5.0), np.eye(3), np.eye(3)])
    found = reference.fit_grain(frames, [0, 0, 1, 0], rotations)
    assert torch.isnan(found.strain[1]).all() and torch.isnan(found.strain[2]).all()
    assert torch.isnan(found.score[[1, 2]]).all()
    alone = reference.fit(test[None], rotations=np.eye(3)[None])
    for row in (0, 3):
        assert (found.strain[row] - alone.strain[0]).abs().max() < 1e-6
        assert found.score[row] > 0.9


def test_a_saved_reference_fits_as_the_one_it_was_saved_from(master, detector, tmp_path):
    f = torch.eye(3, dtype=DT) + 2e-3 * _BETA
    test = (4 + _render(master, detector, f)).float()[None]
    reference = StrainReference(
        (4 + _render(master, detector)).float(),
        detector,
        rotation=np.eye(3),
        symmetry=np.eye(3)[None],
        phase=0,
    )
    path = tmp_path / "reference.npz"
    reference.save(path, point=[3, 4], frames=25)
    loaded, about = StrainReference.load(path)
    assert about == {"point": [3, 4], "frames": 25}
    assert loaded.shape == reference.shape and loaded.phase == 0
    assert loaded.detector == reference.detector
    np.testing.assert_array_equal(loaded.pattern, reference.pattern)
    np.testing.assert_array_equal(loaded.rotation, reference.rotation)
    a = reference.fit(test, rotations=np.eye(3)[None]).strain
    b = loaded.fit(test, rotations=np.eye(3)[None]).strain
    assert torch.equal(a, b)


def test_the_fixed_pattern_is_the_pixel_pattern_every_frame_shares(master, detector):
    """Frames with their own bands and noise share one pixel pattern: it comes
    back, and dividing it out leaves frames that share none."""
    rng = np.random.default_rng(5)
    shared = torch.as_tensor(0.05 * rng.standard_normal((SIDE, SIDE)), dtype=torch.float32)
    frames = []
    for k in range(32):
        turn = _rotation([0.1 * k, 1.0, 0.2], np.deg2rad(0.5 * k))
        clean = (4 + _render(master, detector, turn)).float()
        frames.append(torch.poisson(clean * 200) / 200 * (1 + shared))
    frames = torch.stack(frames)
    found = reference_module.fixed_pattern(frames)
    assert found.shape == (SIDE, SIDE)
    assert np.corrcoef(found.ravel(), shared.numpy().ravel())[0, 1] > 0.9
    # as pieces, it is the same mean
    pieces = reference_module.fixed_pattern(iter([frames[:10], frames[10:]]))
    np.testing.assert_allclose(pieces, found, atol=1e-6)
    left = reference_module.fixed_pattern(frames / (1 + torch.as_tensor(found)))
    assert np.abs(np.corrcoef(left.ravel(), shared.numpy().ravel())[0, 1]) < 0.3
