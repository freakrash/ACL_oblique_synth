"""Tests for make_isotropic_grid on synthetic SimpleITK images.

The grid must cover the same physical field of view as the reference image:
same direction, same physical centre, same extent (to within the rounding of
the voxel count). No patient data is used.
"""

import numpy as np
import pytest
import SimpleITK as sitk

from aclprep.s5_register import make_isotropic_grid


def rotation(axis, degrees):
    """Right-handed rotation matrix about a coordinate axis."""
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def make_reference(size, spacing, origin, direction):
    img = sitk.Image([int(n) for n in size], sitk.sitkFloat32)
    img.SetSpacing([float(v) for v in spacing])
    img.SetOrigin([float(v) for v in origin])
    img.SetDirection([float(v) for v in np.asarray(direction).ravel()])
    return img


def physical_centre(img):
    """Physical position of the centre of the voxel lattice (ITK convention)."""
    return np.array(img.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in img.GetSize()]))


def extent_mm(img):
    return np.array(img.GetSpacing()) * np.array(img.GetSize())


IDENTITY = np.eye(3)
# An oblique acquisition: tilted about two axes, as a scanner prescription can be.
OBLIQUE = rotation("z", 25.0) @ rotation("x", -12.0)

# Thick-slice 2D-style reference: 0.4 mm in plane, 3 mm through plane.
THICK = dict(size=(160, 120, 20), spacing=(0.4, 0.4, 3.0), origin=(-31.5, 12.25, 40.0))


@pytest.mark.parametrize("direction", [IDENTITY, OBLIQUE], ids=["axis-aligned", "oblique"])
def test_exactly_divisible_extent_is_preserved_exactly(direction):
    # Extent is 64 x 48 x 60 mm, divisible by 0.5 mm, so nothing is rounded.
    ref = make_reference(direction=direction, **THICK)
    grid = make_isotropic_grid(ref, spacing=(0.5, 0.5, 0.5))

    assert grid.GetSize() == (128, 96, 120)
    assert grid.GetSpacing() == pytest.approx((0.5, 0.5, 0.5))
    np.testing.assert_allclose(extent_mm(grid), [64.0, 48.0, 60.0], atol=1e-9)
    np.testing.assert_allclose(extent_mm(grid), extent_mm(ref), atol=1e-9)


@pytest.mark.parametrize("direction", [IDENTITY, OBLIQUE], ids=["axis-aligned", "oblique"])
@pytest.mark.parametrize("spacing", [(0.5, 0.5, 0.5), (0.6, 0.6, 0.6), (0.7, 0.9, 1.3)])
def test_physical_centre_is_preserved(direction, spacing):
    ref = make_reference(direction=direction, **THICK)
    grid = make_isotropic_grid(ref, spacing=spacing)
    np.testing.assert_allclose(physical_centre(grid), physical_centre(ref), atol=1e-6)


@pytest.mark.parametrize("direction", [IDENTITY, OBLIQUE], ids=["axis-aligned", "oblique"])
def test_direction_is_copied_from_the_reference(direction):
    ref = make_reference(direction=direction, **THICK)
    grid = make_isotropic_grid(ref, spacing=(0.6, 0.6, 0.6))
    np.testing.assert_allclose(grid.GetDirection(), ref.GetDirection(), atol=1e-12)


@pytest.mark.parametrize("spacing", [(0.6, 0.6, 0.6), (0.7, 0.9, 1.3)])
def test_rounded_extent_is_within_half_a_voxel_per_axis(spacing):
    # 64 / 0.6 = 106.67 voxels is not an integer, so the voxel count is rounded
    # and the extent can change by at most half a new voxel on each axis.
    ref = make_reference(direction=OBLIQUE, **THICK)
    grid = make_isotropic_grid(ref, spacing=spacing)
    diff = np.abs(extent_mm(grid) - extent_mm(ref))
    assert np.all(diff <= 0.5 * np.array(spacing) + 1e-9)


def test_known_voxel_counts_for_non_divisible_spacing():
    # 64 / 0.6 = 106.67 -> 107, 48 / 0.6 = 80, 60 / 0.6 = 100.
    ref = make_reference(direction=IDENTITY, **THICK)
    grid = make_isotropic_grid(ref, spacing=(0.6, 0.6, 0.6))
    assert grid.GetSize() == (107, 80, 100)


def test_known_origin_for_axis_aligned_reference():
    # With an identity direction the first-voxel centre can be worked out by hand.
    # Reference FOV starts half a voxel before its origin:
    #   x: -31.5 - 0.2 = -31.7,  y: 12.25 - 0.2 = 12.05,  z: 40.0 - 1.5 = 38.5
    # The 0.5 mm grid covers the same FOV, so its first voxel centre sits
    # 0.25 mm inside that corner.
    ref = make_reference(direction=IDENTITY, **THICK)
    grid = make_isotropic_grid(ref, spacing=(0.5, 0.5, 0.5))
    np.testing.assert_allclose(grid.GetOrigin(), [-31.45, 12.30, 38.75], atol=1e-9)


def test_fov_corners_match_for_oblique_reference():
    # The eight physical corners of the field of view (outer voxel faces) must
    # coincide when the extent divides exactly, including for a tilted volume.
    ref = make_reference(direction=OBLIQUE, **THICK)
    grid = make_isotropic_grid(ref, spacing=(0.5, 0.5, 0.5))

    def corners(img):
        n = np.array(img.GetSize(), float)
        return np.array([
            img.TransformContinuousIndexToPhysicalPoint(
                [float(v) for v in (np.array(c) * n - 0.5)])
            for c in np.ndindex(2, 2, 2)
        ])

    np.testing.assert_allclose(corners(grid), corners(ref), atol=1e-6)


def test_grid_never_has_zero_voxels():
    # A reference thinner than the target spacing still yields one voxel.
    ref = make_reference(size=(8, 8, 1), spacing=(1.0, 1.0, 0.2),
                         origin=(0.0, 0.0, 0.0), direction=IDENTITY)
    grid = make_isotropic_grid(ref, spacing=(1.0, 1.0, 1.0))
    assert grid.GetSize() == (8, 8, 1)
    np.testing.assert_allclose(physical_centre(grid), physical_centre(ref), atol=1e-9)


def test_resampled_landmark_stays_at_its_physical_position():
    # A bright block placed in the reference must land at the same physical
    # position after resampling onto the grid (identity transform).
    ref = make_reference(direction=OBLIQUE, **THICK)
    arr = np.zeros(ref.GetSize()[::-1], np.float32)          # numpy order is (z, y, x)
    arr[8:12, 50:70, 90:110] = 1.0
    src = sitk.GetImageFromArray(arr)
    src.CopyInformation(ref)

    grid = make_isotropic_grid(ref, spacing=(0.5, 0.5, 0.5))
    out = sitk.Resample(src, grid, sitk.Transform(), sitk.sitkLinear, 0.0)

    def centroid_mm(img):
        a = sitk.GetArrayFromImage(img)
        idx_zyx = np.argwhere(a > 0.5).mean(axis=0)
        return np.array(img.TransformContinuousIndexToPhysicalPoint(
            [float(v) for v in idx_zyx[::-1]]))

    # Tolerance: half a voxel of the output grid.
    np.testing.assert_allclose(centroid_mm(out), centroid_mm(src), atol=0.25)
