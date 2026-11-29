"""Display geometry: radiological planes, voxel mapping, crop boxes and arrow angles (Qt-free)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from cardiopytomo.core.display import (
    AXIAL,
    CORONAL,
    PLANES,
    SAGITTAL,
    PlaneSpec,
    arrow_angle_from_display,
    arrow_origin_display,
    crop_to_display,
    display_direction_from_arrow_angle,
    display_to_crop,
    display_to_voxel,
    pixel_size_mm,
    plane_image,
    plane_shape,
    plane_stack,
    slice_spacing_mm,
    voxel_to_display,
)
from cardiopytomo.core.models import CropBox
from cardiopytomo.core.reorienter import arrow_endpoints

SHAPE = (20, 24, 28)
VOLUME = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)


def test_radiological_images() -> None:
    assert np.array_equal(plane_image(VOLUME, AXIAL, 5), VOLUME[:, :, 5].T)  # rows y (A top), cols x (R left)
    assert np.array_equal(plane_image(VOLUME, CORONAL, 6), VOLUME[:, 6, ::-1].T)  # rows z (S top), cols x
    assert np.array_equal(
        plane_image(VOLUME, SAGITTAL, 7), VOLUME[7, :, ::-1].T
    )  # rows z (S top), cols y (A left)
    assert AXIAL.labels == ("A", "P", "R", "L") and SAGITTAL.labels == ("S", "I", "A", "P")


@pytest.mark.parametrize("spec", list(PLANES.values()))
def test_stack_shape_and_mapping_round_trip(spec: PlaneSpec) -> None:
    stack = plane_stack(VOLUME, spec)
    assert stack.shape == plane_shape(spec, SHAPE)
    for k, r, c in [(0, 0, 0), (3, 5, 7), (stack.shape[0] - 1, stack.shape[1] - 1, stack.shape[2] - 1)]:
        assert np.array_equal(stack[k], plane_image(VOLUME, spec, k))
        voxel = tuple(int(v) for v in display_to_voxel(spec, SHAPE, k, r, c))
        assert VOLUME[voxel] == stack[k, r, c]
        assert voxel_to_display(spec, SHAPE, voxel) == (k, r, c)


def test_pixel_sizes() -> None:
    voxel = (4.0, 5.0, 6.0)
    assert pixel_size_mm(AXIAL, voxel) == (5.0, 4.0) and slice_spacing_mm(AXIAL, voxel) == 6.0
    assert pixel_size_mm(SAGITTAL, voxel) == (6.0, 5.0) and slice_spacing_mm(SAGITTAL, voxel) == 4.0


@pytest.mark.parametrize("spec", list(PLANES.values()))
def test_crop_box_round_trip(spec: PlaneSpec) -> None:
    box = CropBox((2, 15), (3, 20), (4, 26))
    rows, cols = crop_to_display(spec, SHAPE, box)
    assert display_to_crop(spec, SHAPE, box, rows, cols) == box
    image = plane_image(VOLUME, spec, box.bounds()[spec.slice_axis][0])
    cropped_volume_image = plane_image(VOLUME[box.slices()], spec, 0)
    assert np.array_equal(image[rows[0] : rows[1], cols[0] : cols[1]], cropped_volume_image)


def test_display_crop_edits_only_in_plane_axes() -> None:
    box = CropBox((0, 20), (0, 24), (10, 20))
    new = display_to_crop(CORONAL, SHAPE, box, (0, 14), (5, 15))  # rows = z flipped: [0,14) -> z [14, 28)
    assert new == CropBox((5, 15), (0, 24), (14, 28))
    with pytest.raises(ValueError, match="Invalid crop"):
        display_to_crop(AXIAL, SHAPE, box, (0, 99), (0, 5))


@pytest.mark.parametrize("spec", list(PLANES.values()))
def test_arrow_angle_round_trip(spec: PlaneSpec) -> None:
    for angle in np.arange(0, 360, 15.0):
        drow, dcol = display_direction_from_arrow_angle(spec, angle)
        assert math.hypot(drow, dcol) == pytest.approx(1.0)
        assert arrow_angle_from_display(spec, drow, dcol) == pytest.approx(angle % 360, abs=1e-9)


@pytest.mark.parametrize(
    ("spec", "angle"), list(itertools.product([AXIAL, CORONAL], [0.0, 37.5, 90.0, 251.2]))
)
def test_arrow_on_screen_matches_plot_arrow_on_the_natural_slice(spec: PlaneSpec, angle: float) -> None:
    """The screen arrow points at the same voxel as plot_arrow's arrow on the natural slice."""
    natural = VOLUME[:, :, 0] if spec is AXIAL else VOLUME[:, 0, :]
    _, (ex, ey) = arrow_endpoints(natural.shape, angle, length=6)
    natural_tip = (ey, ex)  # (row, col) on the natural slice
    voxel_tip = [0.0, 0.0, 0.0]
    first, second = spec.natural_axes
    voxel_tip[first], voxel_tip[second] = natural_tip
    _, tip_row, tip_col = voxel_to_display(spec, SHAPE, tuple(voxel_tip))
    origin_row, origin_col = arrow_origin_display(spec, SHAPE)
    drow, dcol = display_direction_from_arrow_angle(spec, angle)
    assert (tip_row - origin_row, tip_col - origin_col) == pytest.approx((6 * drow, 6 * dcol), abs=1e-9)


# ---------------------------------------------------------------------------------------------- Phase 3
from cardiopytomo.core.display import (  # noqa: E402
    acquisition_order,
    cardiac_strip,
    informative_indices,
    projection_stack,
    sinogram_stack,
    strip_indices,
    strip_range,
    upsample_for_display,
)


def test_upsampling_keeps_extent_values_and_range() -> None:
    image = np.zeros((8, 10), np.float32)
    image[2:6, 3:7] = 10
    up = upsample_for_display(image, 4)
    assert up.shape == (32, 40) and up.min() >= 0 and up.max() <= 10
    assert np.allclose(up.reshape(8, 4, 10, 4).mean(axis=(1, 3)).sum(), image.sum(), rtol=0.05)
    constant = np.full((5, 6), 3.5, np.float32)
    assert np.allclose(upsample_for_display(constant, 4), 3.5)
    # edges aligned: the centre of mass of a symmetric blob does not move (no half-pixel shift)
    yy, xx = np.indices(up.shape)
    centre = ((yy * up).sum() / up.sum(), (xx * up).sum() / up.sum())
    assert centre == pytest.approx((4 * 4 - 0.5, 5 * 4 - 0.5), abs=0.05)
    assert np.array_equal(upsample_for_display(image, 1), image)


def test_strip_composition_and_labels() -> None:
    stack = np.arange(5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4)
    composite, tiles = cardiac_strip(stack, [0, 2, 4], "EJEC")
    assert composite.shape == (3, 12)
    assert np.array_equal(composite[:, 4:8], stack[2])
    assert [t.label for t in tiles] == ["1 EJEC", "3 EJEC", "5 EJEC"] and [t.x0 for t in tiles] == [0, 4, 8]
    smooth, tiles_smooth = cardiac_strip(stack, [0, 2, 4], "EJEC", smooth_factor=4)
    assert smooth.shape == (12, 48) and tiles_smooth == tiles  # tile geometry stays in original pixels
    assert strip_indices(20, 3, 15, 4) == [3, 7, 11, 15] and strip_indices(10, 8, 2, 3) == [2, 5, 8]
    assert strip_indices(10, -5, 99, 5) == [0, 5]
    assert strip_range([3, 7, 11, 15]) == (3, 15, 4)


def test_informative_indices_cover_the_ventricle() -> None:
    stack = np.zeros((30, 4, 4), np.float32)
    stack[10:21] = 1.0
    stack[0] = 0.2
    indices = informative_indices(stack, 6)
    assert indices[0] == 10 and indices[-1] == 20 and len(indices) == 6


def test_projection_stacks_and_acquisition_order() -> None:
    from cardiopytomo.core.dicom_loader import nm_view_angles

    beta_acq = nm_view_angles(225, 5.625, 32, "CW")
    sorted_beta = np.sort(beta_acq)
    order = acquisition_order(sorted_beta, (225.0,), 5.625, 32, "CW")
    assert np.allclose(
        sorted_beta[order], beta_acq
    )  # acquisition order recovered: 45 -> 0 -> 354.4 ... 230.6
    assert np.array_equal(acquisition_order(sorted_beta, (10.0,), 3.0, 32, "CW"), np.arange(32))  # mismatch
    projections = np.random.default_rng(1).random((32, 6, 5))  # [θ, r, z]
    images = projection_stack(projections, order)
    assert images.shape == (32, 5, 6) and np.array_equal(images[0], projections[order[0]].T[::-1])
    sinograms = sinogram_stack(projections, order)
    assert sinograms.shape == (5, 32, 6) and np.array_equal(sinograms[0], projections[order][:, :, -1])


def test_default_window_ignores_a_small_hot_focus() -> None:
    from cardiopytomo.core.display import default_window

    volume = np.zeros((40, 40, 40), np.float32)
    volume[10:30, 10:30, 10:30] = np.linspace(1, 10, 20)[None, None, :]  # "myocardium" up to 10
    volume[2, 2, 2:6] = 60.0  # tiny focus 6x hotter
    low, high = default_window(volume)
    assert low == 0.0 and 9.0 <= high < 60.0
    assert default_window(np.zeros((3, 3))) == (0.0, 1.0)
    assert default_window(np.array([-5.0, -1.0])) == (-5.0, -1.0)
