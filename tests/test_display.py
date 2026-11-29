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
