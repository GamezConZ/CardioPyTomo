"""Cardiac reorientation: tutorial replication, verified angle meaning, estimators, views, arrow geometry."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from cardiopytomo.core.models import (
    AngleEstimate,
    AngleSearch,
    CropBox,
    MaskParams,
    ObjectGrid,
    ReorientationParams,
    VolumeData,
)
from cardiopytomo.core.reorienter import (
    angles_from_apex_direction,
    apex_direction_from_angles,
    apply_circular_mask,
    arrow_endpoints,
    axial_rotated_reference,
    axis_line_endpoints,
    cardiac_views,
    compute_mask,
    crop_volume,
    default_slices,
    estimate_angles,
    estimate_angles_principal_axis,
    estimate_angles_tutorial,
    final_angles,
    largest_component,
    reorient,
    rotate_volume,
)


def _rod(shape: tuple[int, int, int], direction: np.ndarray, length: float = 18.0) -> np.ndarray:
    centre = (np.asarray(shape) - 1) / 2
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij"), -1) - centre
    along = grid @ direction
    radial = np.linalg.norm(grid - along[..., None] * direction, axis=-1)
    return ((radial <= 1.0) & (along >= 0) & (along <= length)).astype(np.float32)


def _apex_of(volume: np.ndarray) -> np.ndarray:
    centre = (np.asarray(volume.shape) - 1) / 2
    vector = np.argwhere(volume > 0.3 * volume.max()).mean(axis=0) - centre
    return vector / np.linalg.norm(vector)


@pytest.mark.parametrize(
    "direction",
    [(1, 0, 0), (0, 1, 0), (0.6, -0.6, -0.5), (0.8, 0.0, -0.6), (-0.5, 0.7, 0.5), (0.47, 0.05, 0.88)],
)
def test_rotate_object_brings_the_apex_to_minus_x(direction: tuple[float, float, float]) -> None:
    """The verified meaning of rotate_object's angles (CLAUDE.md, core/reorienter.py)."""
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    axial, sagittal = angles_from_apex_direction(d)
    rotated = rotate_volume(_rod((48, 48, 48), d), axial, sagittal)
    error = math.degrees(math.acos(np.clip(_apex_of(rotated) @ np.array([-1.0, 0, 0]), -1, 1)))
    assert error < 1.0


def test_angle_conversion_round_trip() -> None:
    rng = np.random.default_rng(0)
    for d in rng.normal(size=(20, 3)):
        d /= np.linalg.norm(d)
        assert np.allclose(apex_direction_from_angles(*angles_from_apex_direction(d)), d, atol=1e-12)


def test_crop_volume_matches_slicing() -> None:
    array = np.random.default_rng(1).random((20, 22, 24)).astype(np.float32)
    volume = VolumeData(array, ObjectGrid((2.0, 2.0, 3.0), (20, 22, 24), (5.0, 5.0, 5.0), "patient"))
    cropped = crop_volume(volume, CropBox((2, 18), (0, 22), (5, 15)))
    assert np.array_equal(cropped.array, array[2:18, :, 5:15])
    assert cropped.grid.shape == (16, 22, 10) and cropped.source == "cropped"


def test_mask_thresholds_follow_get_mask() -> None:
    array = np.zeros((8, 8, 8), dtype=np.float32)
    array[1, 1, 1], array[2, 2, 2], array[3, 3, 3], array[4, 4, 4] = 100, 90, 70, 40
    mask = compute_mask(array, MaskParams(0.55, 0.9))
    assert (
        mask[3, 3, 3] == 1 and mask[2, 2, 2] == 0 and mask[1, 1, 1] == 0 and mask[4, 4, 4] == 0
    )  # strict bounds
    with pytest.raises(ValueError, match="empty"):
        compute_mask(array, MaskParams(0.95, 0.99))
    with pytest.raises(ValueError, match="thresholds"):
        compute_mask(array, MaskParams(0.9, 0.5))


def test_largest_component_drops_fragments() -> None:
    mask = np.zeros((20, 20, 20), dtype=np.float32)
    mask[2:8, 2:8, 2:8] = 1
    mask[15, 15, 15] = 1
    kept = largest_component(mask)
    assert kept.sum() == 216 and not kept[15, 15, 15]
    params = MaskParams(0.5, 1.01, largest_component=True)
    assert compute_mask(mask * 10, params).sum() == 216


def test_tutorial_estimate_replicates_pytomography_calls(phantom_study: Any) -> None:
    from pytomography.utils.cardiac_spect import get_angle, get_shift_values

    _, _, truth = phantom_study
    mask = truth.myocardium_mask.astype(np.float32)
    params = ReorientationParams(
        axial_search=AngleSearch(180, 270, 91), sagittal_search=AngleSearch(300, 360, 61)
    )
    estimate = estimate_angles_tutorial(mask, params)
    k, i = default_slices(mask)
    tensor = torch.from_numpy(mask)
    shifted_axial, tx, ty = get_shift_values(tensor[:, :, k])
    shifted_sagittal, _, tz = get_shift_values(tensor[i, :, :])
    assert estimate.axial_slice == k and estimate.sagittal_slice == i
    assert estimate.shifts == pytest.approx((float(tx), float(ty), float(tz)))
    assert estimate.axial_deg == pytest.approx(get_angle(shifted_axial, torch.linspace(180, 270, 91)))
    assert estimate.sagittal_deg == pytest.approx(get_angle(shifted_sagittal, torch.linspace(300, 360, 61)))


def test_tutorial_estimate_flags_range_boundaries(phantom_study: Any) -> None:
    _, _, truth = phantom_study
    params = ReorientationParams(axial_search=AngleSearch(10, 11, 2), sagittal_search=AngleSearch(10, 11, 2))
    estimate = estimate_angles_tutorial(truth.myocardium_mask.astype(np.float32), params)
    assert not estimate.reliable and len(estimate.notes) == 2


def test_tutorial_estimate_validates_slices(phantom_study: Any) -> None:
    _, _, truth = phantom_study
    mask = truth.myocardium_mask.astype(np.float32)
    with pytest.raises(ValueError, match="out of range"):
        estimate_angles_tutorial(mask, ReorientationParams(axial_slice=999))
    with pytest.raises(ValueError, match="empty"):
        estimate_angles_tutorial(mask, ReorientationParams(axial_slice=0))


def test_principal_axis_recovers_the_phantom_apex(phantom_study: Any) -> None:
    _, _, truth = phantom_study
    estimate = estimate_angles_principal_axis(truth.myocardium_mask)
    apex = np.asarray(estimate.apex_direction)
    error = math.degrees(math.acos(np.clip(apex @ np.asarray(truth.apex_direction), -1, 1)))
    assert error < 3.0 and estimate.reliable and estimate.anisotropy > 1.5
    assert (estimate.axial_deg, estimate.sagittal_deg) == pytest.approx(angles_from_apex_direction(apex))
    centre = np.asarray(truth.myocardium_mask.shape) / 2
    assert estimate.shifts == pytest.approx(tuple(centre - np.argwhere(truth.myocardium_mask).mean(axis=0)))


def test_principal_axis_flags_isotropic_masks() -> None:
    grid = np.stack(np.meshgrid(*[np.arange(32.0)] * 3, indexing="ij"), -1) - 15.5
    radius = np.linalg.norm(grid, axis=-1)
    shell = ((radius > 6) & (radius < 9)).astype(np.float32)
    estimate = estimate_angles_principal_axis(shell)
    assert not estimate.reliable and "isotropic" in estimate.notes[0]


def test_estimate_dispatch(phantom_study: Any) -> None:
    _, _, truth = phantom_study
    mask = truth.myocardium_mask.astype(np.float32)
    assert estimate_angles(mask, ReorientationParams(method="principal_axis")).method == "principal_axis"
    assert estimate_angles(mask, ReorientationParams(method="tutorial")).method == "tutorial"
    with pytest.raises(ValueError, match="Unknown angle method"):
        estimate_angles(mask, ReorientationParams(method="magic"))


def test_final_angles_combine_auto_and_manual() -> None:
    estimate = AngleEstimate("tutorial", 355.0, 10.0, (0.0, 0.0, 0.0))
    assert final_angles(estimate, ReorientationParams()) == (355.0, 10.0)
    assert final_angles(estimate, ReorientationParams(axial_delta_deg=10.0, sagittal_delta_deg=-15.0)) == (
        5.0,
        355.0,
    )
    overridden = ReorientationParams(
        axial_override_deg=200.0, axial_delta_deg=50.0, sagittal_override_deg=-30.0
    )
    assert final_angles(estimate, overridden) == (200.0, 330.0)


def test_reorient_follows_the_tutorial_sequence(phantom_study: Any) -> None:
    from pytomography.utils.cardiac_spect import rotate_object, shift_object

    _, phantom, _ = phantom_study
    volume = crop_volume(phantom, CropBox.z_range(phantom.grid.shape, 16, 48))
    estimate = AngleEstimate("tutorial", 230.0, 340.0, (1.5, -2.0, 0.5))
    params = ReorientationParams(axial_delta_deg=-5.0, circular_mask_radius=10)
    result = reorient(volume, estimate, params)
    expected = torch.clamp(
        rotate_object(shift_object(torch.from_numpy(volume.array), -1.5, 2.0, -0.5), 225.0, 340.0), min=0
    ).permute(2, 1, 0)
    assert np.allclose(result.volume.array, expected.numpy(), atol=1e-4)
    assert (result.axial_deg, result.sagittal_deg) == (225.0, 340.0)
    assert result.volume.grid.shape == (32, 64, 64) and result.volume.grid.frame == "scanner"
    assert result.volume.grid.centre_mm == (0.0, 0.0, 0.0)
    assert result.masked is not None and result.masked.array.sum() < result.volume.array.sum()
    assert result.volume.array.min() >= 0


@pytest.mark.filterwarnings("ignore:To copy construct from a tensor:UserWarning")
def test_circular_mask_matches_pytomography() -> None:
    from pytomography.utils.cardiac_spect import masking

    array = np.random.default_rng(2).random((20, 24, 24)).astype(np.float32)
    assert np.allclose(apply_circular_mask(array, 8), masking(torch.from_numpy(array), 8).numpy())
    with pytest.raises(ValueError):
        apply_circular_mask(array, 0)


def test_cardiac_views_follow_the_tutorial_expressions() -> None:
    array = np.random.default_rng(3).random((15, 64, 60)).astype(np.float32)
    volume = VolumeData(array, ObjectGrid((6.0, 5.0, 4.0), (15, 64, 60)), source="reoriented")
    views = cardiac_views(volume)
    t = torch.from_numpy(array)
    assert np.array_equal(views.sa[32], torch.flip(t[:, :, 32], [0]).numpy())
    assert np.array_equal(views.hla[32], torch.flip(t[:, 32, :], [0, 1]).numpy())
    assert np.array_equal(views.vla[7], torch.flip(t[7, :, :], [0]).T.numpy())
    assert (
        views.sa.shape == (60, 15, 64) and views.hla.shape == (64, 15, 60) and views.vla.shape == (15, 60, 64)
    )
    assert views.pixel_size_mm == {"sa": (6.0, 5.0), "hla": (6.0, 4.0), "vla": (4.0, 5.0)}
    assert views.slice_spacing_mm == {"sa": 4.0, "hla": 5.0, "vla": 6.0}


def test_arrow_geometry_replicates_plot_arrow() -> None:
    start, end = arrow_endpoints((64, 64), 0.0)
    assert start == (32.0, 32.0) and end == pytest.approx((32.0, 0.0))  # up
    assert arrow_endpoints((64, 64), 90.0)[1] == pytest.approx((64.0, 32.0))  # right
    _, end = arrow_endpoints((40, 64), 235.0)
    assert end == pytest.approx(
        (32 + 20 * math.sin(math.radians(235)), 20 - 20 * math.cos(math.radians(235)))
    )


def test_axis_line_geometry_matches_get_angle_convention() -> None:
    a, b = axis_line_endpoints((41, 41), 45.0, length=10)
    assert a == pytest.approx((20 - 7.0710678, 20 - 7.0710678)) and b == pytest.approx(
        (20 + 7.0710678, 20 + 7.0710678)
    )


def test_axial_rotated_reference_is_an_xz_slice(phantom_study: Any) -> None:
    _, phantom, _ = phantom_study
    estimate = AngleEstimate("tutorial", 225.0, 330.0, (0.0, 0.0, 0.0))
    reference = axial_rotated_reference(phantom.array, estimate, 225.0)
    assert reference.shape == (phantom.grid.shape[0], phantom.grid.shape[2])
