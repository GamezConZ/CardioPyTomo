"""State dataclasses: geometry, dict round trips (recipes), validation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cardiopytomo.core.models import (
    AngleSearch,
    CropBox,
    IntensityStats,
    LoadReport,
    ManualCollimator,
    MaskParams,
    ObjectGrid,
    PipelineManifest,
    ProjectionOrientation,
    ReconstructionParams,
    ReorientationParams,
    VolumeData,
    from_dict,
    to_dict,
)


@pytest.mark.parametrize(
    "params",
    [
        ReconstructionParams(),
        ReconstructionParams(
            collimator_mode="manual",
            manual_collimator=ManualCollimator.from_preset(),
            ror_override_mm=230.0,
            postfilter_fwhm_mm=8.0,
            scatter_lower_window=1,
        ),
        ReorientationParams(
            method="principal_axis",
            axial_search=AngleSearch(200.0, 250.0, 51),
            axial_delta_deg=-3.5,
            sagittal_override_deg=340.0,
            circular_mask_radius=10,
        ),
        CropBox((2, 60), (3, 61), (30, 45)),
        MaskParams(0.5, 0.95, largest_component=True),
        ProjectionOrientation(flip_r=True, flip_z=False),
    ],
)
def test_dict_round_trip_through_json(params: object) -> None:
    rebuilt = from_dict(type(params), json.loads(json.dumps(to_dict(params))))
    assert rebuilt == params


def test_grid_affine_matches_pytomography() -> None:
    grid = ObjectGrid((5.31, 5.31, 6.0), (64, 64, 40), (12.0, -7.5, 30.0), "patient")
    assert np.allclose(grid.affine(), np.asarray(grid.to_object_meta(spect=True).affine))
    assert np.allclose(grid.affine(), np.asarray(grid.to_object_meta().affine))


def test_cropped_grid_keeps_voxels_in_place() -> None:
    grid = ObjectGrid((5.0, 5.0, 4.0), (64, 64, 50), (1.0, 2.0, 3.0), "patient")
    box = CropBox((10, 40), (5, 61), (30, 45))
    cropped = grid.cropped(box)
    assert cropped.shape == (30, 56, 15)
    corner = grid.affine() @ np.array([10, 5, 30, 1.0])
    assert np.allclose(cropped.affine() @ np.array([0, 0, 0, 1.0]), corner)
    assert cropped.frame == "patient" and cropped.voxel_size_mm == grid.voxel_size_mm


@pytest.mark.parametrize("box", [CropBox((0, 65), (0, 64), (0, 64)), CropBox((10, 10), (0, 64), (0, 64))])
def test_invalid_crops_are_rejected(box: CropBox) -> None:
    with pytest.raises(ValueError, match="Invalid crop"):
        box.validate((64, 64, 64))


def test_z_range_crop_matches_tutorial_slicing() -> None:
    box = CropBox.z_range((64, 64, 64), 30, 45)
    array = np.arange(64**3, dtype=np.float32).reshape(64, 64, 64)
    assert np.array_equal(array[box.slices()], array[:, :, 30:45])


def test_intensity_stats_mismatch() -> None:
    stats = IntensityStats.from_array(np.array([0, 10, 653]), header_largest_value=60)
    assert stats.maximum == 653 and stats.header_mismatch
    assert not IntensityStats.from_array(np.array([0, 60]), header_largest_value=60).header_mismatch
    assert not IntensityStats.from_array(np.array([0, 60])).header_mismatch


def test_volume_shape_must_match_grid() -> None:
    with pytest.raises(ValueError, match="does not match"):
        VolumeData(np.zeros((4, 4, 4), np.float32), ObjectGrid((1.0, 1.0, 1.0), (4, 4, 5)))


def test_angle_search_validation() -> None:
    assert np.allclose(AngleSearch(240, 270, 4).values(), [240, 250, 260, 270])
    with pytest.raises(ValueError):
        AngleSearch(270, 240, 10).values()


def test_manifest_recipe_and_schema_guard() -> None:
    manifest = PipelineManifest(
        reconstruction={"params": to_dict(ReconstructionParams(n_iters=6))},
        crop={"params": to_dict(CropBox((0, 64), (0, 64), (30, 45)))},
        load={"orientation": to_dict(ProjectionOrientation()), "ror_mm": 230.0},
    )
    recipe = PipelineManifest.from_json(manifest.to_json()).recipe()
    assert recipe.reconstruction == ReconstructionParams(n_iters=6)
    assert recipe.crop == CropBox((0, 64), (0, 64), (30, 45))
    assert recipe.projection_orientation == ProjectionOrientation()
    assert recipe.ror_mm == 230.0 and recipe.mask is None and recipe.reorientation is None
    newer = json.loads(manifest.to_json())
    newer["schema_version"] = 999
    with pytest.raises(ValueError, match="newer"):
        PipelineManifest.from_json(json.dumps(newer))


def test_load_report_is_json_ready() -> None:
    report = LoadReport(
        reader="fallback", reasons=["x"], filled={"radii_mm": "230"}, assumed={"frame": "scanner"}
    )
    assert json.loads(json.dumps(report.to_dict()))["filled"] == {"radii_mm": "230"}
