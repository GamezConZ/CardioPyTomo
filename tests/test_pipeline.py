"""Pipeline session: cascading invalidation, manifest, exports (smoothing never quantitative) and recipe replay."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import nibabel
import numpy as np
import pydicom
import pytest
import tifffile

from cardiopytomo.core.exporter import read_manifest
from cardiopytomo.core.models import (
    CropBox,
    MaskParams,
    ProjectionOrientation,
    ReconstructionParams,
)
from cardiopytomo.core.pipeline import (
    ExportSelection,
    PipelineSession,
    load_with_recipe,
    run_recipe,
)
from cardiopytomo.core.reconstructor import reconstruct_osem
from dicom_mocks import MEDISO_INTERVIEWXP, ramp_projections, write_nm_file

FAST = ReconstructionParams(collimator_code="ME-LEHR", n_iters=2, n_subsets=8)


@pytest.fixture(scope="module")
def done_session(phantom_session: Any) -> PipelineSession:
    """Every stage done on the phantom (conftest's ``phantom_session``)."""
    return phantom_session


def test_stages_and_cascading_invalidation(phantom_study: Any) -> None:
    study, _, _ = phantom_study
    session = PipelineSession()
    assert not session.has("source") and session.transaxial is None
    session.set_study(study)
    assert session.has("source") and session.transaxial is None  # needs a reconstruction
    session.set_reconstruction(reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1)))
    box = session.suggest_crop().box
    assert session.set_crop(box) == [] and session.cropped.array.shape == box.shape
    session.set_mask(MaskParams(0.5, 1.01, largest_component=True))
    session.reorient()
    assert all(session.has(s) for s in ("source", "reconstruction", "crop", "mask", "reorientation"))
    assert session.views is not None and session.estimate.method == "principal_axis"

    smaller = CropBox(box.x, box.y, (box.z[0] + 1, box.z[1]))
    assert session.set_crop(smaller) == ["mask", "reorientation"]
    assert session.mask is None and session.views is None and session.mask_params.largest_component
    assert session.set_crop(smaller) == []  # unchanged: nothing discarded
    session.set_mask(session.mask_params)
    cleared = session.set_reconstruction(reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1)))
    assert cleared == ["mask"] and session.crop == smaller  # the crop still fits the new volume
    assert session.set_study(study) == ["reconstruction", "crop"]


def test_validation(phantom_study: Any) -> None:
    _, phantom, _ = phantom_study
    session = PipelineSession()
    with pytest.raises(ValueError, match="No volume"):
        session.set_crop(CropBox((0, 5), (0, 5), (0, 5)))
    session.set_source_volume(phantom)
    assert session.transaxial is phantom and session.study is None
    with pytest.raises(ValueError, match="Invalid crop"):
        session.set_crop(CropBox((0, 99), (0, 5), (0, 5)))
    session.set_crop(CropBox((10, 50), (10, 50), (10, 50)))
    with pytest.raises(ValueError, match="does not match"):
        session.set_mask(MaskParams(), np.zeros((3, 3, 3), np.float32))
    with pytest.raises(ValueError, match="mask first"):
        session.estimate_angles()


def test_manifest_of_the_session(done_session: PipelineSession) -> None:
    manifest = done_session.build_manifest()
    assert manifest.reconstruction["params"]["n_iters"] == 2
    assert (
        manifest.crop["params"]["x"] == list(done_session.crop.x)
        or tuple(manifest.crop["params"]["x"]) == done_session.crop.x
    )
    assert manifest.mask["voxels"] == int(done_session.mask.sum())
    assert manifest.reorientation["applied"]["axial_source"] == "manual"


def test_smoothing_never_changes_quantitative_exports(done_session: PipelineSession, tmp_path: Path) -> None:
    """Visual smoothing reaches the mosaic only: DICOM, NIfTI and TIFF values are identical with and without it."""
    outputs = {}
    for smooth in (False, True):
        selection = ExportSelection(
            dicom_transaxial=True,
            nifti_transaxial=True,
            mosaic_png=True,
            mosaic_svg=False,
            smooth_mosaic=smooth,
        )
        folder = tmp_path / f"smooth_{smooth}"
        outputs[smooth] = (folder, done_session.export(folder, selection))
    (plain, records_plain), (smooth, records_smooth) = outputs[False], outputs[True]
    assert [r.kind for r in records_plain] == [r.kind for r in records_smooth]
    for name in ("transaxial.nii.gz", "EJEC_SA.nii.gz"):
        a, b = (np.asarray(nibabel.load(str(f / name)).dataobj) for f in (plain, smooth))
        assert a.dtype == np.float32 and np.array_equal(a, b)
    for name in ("EJEC_SA.tif", "ELV_VLA.tif", "ELH_HLA.tif"):
        a, b = (tifffile.imread(f / name) for f in (plain, smooth))
        assert a.dtype == np.float32 and np.array_equal(a, b)
    np.testing.assert_array_equal(tifffile.imread(plain / "EJEC_SA.tif"), done_session.views.sa)  # raw values
    for folder_name in ("DICOM_transaxial", "DICOM_EJEC_SA"):
        a, b = (pydicom.dcmread(next((f / folder_name).glob("*.dcm"))).pixel_array for f in (plain, smooth))
        assert np.array_equal(a, b)
    png_plain = (plain / "mosaico_EJEC_ELV_ELH.png").read_bytes()
    assert png_plain != (smooth / "mosaico_EJEC_ELV_ELH.png").read_bytes()  # only the picture changes
    assert records_plain[-1].kind == "manifest"


def test_recipe_replay_reproduces_the_session(
    done_session: PipelineSession, tmp_path: Path, phantom_study: Any
) -> None:
    folder = tmp_path / "out"
    done_session.export(
        folder,
        ExportSelection(dicom_reoriented=False, nifti_reoriented=False, tiff_axes=False, mosaic_png=False),
    )
    recipe = read_manifest(folder / "pipeline_manifest.json").recipe()
    study, _, _ = phantom_study
    fresh = PipelineSession()
    fresh.set_study(study)
    fragments: list[float] = []
    run_recipe(fresh, recipe, device="cpu", progress=lambda f, _m: fragments.append(f))
    assert fragments[-1] == 1.0 and fragments == sorted(fragments)
    assert fresh.crop == done_session.crop and fresh.mask_params == done_session.mask_params
    assert fresh.reorientation.axial_deg == pytest.approx(done_session.reorientation.axial_deg, abs=1e-9)
    assert fresh.reorientation.sagittal_deg == pytest.approx(
        done_session.reorientation.sagittal_deg, abs=1e-9
    )
    np.testing.assert_allclose(fresh.views.sa, done_session.views.sa, rtol=1e-5, atol=1e-6)


def test_recipe_needs_a_source() -> None:
    from cardiopytomo.core.models import Recipe

    with pytest.raises(ValueError, match="Load a study"):
        run_recipe(PipelineSession(), Recipe())


def test_load_with_recipe_uses_orientation_and_ror(tmp_path: Path) -> None:
    from cardiopytomo.core.models import Recipe

    profile = dataclasses.replace(MEDISO_INTERVIEWXP, flip_r=True, flip_z=False)
    canonical = ramp_projections(profile)
    path = write_nm_file(tmp_path / "m.dcm", canonical, profile)
    recipe = Recipe(projection_orientation=ProjectionOrientation(flip_r=True, flip_z=False), ror_mm=210.0)
    study = load_with_recipe(path, recipe)
    assert np.array_equal(study.window(0), canonical) and np.all(study.geometry.radii_mm == 210.0)
