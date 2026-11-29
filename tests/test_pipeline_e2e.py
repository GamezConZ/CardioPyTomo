"""End-to-end pipelines: synthetic phantom, and a mock Mediso InterViewXP DICOM (CLAUDE.md §8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from cardiopytomo.core.collimator import preset_psf_meta
from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.exporter import (
    build_manifest,
    export_cardiac_tiffs,
    export_dicom,
    export_mosaic,
    export_nifti,
    read_manifest,
    write_manifest,
)
from cardiopytomo.core.models import CropBox, MaskParams, ReconstructionParams, ReorientationParams
from cardiopytomo.core.reconstructor import reconstruct_osem
from cardiopytomo.core.reorienter import (
    apex_direction_from_angles,
    cardiac_views,
    compute_mask,
    crop_volume,
    estimate_angles,
    reorient,
)
from cardiopytomo.core.synthetic_phantom import cardiac_orbit, make_cardiac_phantom, simulate_projections
from dicom_mocks import MEDISO_INTERVIEWXP, write_nm_file

pytestmark = pytest.mark.slow

OSEM = ReconstructionParams(collimator_code="ME-LEHR", n_iters=4, n_subsets=8)


def test_synthetic_phantom_pipeline(phantom_study: Any, tmp_path: Path) -> None:
    study, _, truth = phantom_study
    reconstruction = reconstruct_osem(study, OSEM)
    crop = CropBox.full(reconstruction.volume.grid.shape)
    cropped = crop_volume(reconstruction.volume, crop)
    mask_params = MaskParams(0.5, 1.01, largest_component=True)
    mask = compute_mask(cropped.array, mask_params)
    params = ReorientationParams(method="principal_axis", circular_mask_radius=14)
    estimate = estimate_angles(mask, params)
    result = reorient(cropped, estimate, params)

    # the apex recovered from the noisy reconstruction matches the phantom's
    apex = np.asarray(apex_direction_from_angles(result.axial_deg, result.sagittal_deg))
    error = math.degrees(math.acos(np.clip(apex @ np.asarray(truth.apex_direction), -1, 1)))
    assert error < 5.0 and estimate.reliable

    # the central short-axis slice is a ring: hot wall, cold cavity at the centre
    views = cardiac_views(result.volume)
    centre = views.sa.shape[0] // 2
    sa = views.sa[centre]
    rows, cols = np.indices(sa.shape)
    radius = np.hypot(rows - sa.shape[0] / 2, cols - sa.shape[1] / 2)
    assert sa[radius < 2].mean() < 0.5 * sa[(radius > 3) & (radius < 7)].max()

    out = tmp_path / "export"
    records = [
        export_dicom(reconstruction.volume, out / "dicom_osem", series_description="OSEM 4x8"),
        export_dicom(result.volume, out / "dicom_reoriented", series_description="Reoriented"),
        export_nifti(result.volume, out / "reoriented.nii.gz"),
        *export_cardiac_tiffs(views, out),
        export_mosaic(views, out / "mosaic.png", parameters={"OSEM": "4x8"}),
    ]
    manifest = build_manifest(
        study=study,
        reconstruction=reconstruction,
        crop=crop,
        mask_params=mask_params,
        mask_voxels=int(mask.sum()),
        reorientation=result,
        exports=records,
    )
    write_manifest(manifest, out)

    # replaying the recipe gives the same angles
    recipe = read_manifest(out / "pipeline_manifest.json").recipe()
    replay_volume = crop_volume(reconstruct_osem(study, recipe.reconstruction).volume, recipe.crop)
    replay_estimate = estimate_angles(compute_mask(replay_volume.array, recipe.mask), recipe.reorientation)
    assert replay_estimate.axial_deg == pytest.approx(estimate.axial_deg, abs=1e-6)
    assert replay_estimate.sagittal_deg == pytest.approx(estimate.sagittal_deg, abs=1e-6)


def test_mediso_interviewxp_mock_loads_reconstructs_and_exports(tmp_path: Path) -> None:
    """64x64x32, RadialPosition = 0, empty IPP/IOP, 180° from 225° CW, feet-first, one 126-154 keV window."""
    phantom, _ = make_cardiac_phantom()
    orbit = cardiac_orbit()  # 225° CW, 32 x 5.625°, 230 mm, 5.31 mm, 64 matrix
    canonical = simulate_projections(
        phantom, orbit, preset_psf_meta("ME-LEHR", 140.5), total_counts=2e6, seed=7
    )
    source = write_nm_file(tmp_path / "interviewxp.dcm", canonical, MEDISO_INTERVIEWXP)

    header = pydicom.dcmread(source, stop_before_pixels=True)
    assert header.RotationInformationSequence[0].RadialPosition == 0
    assert header.DetectorInformationSequence[0].ImagePositionPatient in (None, "")

    study = load_projections(source)
    assert study.report.reader == "fallback"
    assert np.array_equal(study.window(0), canonical)  # integer Poisson counts survive uint16 exactly
    assert np.allclose(study.geometry.angles_deg, orbit.angles_deg)
    assert study.geometry.radii_source == "filled" and np.all(study.geometry.radii_mm == 230.0)

    reconstruction = reconstruct_osem(study, OSEM)
    volume = reconstruction.volume
    assert volume.array.shape == (64, 64, 64) and np.all(np.isfinite(volume.array))
    assert volume.array.max() > 0 and reconstruction.radii_used_mm == (230.0, 230.0)

    dicom = export_dicom(
        volume, tmp_path / "out" / "dicom", reference=source, series_description="OSEM Mediso"
    )
    nifti = export_nifti(volume, tmp_path / "out" / "osem.nii.gz")
    for record in (dicom, nifti):
        assert all(status.startswith("ok") for _, status in record.checks)
        image = sitk.ReadImage(record.path)
        assert image.GetSize() == (64, 64, 64) and np.allclose(image.GetSpacing(), 5.31)
    exported = pydicom.dcmread(dicom.path)
    assert exported.StudyInstanceUID == header.StudyInstanceUID

    manifest_record = write_manifest(
        build_manifest(study=study, reconstruction=reconstruction, exports=[dicom, nifti]), tmp_path / "out"
    )
    data = json.loads(Path(manifest_record.path).read_text(encoding="utf-8"))
    load = data["load"]
    assert load["reader"] == "fallback" and load["ror_mm"] == 230.0
    assert load["orientation"] == {"flip_r": False, "flip_z": True}
    assert load["patient_position"]["code"] == "FFS"
    assert {"centre_mm", "frame", "orientation"} <= set(load["assumed"])
    assert load["stats"]["header_largest_value"] == 60 and load["stats"]["header_mismatch"]
    assert data["source"]["energy_windows"][0]["ranges_kev"] == [[126.0, 154.0]]
