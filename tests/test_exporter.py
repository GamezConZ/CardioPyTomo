"""Exports (verified on re-read) and the audit manifest (reproducible, no patient identifiers)."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel
import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
import tifffile

from cardiopytomo import config
from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.exporter import (
    build_manifest,
    export_cardiac_tiffs,
    export_dicom,
    export_mosaic,
    export_nifti,
    export_tiff_stack,
    read_manifest,
    write_manifest,
)
from cardiopytomo.core.models import (
    CropBox,
    MaskParams,
    ObjectGrid,
    ReconstructionParams,
    ReorientationParams,
    VolumeData,
)
from cardiopytomo.core.reconstructor import reconstruct_osem
from cardiopytomo.core.reorienter import cardiac_views, compute_mask, estimate_angles, reorient
from dicom_mocks import (
    MEDISO_INTERVIEWXP,
    MOCK_PATIENT_ID,
    MOCK_PATIENT_NAME,
    ramp_projections,
    write_nm_file,
)


@pytest.fixture
def volume() -> VolumeData:
    array = np.random.default_rng(4).random((24, 30, 18)).astype(np.float32) * 300
    return VolumeData(
        array, ObjectGrid((5.31, 5.31, 5.31), (24, 30, 18), (0.0, 0.0, 0.0), "scanner"), "counts", "Test"
    )


def _all_ok(record: object) -> bool:
    return all(status.startswith("ok") for _, status in record.checks)  # type: ignore[attr-defined]


def test_dicom_without_patient_geometry_is_valid(volume: VolumeData, tmp_path: Path) -> None:
    record = export_dicom(volume, tmp_path / "dcm", series_description="Reoriented SA", comments="step 4")
    assert _all_ok(record)
    ds = pydicom.dcmread(record.path)
    assert ds.Modality == "NM" and ds.SeriesDescription == "Reoriented SA"
    assert config.DISCLAIMER_ASCII in ds.ImageComments and "step 4" in ds.ImageComments
    detector = ds.DetectorInformationSequence[0]
    assert len(detector.ImagePositionPatient) == 3 and len(detector.ImageOrientationPatient) == 6
    image = sitk.ReadImage(record.path)
    assert image.GetSize() == (24, 30, 18) and np.allclose(image.GetSpacing(), 5.31)


def test_dicom_with_reference_joins_the_study(volume: VolumeData, tmp_path: Path) -> None:
    source = write_nm_file(tmp_path / "src.dcm", ramp_projections(), MEDISO_INTERVIEWXP)
    record = export_dicom(volume, tmp_path / "dcm", reference=source)
    assert pydicom.dcmread(record.path).StudyInstanceUID == pydicom.dcmread(source).StudyInstanceUID


def test_nifti_is_float32_with_geometry_and_disclaimer(volume: VolumeData, tmp_path: Path) -> None:
    record = export_nifti(volume, tmp_path / "vol.nii.gz")
    assert _all_ok(record) and record.path.endswith(".nii.gz")
    header = nibabel.load(record.path).header
    assert int(header["sform_code"]) == 2  # 'scanner' frame -> aligned
    assert config.DISCLAIMER_ASCII in header["descrip"].tobytes().decode("ascii", "ignore")
    image = sitk.ReadImage(record.path)
    assert image.GetPixelID() == sitk.sitkFloat32 and np.allclose(image.GetSpacing(), 5.31)


def test_tiff_keeps_float32_values(tmp_path: Path) -> None:
    stack = (np.random.default_rng(5).normal(size=(5, 12, 10)) * 1e3).astype(np.float32)
    record = export_tiff_stack(
        stack, tmp_path / "s.tif", pixel_size_mm=(5.0, 4.0), slice_spacing_mm=6.0, label="SA"
    )
    assert _all_ok(record)
    with tifffile.TiffFile(record.path) as tif:
        assert np.array_equal(tif.asarray(), stack)  # negative and fractional values intact
        assert tif.imagej_metadata["unit"] == "mm" and tif.imagej_metadata["spacing"] == 6.0
        x_resolution = tif.pages[0].tags["XResolution"].value
        assert x_resolution[1] / x_resolution[0] == pytest.approx(4.0)


def test_cardiac_tiffs_and_mosaics(volume: VolumeData, tmp_path: Path) -> None:
    views = cardiac_views(VolumeData(volume.array, volume.grid, source="reoriented"))
    records = export_cardiac_tiffs(views, tmp_path, prefix="study")
    assert [Path(r.path).name for r in records] == [
        "study_EJEC_SA.tif",
        "study_ELV_VLA.tif",
        "study_ELH_HLA.tif",
    ]
    assert [Path(r.path).name for r in export_cardiac_tiffs(views, tmp_path / "plain")] == [
        "EJEC_SA.tif",
        "ELV_VLA.tif",
        "ELH_HLA.tif",
    ]
    for suffix in (".png", ".svg"):
        mosaic = export_mosaic(
            views,
            tmp_path / f"m{suffix}",
            lut="Spectrum",
            parameters={"OSEM": "4x8"},
            slice_indices={"sa": [1, 2]},
        )
        assert _all_ok(mosaic)
    with pytest.raises(ValueError, match=r"png or \.svg"):
        export_mosaic(views, tmp_path / "m.jpg")


@pytest.mark.slow
def test_manifest_is_reproducible_and_anonymous(tmp_path: Path) -> None:
    source = write_nm_file(tmp_path / "src.dcm", ramp_projections(), MEDISO_INTERVIEWXP)
    study = load_projections(source)
    params = ReconstructionParams(collimator_code="ME-LEHR", n_iters=1, n_subsets=4)
    reconstruction = reconstruct_osem(study, params)
    crop = CropBox.full(reconstruction.volume.grid.shape)
    mask_params = MaskParams(0.5, 1.01, largest_component=True)
    mask = compute_mask(reconstruction.volume.array, mask_params)
    reorient_params = ReorientationParams(method="principal_axis", axial_delta_deg=2.0)
    reorientation = reorient(reconstruction.volume, estimate_angles(mask, reorient_params), reorient_params)
    exported = export_nifti(reorientation.volume, tmp_path / "out" / "sa.nii.gz")
    manifest = build_manifest(
        study=study,
        reconstruction=reconstruction,
        crop=crop,
        mask_params=mask_params,
        mask_voxels=int(mask.sum()),
        reorientation=reorientation,
        exports=[exported],
    )
    record = write_manifest(manifest, tmp_path / "out")
    text = Path(record.path).read_text(encoding="utf-8")
    data = json.loads(text)
    # traceability
    assert data["disclaimer"] == config.DISCLAIMER and data["application"]["name"] == "CardioPyTomo"
    assert data["environment"]["packages"]["pytomography"].startswith("4.0")
    assert data["source"]["source_sha256"] == study.acquisition.source_sha256
    assert data["load"]["reader"] == "fallback" and data["load"]["ror_mm"] == 230.0
    assert data["load"]["orientation"] == {"flip_r": False, "flip_z": True}
    assert data["load"]["patient_position"]["code"] == "FFS"
    assert data["reorientation"]["applied"]["axial_source"] == "manual"
    assert data["reorientation"]["applied"]["sagittal_source"] == "auto"
    assert data["exports"][0]["kind"] == "nifti"
    # no patient identifiers
    assert MOCK_PATIENT_ID not in text and MOCK_PATIENT_NAME.split("^")[0] not in text
    # recipe replay
    recipe = read_manifest(record.path).recipe()
    assert recipe.reconstruction == params and recipe.crop == crop and recipe.mask == mask_params
    assert recipe.reorientation == reorient_params and recipe.ror_mm == 230.0
