"""Tolerant NM loader: PyTomography reader, pydicom fallback, angles, ROR, position, statistics."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pydicom
import pytest

from cardiopytomo import config
from cardiopytomo.core.dicom_loader import (
    inspect_nm_header,
    load_projections,
    load_volume,
    nm_view_angles,
    parse_patient_position,
)
from cardiopytomo.core.exporter import export_nifti
from cardiopytomo.core.models import (
    LOADER_FALLBACK,
    LOADER_PYTOMOGRAPHY,
    ObjectGrid,
    ProjectionOrientation,
    VolumeData,
)
from dicom_mocks import MEDISO_INTERVIEWXP, WELL_FORMED, ramp_projections, write_nm_file


@pytest.fixture
def mediso_file(tmp_path: Path) -> Path:
    return write_nm_file(tmp_path / "mediso.dcm", ramp_projections(), MEDISO_INTERVIEWXP)


def test_view_angles_follow_pytomography_convention() -> None:
    beta = nm_view_angles(225, 5.625, 32, "CW")
    assert beta[0] == pytest.approx(45.0)
    assert beta[-1] == pytest.approx(230.625)
    assert np.allclose(np.diff(beta[:8]), -5.625)
    assert np.allclose(nm_view_angles(225, 5.625, 3, "CC"), [45.0, 50.625, 56.25])
    assert np.allclose(nm_view_angles(225, 5.625, 3, "CCW"), [45.0, 50.625, 56.25])
    with pytest.raises(ValueError, match="RotationDirection"):
        nm_view_angles(0, 1, 2, "SIDEWAYS")


def test_mediso_header_is_detected_as_incomplete(mediso_file: Path) -> None:
    check = inspect_nm_header(pydicom.dcmread(mediso_file, stop_before_pixels=True))
    assert not check.geometry_valid
    assert not check.radii_valid
    text = " ".join(check.problems)
    assert "ImagePositionPatient" in text and "ImageOrientationPatient" in text and "RadialPosition" in text


def test_well_formed_header_is_valid(tmp_path: Path) -> None:
    path = write_nm_file(tmp_path / "ok.dcm", ramp_projections(), WELL_FORMED)
    check = inspect_nm_header(pydicom.dcmread(path, stop_before_pixels=True))
    assert check.geometry_valid and check.radii_valid and not check.problems


def test_mediso_profile_loads_with_fallback(mediso_file: Path) -> None:
    canonical = ramp_projections()
    study = load_projections(mediso_file)
    report = study.report
    assert report.reader == LOADER_FALLBACK
    assert any("ImagePositionPatient" in r for r in report.reasons)
    # projections, angles and grid
    assert study.projections.shape == (1, 32, 64, 64)
    assert np.array_equal(study.window(0), canonical)
    expected_beta = np.sort(nm_view_angles(225, 5.625, 32, "CW"))
    assert np.allclose(study.geometry.angles_deg, expected_beta)
    assert study.geometry.pixel_size_mm == (5.31, 5.31)
    assert study.grid == ObjectGrid((5.31, 5.31, 5.31), (64, 64, 64), (0.0, 0.0, 0.0), "scanner")
    # ROR completed and everything assumed is recorded
    assert np.all(study.geometry.radii_mm == config.DEFAULT_ROR_MM)
    assert study.geometry.radii_source == "filled"
    assert "radii_mm" in report.filled and "230.0 mm" in report.filled["radii_mm"]
    assert {"centre_mm", "frame", "orientation"} <= set(report.assumed)
    assert study.orientation == ProjectionOrientation(flip_r=False, flip_z=True)
    # acquisition facts
    acquisition = study.acquisition
    assert acquisition.patient_position.code == "FFS"
    assert "0054,0414" in acquisition.patient_position.source
    assert acquisition.energy_windows[0].ranges_kev == ((126.0, 154.0),)
    assert acquisition.energy_windows[0].photon_energy_kev == pytest.approx(140.5)
    assert acquisition.n_detectors_header == 2 and acquisition.detector_ids == (1,)
    assert acquisition.radial_positions_mm == (0.0,) * 32
    assert acquisition.collimator_name == "LEHR" and acquisition.collimator_type is None
    assert acquisition.zoom_factor == pytest.approx((1.7778, 1.7778))
    assert acquisition.scan_arc_deg == 180.0 and acquisition.rotation_direction == "CW"
    assert len(acquisition.source_sha256) == 64
    # statistics from the real pixels, not from LargestImagePixelValue
    assert study.stats.maximum == 653 and study.stats.header_largest_value == 60
    assert study.stats.header_mismatch
    warnings_text = " ".join(report.warnings)
    assert "LargestImagePixelValue" in warnings_text
    assert "NumberOfDetectors = 2" in warnings_text


def test_no_patient_identifiers_in_acquisition(mediso_file: Path) -> None:
    from dicom_mocks import MOCK_PATIENT_ID, MOCK_PATIENT_NAME

    text = repr(load_projections(mediso_file).acquisition)
    assert MOCK_PATIENT_NAME.split("^")[0] not in text and MOCK_PATIENT_ID not in text


@pytest.mark.parametrize(("flip_r", "flip_z"), [(False, True), (True, True), (False, False), (True, False)])
def test_orientation_is_configurable_and_inverts_the_writer(
    tmp_path: Path, flip_r: bool, flip_z: bool
) -> None:
    canonical = ramp_projections()
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, flip_r=flip_r, flip_z=flip_z)
    path = write_nm_file(tmp_path / "o.dcm", canonical, profile)
    study = load_projections(path, orientation=ProjectionOrientation(flip_r=flip_r, flip_z=flip_z))
    assert np.array_equal(study.window(0), canonical)
    assert f"flip_r={flip_r}, flip_z={flip_z}" in study.report.assumed["orientation"]


def test_fallback_matches_pytomography_reader(tmp_path: Path) -> None:
    """The explicit reader reproduces PyTomography's projections, angles and radii on a well-formed file."""
    path = write_nm_file(tmp_path / "ok.dcm", ramp_projections(), WELL_FORMED)
    native = load_projections(path)
    fallback = load_projections(path, force_fallback=True)
    assert native.report.reader == LOADER_PYTOMOGRAPHY and native.orientation is None
    assert fallback.report.reader == LOADER_FALLBACK
    assert np.array_equal(native.projections, fallback.projections)
    assert np.allclose(native.geometry.angles_deg, fallback.geometry.angles_deg, atol=1e-4)
    assert np.allclose(native.geometry.radii_mm, fallback.geometry.radii_mm)
    assert native.geometry.radii_source == "header"
    assert native.grid.frame == "patient" and fallback.grid.frame == "scanner"
    assert any("UnverifiedVendorRule" in w for w in native.report.warnings)  # Mediso rule unverified upstream


def test_radius_of_rotation_argument(mediso_file: Path) -> None:
    study = load_projections(mediso_file, ror_mm=198.5)
    assert np.all(study.geometry.radii_mm == 198.5)
    with pytest.raises(ValueError, match="radius of rotation"):
        load_projections(mediso_file, ror_mm=None)


def test_counter_clockwise_orbit(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, direction="CC", start_angle=315.0)
    canonical = ramp_projections(profile)
    study = load_projections(write_nm_file(tmp_path / "cc.dcm", canonical, profile))
    assert np.allclose(study.geometry.angles_deg, np.sort(nm_view_angles(315, 5.625, 32, "CC")))
    assert np.array_equal(study.window(0), canonical)


def test_inconsistent_frame_count_is_rejected(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, views_in_rotation=30)
    with pytest.raises(ValueError, match="frames"):
        load_projections(write_nm_file(tmp_path / "bad.dcm", ramp_projections(), profile))


def test_scan_arc_mismatch_warns(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, scan_arc=360.0)
    study = load_projections(write_nm_file(tmp_path / "arc.dcm", ramp_projections(), profile))
    assert any("ScanArc" in w for w in study.report.warnings)


def test_head_first_position_is_recorded_and_warned(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, position="HFS")
    study = load_projections(write_nm_file(tmp_path / "hfs.dcm", ramp_projections(), profile))
    assert study.acquisition.patient_position.code == "HFS"
    assert any("HFS" in w and "FFS" in w for w in study.report.warnings)


def test_patient_position_tag_is_the_alternative(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, position=None, patient_position_tag="FFS")
    ds = pydicom.dcmread(
        write_nm_file(tmp_path / "tag.dcm", ramp_projections(), profile), stop_before_pixels=True
    )
    position = parse_patient_position(ds)
    assert position.code == "FFS" and position.source == "(0018,5100)"


def test_missing_position_is_reported(tmp_path: Path) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, position=None)
    study = load_projections(write_nm_file(tmp_path / "none.dcm", ramp_projections(), profile))
    assert study.acquisition.patient_position.code is None
    assert any("patient position" in w for w in study.report.warnings)


@pytest.mark.parametrize(
    ("modality", "image_type"),
    [("CT", ("ORIGINAL", "PRIMARY", "TOMO")), ("NM", ("DERIVED", "PRIMARY", "RECON TOMO", "EMISSION"))],
)
def test_non_projection_files_are_rejected(
    tmp_path: Path, modality: str, image_type: tuple[str, ...]
) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, modality=modality, image_type=image_type)
    with pytest.raises(ValueError, match="not a file of SPECT projections"):
        load_projections(write_nm_file(tmp_path / "x.dcm", ramp_projections(), profile))


def test_cancellation_before_reading(mediso_file: Path) -> None:
    import threading

    from cardiopytomo.core.progress import OperationCancelled

    event = threading.Event()
    event.set()
    with pytest.raises(OperationCancelled):
        load_projections(mediso_file, cancel_event=event)


def test_progress_reaches_one(mediso_file: Path) -> None:
    fractions: list[float] = []
    load_projections(mediso_file, progress=lambda fraction, _message: fractions.append(fraction))
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)


def test_load_volume_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    grid = ObjectGrid((4.0, 4.0, 5.0), (20, 22, 18), (10.0, -5.0, 30.0), "patient")
    volume = VolumeData(rng.random((20, 22, 18)).astype(np.float32) * 50, grid, "counts", "test volume")
    record = export_nifti(volume, tmp_path / "v.nii.gz")
    loaded = load_volume(record.path)
    assert np.allclose(loaded.array, volume.array, atol=1e-5)
    assert loaded.grid.shape == grid.shape
    assert np.allclose(loaded.grid.voxel_size_mm, grid.voxel_size_mm)
    assert np.allclose(loaded.grid.centre_mm, grid.centre_mm, atol=1e-3)
    assert loaded.source == "file"


@pytest.mark.parametrize(
    ("in_detector", "zoom", "expected"),
    [(True, 1.7778, (1.7778, 1.7778)), (False, 2.0, (2.0, 2.0)), (True, None, None)],
)
def test_zoom_factor_is_read_where_the_vendor_writes_it(
    tmp_path: Path, in_detector: bool, zoom: float | None, expected: tuple[float, float] | None
) -> None:
    profile = dataclasses.replace(MEDISO_INTERVIEWXP, zoom_in_detector=in_detector, zoom=zoom)
    study = load_projections(write_nm_file(tmp_path / "z.dcm", ramp_projections(), profile))
    assert study.acquisition.zoom_factor == (pytest.approx(expected) if expected else None)
    assert study.geometry.pixel_size_mm == (5.31, 5.31)  # PixelSpacing already includes the zoom
