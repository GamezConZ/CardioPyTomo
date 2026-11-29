"""Mock NM DICOM projection files for tests (no real patient data).

``MEDISO_INTERVIEWXP`` reproduces the Mediso Nucline DHV / InterViewXP profile of CLAUDE.md §8 exactly: 64 x 64 x 32
uint16 frames, 5.31 mm pixels, Tc-99m with one 126-154 keV window, a 180° CW orbit from 225° in 5.625° steps,
NumberOfDetectors = 2 with a DetectorVector of 32 ones, two DetectorInformationSequence items holding the
ZoomFactor (1.7778) but no StartAngle or RadialPosition, RadialPosition = 0 in the rotation, empty
ImagePositionPatient / ImageOrientationPatient, LEHR collimator with empty type and focal distance, feet-first
supine, and a wrong LargestImagePixelValue (60). This layout was checked against a real file's header.

``WELL_FORMED`` is the same acquisition with a valid geometry (IPP/IOP consistent with the first view) and a
230 mm radius, which PyTomography's own reader accepts.

Frames are written from canonical PyTomography projections ``[θ (sorted by β), r, z]`` with the inverse of the
loader's conventions, so reading them back must give the same array.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from cardiopytomo.core.dicom_loader import nm_view_angles

NM_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.20"
MOCK_PATIENT_NAME = "Mockpatient^Fictional"
MOCK_PATIENT_ID = "MOCK-ID-0001"


@dataclass(frozen=True)
class NMProfile:
    """Header and geometry of a mock NM projection file."""

    manufacturer: str = "MEDISO"
    model: str = "NUCLINE"
    start_angle: float = 225.0
    angular_step: float = 5.625
    scan_arc: float = 180.0
    direction: str = "CW"
    n_views: int = 32
    views_in_rotation: int | None = None  # NumberOfFramesInRotation (default: n_views)
    matrix: int = 64
    pixel_mm: float = 5.31
    zoom: float | None = 1.7778
    zoom_in_detector: bool = True  # InterViewXP: ZoomFactor in the detector items, not at the top level
    n_detector_items: int = 2
    detector_start_angle: bool = False  # InterViewXP: StartAngle only in the rotation item
    radial_mm: float = 0.0
    geometry: str = "empty"  # "empty" (IPP/IOP present but empty) or "valid"
    n_detectors_header: int = 2
    position: str | None = "FFS"  # "FFS", "HFS" or None (no position codes)
    patient_position_tag: str | None = None  # PatientPosition (0018,5100)
    window_kev: tuple[float, float] = (126.0, 154.0)
    largest_pixel_header: int = 60
    nuclide: str = "^99m^Technetium"
    collimator: str = "LEHR"
    flip_r: bool = False
    flip_z: bool = True
    modality: str = "NM"
    image_type: tuple[str, ...] = ("ORIGINAL", "PRIMARY", "TOMO", "EMISSION")


MEDISO_INTERVIEWXP = NMProfile()
WELL_FORMED = dataclasses.replace(MEDISO_INTERVIEWXP, geometry="valid", radial_mm=230.0)


def _code(value: str, meaning: str, scheme: str = "SRT") -> Dataset:
    item = Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = value, scheme, meaning
    return item


def acquisition_order(profile: NMProfile) -> np.ndarray:
    """For every view sorted by β, its index in acquisition order."""
    beta = nm_view_angles(profile.start_angle, profile.angular_step, profile.n_views, profile.direction)
    return np.argsort(beta, kind="stable")


def canonical_to_frames(canonical: np.ndarray, profile: NMProfile) -> np.ndarray:
    """Canonical ``[θ sorted, r, z]`` projections -> uint16 frames ``[acquisition order, rows (z), columns (r)]``."""
    frames = np.zeros((profile.n_views, canonical.shape[2], canonical.shape[1]), dtype=np.uint16)
    for sorted_index, acquired in enumerate(acquisition_order(profile)):
        image = canonical[sorted_index].T  # rows z (foot to head), columns r
        if profile.flip_z:
            image = image[::-1, :]
        if profile.flip_r:
            image = image[:, ::-1]
        frames[acquired] = np.clip(np.round(image), 0, 65535).astype(np.uint16)
    return frames


def write_nm_file(path: str | Path, canonical: np.ndarray, profile: NMProfile = MEDISO_INTERVIEWXP) -> Path:
    """Writes a mock NM TOMO projection file.

    Args:
        path: Output file.
        canonical: Projections ``[θ, r, z]`` (views sorted by β), counts.
        profile: Header and geometry.

    Returns:
        Path: The file.
    """
    path = Path(path)
    n_views, n_r, n_z = canonical.shape
    if n_views != profile.n_views:
        raise ValueError("canonical projections and profile disagree on the number of views")
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = NM_IMAGE_STORAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = NM_IMAGE_STORAGE, meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.PatientName, ds.PatientID = MOCK_PATIENT_NAME, MOCK_PATIENT_ID
    ds.Modality, ds.Manufacturer, ds.ManufacturerModelName = (
        profile.modality,
        profile.manufacturer,
        profile.model,
    )
    ds.ImageType = list(profile.image_type)
    ds.SeriesDescription = "Mock cardiac SPECT"
    ds.Rows, ds.Columns, ds.NumberOfFrames = n_z, n_r, n_views
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelSpacing = [profile.pixel_mm, profile.pixel_mm]
    if profile.zoom is not None and not profile.zoom_in_detector:
        ds.ZoomFactor = [profile.zoom, profile.zoom]
    ds.LargestImagePixelValue = profile.largest_pixel_header
    ds.NumberOfDetectors = profile.n_detectors_header
    ds.DetectorVector = [1] * n_views
    ds.NumberOfEnergyWindows = 1
    ds.EnergyWindowVector = [1] * n_views
    ds.NumberOfRotations = 1
    ds.RotationVector = [1] * n_views
    ds.AngularViewVector = list(range(1, n_views + 1))

    window_range = Dataset()
    window_range.EnergyWindowLowerLimit, window_range.EnergyWindowUpperLimit = profile.window_kev
    window = Dataset()
    window.EnergyWindowRangeSequence = Sequence([window_range])
    window.EnergyWindowName = "Tc99m"
    ds.EnergyWindowInformationSequence = Sequence([window])
    pharmaceutical = Dataset()
    pharmaceutical.RadionuclideCodeSequence = Sequence([_code("C-163A8", profile.nuclide)])
    ds.RadiopharmaceuticalInformationSequence = Sequence([pharmaceutical])

    detectors = []
    for _ in range(profile.n_detector_items):
        detector = Dataset()
        detector.CollimatorGridName = profile.collimator
        detector.CollimatorType = ""
        detector.FocalDistance = None
        if profile.zoom is not None and profile.zoom_in_detector:
            detector.ZoomFactor = [profile.zoom, profile.zoom]
        if profile.detector_start_angle:
            detector.StartAngle = profile.start_angle
        if profile.geometry == "empty":
            detector.ImagePositionPatient = None
            detector.ImageOrientationPatient = None
        else:
            beta0 = np.radians(nm_view_angles(profile.start_angle, 0, 1, profile.direction)[0])
            row_dir = np.array([np.cos(beta0), -np.sin(beta0), 0.0]) * (-1 if profile.flip_r else 1)
            col_dir = np.array([0.0, 0.0, -1.0 if profile.flip_z else 1.0])
            detector.ImageOrientationPatient = [round(float(v), 8) for v in (*row_dir, *col_dir)]
            z_first = (n_z - 1) / 2 * profile.pixel_mm * (1 if profile.flip_z else -1)
            detector.ImagePositionPatient = [-(n_r - 1) / 2 * profile.pixel_mm, 0.0, z_first]
        detectors.append(detector)
    ds.DetectorInformationSequence = Sequence(detectors)

    rotation = Dataset()
    rotation.StartAngle = profile.start_angle
    rotation.AngularStep = profile.angular_step
    rotation.ScanArc = profile.scan_arc
    rotation.RotationDirection = profile.direction
    rotation.NumberOfFramesInRotation = profile.views_in_rotation or n_views
    rotation.RadialPosition = profile.radial_mm
    rotation.TableHeight = 0
    rotation.ActualFrameDuration = 2356
    ds.RotationInformationSequence = Sequence([rotation])
    ds.TypeOfDetectorMotion = "STEP AND SHOOT"

    if profile.position is not None:
        first = (
            _code("F-10480", "feet-first") if profile.position[:2] == "FF" else _code("F-10470", "head-first")
        )
        lying = _code("F-10340", "supine") if profile.position[2:] == "S" else _code("F-10310", "prone")
        orientation = _code("F-10450", "recumbent")
        orientation.PatientOrientationModifierCodeSequence = Sequence([lying])
        ds.PatientOrientationCodeSequence = Sequence([orientation])
        ds.PatientGantryRelationshipCodeSequence = Sequence([first])
    if profile.patient_position_tag is not None:
        ds.PatientPosition = profile.patient_position_tag

    ds.PixelData = canonical_to_frames(canonical, profile).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def ramp_projections(profile: NMProfile = MEDISO_INTERVIEWXP, peak: int = 653) -> np.ndarray:
    """Distinctive integer projections ``[θ, r, z]`` (every view, row and column different) with a known maximum."""
    theta, r, z = np.meshgrid(
        np.arange(profile.n_views), np.arange(profile.matrix), np.arange(profile.matrix), indexing="ij"
    )
    values = (theta * 7 + r * 3 + z * 5) % 251 + 1
    values = values.astype(np.float32)
    values[3, 10, 50] = peak
    return values
