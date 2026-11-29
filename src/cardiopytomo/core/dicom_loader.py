"""Loading of SPECT NM projections and reconstructed volumes, with technical metadata.

Projections (:func:`load_projections`) are read by one of two readers, chosen by checking the header first
(:func:`inspect_nm_header`), because PyTomography's ``read_dicom`` fails with ``TypeError`` (not ``ValueError``)
on empty ImagePositionPatient / ImageOrientationPatient, and silently accepts RadialPosition = 0 (CLAUDE.md §8):

* ``pytomography``: ``pytomography.io.SPECT.read_dicom`` when every detector has a valid, consistent geometry;
* ``fallback``: an explicit pydicom reader that builds the same ``[W, θ, r, z]`` projections and angles with
  PyTomography's conventions (β = (StartAngle + s · step · k + 180) mod 360, s = +1 for CC/CCW and −1 for CW,
  views sorted by β), on a grid centred at the origin in the ``"scanner"`` frame, with a configurable
  row/column orientation (:class:`~cardiopytomo.core.models.ProjectionOrientation`).

Radii that are missing or <= 0 are replaced by a radius of rotation (ROR) in either reader. Every value completed
or assumed is logged and recorded in the :class:`~cardiopytomo.core.models.LoadReport`. Intensity statistics
always come from the real pixel array, never from LargestImagePixelValue.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import logging
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pydicom
from pydicom.dataset import Dataset

from cardiopytomo import config
from cardiopytomo.core.models import (
    LOADER_FALLBACK,
    LOADER_PYTOMOGRAPHY,
    AcquisitionInfo,
    EnergyWindowInfo,
    FloatArray,
    IntensityStats,
    LoadReport,
    ObjectGrid,
    PatientPosition,
    ProjectionGeometry,
    ProjectionOrientation,
    ProjectionStudy,
    VolumeData,
)
from cardiopytomo.core.privacy import register_sensitive_path
from cardiopytomo.core.progress import ProgressCallback, check_cancelled, report

logger = logging.getLogger(__name__)

_DIRECTION_TOLERANCE = 0.99  # |cos| between direction vectors accepted as parallel (same as PyTomography)

# Patient position codes (DICOM CID 19 / CID 21): legacy SNOMED-RT (SRT) and SNOMED CT values.
_HEAD_FIRST = {"F-10470", "102540008"}
_FEET_FIRST = {"F-10480", "102541007"}
_SUPINE = {"F-10340", "40199007"}
_PRONE = {"F-10310", "1240000"}


# ============================================================================ header inspection
@dataclass(frozen=True, slots=True)
class HeaderCheck:
    """Result of :func:`inspect_nm_header`.

    Attributes:
        geometry_valid: Every detector has numeric ImagePositionPatient and ImageOrientationPatient, rows along z
            and columns along the detector at its first view: PyTomography's reader can place the data.
        radii_valid: Every view has a finite RadialPosition > 0.
        problems: Human-readable reasons when something is not valid.
    """

    geometry_valid: bool
    radii_valid: bool
    problems: tuple[str, ...]


def nm_view_angles(
    start_deg: float, step_deg: float, n_views: int, direction: str
) -> npt.NDArray[np.float64]:
    """PyTomography's β of consecutive views of one detector, in acquisition order.

    Args:
        start_deg: DICOM StartAngle of the detector.
        step_deg: DICOM AngularStep.
        n_views: Number of views of the detector.
        direction: DICOM RotationDirection (``"CW"``, ``"CC"``; ``"CCW"`` accepted).

    Returns:
        npt.NDArray[np.float64]: β = (start + s · step · k + 180) mod 360 for k = 0..n_views−1.
    """
    sign = _direction_sign(direction)
    return (float(start_deg) + sign * float(step_deg) * np.arange(n_views) + 180.0) % 360.0


def _direction_sign(direction: str) -> float:
    value = str(direction).strip().upper()
    if value in ("CC", "CCW"):
        return 1.0
    if value == "CW":
        return -1.0
    raise ValueError(f"Unknown RotationDirection {direction!r} (expected CW or CC)")


def _floats(value: Any, n: int) -> npt.NDArray[np.float64] | None:
    """``n`` finite floats from a DICOM value, or None when it is missing, empty or malformed."""
    if value is None or isinstance(value, str | bytes):
        return None
    try:
        array = np.asarray([float(v) for v in value], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.size == n and np.all(np.isfinite(array)) else None


def _require_projections(ds: Dataset, source: str) -> None:
    image_type = " ".join(str(t).upper() for t in (ds.get("ImageType") or []))
    if str(ds.get("Modality", "")).upper() != "NM" or "RECON" in image_type:
        raise ValueError(
            f"{source} is not a file of SPECT projections (Modality NM, not RECON): use load_volume"
        )
    if not ds.get("RotationInformationSequence") or not ds.get("DetectorInformationSequence"):
        raise ValueError(f"{source} has no Rotation/Detector Information Sequence: not SPECT projections")


def _vector(ds: Dataset, key: str, n: int) -> npt.NDArray[np.int64] | None:
    if key not in ds or ds[key].value in (None, ""):
        return None
    return np.asarray(ds[key].value, dtype=np.int64).ravel()


def _detector_item(ds: Dataset, detector: int) -> Dataset:
    info = ds.DetectorInformationSequence
    return info[detector - 1] if len(info) >= detector else info[0]


def _start_angle(ds: Dataset, detector: int, n_detectors: int) -> float:
    item = _detector_item(ds, detector)
    if item.get("StartAngle") not in (None, ""):
        return float(item.StartAngle)
    rotation = ds.RotationInformationSequence[0]
    if n_detectors == 1 and rotation.get("StartAngle") not in (None, ""):
        return float(rotation.StartAngle)
    raise ValueError(f"No StartAngle for detector {detector}: the views cannot be placed")


def _raw_radii(ds: Dataset, detector: int, n_views: int) -> npt.NDArray[np.float64]:
    """RadialPosition of every view of a detector as written (NaN when missing), PyTomography's tag priority."""
    rotations = ds.RotationInformationSequence
    item = _detector_item(ds, detector)
    rotation = rotations[min(detector, len(rotations)) - 1]
    vendor = str(ds.get("Manufacturer", "") or "").strip().upper()
    if vendor.startswith("MEDISO") or "RadialPosition" not in item:
        value = rotation.get("RadialPosition")
    else:
        value = item.get("RadialPosition")
    if value is None or value == "":
        return np.full(n_views, np.nan)
    if not isinstance(value, collections.abc.Sequence) or isinstance(value, str):
        value = [value] * n_views
    radii = np.asarray([float(v) if v not in (None, "") else np.nan for v in value], dtype=np.float64)
    if radii.size != n_views:
        raise ValueError(f"Detector {detector} has {radii.size} radial positions for {n_views} views")
    return radii


def inspect_nm_header(ds: Dataset, source: str = "") -> HeaderCheck:
    """Checks whether PyTomography's reader can place a NM projection file, without reading it.

    Args:
        ds: The file's header.
        source: The file name, for messages.

    Returns:
        HeaderCheck: Validity of the geometry and the radii, with the reasons.

    Raises:
        ValueError: If the file is not SPECT projections.
    """
    _require_projections(ds, source)
    n_frames = int(ds.get("NumberOfFrames", 1) or 1)
    detector_vector = _vector(ds, "DetectorVector", n_frames)
    detectors = np.unique(detector_vector) if detector_vector is not None else np.array([1])
    rotation = ds.RotationInformationSequence[0]
    n_views = int(rotation.NumberOfFramesInRotation)
    problems: list[str] = []
    geometry_valid = True
    radii_valid = True
    for detector in (int(d) for d in detectors):
        item = _detector_item(ds, detector)
        if _floats(item.get("ImagePositionPatient"), 3) is None:
            problems.append(f"detector {detector}: ImagePositionPatient missing or empty")
            geometry_valid = False
        iop = _floats(item.get("ImageOrientationPatient"), 6)
        if iop is None:
            problems.append(f"detector {detector}: ImageOrientationPatient missing or empty")
            geometry_valid = False
        else:
            row_norm, col_norm = np.linalg.norm(iop[:3]), np.linalg.norm(iop[3:])
            if row_norm == 0 or col_norm == 0:
                problems.append(f"detector {detector}: degenerate ImageOrientationPatient")
                geometry_valid = False
            else:
                row_dir, col_dir = iop[:3] / row_norm, iop[3:] / col_norm
                beta0 = np.radians(
                    nm_view_angles(
                        _start_angle(ds, detector, len(detectors)), 0, 1, rotation.RotationDirection
                    )[0]
                )
                along = abs(float(row_dir @ np.array([np.cos(beta0), -np.sin(beta0), 0.0])))
                if abs(col_dir[2]) < _DIRECTION_TOLERANCE:
                    problems.append(f"detector {detector}: projection rows do not run along z")
                    geometry_valid = False
                elif along < _DIRECTION_TOLERANCE:
                    problems.append(
                        f"detector {detector}: columns do not run along the detector at its first view"
                    )
                    geometry_valid = False
        radii = _raw_radii(ds, detector, n_views)
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            problems.append(f"detector {detector}: RadialPosition missing or <= 0")
            radii_valid = False
    return HeaderCheck(geometry_valid=geometry_valid, radii_valid=radii_valid, problems=tuple(problems))


# ============================================================================ acquisition metadata
def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes (hex)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def anonymized_id(ds: Dataset) -> str:
    """A short, non-identifying ID of a series, from its UIDs (no patient attribute is used)."""
    key = "|".join(
        str(ds.get(tag, "")) for tag in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")
    )
    return hashlib.sha256(f"cardiopytomo:{key}".encode()).hexdigest()[:12]


def _code_items(ds: Dataset, keyword: str) -> list[Dataset]:
    return list(ds.get(keyword) or [])


def _classify(
    items: list[Dataset], groups: dict[str, set[str]], words: dict[str, tuple[str, ...]]
) -> str | None:
    for item in items:
        value = str(item.get("CodeValue", "") or "").strip()
        meaning = str(item.get("CodeMeaning", "") or "").strip().lower()
        for label, codes in groups.items():
            if value in codes or any(word in meaning for word in words[label]):
                return label
    return None


def parse_patient_position(ds: Dataset) -> PatientPosition:
    """The patient's position from the NM code sequences, with PatientPosition (0018,5100) as an alternative.

    PatientGantryRelationshipCodeSequence (0054,0414) gives head/feet first; PatientOrientationCodeSequence
    (0054,0410) and its modifier (0054,0412) give recumbent/supine/prone. Codes are matched by CodeValue (SNOMED-RT
    and SNOMED CT) and by CodeMeaning text.

    Args:
        ds: The file's header.

    Returns:
        PatientPosition: The position; ``code`` is None when the file does not say.
    """
    gantry_items = _code_items(ds, "PatientGantryRelationshipCodeSequence")
    orientation_items = _code_items(ds, "PatientOrientationCodeSequence")
    modifier_items = [
        m for item in orientation_items for m in (item.get("PatientOrientationModifierCodeSequence") or [])
    ]
    first = _classify(
        gantry_items, {"HF": _HEAD_FIRST, "FF": _FEET_FIRST}, {"HF": ("head",), "FF": ("feet", "foot")}
    )
    lying = _classify(modifier_items, {"S": _SUPINE, "P": _PRONE}, {"S": ("supine",), "P": ("prone",)})
    gantry_text = ", ".join(str(i.get("CodeMeaning", "")) for i in gantry_items) or None
    orientation_text = ", ".join(str(i.get("CodeMeaning", "")) for i in orientation_items) or None
    modifier_text = ", ".join(str(i.get("CodeMeaning", "")) for i in modifier_items) or None
    from_codes = f"{first}{lying}" if first and lying else None
    tag_position = str(ds.get("PatientPosition", "") or "").strip().upper() or None
    if from_codes and tag_position and from_codes != tag_position:
        logger.warning(
            "PatientPosition %s disagrees with the NM code sequences (%s); using the code sequences",
            tag_position,
            from_codes,
        )
    code, source = (
        (from_codes, "(0054,0414) + (0054,0410/0412)") if from_codes else (tag_position, "(0018,5100)")
    )
    return PatientPosition(
        code=code,
        gantry_relationship=gantry_text,
        orientation=orientation_text,
        orientation_modifier=modifier_text,
        source=source if code else "",
    )


def _nuclide(ds: Dataset) -> str | None:
    for item in ds.get("RadiopharmaceuticalInformationSequence") or []:
        for code in item.get("RadionuclideCodeSequence") or []:
            if code.get("CodeMeaning"):
                return str(code.CodeMeaning)
    return None


def _energy_windows(ds: Dataset, nuclide: str | None) -> tuple[EnergyWindowInfo, ...]:
    from pytomography.io.SPECT.dicom import photon_energy

    windows = []
    for i, window in enumerate(ds.get("EnergyWindowInformationSequence") or []):
        ranges = tuple(
            (float(r.EnergyWindowLowerLimit), float(r.EnergyWindowUpperLimit))
            for r in window.get("EnergyWindowRangeSequence") or []
        )
        name = str(window.get("EnergyWindowName", "") or f"window {i}")
        energy = float(photon_energy(ranges, nuclide or name)) if ranges else config.DEFAULT_PHOTON_ENERGY_KEV
        windows.append(EnergyWindowInfo(name=name, ranges_kev=ranges, photon_energy_kev=energy))
    return tuple(windows)


def _zoom_factor(ds: Dataset) -> tuple[float, ...] | None:
    """ZoomFactor (0028,0031): at the top level, or in the detector items (Mediso InterViewXP writes it there)."""
    for item in (ds, *(ds.get("DetectorInformationSequence") or [])):
        value = item.get("ZoomFactor")
        if value in (None, ""):
            continue
        values = (
            value if isinstance(value, collections.abc.Sequence) and not isinstance(value, str) else [value]
        )
        return tuple(float(v) for v in values)
    return None


def _optional_float(value: Any) -> float | None:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def read_acquisition_info(ds: Dataset, path: str | Path) -> AcquisitionInfo:
    """Technical metadata of a NM projection file (no patient identifiers).

    Args:
        ds: The file's header.
        path: The file, for its name and SHA-256.

    Returns:
        AcquisitionInfo: The metadata.
    """
    path = Path(path)
    n_frames = int(ds.get("NumberOfFrames", 1) or 1)
    rotation = ds.RotationInformationSequence[0]
    detector_vector = _vector(ds, "DetectorVector", n_frames)
    detectors = tuple(int(d) for d in np.unique(detector_vector)) if detector_vector is not None else (1,)
    n_views = int(rotation.NumberOfFramesInRotation)
    item = ds.DetectorInformationSequence[0]
    nuclide = _nuclide(ds)
    duration = _optional_float(rotation.get("ActualFrameDuration"))
    acquisition_start = str(ds.get("AcquisitionDateTime", "") or "") or (
        f"{ds.get('AcquisitionDate', '')}{ds.get('AcquisitionTime', '')}".strip() or None
    )
    radii = np.concatenate([_raw_radii(ds, d, n_views) for d in detectors])
    return AcquisitionInfo(
        manufacturer=str(ds.get("Manufacturer", "") or ""),
        model=str(ds.get("ManufacturerModelName", "") or ""),
        modality=str(ds.get("Modality", "") or ""),
        image_type=tuple(str(t) for t in (ds.get("ImageType") or [])),
        nuclide=nuclide,
        energy_windows=_energy_windows(ds, nuclide),
        rows=int(ds.Rows),
        columns=int(ds.Columns),
        n_frames=n_frames,
        pixel_spacing_mm=tuple(float(v) for v in ds.PixelSpacing),  # type: ignore[arg-type]
        zoom_factor=_zoom_factor(ds),
        n_detectors_header=int(ds.NumberOfDetectors)
        if ds.get("NumberOfDetectors") not in (None, "")
        else None,
        detector_ids=detectors,
        views_per_detector=n_views,
        start_angles_deg=tuple(_start_angle(ds, d, len(detectors)) for d in detectors),
        angular_step_deg=float(rotation.AngularStep),
        scan_arc_deg=_optional_float(rotation.get("ScanArc")),
        rotation_direction=str(rotation.RotationDirection),
        detector_motion=str(ds.get("TypeOfDetectorMotion", "") or "") or None,
        radial_positions_mm=tuple(float(r) for r in radii),
        collimator_name=str(item.get("CollimatorGridName", "") or "") or None,
        collimator_type=str(item.get("CollimatorType", "") or "") or None,
        patient_position=parse_patient_position(ds),
        frame_duration_s=None if duration is None else duration / 1000.0,
        acquisition_start=acquisition_start,
        anonymized_id=anonymized_id(ds),
        source_name=path.name,
        source_sha256=file_sha256(path),
    )


def _pixels(ds: Dataset) -> FloatArray:
    """The real pixel values ``[frames, rows, columns]`` (RescaleSlope/Intercept applied)."""
    pixels = ds.pixel_array.astype(np.float32)
    if pixels.ndim == 2:
        pixels = pixels[None]
    slope = float(ds.get("RescaleSlope", 1) or 1)
    intercept = float(ds.get("RescaleIntercept", 0) or 0)
    if slope != 1 or intercept != 0:
        pixels = pixels * slope + intercept
    return pixels


# ============================================================================ readers
def _read_with_pytomography(
    path: Path, load_report: LoadReport
) -> tuple[FloatArray, ObjectGrid, ProjectionGeometry]:
    from pytomography.io.SPECT import read_dicom

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        projections, object_meta, proj_meta = read_dicom(str(path))
    for warning in caught:
        message = f"PyTomography: {warning.category.__name__}: {warning.message}".replace(
            str(path), "<source>"
        )
        load_report.warnings.append(message)
        logger.warning(message)
    array = projections.detach().cpu().numpy().astype(np.float32)
    if array.ndim == 3:
        array = array[None]
    geometry = ProjectionGeometry(
        angles_deg=proj_meta.angles.detach().cpu().numpy().astype(np.float64),
        radii_mm=np.asarray(proj_meta.radii, dtype=np.float64),
        pixel_size_mm=(float(proj_meta.dr[0]), float(proj_meta.dr[1])),
        shape=tuple(int(n) for n in proj_meta.shape),  # type: ignore[arg-type]
    )
    return array, ObjectGrid.from_object_meta(object_meta), geometry


def _read_with_fallback(
    ds: Dataset, orientation: ProjectionOrientation, load_report: LoadReport
) -> tuple[FloatArray, ObjectGrid, ProjectionGeometry]:
    n_frames = int(ds.get("NumberOfFrames", 1) or 1)
    ones = np.ones(n_frames, dtype=np.int64)
    window = _vector(ds, "EnergyWindowVector", n_frames)
    detector = _vector(ds, "DetectorVector", n_frames)
    rotation_vector = _vector(ds, "RotationVector", n_frames)
    slot = _vector(ds, "TimeSlotVector", n_frames)
    view = _vector(ds, "AngularViewVector", n_frames)
    window, detector = (ones if window is None else window), (ones if detector is None else detector)
    rotation_vector, slot = (
        (ones if rotation_vector is None else rotation_vector),
        (ones if slot is None else slot),
    )
    for name, vector in (
        ("EnergyWindowVector", window),
        ("DetectorVector", detector),
        ("TimeSlotVector", slot),
    ):
        if len(vector) != n_frames:
            raise ValueError(f"{name} has {len(vector)} entries for {n_frames} frames")
    if len(np.unique(rotation_vector)) > 1:
        raise NotImplementedError("The file holds more than one rotation (dynamic SPECT is not supported)")
    if len(np.unique(slot)) > 1:
        raise NotImplementedError("Gated SPECT (several time slots) is not supported yet")
    rotation = ds.RotationInformationSequence[0]
    n_views = int(rotation.NumberOfFramesInRotation)
    detectors = [int(d) for d in np.unique(detector)]
    windows = [int(w) for w in np.unique(window)]
    expected = len(windows) * len(detectors) * n_views
    if expected != n_frames:
        raise ValueError(
            f"{n_frames} frames, but {len(windows)} windows x {len(detectors)} detectors x {n_views} views = {expected}"
        )
    if view is None:  # number the views of every (window, detector) group in frame order
        view = np.zeros(n_frames, dtype=np.int64)
        for w in windows:
            for d in detectors:
                members = np.flatnonzero((window == w) & (detector == d))
                view[members] = np.arange(1, len(members) + 1)
        load_report.assumed["AngularViewVector"] = "views numbered in frame order (tag missing)"
    step = float(rotation.AngularStep)
    beta_parts, radius_parts, heads, numbers = [], [], [], []
    for d in detectors:
        beta_parts.append(
            nm_view_angles(_start_angle(ds, d, len(detectors)), step, n_views, rotation.RotationDirection)
        )
        radius_parts.append(_raw_radii(ds, d, n_views))
        heads += [d] * n_views
        numbers += list(range(1, n_views + 1))
    beta, radii = np.concatenate(beta_parts), np.concatenate(radius_parts)
    order = np.argsort(beta, kind="stable")
    frame_of = {
        (int(w), int(d), int(v)): f for f, (w, d, v) in enumerate(zip(window, detector, view, strict=True))
    }
    try:
        frames = np.array([[frame_of[(w, heads[i], numbers[i])] for i in order] for w in windows])
    except KeyError as missing:
        raise ValueError(f"No frame for (window, detector, view) {missing.args[0]}") from None
    views = _pixels(ds)[frames]  # [W, θ, rows (z), columns (r)]
    if orientation.flip_z:
        views = views[..., ::-1, :]
    views = np.swapaxes(views, -1, -2)  # [W, θ, r, z]
    if orientation.flip_r:
        views = views[..., ::-1, :]
    dz, dr = (float(v) for v in ds.PixelSpacing)  # (between rows, between columns)
    n_z, n_r = int(ds.Rows), int(ds.Columns)
    grid = ObjectGrid((dr, dr, dz), (n_r, n_r, n_z), (0.0, 0.0, 0.0), "scanner")
    geometry = ProjectionGeometry(
        angles_deg=beta[order], radii_mm=radii[order], pixel_size_mm=(dr, dz), shape=(len(order), n_r, n_z)
    )
    load_report.assumed["centre_mm"] = "(0, 0, 0): no usable ImagePositionPatient"
    load_report.assumed["frame"] = "scanner: the volume is not placed in the patient"
    load_report.assumed["orientation"] = (
        f"flip_r={orientation.flip_r}, flip_z={orientation.flip_z} (no usable ImageOrientationPatient; "
        "to be validated against the vendor reconstruction)"
    )
    for key, value in load_report.assumed.items():
        logger.info("Fallback reader assumed %s = %s", key, value)
    return np.ascontiguousarray(views, dtype=np.float32), grid, geometry


def _complete_radii(
    geometry: ProjectionGeometry, ror_mm: float | None, load_report: LoadReport
) -> ProjectionGeometry:
    radii = np.asarray(geometry.radii_mm, dtype=np.float64)
    bad = ~np.isfinite(radii) | (radii <= 0)
    if not bad.any():
        return geometry
    if ror_mm is None or ror_mm <= 0:
        raise ValueError("The file has no usable RadialPosition and no radius of rotation (ror_mm) was given")
    message = f"{ror_mm:.1f} mm for {int(bad.sum())} of {radii.size} views (RadialPosition missing or <= 0)"
    load_report.filled["radii_mm"] = message
    logger.warning("Radius of rotation completed: %s", message)
    return dataclasses.replace(geometry, radii_mm=np.where(bad, ror_mm, radii), radii_source="filled")


def load_projections(
    path: str | Path,
    *,
    ror_mm: float | None = config.DEFAULT_ROR_MM,
    orientation: ProjectionOrientation | None = None,
    force_fallback: bool = False,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ProjectionStudy:
    """Reads SPECT projections from a NM DICOM file (one bed, one rotation, not gated).

    Args:
        path: The NM file.
        ror_mm: Radius of rotation for views whose RadialPosition is missing or <= 0.
        orientation: Row/column convention of the fallback reader (default: config). Ignored, with a warning,
            when PyTomography's reader is used (ImageOrientationPatient is then authoritative).
        force_fallback: Use the fallback reader even when the geometry is valid.
        progress: Progress callback.
        cancel_event: Cancellation flag.

    Returns:
        ProjectionStudy: Projections ``[W, θ, r, z]`` and everything known about them.

    Raises:
        ValueError: If the file is not SPECT projections or its frames do not add up.
        NotImplementedError: For dynamic or gated files.
        OperationCancelled: If ``cancel_event`` is set.
    """
    path = Path(path)
    register_sensitive_path(path, "source")
    logger.debug("Reading NM projections from %s", path)
    report(progress, 0.0, "Reading DICOM")
    ds = pydicom.dcmread(path)
    _require_projections(ds, "the file")
    check_cancelled(cancel_event, "DICOM header")
    acquisition = read_acquisition_info(ds, path)
    register_sensitive_path(path, f"source {acquisition.anonymized_id}")
    check = inspect_nm_header(ds, "the file")
    load_report = LoadReport()
    for problem in check.problems:
        logger.info("Header check: %s", problem)
    report(progress, 0.3, "Reading projections")

    result = None
    if force_fallback:
        load_report.reasons.append("fallback reader forced by the caller")
    elif not check.geometry_valid:
        load_report.reasons.extend(p for p in check.problems if "RadialPosition" not in p)
    else:
        try:
            result = _read_with_pytomography(path, load_report)
            load_report.reader = LOADER_PYTOMOGRAPHY
            if orientation is not None:
                load_report.warnings.append("orientation argument ignored: ImageOrientationPatient is used")
        except Exception as error:  # PyTomography raises TypeError/ValueError/IndexError on odd headers
            reason = str(error).replace(str(path), "<source>")
            message = f"PyTomography read_dicom failed ({type(error).__name__}: {reason}); using the fallback reader"
            load_report.reasons.append(message)
            logger.warning(message)
    used_orientation = orientation or ProjectionOrientation()
    if result is None:
        load_report.reader = LOADER_FALLBACK
        result = _read_with_fallback(ds, used_orientation, load_report)
    projections, grid, geometry = result
    check_cancelled(cancel_event, "projection reading")

    geometry = _complete_radii(geometry, ror_mm, load_report)
    stats = IntensityStats.from_array(_pixels(ds), _optional_float(ds.get("LargestImagePixelValue")))
    if stats.header_mismatch:
        message = (
            f"LargestImagePixelValue (0028,0107) = {stats.header_largest_value:g} but the real maximum is "
            f"{stats.maximum:g}; statistics use the pixel array"
        )
        load_report.warnings.append(message)
        logger.warning(message)
    _check_acquisition(acquisition, load_report)

    logger.info(
        "Loaded study %s with the %s reader: projections %s (W, θ, r, z), pixel %.3f x %.3f mm, β %.2f..%.2f "
        "deg, radii %.1f..%.1f mm (%s), grid %s voxel %s mm frame %s, windows %s, position %s",
        acquisition.anonymized_id,
        load_report.reader,
        tuple(projections.shape),
        *geometry.pixel_size_mm,
        float(geometry.angles_deg.min()),
        float(geometry.angles_deg.max()),
        float(geometry.radii_mm.min()),
        float(geometry.radii_mm.max()),
        geometry.radii_source,
        grid.shape,
        tuple(round(v, 4) for v in grid.voxel_size_mm),
        grid.frame,
        [(w.name, w.ranges_kev, w.photon_energy_kev) for w in acquisition.energy_windows],
        acquisition.patient_position.code,
    )
    report(progress, 1.0, "Projections loaded")
    return ProjectionStudy(
        projections=projections,
        geometry=geometry,
        grid=grid,
        acquisition=acquisition,
        stats=stats,
        report=load_report,
        orientation=used_orientation if load_report.reader == LOADER_FALLBACK else None,
    )


def _check_acquisition(acquisition: AcquisitionInfo, load_report: LoadReport) -> None:
    """Consistency warnings that do not stop loading."""
    notes = []
    position = acquisition.patient_position.code
    if position and position != "FFS":
        notes.append(
            f"patient position {position}: PyTomography's angle convention has only been checked on FFS data"
        )
    if position is None:
        notes.append("the file does not state the patient position")
    if acquisition.n_detectors_header and acquisition.n_detectors_header != len(acquisition.detector_ids):
        notes.append(
            f"NumberOfDetectors = {acquisition.n_detectors_header} but DetectorVector holds "
            f"{len(acquisition.detector_ids)} detector id(s): treated as {len(acquisition.detector_ids)} detector(s) "
            f"of {acquisition.views_per_detector} views"
        )
    if acquisition.scan_arc_deg is not None:
        arc = acquisition.angular_step_deg * acquisition.views_per_detector
        if not np.isclose(arc, acquisition.scan_arc_deg, atol=0.5):
            notes.append(
                f"AngularStep x views = {arc:g} deg differs from ScanArc = {acquisition.scan_arc_deg:g} deg"
            )
    for note in notes:
        load_report.warnings.append(note)
        logger.warning(note)


# ============================================================================ reconstructed volumes
def load_volume(path: str | Path, description: str | None = None) -> VolumeData:
    """Reads an already reconstructed volume (DICOM file or series folder, NIfTI, NRRD, Interfile).

    Args:
        path: The file or DICOM series folder.
        description: Description to keep (default: the file name).

    Returns:
        VolumeData: The volume ``[x, y, z]``, reoriented by PyTomography so that its axes run along +x, +y, +z.
    """
    from pytomography.io import load_image

    path = Path(path)
    register_sensitive_path(path, "volume")
    logger.debug("Reading volume from %s", path)
    image = load_image(str(path))
    data = np.asarray(image.data, dtype=np.float32)
    affine = np.asarray(image.affine, dtype=np.float64)
    voxel = tuple(float(v) for v in image.voxel_size)
    centre = affine @ np.array([*((np.asarray(data.shape) - 1) / 2), 1.0])
    off_diagonal = affine[:3, :3] - np.diag(np.diag(affine[:3, :3]))
    if np.abs(off_diagonal).max() > 1e-3 * min(voxel):
        logger.warning("The volume is not axis-aligned; its rotation is not kept (grid is axis-aligned)")
    grid = ObjectGrid(
        voxel, tuple(int(n) for n in data.shape), tuple(float(c) for c in centre[:3]), image.frame
    )  # type: ignore[arg-type]
    logger.info("Loaded volume: shape %s, voxel %s mm, frame %s", data.shape, voxel, image.frame)
    return VolumeData(
        array=data,
        grid=grid,
        units=str(image.units or "counts"),
        description=description or path.name,
        source="file",
    )
