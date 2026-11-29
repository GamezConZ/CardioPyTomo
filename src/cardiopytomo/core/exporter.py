"""Export of volumes, cardiac views and the audit manifest, each file verified after writing.

* DICOM: ``pytomography.io.save_dicom`` (one multi-frame NM file), which writes ImagePositionPatient,
  ImageOrientationPatient, PixelSpacing and slice spacing from the grid even when the source had no patient
  geometry (``"scanner"`` frame, centred at the origin). The ASCII disclaimer goes to ImageComments (pydicom).
* NIfTI ``.nii.gz``: ``pytomography.io.save_nifti`` (float32, sform/qform), disclaimer in ``descrip`` (ASCII).
* TIFF: one 32-bit float ImageJ stack per cardiac axis, spacing in mm, disclaimer in the ImageJ ``Info``.
* Mosaic: PNG or SVG of SA / HLA / VLA slices with a colour bar, parameters and the disclaimer (Matplotlib
  ``Figure`` without pyplot, so no GUI backend is touched).
* ``pipeline_manifest.json``: :class:`~cardiopytomo.core.models.PipelineManifest`.

Every writer re-reads its output (pydicom, SimpleITK, ``io.load_image``, tifffile) and raises
:class:`ExportVerificationError` when a check fails.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pydicom
import SimpleITK as sitk
import tifffile

from cardiopytomo import __version__, config
from cardiopytomo.core import runtime
from cardiopytomo.core.models import (
    CardiacViews,
    CropBox,
    ExportRecord,
    MaskParams,
    PipelineManifest,
    ProjectionStudy,
    ReconstructionResult,
    ReorientationResult,
    VolumeData,
    to_dict,
)
from cardiopytomo.core.privacy import register_sensitive_path

logger = logging.getLogger(__name__)

AXIS_LABELS = {
    "sa": "Short Axis (SA)",
    "hla": "Horizontal Long Axis (HLA)",
    "vla": "Vertical Long Axis (VLA)",
}


class ExportVerificationError(RuntimeError):
    """An exported file could not be read back as expected."""


def _check(checks: list[tuple[str, str]], name: str, ok: bool, detail: str) -> None:
    checks.append((name, ("ok: " if ok else "FAILED: ") + detail))
    if not ok:
        raise ExportVerificationError(f"{name}: {detail}")


def _check_spacing(
    checks: list[tuple[str, str]], name: str, got: Sequence[float], expected: Sequence[float]
) -> None:
    _check(
        checks,
        name,
        bool(np.allclose(got, expected, rtol=1e-3)),
        f"{np.round(got, 4).tolist()} vs {np.round(expected, 4).tolist()} mm",
    )


# ============================================================================ volumes
def export_dicom(
    volume: VolumeData,
    folder: str | Path,
    *,
    reference: str | Path | None = None,
    series_description: str | None = None,
    series_number: int = 1000,
    comments: str = "",
) -> ExportRecord:
    """Writes a volume as a NM DICOM file with valid geometry, then verifies it.

    Args:
        volume: The volume ``[x, y, z]``.
        folder: Output folder (created if needed).
        reference: The source NM file, so the series joins its patient and study (and, for a volume in the
            patient frame, its frame of reference). Without it the series gets new UIDs.
        series_description: Series description (64 characters at most; default: the volume's description).
        series_number: Series number.
        comments: Extra text appended to ImageComments after the disclaimer.

    Returns:
        ExportRecord: The file and the checks run on it.
    """
    from pytomography.io import load_image, save_dicom

    folder = Path(folder)
    register_sensitive_path(folder, "export folder")
    description = (series_description or volume.description or config.APP_NAME)[:64]
    files = save_dicom(
        volume.array,
        folder,
        volume.grid.to_object_meta(units=volume.units),
        reference=str(reference) if reference else None,
        series_description=description,
        series_number=series_number,
        overwrite=True,
    )
    path = Path(files[0])
    for file in files:
        ds = pydicom.dcmread(file)
        ds.ImageComments = " | ".join(t for t in (config.DISCLAIMER_ASCII, comments) if t)  # Latin-1 safe
        ds.DerivationDescription = f"{config.APP_NAME} {__version__}: {volume.description}"[:1024]
        ds.save_as(file)

    checks: list[tuple[str, str]] = []
    ds = pydicom.dcmread(path)
    items = [ds, *(ds.get("DetectorInformationSequence") or [])]
    has_ipp = any(item.get("ImagePositionPatient") not in (None, "") for item in items)
    has_iop = any(item.get("ImageOrientationPatient") not in (None, "") for item in items)
    _check(
        checks,
        "geometry tags",
        has_ipp and has_iop,
        "ImagePositionPatient and ImageOrientationPatient present",
    )
    _check(checks, "disclaimer", config.DISCLAIMER_ASCII in str(ds.get("ImageComments", "")), "ImageComments")
    image = sitk.ReadImage(str(path))
    _check(checks, "SimpleITK size", tuple(image.GetSize()) == volume.grid.shape, f"{image.GetSize()}")
    _check_spacing(checks, "SimpleITK spacing", image.GetSpacing(), volume.grid.voxel_size_mm)
    back = np.asarray(load_image(str(path)).data, dtype=np.float32)
    tolerance = max(float(np.abs(volume.array).max()) * 1e-3, 1e-6)  # 16-bit storage with a rescale slope
    error = float(np.abs(back - volume.array).max()) if back.shape == volume.array.shape else float("inf")
    _check(
        checks,
        "load_image round trip",
        error <= tolerance,
        f"max |diff| {error:.3g} (tolerance {tolerance:.3g})",
    )
    logger.info("DICOM written and verified (%d checks): %s", len(checks), description)
    logger.debug("DICOM file: %s", path)
    return ExportRecord("dicom", str(path), tuple(checks))


def export_nifti(volume: VolumeData, path: str | Path) -> ExportRecord:
    """Writes a volume as ``.nii.gz`` (float32, sform/qform), then verifies it with SimpleITK and PyTomography.

    Args:
        volume: The volume ``[x, y, z]``.
        path: Output file (``.nii.gz`` is added when missing).

    Returns:
        ExportRecord: The file and the checks run on it.
    """
    import nibabel
    from pytomography.io import load_image, save_nifti

    register_sensitive_path(path, "export file")

    written = Path(
        save_nifti(
            volume.array,
            path,
            volume.grid.to_object_meta(units=volume.units),
            units=volume.units,
            description=config.DISCLAIMER_ASCII,
        )
    )
    checks: list[tuple[str, str]] = []
    image = sitk.ReadImage(str(written))
    _check(checks, "SimpleITK size", tuple(image.GetSize()) == volume.grid.shape, f"{image.GetSize()}")
    _check_spacing(checks, "SimpleITK spacing", image.GetSpacing(), volume.grid.voxel_size_mm)
    _check(
        checks, "SimpleITK pixel type", image.GetPixelID() == sitk.sitkFloat32, image.GetPixelIDTypeAsString()
    )
    back = np.asarray(load_image(str(written)).data, dtype=np.float32)
    exact = back.shape == volume.array.shape and np.allclose(back, volume.array, rtol=0, atol=1e-5)
    _check(checks, "load_image round trip", bool(exact), "float32 values preserved")
    descrip = nibabel.load(str(written)).header["descrip"].tobytes().rstrip(b"\0").decode("ascii", "replace")
    _check(checks, "disclaimer", config.DISCLAIMER_ASCII in descrip, "NIfTI descrip")
    logger.info("NIfTI written and verified (%d checks)", len(checks))
    logger.debug("NIfTI file: %s", written)
    return ExportRecord("nifti", str(written), tuple(checks))


# ============================================================================ cardiac views
def export_tiff_stack(
    stack: npt.ArrayLike,
    path: str | Path,
    *,
    pixel_size_mm: tuple[float, float],
    slice_spacing_mm: float,
    label: str = "",
) -> ExportRecord:
    """Writes a ``[n, rows, cols]`` stack as a 32-bit float ImageJ TIFF (no 8-bit quantisation), then verifies it.

    Args:
        stack: The slices.
        path: Output file.
        pixel_size_mm: (row, column) pixel size.
        slice_spacing_mm: Distance between slices.
        label: Description stored with the disclaimer in the ImageJ ``Info`` property.

    Returns:
        ExportRecord: The file and the checks run on it.
    """
    data = np.ascontiguousarray(stack, dtype=np.float32)
    path = Path(path)
    register_sensitive_path(path, "export file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1.0 / pixel_size_mm[1], 1.0 / pixel_size_mm[0]),
        metadata={
            "spacing": float(slice_spacing_mm),
            "unit": "mm",
            "axes": "ZYX",
            "Info": f"{config.DISCLAIMER_ASCII}\n{config.APP_NAME} {__version__}\n{label}",
        },
    )
    checks: list[tuple[str, str]] = []
    with tifffile.TiffFile(path) as tif:
        back = tif.asarray()
        metadata = tif.imagej_metadata or {}
    _check(checks, "dtype", back.dtype == np.float32, str(back.dtype))
    _check(checks, "values", back.shape == data.shape and np.array_equal(back, data), f"shape {back.shape}")
    _check(
        checks, "spacing", np.isclose(float(metadata.get("spacing", -1)), slice_spacing_mm), "ImageJ spacing"
    )
    _check(checks, "disclaimer", config.DISCLAIMER_ASCII in str(metadata.get("Info", "")), "ImageJ Info")
    logger.info("TIFF stack written and verified: %s float32 (%s)", data.shape, label or "stack")
    logger.debug("TIFF file: %s", path)
    return ExportRecord("tiff", str(path), tuple(checks))


def export_cardiac_tiffs(views: CardiacViews, folder: str | Path, prefix: str = "") -> list[ExportRecord]:
    """One float32 TIFF stack per axis: ``EJEC_SA.tif``, ``ELV_VLA.tif``, ``ELH_HLA.tif`` (optionally prefixed).

    The stacks are the reoriented values as they are: no interpolation and no display smoothing, ever.
    """
    folder = Path(folder)
    records = []
    for name, stack in views.stacks().items():
        file_name = config.CARDIAC_AXIS_FILE_NAMES[name] + ".tif"
        records.append(
            export_tiff_stack(
                stack,
                folder / (f"{prefix}_{file_name}" if prefix else file_name),
                pixel_size_mm=views.pixel_size_mm[name],
                slice_spacing_mm=views.slice_spacing_mm[name],
                label=f"{config.CARDIAC_AXIS_NAMES[name]} - {AXIS_LABELS[name]}",
            )
        )
    return records


def lut_colormap(name: str) -> Any:
    """A Matplotlib colormap from a LUT of :data:`config.LUTS`."""
    from matplotlib.colors import LinearSegmentedColormap

    stops = config.LUTS[name]
    return LinearSegmentedColormap.from_list(name, [(pos, tuple(c / 255 for c in rgb)) for pos, rgb in stops])


def mosaic_indices(
    views: CardiacViews,
    slice_indices: dict[str, Sequence[int]] | None = None,
    slices_per_row: int = config.STRIP_SLICES_PER_ROW,
) -> dict[str, list[int]]:
    """Slices of each row: the given ones (valid only), else evenly spaced through the ventricle."""
    from cardiopytomo.core.display import informative_indices

    rows = {}
    for name, stack in views.stacks().items():
        if slice_indices and name in slice_indices:
            rows[name] = [int(i) for i in slice_indices[name] if 0 <= int(i) < stack.shape[0]]
        else:
            rows[name] = informative_indices(stack, slices_per_row)
    return rows


def export_mosaic(
    views: CardiacViews,
    path: str | Path,
    *,
    lut: str = config.REVIEW_LUT,
    slice_indices: dict[str, Sequence[int]] | None = None,
    slices_per_row: int = config.STRIP_SLICES_PER_ROW,
    smooth: bool = False,
    levels: tuple[float, float] | None = None,
    parameters: dict[str, Any] | None = None,
    title: str = "",
) -> ExportRecord:
    """Writes the review mosaic (PNG or SVG) in the visual standard of step 5 (CLAUDE.md §10).

    Rows EJEC (SA), ELV (VLA) and ELH (HLA), in that order, each a strip of contiguous slices on pure black,
    every tile labelled in its top-left corner (``"6 EJEC"``), one colour scale common to the three rows
    (default 0 to the reoriented volume's maximum), a thin colour bar, the parameters and the disclaimer.

    Args:
        views: The cardiac views.
        path: Output file; its suffix (``.png`` or ``.svg``) chooses the format.
        lut: LUT name from :data:`config.LUTS` (default ``Cool``).
        slice_indices: Slices per row (``"sa"``, ``"vla"``, ``"hla"``, 0-based); default: evenly spaced through
            the ventricle.
        slices_per_row: Number of slices per row when they are not given.
        smooth: Visual smoothing (bicubic x :data:`config.DISPLAY_SMOOTH_FACTOR` per tile). Display only: it never
            touches the quantitative exports.
        levels: Common (low, high) of the colour scale; default ``(0, max)``.
        parameters: Key/value pairs printed under the images.
        title: Title line.

    Returns:
        ExportRecord: The file and the checks run on it.
    """
    from matplotlib.figure import Figure

    from cardiopytomo.core.display import cardiac_strip

    path = Path(path)
    register_sensitive_path(path, "export file")
    if path.suffix.lower() not in (".png", ".svg"):
        raise ValueError("The mosaic must be .png or .svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    stacks = views.stacks()
    low, high = levels if levels is not None else (0.0, max(float(s.max()) for s in stacks.values()) or 1.0)
    factor = config.DISPLAY_SMOOTH_FACTOR if smooth else 1
    indices = mosaic_indices(views, slice_indices, slices_per_row)
    strips = {name: cardiac_strip(stacks[name], indices[name], config.CARDIAC_AXIS_NAMES[name], smooth_factor=factor)
              for name in stacks}  # fmt: skip
    # physical size of each row (mm), so rows keep their real proportions on a common scale
    widths_mm = {n: len(t) * views.pixel_size_mm[n][1] * stacks[n].shape[2] for n, (_, t) in strips.items()}
    heights_mm = {n: views.pixel_size_mm[n][0] * stacks[n].shape[1] for n in stacks}
    width_mm = max(max(widths_mm.values()), 1e-6)
    total_mm = sum(heights_mm.values())
    fig_width = 12.0
    image_height = fig_width * 0.9 * total_mm / width_mm
    header, footer = 0.55, 0.55
    figure = Figure(figsize=(fig_width, image_height + header + footer), facecolor="black")
    cmap = lut_colormap(lut)
    image = None
    y = footer
    for name in reversed(list(stacks)):  # matplotlib's y grows upwards: draw ELH first, EJEC on top
        composite, tiles = strips[name]
        height = image_height * heights_mm[name] / total_mm
        width = fig_width * 0.9 * widths_mm[name] / width_mm
        ax = figure.add_axes(
            (0.0, y / figure.get_figheight(), width / fig_width, height / figure.get_figheight())
        )
        ax.set_facecolor("black")
        ax.set_axis_off()
        if tiles:
            rows, cols = stacks[name].shape[1], stacks[name].shape[2]
            image = ax.imshow(
                composite,
                cmap=cmap,
                vmin=low,
                vmax=high,
                interpolation="nearest",
                extent=(0, cols * len(tiles), rows, 0),
                aspect="auto",
            )
            for tile in tiles:
                ax.text(tile.x0 + 0.4, 0.4, tile.label, color="white", fontsize=6.5, ha="left", va="top")
        y += height
    if image is not None:
        bar_ax = figure.add_axes(
            (0.925, footer / figure.get_figheight(), 0.012, image_height / figure.get_figheight())
        )
        bar = figure.colorbar(image, cax=bar_ax)
        bar.ax.tick_params(colors="white", labelsize=6)
        bar.outline.set_edgecolor("white")
    figure.text(
        0.01, 1 - 0.1 / figure.get_figheight(), title or config.APP_NAME, color="white", fontsize=9, va="top"
    )
    figure.text(
        0.01, 1 - 0.32 / figure.get_figheight(), config.DISCLAIMER, color="#fdba74", fontsize=7.5, va="top"
    )
    details = dict(parameters or {})
    details.setdefault("LUT", lut)
    details.setdefault("suavizado visual", "sí" if smooth else "no")
    figure.text(
        0.01, 0.12 / figure.get_figheight(), "   ".join(f"{k}: {v}" for k, v in details.items()),
        color="white", fontsize=6.5, va="bottom",
    )  # fmt: skip
    figure.savefig(path, dpi=200, facecolor="black")
    checks: list[tuple[str, str]] = []
    _check(checks, "file", path.is_file() and path.stat().st_size > 0, f"{path.stat().st_size} bytes")
    logger.info(
        "Mosaic written: %s, LUT %s, rows EJEC/ELV/ELH with %s slices, smoothing %s",
        path.suffix.lstrip(".").upper(),
        lut,
        [len(indices[n]) for n in stacks],
        "on" if smooth else "off",
    )
    logger.debug("Mosaic file: %s", path)
    return ExportRecord("mosaic", str(path), tuple(checks))


# ============================================================================ manifest
def build_manifest(
    *,
    study: ProjectionStudy | None = None,
    source_volume: VolumeData | None = None,
    source_path: str | Path | None = None,
    reconstruction: ReconstructionResult | None = None,
    crop: CropBox | None = None,
    mask_params: MaskParams | None = None,
    mask_voxels: int | None = None,
    reorientation: ReorientationResult | None = None,
    exports: Iterable[ExportRecord] = (),
) -> PipelineManifest:
    """The audit manifest of a pipeline run: environment, source, every step's parameters, automatic vs manual.

    Args:
        study: The projections, when the pipeline started from them.
        source_volume: The volume, when the pipeline started from an already reconstructed volume.
        source_path: That volume's file, for its SHA-256.
        reconstruction: The OSEM result.
        crop: The crop box.
        mask_params: The myocardial mask parameters.
        mask_voxels: Number of mask voxels.
        reorientation: The reorientation result.
        exports: Exported files.

    Returns:
        PipelineManifest: The manifest (no patient identifiers).
    """
    from cardiopytomo.core.dicom_loader import file_sha256

    manifest = PipelineManifest(
        application={"name": config.APP_NAME, "version": __version__, "repository": config.REPOSITORY_URL},
        created_utc=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        environment=runtime.environment_report(),
    )
    if study is not None:
        acquisition = dataclasses.asdict(study.acquisition)
        manifest.source = {"kind": "projections", **acquisition}
        geometry = study.geometry
        manifest.load = {
            **study.report.to_dict(),
            "orientation": to_dict(study.orientation) if study.orientation is not None else None,
            "ror_mm": float(geometry.radii_mm[0]) if geometry.radii_source == "filled" else None,
            "radii_source": geometry.radii_source,
            "patient_position": dataclasses.asdict(study.acquisition.patient_position),
            "stats": {**dataclasses.asdict(study.stats), "header_mismatch": study.stats.header_mismatch},
            "grid": dataclasses.asdict(study.grid),
            "angles_deg": [float(a) for a in geometry.angles_deg],
            "radii_mm": [float(r) for r in geometry.radii_mm],
        }
    elif source_volume is not None:
        manifest.source = {
            "kind": "volume",
            "file": Path(source_path).name if source_path else source_volume.description,
            "sha256": file_sha256(source_path) if source_path else None,
            "grid": dataclasses.asdict(source_volume.grid),
        }
    if reconstruction is not None:
        manifest.reconstruction = {
            "params": to_dict(reconstruction.params),
            "device": reconstruction.device,
            "elapsed_s": round(reconstruction.elapsed_s, 3),
            "photon_energy_kev": reconstruction.photon_energy_kev,
            "radii_used_mm": list(reconstruction.radii_used_mm),
            "psf": reconstruction.psf,
            "warnings": reconstruction.warnings,
        }
    if crop is not None:
        manifest.crop = {"params": to_dict(crop), "shape": list(crop.shape)}
    if mask_params is not None:
        manifest.mask = {"params": to_dict(mask_params), "voxels": mask_voxels}
    if reorientation is not None:
        params = reorientation.params
        manifest.reorientation = {
            "params": to_dict(params),
            "automatic": reorientation.estimate.to_dict(),
            "applied": {
                "shift_object_args": [-s for s in reorientation.estimate.shifts],
                "axial_deg": reorientation.axial_deg,
                "sagittal_deg": reorientation.sagittal_deg,
                "axial_source": "manual"
                if params.axial_override_deg is not None or params.axial_delta_deg
                else "auto",
                "sagittal_source": "manual"
                if params.sagittal_override_deg is not None or params.sagittal_delta_deg
                else "auto",
                "permute": [2, 1, 0],
                "output_geometry": "axis-aligned grid, 'scanner' frame, centred at the origin",
            },
        }
    manifest.exports = [dataclasses.asdict(record) for record in exports]
    return manifest


def write_manifest(manifest: PipelineManifest, folder: str | Path) -> ExportRecord:
    """Writes ``pipeline_manifest.json`` in ``folder`` and verifies it reads back."""
    folder = Path(folder)
    register_sensitive_path(folder, "export folder")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / config.MANIFEST_FILENAME
    path.write_text(manifest.to_json(), encoding="utf-8")
    checks: list[tuple[str, str]] = []
    back = read_manifest(path)
    _check(checks, "round trip", back.schema_version == manifest.schema_version, "JSON re-read")
    logger.info("Manifest written (%s)", config.MANIFEST_FILENAME)
    logger.debug("Manifest file: %s", path)
    return ExportRecord("manifest", str(path), tuple(checks))


def read_manifest(path: str | Path) -> PipelineManifest:
    """Reads a ``pipeline_manifest.json`` (e.g. to import it as a recipe with :meth:`PipelineManifest.recipe`)."""
    return PipelineManifest.from_json(Path(path).read_text(encoding="utf-8"))
