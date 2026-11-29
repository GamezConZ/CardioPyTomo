"""Pipeline session (Qt-free): the five steps' data, cascading invalidation, manifest, exports and recipes.

Stages, in order: ``source`` (projections or an already reconstructed volume) -> ``reconstruction`` -> ``crop``
-> ``mask`` -> ``reorientation``. Changing a stage discards the results of every later stage (and says which),
while the *parameters* of every stage are kept for the user to re-run. The UI shows a session; tests and
scripts drive it directly; :func:`run_recipe` replays a ``pipeline_manifest.json`` on another study.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cardiopytomo import config
from cardiopytomo.core.models import (
    AngleEstimate,
    CardiacViews,
    CropBox,
    CropSuggestion,
    ExportRecord,
    FloatArray,
    MaskParams,
    PipelineManifest,
    ProjectionOrientation,
    ProjectionStudy,
    Recipe,
    ReconstructionParams,
    ReconstructionResult,
    ReorientationParams,
    ReorientationResult,
    VolumeData,
)
from cardiopytomo.core.progress import ProgressCallback, check_cancelled, report, scaled

logger = logging.getLogger(__name__)

STAGE_SOURCE = "source"
STAGE_RECONSTRUCTION = "reconstruction"
STAGE_CROP = "crop"
STAGE_MASK = "mask"
STAGE_REORIENTATION = "reorientation"
STAGES = (STAGE_SOURCE, STAGE_RECONSTRUCTION, STAGE_CROP, STAGE_MASK, STAGE_REORIENTATION)

DEFAULT_SESSION_MASK = MaskParams(
    config.DEFAULT_MASK_LOWER_THRESHOLD, config.DEFAULT_MASK_UPPER_THRESHOLD, largest_component=True
)
"""Tutorial thresholds, keeping only the largest component (drops extracardiac fragments left by the crop)."""


@dataclass(frozen=True)
class ExportSelection:
    """What :meth:`PipelineSession.export` writes.

    ``smooth_mosaic`` is the visual smoothing: it reaches the PNG/SVG mosaic only. The quantitative exports
    (DICOM, NIfTI, TIFF) have no smoothing parameter at all, so they can never be interpolated.
    """

    dicom_transaxial: bool = False
    nifti_transaxial: bool = False
    dicom_reoriented: bool = True
    nifti_reoriented: bool = True
    tiff_axes: bool = True
    mosaic_png: bool = True
    mosaic_svg: bool = False
    manifest: bool = True
    lut: str = config.REVIEW_LUT
    smooth_mosaic: bool = False
    slice_indices: dict[str, Sequence[int]] | None = None
    levels: tuple[float, float] | None = None


@dataclass(slots=True, eq=False)
class PipelineSession:
    """Data and parameters of the five steps for one study."""

    study: ProjectionStudy | None = None
    source_volume: VolumeData | None = None
    source_path: str | None = None
    reconstruction_params: ReconstructionParams = field(default_factory=ReconstructionParams)
    reconstruction: ReconstructionResult | None = None
    crop: CropBox | None = None
    mask_params: MaskParams = DEFAULT_SESSION_MASK
    mask: FloatArray | None = None
    reorientation_params: ReorientationParams = field(default_factory=ReorientationParams)
    estimate: AngleEstimate | None = None
    reorientation: ReorientationResult | None = None
    views: CardiacViews | None = None
    _cropped: VolumeData | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ state
    @property
    def transaxial(self) -> VolumeData | None:
        """The transaxial volume of steps 3-5: the reconstruction, or the loaded volume."""
        if self.reconstruction is not None:
            return self.reconstruction.volume
        return self.source_volume

    @property
    def cropped(self) -> VolumeData | None:
        """The transaxial volume inside the crop box (the whole volume without a crop)."""
        volume = self.transaxial
        if volume is None:
            return None
        if self._cropped is None:
            from cardiopytomo.core.reorienter import crop_volume

            box = self.crop or CropBox.full(volume.grid.shape)
            self._cropped = crop_volume(volume, box)
        return self._cropped

    def has(self, stage: str) -> bool:
        """True when a stage has its result."""
        return {
            STAGE_SOURCE: self.study is not None or self.source_volume is not None,
            STAGE_RECONSTRUCTION: self.reconstruction is not None,
            STAGE_CROP: self.crop is not None,
            STAGE_MASK: self.mask is not None,
            STAGE_REORIENTATION: self.reorientation is not None,
        }[stage]

    def _clear_after(self, stage: str) -> list[str]:
        """Discards the results of every stage after ``stage``; returns the names that had one."""
        cleared = []
        later = STAGES[STAGES.index(stage) + 1 :]
        if STAGE_RECONSTRUCTION in later and self.reconstruction is not None:
            self.reconstruction = None
            cleared.append(STAGE_RECONSTRUCTION)
        if STAGE_CROP in later and self.crop is not None:
            self.crop = None
            cleared.append(STAGE_CROP)
        if STAGE_MASK in later and self.mask is not None:
            self.mask = None
            cleared.append(STAGE_MASK)
        if STAGE_REORIENTATION in later and self.reorientation is not None:
            self.reorientation, self.estimate, self.views = None, None, None
            cleared.append(STAGE_REORIENTATION)
        if later:
            self._cropped = None
        if cleared:
            logger.info("Pipeline: %s changed, discarded %s", stage, ", ".join(cleared))
        return cleared

    # ------------------------------------------------------------------ setters
    def set_study(self, study: ProjectionStudy, path: str | Path | None = None) -> list[str]:
        """Starts from projections (steps 2-5 to run)."""
        cleared = self._clear_after(STAGE_SOURCE)
        self.study, self.source_volume = study, None
        self.source_path = str(path) if path else None
        self.reconstruction_params = dataclasses.replace(
            self.reconstruction_params,
            energy_window=min(self.reconstruction_params.energy_window, study.n_windows - 1),
        )
        logger.info(
            "Pipeline source: study %s, %d window(s)", study.acquisition.anonymized_id, study.n_windows
        )
        return cleared

    def set_source_volume(self, volume: VolumeData, path: str | Path | None = None) -> list[str]:
        """Starts from an already reconstructed volume (step 2 skipped)."""
        cleared = self._clear_after(STAGE_SOURCE)
        self.study, self.source_volume = None, volume
        self.source_path = str(path) if path else None
        logger.info("Pipeline source: reconstructed volume %s (step 2 skipped)", volume.grid.shape)
        return cleared

    def set_reconstruction(self, result: ReconstructionResult) -> list[str]:
        """Stores an OSEM result; a crop box that still fits the new volume is kept."""
        crop = self.crop
        cleared = self._clear_after(STAGE_RECONSTRUCTION)
        self.reconstruction = result
        self.reconstruction_params = result.params
        if crop is not None:
            try:
                crop.validate(result.volume.grid.shape)
                self.crop = crop
                cleared.remove(STAGE_CROP)
            except ValueError:
                pass
        return cleared

    def set_crop(self, box: CropBox | None) -> list[str]:
        """Sets the crop box (None: whole volume); later results are discarded when it changes."""
        volume = self.transaxial
        if volume is None:
            raise ValueError("No volume to crop")
        if box is not None:
            box.validate(volume.grid.shape)
        if box == self.crop:
            return []
        cleared = self._clear_after(STAGE_CROP)
        self.crop = box
        return cleared

    def compute_mask(self, params: MaskParams | None = None) -> FloatArray:
        """The myocardial mask of the cropped volume (not stored)."""
        from cardiopytomo.core.reorienter import compute_mask

        volume = self.cropped
        if volume is None:
            raise ValueError("No volume to mask")
        return compute_mask(volume.array, params or self.mask_params)

    def set_mask(self, params: MaskParams, mask: FloatArray | None = None) -> list[str]:
        """Stores the mask parameters and the mask (computed when not given)."""
        if self.cropped is None:
            raise ValueError("No volume to mask")
        if self.crop is None:
            self.crop = CropBox.full(self.transaxial.grid.shape)  # type: ignore[union-attr]
        mask = self.compute_mask(params) if mask is None else mask
        if mask.shape != self.cropped.array.shape:  # type: ignore[union-attr]
            raise ValueError(f"Mask shape {mask.shape} does not match the crop {self.cropped.array.shape}")
        cleared = self._clear_after(STAGE_MASK)
        self.mask_params, self.mask = params, mask
        return cleared

    def suggest_crop(self) -> CropSuggestion:
        """``reorienter.suggest_crop`` on the transaxial volume."""
        from cardiopytomo.core.reorienter import suggest_crop

        if self.transaxial is None:
            raise ValueError("No volume to crop")
        return suggest_crop(self.transaxial.array)

    def estimate_angles(self, params: ReorientationParams | None = None) -> AngleEstimate:
        """Automatic centring and angles of the mask (``params.method``)."""
        from cardiopytomo.core.reorienter import estimate_angles

        if self.mask is None:
            raise ValueError("Compute the mask first")
        return estimate_angles(self.mask, params or self.reorientation_params)

    def reorient(
        self, params: ReorientationParams | None = None, estimate: AngleEstimate | None = None
    ) -> list[str]:
        """Estimates (unless given), reorients the cropped volume and computes the ASNC views."""
        from cardiopytomo.core.reorienter import cardiac_views, reorient

        params = params or self.reorientation_params
        estimate = estimate or self.estimate_angles(params)
        result = reorient(self.cropped, estimate, params)  # type: ignore[arg-type]
        cleared = self._clear_after(STAGE_REORIENTATION)
        self.reorientation_params, self.estimate, self.reorientation = params, estimate, result
        self.views = cardiac_views(result.masked or result.volume)
        return cleared

    @property
    def reoriented_volume(self) -> VolumeData | None:
        """The reoriented volume of the views and exports: circularly masked when the mask is enabled."""
        if self.reorientation is None:
            return None
        return self.reorientation.masked or self.reorientation.volume

    def copy_source(self) -> PipelineSession:
        """A new session with the same source and parameters (no results), e.g. to replay a recipe safely."""
        session = PipelineSession(
            reconstruction_params=self.reconstruction_params,
            mask_params=self.mask_params,
            reorientation_params=self.reorientation_params,
        )
        if self.study is not None:
            session.set_study(self.study, self.source_path)
        elif self.source_volume is not None:
            session.set_source_volume(self.source_volume, self.source_path)
        return session

    # ------------------------------------------------------------------ outputs
    def write_recipe(self, path: str | Path) -> ExportRecord:
        """Writes the manifest of the stages done so far as a JSON recipe (any file name), verified on re-read."""
        from cardiopytomo.core.privacy import register_sensitive_path

        path = Path(path)
        register_sensitive_path(path, "recipe")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.build_manifest().to_json(), encoding="utf-8")
        recipe = PipelineManifest.from_json(path.read_text(encoding="utf-8")).recipe()
        steps = [
            name for name in ("reconstruction", "crop", "mask", "reorientation") if getattr(recipe, name)
        ]
        logger.info("Recipe saved: steps %s", ", ".join(steps) or "none")
        logger.debug("Recipe file: %s", path)
        return ExportRecord("recipe", str(path), (("round trip", f"ok: steps {', '.join(steps)}"),))

    def build_manifest(self, exports: Sequence[ExportRecord] = ()) -> PipelineManifest:
        """The audit manifest of the stages done so far."""
        from cardiopytomo.core.exporter import build_manifest

        return build_manifest(
            study=self.study,
            source_volume=self.source_volume,
            source_path=self.source_path if self.source_volume is not None else None,
            reconstruction=self.reconstruction,
            crop=self.crop,
            mask_params=self.mask_params if self.mask is not None else None,
            mask_voxels=int(self.mask.sum()) if self.mask is not None else None,
            reorientation=self.reorientation,
            exports=exports,
        )

    def export(
        self,
        folder: str | Path,
        selection: ExportSelection = ExportSelection(),
        *,
        progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[ExportRecord]:
        """Writes the selected outputs to ``folder`` (each verified on re-read) and, last, the manifest.

        Returns:
            list[ExportRecord]: Every file written.
        """
        from cardiopytomo.core import exporter

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        transaxial, reoriented, views = self.transaxial, self.reorientation, self.views
        reference = self.source_path if self.study is not None and self.source_path else None
        jobs: list[tuple[str, Callable[[], Any]]] = []
        if transaxial is not None and selection.dicom_transaxial:
            jobs.append(("DICOM transaxial", lambda: exporter.export_dicom(
                transaxial, folder / "DICOM_transaxial", reference=reference,
                series_description=f"{transaxial.description} transaxial"[:64], series_number=1001,
            )))  # fmt: skip
        if transaxial is not None and selection.nifti_transaxial:
            jobs.append(
                ("NIfTI transaxial", lambda: exporter.export_nifti(transaxial, folder / "transaxial.nii.gz"))
            )
        if reoriented is not None and selection.dicom_reoriented:
            jobs.append(("DICOM EJEC_SA", lambda: exporter.export_dicom(
                self.reoriented_volume, folder / "DICOM_EJEC_SA", reference=reference,
                series_description="EJEC_SA reorientado (CardioPyTomo)", series_number=1002,
            )))  # fmt: skip
        if reoriented is not None and selection.nifti_reoriented:
            jobs.append(
                (
                    "NIfTI EJEC_SA",
                    lambda: exporter.export_nifti(self.reoriented_volume, folder / "EJEC_SA.nii.gz"),
                )
            )
        if views is not None and selection.tiff_axes:
            jobs.append(("TIFF EJEC/ELV/ELH", lambda: exporter.export_cardiac_tiffs(views, folder)))
        for suffix, wanted in ((".png", selection.mosaic_png), (".svg", selection.mosaic_svg)):
            if views is not None and wanted:
                jobs.append((f"mosaic {suffix}", lambda s=suffix: exporter.export_mosaic(
                    views, folder / f"mosaico_EJEC_ELV_ELH{s}", lut=selection.lut,
                    slice_indices=selection.slice_indices, smooth=selection.smooth_mosaic,
                    levels=selection.levels, parameters=self._summary(), title=f"{config.APP_NAME} — EJEC / ELV / ELH",
                )))  # fmt: skip
        records: list[ExportRecord] = []
        total = len(jobs) + (1 if selection.manifest else 0)
        for done, (name, job) in enumerate(jobs):
            check_cancelled(cancel_event, f"export {name}")
            report(progress, done / max(total, 1), f"Exportando {name}")
            result = job()
            records.extend(result if isinstance(result, list) else [result])
        if selection.manifest:
            records.append(exporter.write_manifest(self.build_manifest(records), folder))
        report(progress, 1.0, "Exportación terminada")
        logger.info("Exported %d file(s)", len(records))
        return records

    def _summary(self) -> dict[str, str]:
        """Short parameters printed on the mosaic."""
        summary: dict[str, str] = {}
        if self.reconstruction is not None:
            p = self.reconstruction.params
            summary["OSEM"] = f"{p.n_iters}it x {p.n_subsets}ss"
            summary["PSF"] = p.collimator_code if p.collimator_mode == "preset" else p.collimator_mode
        if self.reorientation is not None:
            summary["ejes"] = (
                f"A {self.reorientation.axial_deg:.1f}°, S {self.reorientation.sagittal_deg:.1f}°"
            )
        return summary


# ============================================================================ recipes
def load_with_recipe(
    path: str | Path,
    recipe: Recipe | None = None,
    *,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ProjectionStudy:
    """Loads projections with a recipe's orientation and radius of rotation (when it has them)."""
    from cardiopytomo.core.dicom_loader import load_projections

    orientation: ProjectionOrientation | None = recipe.projection_orientation if recipe else None
    ror = recipe.ror_mm if recipe and recipe.ror_mm else config.DEFAULT_ROR_MM
    return load_projections(
        path, ror_mm=ror, orientation=orientation, progress=progress, cancel_event=cancel_event
    )


def run_recipe(
    session: PipelineSession,
    recipe: Recipe,
    *,
    device: str | None = None,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PipelineSession:
    """Replays a recipe on the session's source: reconstruction -> crop -> mask -> reorientation.

    Steps the recipe lacks use the session's current parameters (and the suggested crop). The manual angle
    adjustments of the recipe are applied as they were recorded.

    Args:
        session: A session with a source (projections or a reconstructed volume).
        recipe: The parameters, e.g. ``read_manifest(path).recipe()``.
        device: Compute device to use instead of the recipe's (it may come from another machine).
        progress: Progress callback.
        cancel_event: Cancellation flag.

    Returns:
        PipelineSession: The same session, every stage done.
    """
    from cardiopytomo.core.reconstructor import reconstruct_osem

    if not session.has(STAGE_SOURCE):
        raise ValueError("Load a study or a volume before running a recipe")
    if session.study is not None:
        params = recipe.reconstruction or session.reconstruction_params
        if device is not None:
            params = dataclasses.replace(params, device=device)
        result = reconstruct_osem(
            session.study, params, progress=scaled(progress, 0.0, 0.75), cancel_event=cancel_event
        )
        session.set_reconstruction(result)
    check_cancelled(cancel_event, "recipe")
    report(progress, 0.8, "Recorte y máscara")
    session.set_crop(recipe.crop or session.suggest_crop().box)
    session.set_mask(recipe.mask or session.mask_params)
    report(progress, 0.9, "Reorientación")
    session.reorient(recipe.reorientation or session.reorientation_params)
    report(progress, 1.0, "Receta aplicada")
    logger.info(
        "Recipe replayed: axial %.2f, sagittal %.2f deg",
        session.reorientation.axial_deg,
        session.reorientation.sagittal_deg,
    )  # type: ignore[union-attr]
    return session


def replay_recipe(
    source: PipelineSession,
    recipe: Recipe,
    *,
    device: str | None = None,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PipelineSession:
    """Replays a recipe on a *copy* of ``source`` (safe to run in a worker thread while the UI shows ``source``).

    When the source is a projection file loaded with another orientation or radius of rotation than the recipe
    records, the file is reloaded with the recipe's first.

    Returns:
        PipelineSession: A new session with every stage done.
    """
    session = source.copy_source()
    study = session.study
    if study is not None and session.source_path and Path(session.source_path).is_file():
        wanted = recipe.projection_orientation
        filled_ror = float(study.geometry.radii_mm[0]) if study.geometry.radii_source == "filled" else None
        if (wanted is not None and wanted != study.orientation) or (
            recipe.ror_mm and recipe.ror_mm != filled_ror
        ):
            logger.info("Reloading the source with the recipe's orientation / radius of rotation")
            session.set_study(
                load_with_recipe(session.source_path, recipe, cancel_event=cancel_event), session.source_path
            )
    return run_recipe(session, recipe, device=device, progress=progress, cancel_event=cancel_event)
