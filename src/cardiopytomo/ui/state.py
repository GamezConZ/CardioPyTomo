"""Session state shared by the main window and the tabs: a :class:`PipelineSession` with Qt signals.

Every mutation goes through this object, which forwards it to the Qt-free pipeline and emits the signal of the
stage that changed, plus :attr:`SessionState.invalidated` with the later stages whose results were discarded.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from cardiopytomo.core.models import (
    CropBox,
    FloatArray,
    MaskParams,
    ProjectionStudy,
    Recipe,
    ReconstructionResult,
    ReorientationParams,
    VolumeData,
)
from cardiopytomo.core.pipeline import (
    STAGE_CROP,
    STAGE_MASK,
    STAGE_RECONSTRUCTION,
    STAGE_REORIENTATION,
    PipelineSession,
)

logger = logging.getLogger(__name__)

STAGE_NAMES_ES = {
    STAGE_RECONSTRUCTION: "reconstrucción",
    STAGE_CROP: "recorte",
    STAGE_MASK: "máscara",
    STAGE_REORIENTATION: "reorientación",
}


class SessionState(QObject):
    """Compute device, recipe, display options and the pipeline, with change signals."""

    device_changed = Signal(str)
    recipe_changed = Signal(object)
    smoothing_changed = Signal(bool)
    source_changed = Signal()
    reconstruction_changed = Signal()
    crop_changed = Signal()
    mask_changed = Signal()
    reorientation_changed = Signal()
    invalidated = Signal(list)
    """Names of the stages whose results were discarded by an upstream change."""

    def __init__(self, device: str = "cpu", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._device = device
        self._recipe: Recipe | None = None
        self._smoothing = False
        self.pipeline = PipelineSession()

    # ------------------------------------------------------------------ options
    @property
    def device(self) -> str:
        """Compute device for PyTomography jobs (``"cpu"`` or ``"cuda"``)."""
        return self._device

    @device.setter
    def device(self, value: str) -> None:
        if value != self._device:
            self._device = value
            logger.info("Compute device selected: %s", value)
            self.device_changed.emit(value)

    @property
    def recipe(self) -> Recipe | None:
        """Parameters imported from a ``pipeline_manifest.json``."""
        return self._recipe

    @recipe.setter
    def recipe(self, value: Recipe | None) -> None:
        self._recipe = value
        self.recipe_changed.emit(value)

    @property
    def display_smoothing(self) -> bool:
        """Visual smoothing of every viewer (display and mosaic only)."""
        return self._smoothing

    @display_smoothing.setter
    def display_smoothing(self, value: bool) -> None:
        if bool(value) != self._smoothing:
            self._smoothing = bool(value)
            logger.info("Visual smoothing %s (display only)", "on" if value else "off")
            self.smoothing_changed.emit(self._smoothing)

    # ------------------------------------------------------------------ pipeline
    def set_study(self, study: ProjectionStudy, path: str | Path | None = None) -> None:
        """New projections: everything downstream is discarded."""
        self._after(self.pipeline.set_study(study, path))
        self.source_changed.emit()

    def set_source_volume(self, volume: VolumeData, path: str | Path | None = None) -> None:
        """New reconstructed volume (step 2 skipped)."""
        self._after(self.pipeline.set_source_volume(volume, path))
        self.source_changed.emit()

    def set_reconstruction(self, result: ReconstructionResult) -> None:
        """New OSEM result."""
        self._after(self.pipeline.set_reconstruction(result))
        self.reconstruction_changed.emit()

    def set_crop(self, box: CropBox | None) -> None:
        """New crop box."""
        cleared = self.pipeline.set_crop(box)
        self._after(cleared)
        self.crop_changed.emit()

    def set_mask(self, params: MaskParams, mask: FloatArray | None = None) -> None:
        """New mask (computed when not given)."""
        self._after(self.pipeline.set_mask(params, mask))
        self.mask_changed.emit()

    def reorient(self, params: ReorientationParams | None = None) -> None:
        """Estimates and reorients (step 4)."""
        self._after(self.pipeline.reorient(params))
        self.reorientation_changed.emit()

    def replace_pipeline(self, pipeline: PipelineSession) -> None:
        """Adopts a whole new session (e.g. a replayed recipe) and refreshes every step."""
        self.pipeline = pipeline
        for signal in (
            self.source_changed,
            self.reconstruction_changed,
            self.crop_changed,
            self.mask_changed,
            self.reorientation_changed,
        ):
            signal.emit()

    def _after(self, cleared: list[str]) -> None:
        if not cleared:
            return
        logger.info("Discarded after an upstream change: %s", ", ".join(cleared))
        self.invalidated.emit(cleared)
        signals = {
            STAGE_RECONSTRUCTION: self.reconstruction_changed,
            STAGE_CROP: self.crop_changed,
            STAGE_MASK: self.mask_changed,
            STAGE_REORIENTATION: self.reorientation_changed,
        }
        for stage in cleared:
            signals[stage].emit()
