"""Step 3: synchronised triplanar viewer, crop box (suggested or manual) and myocardial mask preview."""

from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo.core.models import CropBox, CropSuggestion, MaskParams
from cardiopytomo.core.reorienter import compute_mask, crop_volume
from cardiopytomo.ui.state import SessionState
from cardiopytomo.ui.widgets.triplanar import TriplanarViewer
from cardiopytomo.workers.qt_workers import TaskRunner

logger = logging.getLogger(__name__)
TITLE = "3 · Recorte y máscara"
AXES = ("x", "y", "z")


class CropMaskTab(QWidget):
    """Crop box (two-way: rectangle in the planes <-> spin boxes) and mask preview; confirm stores both."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        self.last_suggestion: CropSuggestion | None = None
        self.preview_mask: np.ndarray | None = None
        self.triplanar = TriplanarViewer()
        self.bound_spins: dict[str, tuple[QSpinBox, QSpinBox]] = {}
        crop = QGroupBox("Recorte (vóxeles, [desde, hasta) )")
        grid = QGridLayout(crop)
        for row, axis in enumerate(AXES):
            low, high = QSpinBox(), QSpinBox()
            for spin in (low, high):
                spin.valueChanged.connect(self._spins_edited)
            self.bound_spins[axis] = (low, high)
            grid.addWidget(QLabel(axis), row, 0)
            grid.addWidget(low, row, 1)
            grid.addWidget(QLabel("–"), row, 2)
            grid.addWidget(high, row, 3)
        self.suggest_button = QPushButton("Sugerir recorte automático")
        self.z_only_button = QPushButton("Recorte solo en Z")
        self.full_button = QPushButton("Todo el volumen")
        self.suggestion_label = QLabel()
        self.suggestion_label.setWordWrap(True)
        grid.addWidget(self.suggest_button, 3, 0, 1, 4)
        buttons = QHBoxLayout()
        buttons.addWidget(self.z_only_button)
        buttons.addWidget(self.full_button)
        grid.addLayout(buttons, 4, 0, 1, 4)
        grid.addWidget(self.suggestion_label, 5, 0, 1, 4)

        mask = QGroupBox("Máscara miocárdica (get_mask sobre el recorte)")
        form = QFormLayout(mask)
        self.lower = QDoubleSpinBox()
        self.upper = QDoubleSpinBox()
        for spin, value in ((self.lower, 0.55), (self.upper, 0.90)):
            spin.setRange(0.0, 1.01)
            spin.setSingleStep(0.01)
            spin.setDecimals(2)
            spin.setValue(value)
            spin.valueChanged.connect(self.schedule_preview)
        self.largest = QCheckBox("Solo la mayor componente conexa")
        self.largest.setChecked(True)
        self.largest.toggled.connect(self.schedule_preview)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(35)
        self.opacity.valueChanged.connect(lambda v: self.triplanar.set_mask_opacity(v / 100))
        self.mask_info = QLabel()
        self.mask_info.setWordWrap(True)
        form.addRow("Umbral inferior (× máx.):", self.lower)
        form.addRow("Umbral superior (× máx.):", self.upper)
        form.addRow(self.largest)
        form.addRow("Opacidad:", self.opacity)
        form.addRow(self.mask_info)
        self.confirm_button = QPushButton("Confirmar recorte y máscara")
        self.status = QLabel()
        self.status.setWordWrap(True)

        left = QVBoxLayout()
        left.addWidget(crop)
        left.addWidget(mask)
        left.addWidget(self.confirm_button)
        left.addWidget(self.status)
        left.addStretch(1)
        container = QWidget()
        container.setLayout(left)
        container.setMaximumWidth(380)
        layout = QHBoxLayout(self)
        layout.addWidget(container)
        layout.addWidget(self.triplanar, 1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.update_preview)
        self.suggest_button.clicked.connect(self.suggest)
        self.z_only_button.clicked.connect(self.z_only)
        self.full_button.clicked.connect(lambda: self.set_crop_box(self._full_box()))
        self.confirm_button.clicked.connect(self.confirm)
        self.triplanar.crop_changed.connect(self._crop_from_viewer)
        self.state.source_changed.connect(self.refresh)
        self.state.reconstruction_changed.connect(self.refresh)
        self.state.mask_changed.connect(self._update_status)
        self.state.smoothing_changed.connect(self.triplanar.set_display_smoothing)
        self.state.recipe_changed.connect(self._recipe_changed)
        self.refresh()

    # ------------------------------------------------------------------ crop
    def crop_box(self) -> CropBox:
        """The crop box of the spin boxes."""
        bounds = [(low.value(), high.value()) for low, high in self.bound_spins.values()]
        return CropBox(*bounds)  # type: ignore[arg-type]

    def set_crop_box(self, box: CropBox) -> None:
        """Shows a crop box in the spin boxes and the three planes, and previews the mask."""
        self._set_spins(box)
        self.triplanar.set_crop_box(box)
        self.schedule_preview()

    def suggest(self) -> CropSuggestion | None:
        """Applies ``suggest_crop`` (central slab in z + largest component + margin)."""
        if self.state.pipeline.transaxial is None:
            return None
        suggestion = self.state.pipeline.suggest_crop()
        self.last_suggestion = suggestion
        self.set_crop_box(suggestion.box)
        centre = ", ".join(f"{c:.0f}" for c in suggestion.candidate_centre_vox)
        self.suggestion_label.setText(
            f"Corazón candidato: {suggestion.candidate_voxels} vóxeles en ({centre}); búsqueda z "
            f"[{suggestion.search_z[0]}, {suggestion.search_z[1]}), margen {suggestion.margin} vóxeles."
        )
        self.triplanar.group.set_voxel(tuple(round(c) for c in suggestion.candidate_centre_vox))  # type: ignore[arg-type]
        self.window_to_crop()
        return suggestion

    def window_to_crop(self) -> None:
        """Display window 0 .. maximum inside the crop (the heart, not the hot extracardiac activity)."""
        volume = self.state.pipeline.transaxial
        if volume is None:
            return
        try:
            box = self.crop_box()
            box.validate(volume.grid.shape)
        except ValueError:
            return
        self.triplanar.set_default_levels(0.0, float(volume.array[box.slices()].max()))

    def z_only(self) -> None:
        """Keeps the current z range over the whole x-y plane (the tutorial's ``recon[:, :, z0:z1]``)."""
        box, full = self.crop_box(), self._full_box()
        self.set_crop_box(CropBox(full.x, full.y, box.z))

    def _full_box(self) -> CropBox:
        volume = self.state.pipeline.transaxial
        return CropBox.full(volume.grid.shape) if volume is not None else CropBox((0, 1), (0, 1), (0, 1))

    def _set_spins(self, box: CropBox) -> None:
        for (low, high), (lo, hi) in zip(self.bound_spins.values(), box.bounds(), strict=True):
            for spin, value in ((low, lo), (high, hi)):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)

    def _spins_edited(self) -> None:
        bounds = []
        for low, high in self.bound_spins.values():
            if high.value() <= low.value():
                return  # wait until the range is valid
            bounds.append((low.value(), high.value()))
        box = CropBox(*bounds)  # type: ignore[arg-type]
        self.triplanar.set_crop_box(box)
        self.schedule_preview()

    def _crop_from_viewer(self, box: CropBox) -> None:
        self._set_spins(box)
        self.schedule_preview()

    # ------------------------------------------------------------------ mask
    def mask_params(self) -> MaskParams:
        """The mask parameters shown."""
        return MaskParams(self.lower.value(), self.upper.value(), self.largest.isChecked())

    def set_mask_params(self, params: MaskParams) -> None:
        """Shows mask parameters (e.g. from a recipe)."""
        self.lower.setValue(params.lower)
        self.upper.setValue(params.upper)
        self.largest.setChecked(params.largest_component)

    def schedule_preview(self) -> None:
        """Previews the mask after a short pause."""
        self._timer.start()

    def update_preview(self) -> None:
        """Computes the mask of the current crop and overlays it on the whole volume."""
        volume = self.state.pipeline.transaxial
        if volume is None:
            return
        box = self.crop_box()
        try:
            box.validate(volume.grid.shape)
            mask = compute_mask(crop_volume(volume, box).array, self.mask_params())
        except ValueError as error:
            self.preview_mask = None
            self.triplanar.set_mask(None)
            self.mask_info.setStyleSheet("color: #b91c1c;")
            self.mask_info.setText(f"Máscara no válida: {error}")
            return
        full = np.zeros(volume.array.shape, dtype=np.float32)
        full[box.slices()] = mask
        self.preview_mask = mask
        self.triplanar.set_mask(full, opacity=self.opacity.value() / 100)
        count = int(mask.sum())
        self.mask_info.setStyleSheet("")
        self.mask_info.setText(f"{count} vóxeles ({100 * count / mask.size:.1f} % del recorte {box.shape}).")

    def confirm(self) -> bool:
        """Stores the crop and the mask in the session (steps 4-5 start from them); False if the mask is empty."""
        self._timer.stop()
        self.update_preview()
        if self.preview_mask is None:
            return False
        self.state.set_crop(self.crop_box())
        self.state.set_mask(self.mask_params(), self.preview_mask)
        logger.info(
            "Crop %s and mask (%d voxels) confirmed", self.crop_box().bounds(), int(self.preview_mask.sum())
        )
        return True

    def _recipe_changed(self, recipe: object) -> None:
        mask = getattr(recipe, "mask", None)
        crop = getattr(recipe, "crop", None)
        if mask is not None:
            self.set_mask_params(mask)
        volume = self.state.pipeline.transaxial
        if crop is not None and volume is not None:
            try:
                crop.validate(volume.grid.shape)
                self.set_crop_box(crop)
                self.window_to_crop()
            except ValueError:
                logger.warning("The recipe's crop does not fit this volume; keeping the current one")

    # ------------------------------------------------------------------ display
    def refresh(self) -> None:
        """Shows the transaxial volume with the session's crop (or the whole volume)."""
        volume = self.state.pipeline.transaxial
        self.setEnabled(volume is not None)
        self.triplanar.set_volume(volume)
        if volume is None:
            self.status.setText("")
            return
        for (low, high), size in zip(self.bound_spins.values(), volume.grid.shape, strict=True):
            for spin in (low, high):
                spin.blockSignals(True)
                spin.setRange(0, size)
                spin.blockSignals(False)
        self.set_mask_params(self.state.pipeline.mask_params)
        self.set_crop_box(self.state.pipeline.crop or CropBox.full(volume.grid.shape))
        if self.state.pipeline.crop is not None:
            self.window_to_crop()
        self.triplanar.set_display_smoothing(self.state.display_smoothing)
        self._update_status()

    def _update_status(self) -> None:
        pipeline = self.state.pipeline
        if pipeline.mask is not None and pipeline.crop is not None:
            self.status.setStyleSheet("color: #15803d;")
            voxels = int(pipeline.mask.sum())
            self.status.setText(f"Confirmado: recorte {pipeline.crop.bounds()}, máscara {voxels} vóxeles.")
        else:
            self.status.setStyleSheet("color: #c2410c;")
            self.status.setText("Pendiente de confirmar (necesario para el Paso 4).")
