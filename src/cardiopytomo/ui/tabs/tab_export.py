"""Step 5: EJEC / ELV / ELH review strip and selectable, verified export (plus the JSON recipe)."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo.core.models import ExportRecord
from cardiopytomo.core.pipeline import ExportSelection
from cardiopytomo.ui.state import SessionState
from cardiopytomo.ui.widgets.cardiac_strip import CardiacStripWidget
from cardiopytomo.workers.qt_workers import TaskRunner, TaskSignals

logger = logging.getLogger(__name__)
TITLE = "5 · Ejes y exportación"
OPTIONS = (
    ("dicom_transaxial", "DICOM transaxial", False),
    ("nifti_transaxial", "NIfTI transaxial (.nii.gz)", False),
    ("dicom_reoriented", "DICOM reorientado (EJEC_SA)", True),
    ("nifti_reoriented", "NIfTI reorientado (EJEC_SA.nii.gz)", True),
    ("tiff_axes", "TIFF float32 por eje (EJEC/ELV/ELH)", True),
    ("mosaic_png", "Mosaico PNG", True),
    ("mosaic_svg", "Mosaico SVG", False),
    ("manifest", "pipeline_manifest.json", True),
)


class ExportTab(QWidget):
    """Review strip (LUT ``Cool``, common scale, visual smoothing) and export with re-read checks."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        self.records: list[ExportRecord] = []
        self.strip = CardiacStripWidget()
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("Carpeta de destino")
        self.folder_button = QPushButton("Elegir…")
        self.options = {key: QCheckBox(text) for key, text, _ in OPTIONS}
        for key, _, default in OPTIONS:
            self.options[key].setChecked(default)
        self.export_button = QPushButton("Exportar")
        self.recipe_button = QPushButton("Guardar receta JSON…")
        self.results = QTableWidget(0, 3)
        self.results.setHorizontalHeaderLabels(["Tipo", "Archivo", "Verificación al releer"])
        self.results.horizontalHeader().setStretchLastSection(True)
        self.results.verticalHeader().setVisible(False)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        box = QGroupBox("Exportación (cada archivo se verifica al releerlo)")
        grid = QGridLayout(box)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(self.folder_button)
        grid.addLayout(folder_row, 0, 0, 1, 2)
        for index, (key, _, _) in enumerate(OPTIONS):
            grid.addWidget(self.options[key], 1 + index // 2, index % 2)
        note = QLabel(
            "El suavizado visual solo afecta al mosaico; DICOM, NIfTI y TIFF guardan los valores sin interpolar."
        )
        note.setWordWrap(True)
        grid.addWidget(note, 6, 0, 1, 2)
        buttons = QHBoxLayout()
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.recipe_button)
        grid.addLayout(buttons, 7, 0, 1, 2)
        side = QVBoxLayout()
        side.addWidget(box)
        side.addWidget(self.results, 1)
        side.addWidget(self.summary)
        container = QWidget()
        container.setLayout(side)
        container.setMinimumWidth(430)
        container.setMaximumWidth(520)
        layout = QHBoxLayout(self)
        layout.addWidget(self.strip, 1)
        layout.addWidget(container)

        self.folder_button.clicked.connect(self._folder_dialog)
        self.export_button.clicked.connect(self.export)
        self.recipe_button.clicked.connect(self._recipe_dialog)
        self.strip.smooth_check.toggled.connect(lambda on: setattr(self.state, "display_smoothing", on))
        self.state.smoothing_changed.connect(self.strip.set_display_smoothing)
        self.state.reorientation_changed.connect(self.refresh)
        self.runner.busy_changed.connect(lambda busy: self._update_buttons(busy))
        self.refresh()

    def selection(self) -> ExportSelection:
        """What to export, with the strip's slices, LUT, scale and smoothing for the mosaic."""
        flags = {key: self.options[key].isChecked() for key, _, _ in OPTIONS}
        return ExportSelection(
            **flags,
            lut=self.strip.lut,
            smooth_mosaic=self.strip.display_smoothing,
            slice_indices=self.strip.indices(),
            levels=self.strip.levels,
        )

    def export(self, folder: str | Path | None = None) -> TaskSignals | None:
        """Exports the selection in the background and lists every file with its checks."""
        target = (
            Path(folder)
            if folder
            else Path(self.folder.text().strip())
            if self.folder.text().strip()
            else None
        )
        if target is None or self.state.pipeline.reorientation is None:
            self.summary.setText(
                "Elige una carpeta de destino." if target is None else "Aplica la reorientación (Paso 4)."
            )
            return None
        self.folder.setText(str(target))
        try:
            signals = self.runner.submit(
                "Exportar", self.state.pipeline.export, folder=target, selection=self.selection()
            )
        except RuntimeError as error:
            logger.warning("%s", error)
            return None
        signals.finished.connect(self.show_records)
        signals.failed.connect(lambda message, _tb: self.summary.setText(f"Error de exportación: {message}"))
        return signals

    def save_recipe(self, path: str | Path) -> ExportRecord | None:
        """Writes the JSON recipe (the manifest of the steps done)."""
        if self.state.pipeline.reorientation is None:
            return None
        record = self.state.pipeline.write_recipe(path)
        self.summary.setText(f"Receta guardada: {Path(record.path).name} ({record.checks[0][1]}).")
        return record

    def show_records(self, records: list[ExportRecord]) -> None:
        """Fills the results table (green when every check passed)."""
        self.records = list(records)
        self.results.setRowCount(len(records))
        failed = 0
        for row, record in enumerate(records):
            ok = all(status.startswith("ok") for _, status in record.checks)
            failed += not ok
            passed = sum(status.startswith("ok") for _, status in record.checks)
            cells = [record.kind, Path(record.path).name, f"{passed}/{len(record.checks)} correctas"]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip("\n".join(f"{name}: {status}" for name, status in record.checks))
                if column == 2:
                    item.setForeground(QColor("#15803d" if ok else "#b91c1c"))
                self.results.setItem(row, column, item)
        self.results.resizeColumnsToContents()
        self.summary.setText(
            f"{len(records)} archivo(s) exportados y verificados."
            if not failed
            else f"{failed} archivo(s) con fallos."
        )

    def refresh(self) -> None:
        """Shows the reoriented views (keeping the strip's ranges when the shapes do not change)."""
        views = self.state.pipeline.views
        previous = self.strip.views
        same = (
            previous is not None
            and views is not None
            and all(previous.stacks()[n].shape == views.stacks()[n].shape for n in ("sa", "vla", "hla"))
        )
        self.strip.set_views(views, keep_ranges=same)
        self.strip.set_display_smoothing(self.state.display_smoothing)
        self.setEnabled(views is not None)
        self._update_buttons(self.runner.is_busy)

    def _update_buttons(self, busy: bool) -> None:
        ready = self.state.pipeline.reorientation is not None
        self.export_button.setEnabled(ready and not busy)
        self.recipe_button.setEnabled(ready and not busy)

    def _folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Carpeta de exportación")
        if folder:
            self.folder.setText(folder)

    def _recipe_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar receta", "receta_cardiopytomo.json", "Receta JSON (*.json)"
        )
        if path:
            self.save_recipe(path)
