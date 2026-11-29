"""Step 1: import (NM projections, reconstructed volume or synthetic phantom) and projection QC."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo import config
from cardiopytomo.core.dicom_loader import load_projections, load_volume
from cardiopytomo.core.display import acquisition_order, projection_stack, sinogram_stack
from cardiopytomo.core.models import LOADER_FALLBACK, ProjectionOrientation
from cardiopytomo.core.synthetic_phantom import make_phantom_study
from cardiopytomo.ui.state import SessionState
from cardiopytomo.ui.widgets.report_panel import LoadReportPanel
from cardiopytomo.ui.widgets.slice_viewer import SliceViewer
from cardiopytomo.workers.qt_workers import TaskRunner, TaskSignals

logger = logging.getLogger(__name__)
TITLE = "1 · Importación"
VIEW_NAMES = {45.0: "OAD 45°", 0.0: "anterior", 315.0: "OAI 45°", 270.0: "lateral izq.", 225.0: "OPI 45°"}


class ImportTab(QWidget):
    """Loads the source of the pipeline and shows the projections for quality control."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        self._last_path: Path | None = None
        self._beta: np.ndarray | None = None

        self.projections_button = QPushButton("Abrir proyecciones DICOM…")
        self.volume_button = QPushButton("Abrir volumen reconstruido…")
        self.folder_button = QPushButton("Abrir serie DICOM (carpeta)…")
        self.phantom_button = QPushButton("Fantoma sintético (demo)")
        self.report = LoadReportPanel()
        self.flip_r = QCheckBox("Invertir r (columnas)")
        self.flip_z = QCheckBox("Invertir z (fila 0 = craneal)")
        self.reload_button = QPushButton("Recargar con esta orientación")
        self.orientation_note = QLabel()
        self.orientation_note.setWordWrap(True)
        self.window_combo = QComboBox()
        self.cine = SliceViewer("Proyecciones (cine, orden de adquisición)")
        self.play_button = QPushButton("▶ Reproducir")
        self.play_button.setCheckable(True)
        self.fps = QSpinBox()
        self.fps.setRange(1, 30)
        self.fps.setValue(8)
        self.fps.setSuffix(" fps")
        self.angle_label = QLabel()
        self.sinogram = SliceViewer("Sinograma (fila de proyección)")
        self.timer = QTimer(self)

        buttons = QHBoxLayout()
        for button in (self.projections_button, self.folder_button, self.volume_button, self.phantom_button):
            buttons.addWidget(button)
        orientation = QGroupBox("Orientación de las proyecciones (lector alternativo, sin IOP)")
        orientation_layout = QVBoxLayout(orientation)
        flips = QHBoxLayout()
        flips.addWidget(self.flip_r)
        flips.addWidget(self.flip_z)
        flips.addWidget(self.reload_button)
        orientation_layout.addLayout(flips)
        orientation_layout.addWidget(self.orientation_note)
        form = QFormLayout()
        form.addRow("Ventana energética (fotopico):", self.window_combo)
        left = QVBoxLayout()
        left.addLayout(buttons)
        left.addWidget(self.report, 1)
        left.addWidget(orientation)
        left.addLayout(form)
        cine_controls = QHBoxLayout()
        cine_controls.addWidget(self.play_button)
        cine_controls.addWidget(self.fps)
        cine_controls.addWidget(self.angle_label, 1)
        right = QVBoxLayout()
        right.addWidget(self.cine, 3)
        right.addLayout(cine_controls)
        right.addWidget(self.sinogram, 2)
        layout = QHBoxLayout(self)
        layout.addLayout(left, 1)
        layout.addLayout(right, 1)

        self.projections_button.clicked.connect(self._projections_dialog)
        self.folder_button.clicked.connect(self._folder_dialog)
        self.volume_button.clicked.connect(self._volume_dialog)
        self.phantom_button.clicked.connect(self.load_phantom)
        self.reload_button.clicked.connect(self.reload_with_orientation)
        self.window_combo.currentIndexChanged.connect(self._window_selected)
        self.play_button.toggled.connect(self._play)
        self.fps.valueChanged.connect(lambda fps: self.timer.setInterval(round(1000 / fps)))
        self.timer.setInterval(round(1000 / self.fps.value()))
        self.timer.timeout.connect(self.step_cine)
        self.cine.sigSliceChanged.connect(self._update_angle_label)
        self.state.source_changed.connect(self.refresh)
        self.state.smoothing_changed.connect(self._smoothing)
        self.runner.busy_changed.connect(self._busy)
        self.refresh()

    # ------------------------------------------------------------------ loading (also used by tests and menus)
    def open_projections(
        self, path: str | Path, orientation: ProjectionOrientation | None = None
    ) -> TaskSignals | None:
        """Loads NM projections in the background."""
        self._last_path = Path(path)
        signals = self._submit(
            "Cargar proyecciones",
            load_projections,
            path=self._last_path,
            ror_mm=config.DEFAULT_ROR_MM,
            orientation=orientation,
        )
        if signals is not None:
            signals.finished.connect(lambda study: self.state.set_study(study, self._last_path))
        return signals

    def open_volume(self, path: str | Path) -> TaskSignals | None:
        """Loads an already reconstructed volume (DICOM file or folder, NIfTI) in the background."""
        self._last_path = Path(path)
        signals = self._submit("Cargar volumen", load_volume, path=self._last_path)
        if signals is not None:
            signals.finished.connect(lambda volume: self.state.set_source_volume(volume, self._last_path))
        return signals

    def load_phantom(self) -> TaskSignals | None:
        """Loads the synthetic phantom study (demo, no files)."""
        self._last_path = None
        signals = self._submit("Fantoma sintético", make_phantom_study)
        if signals is not None:
            signals.finished.connect(lambda result: self.state.set_study(result[0], None))
        return signals

    def reload_with_orientation(self) -> TaskSignals | None:
        """Reloads the current file with the orientation of the check boxes (fallback reader)."""
        if self._last_path is None:
            return None
        orientation = ProjectionOrientation(self.flip_r.isChecked(), self.flip_z.isChecked())
        return self.open_projections(self._last_path, orientation)

    def _submit(self, name: str, fn: Any, **kwargs: Any) -> TaskSignals | None:
        try:
            return self.runner.submit(name, fn, **kwargs)
        except RuntimeError as error:
            logger.warning("%s", error)
            return None

    def _projections_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Proyecciones NM", "", "DICOM (*.dcm *.DCM *);;Todos (*)")
        if path:
            self.open_projections(path)

    def _folder_dialog(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Serie DICOM reconstruida")
        if path:
            self.open_volume(path)

    def _volume_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Volumen reconstruido", "", "Volúmenes (*.nii *.nii.gz *.dcm *.nrrd *);;Todos (*)"
        )
        if path:
            self.open_volume(path)

    # ------------------------------------------------------------------ display
    def refresh(self) -> None:
        """Shows the current source."""
        self.timer.stop()
        self.play_button.setChecked(False)
        pipeline = self.state.pipeline
        study, volume = pipeline.study, pipeline.source_volume
        self.window_combo.blockSignals(True)
        self.window_combo.clear()
        self._beta = None
        if study is not None:
            self.report.show_study(study)
            acquisition = study.acquisition
            for index, window in enumerate(acquisition.energy_windows or ()):
                ranges = ", ".join(f"{lo:g}-{hi:g}" for lo, hi in window.ranges_kev)
                self.window_combo.addItem(f"[{index}] {window.name} {ranges} keV", index)
            self.window_combo.setCurrentIndex(pipeline.reconstruction_params.energy_window)
            order = acquisition_order(
                study.geometry.angles_deg,
                acquisition.start_angles_deg,
                acquisition.angular_step_deg,
                acquisition.views_per_detector,
                acquisition.rotation_direction,
            )
            self._beta = np.asarray(study.geometry.angles_deg)[order]
            window = study.window(pipeline.reconstruction_params.energy_window)
            dr, dz = study.geometry.pixel_size_mm
            self.cine.set_stack(projection_stack(window, order), (dz, dr), 1.0, ("S", "I", "", ""))
            self.sinogram.set_stack(sinogram_stack(window, order), (1.0, 1.0), dz, ("", "", "", ""))
            self.cine.set_slice(0)
            self._update_angle_label(0)
            self._update_orientation_controls(study)
        elif volume is not None:
            self.report.show_volume(volume)
            self._clear_projections("Volumen reconstruido: no hay proyecciones que revisar.")
        else:
            self.report.clear_report()
            self._clear_projections("")
        self.window_combo.blockSignals(False)
        self.play_button.setEnabled(study is not None)

    def _update_orientation_controls(self, study: Any) -> None:
        fallback = study.report.reader == LOADER_FALLBACK and self._last_path is not None
        orientation = study.orientation or ProjectionOrientation(False, False)
        self.flip_r.setChecked(orientation.flip_r)
        self.flip_z.setChecked(orientation.flip_z)
        for widget in (self.flip_r, self.flip_z, self.reload_button):
            widget.setEnabled(fallback)
        if fallback:
            self.orientation_note.setText(
                "Sin ImageOrientationPatient: orientación asumida (validada para Mediso InterViewXP FFS). "
                "Cámbiala y recarga si las proyecciones no muestran la cabeza arriba."
            )
        elif study.report.reader == "synthetic_phantom":
            self.orientation_note.setText("Fantoma sintético: orientación conocida.")
        else:
            self.orientation_note.setText("La orientación la fija la ImageOrientationPatient del archivo.")

    def _clear_projections(self, note: str) -> None:
        self.cine.clear()
        self.sinogram.clear()
        self.angle_label.setText("")
        for widget in (self.flip_r, self.flip_z, self.reload_button):
            widget.setEnabled(False)
        self.orientation_note.setText(note)

    def step_cine(self) -> None:
        """Next projection (wraps around)."""
        if self.cine.n_slices:
            self.cine.set_slice((self.cine.slice_index + 1) % self.cine.n_slices)

    def _play(self, playing: bool) -> None:
        self.play_button.setText("⏸ Pausa" if playing else "▶ Reproducir")
        if playing:
            self.timer.start()
        else:
            self.timer.stop()

    def _update_angle_label(self, index: int) -> None:
        if self._beta is None or not 0 <= index < len(self._beta):
            return
        beta = float(self._beta[index]) % 360
        name = VIEW_NAMES.get(round(beta, 3), "")
        self.angle_label.setText(f"vista {index + 1}/{len(self._beta)} · β = {beta:.2f}° {name}")

    def _window_selected(self, index: int) -> None:
        pipeline = self.state.pipeline
        if index < 0 or pipeline.study is None or pipeline.reconstruction_params.energy_window == index:
            return
        pipeline.reconstruction_params = dataclasses.replace(
            pipeline.reconstruction_params, energy_window=index
        )
        self.refresh()

    def _smoothing(self, enabled: bool) -> None:
        for viewer in (self.cine, self.sinogram):
            viewer.set_display_smoothing(enabled)

    def _busy(self, busy: bool) -> None:
        for button in (self.projections_button, self.volume_button, self.folder_button, self.phantom_button):
            button.setEnabled(not busy)
        self.reload_button.setEnabled(not busy and self.flip_r.isEnabled())
