"""Step 2: OSEM reconstruction (collimator PSF, radius of rotation, iterations, subsets, post-filter)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo import config
from cardiopytomo.core.collimator import suggest_collimator
from cardiopytomo.core.models import (
    COLLIMATOR_MANUAL,
    COLLIMATOR_NONE,
    COLLIMATOR_PRESET,
    ManualCollimator,
    ReconstructionParams,
)
from cardiopytomo.core.pipeline import ExportSelection
from cardiopytomo.core.reconstructor import build_psf, reconstruct_osem, valid_subset_counts
from cardiopytomo.ui.state import SessionState
from cardiopytomo.ui.widgets.triplanar import TriplanarViewer
from cardiopytomo.workers.qt_workers import TaskRunner, TaskSignals

logger = logging.getLogger(__name__)
TITLE = "2 · Reconstrucción"
HIGHLIGHT = "background: #fed7aa; color: #7c2d12; font-weight: bold;"


def _spin(
    low: float, high: float, value: float, step: float, decimals: int = 2, suffix: str = ""
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setSuffix(suffix)
    return spin


def parallel_collimator_codes() -> list[str]:
    """Presets first, then every other hexagonal parallel-hole code of PyTomography's table."""
    from pytomography.io.SPECT import collimators

    others = sorted(
        row["code"]
        for row in collimators()
        if row.get("kind") == "parallel"
        and row.get("hole_shape") == "hex"
        and row["code"] not in config.COLLIMATOR_PRESETS
    )
    return [*config.COLLIMATOR_PRESETS, *others]


class ReconstructTab(QWidget):
    """OSEM parameters with live PSF table, background reconstruction and transaxial preview / export."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        # --- collimator
        self.mode_preset = QRadioButton("Preset")
        self.mode_preset.setToolTip("Tabla de colimadores de PyTomography (io.SPECT.collimator_psf)")
        self.mode_manual = QRadioButton("Manual")
        self.mode_manual.setToolTip("Fórmula explícita de orificios paralelos (core/collimator.py)")
        self.mode_none = QRadioButton("Sin PSF")
        self.mode_group = QButtonGroup(self)
        for button in (self.mode_preset, self.mode_manual, self.mode_none):
            self.mode_group.addButton(button)
        self.mode_preset.setChecked(True)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(parallel_collimator_codes())
        self.preset_combo.setCurrentText(config.DEFAULT_COLLIMATOR)
        self.suggestion_label = QLabel()
        self.preset_intrinsic = _spin(0, 10, 0, 0.1, suffix=" mm")
        self.hole_diameter = _spin(0.1, 10, 1.5, 0.05, 3, " mm")
        self.hole_length = _spin(1, 100, 35, 0.5, 2, " mm")
        self.septal = _spin(0, 5, 0.16, 0.01, 3, " mm")
        self.material = QComboBox()
        self.material.addItems(["lead", "tungsten"])
        self.mu_auto = QCheckBox("μ automático (NIST)")
        self.mu_auto.setChecked(True)
        self.mu = _spin(0.01, 20, 2.834, 0.01, 4, " /mm")
        self.manual_intrinsic = _spin(0, 10, 3.9, 0.1, suffix=" mm")
        self.mediso_button = QPushButton("Cargar preset «Mediso LEHR (orientativo)»")
        self._manual_label = ""
        # --- geometry and OSEM
        self.ror_check = QCheckBox("ROR manual (mm)")
        self.ror = _spin(50, 600, config.DEFAULT_ROR_MM, 1, 1, " mm")
        self.ror_note = QLabel()
        self.ror_note.setWordWrap(True)
        self.photon_auto = QCheckBox("De la ventana")
        self.photon_auto.setChecked(True)
        self.photon = _spin(20, 600, config.DEFAULT_PHOTON_ENERGY_KEV, 0.5, 1, " keV")
        self.iterations = QSpinBox()
        self.iterations.setRange(1, 100)
        self.iterations.setValue(config.DEFAULT_N_ITERS)
        self.subsets = QSpinBox()
        self.subsets.setRange(1, 1)
        self.subset_warning = QLabel()
        self.subset_warning.setWordWrap(True)
        self.subset_buttons = QHBoxLayout()
        self.postfilter = _spin(0, 40, config.DEFAULT_POSTFILTER_FWHM_MM, 0.5, 1, " mm")
        self.psf_table = QTableWidget(0, 3)
        self.psf_table.setHorizontalHeaderLabels(["d (mm)", "σ (mm)", "FWHM (mm)"])
        self.psf_table.verticalHeader().setVisible(False)
        self.psf_table.setMinimumHeight(235)
        self.psf_table.horizontalHeader().setStretchLastSection(True)
        self.psf_note = QLabel()
        self.run_button = QPushButton("Reconstruir")
        self.export_button = QPushButton("Exportar transaxial (DICOM + NIfTI)…")
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.triplanar = TriplanarViewer()
        self._psf_timer = QTimer(self)
        self._psf_timer.setSingleShot(True)
        self._psf_timer.setInterval(150)
        self._psf_timer.timeout.connect(self.update_psf_table)

        collimator = QGroupBox("Colimador (PSF)")
        collimator_form = QFormLayout(collimator)
        modes = QHBoxLayout()
        for button in (self.mode_preset, self.mode_manual, self.mode_none):
            modes.addWidget(button)
        collimator_form.addRow(modes)
        collimator_form.addRow("Preset:", self.preset_combo)
        collimator_form.addRow("", self.suggestion_label)
        collimator_form.addRow("FWHM intrínseca a 140 keV:", self.preset_intrinsic)
        self.manual_box = QGroupBox("Colimador manual")
        manual_form = QFormLayout(self.manual_box)
        manual_form.addRow(self.mediso_button)
        manual_form.addRow("Diámetro del agujero D:", self.hole_diameter)
        manual_form.addRow("Longitud del agujero L:", self.hole_length)
        manual_form.addRow("Septo (registro):", self.septal)
        manual_form.addRow("Material:", self.material)
        mu_row = QHBoxLayout()
        mu_row.addWidget(self.mu_auto)
        mu_row.addWidget(self.mu)
        manual_form.addRow("μ del septo:", mu_row)
        manual_form.addRow("FWHM intrínseca a 140 keV:", self.manual_intrinsic)
        osem = QGroupBox("Geometría y OSEM")
        osem_form = QFormLayout(osem)
        ror_row = QHBoxLayout()
        ror_row.addWidget(self.ror_check)
        ror_row.addWidget(self.ror)
        osem_form.addRow(ror_row)
        osem_form.addRow(self.ror_note)
        photon_row = QHBoxLayout()
        photon_row.addWidget(self.photon_auto)
        photon_row.addWidget(self.photon)
        osem_form.addRow("Energía del fotón:", photon_row)
        osem_form.addRow("Iteraciones:", self.iterations)
        osem_form.addRow("Subconjuntos:", self.subsets)
        osem_form.addRow(self.subset_warning)
        osem_form.addRow(self.subset_buttons)
        osem_form.addRow("Filtro gaussiano (FWHM, 0 = no):", self.postfilter)
        psf = QGroupBox("PSF σ(d) en vivo (distancia a la cara del colimador)")
        psf_layout = QVBoxLayout(psf)
        psf_layout.addWidget(self.psf_table)
        psf_layout.addWidget(self.psf_note)
        left = QVBoxLayout()
        left.addWidget(collimator)
        left.addWidget(self.manual_box)
        left.addWidget(osem)
        left.addWidget(psf)
        actions = QHBoxLayout()
        actions.addWidget(self.run_button)
        actions.addWidget(self.export_button)
        left.addLayout(actions)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.summary)
        right.addWidget(self.triplanar, 1)
        layout = QHBoxLayout(self)
        container = QWidget()
        container.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(container)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(500)
        scroll.setMaximumWidth(540)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)

        for widget in (self.mode_preset, self.mode_manual, self.mode_none, self.mu_auto, self.photon_auto):
            widget.toggled.connect(self._changed)
        for widget in (self.preset_combo, self.material):
            widget.currentTextChanged.connect(self._changed)
        for widget in (
            self.preset_intrinsic, self.hole_diameter, self.hole_length, self.septal, self.mu, self.manual_intrinsic,
            self.photon,
        ):  # fmt: skip
            widget.valueChanged.connect(self._changed)
        self.subsets.valueChanged.connect(self._update_subset_warning)
        self.mediso_button.clicked.connect(self.load_mediso_preset)
        self.run_button.clicked.connect(self.run)
        self.export_button.clicked.connect(self._export_dialog)
        self.state.recipe_changed.connect(self._recipe_changed)
        self.state.source_changed.connect(self.refresh)
        self.state.reconstruction_changed.connect(self._show_reconstruction)
        self.state.smoothing_changed.connect(self.triplanar.set_display_smoothing)
        self.runner.busy_changed.connect(lambda busy: self._update_buttons(busy))
        self.refresh()

    # ------------------------------------------------------------------ parameters
    def params(self) -> ReconstructionParams:
        """The parameters shown (device from the toolbar selector)."""
        if self.mode_preset.isChecked():
            mode = COLLIMATOR_PRESET
        else:
            mode = COLLIMATOR_MANUAL if self.mode_manual.isChecked() else COLLIMATOR_NONE
        manual = ManualCollimator(
            hole_diameter_mm=self.hole_diameter.value(),
            hole_length_mm=self.hole_length.value(),
            septal_thickness_mm=self.septal.value(),
            material=self.material.currentText(),
            septal_mu_per_mm=None if self.mu_auto.isChecked() else self.mu.value(),
            intrinsic_fwhm_140kev_mm=self.manual_intrinsic.value(),
            label=self._manual_label,
        )
        return ReconstructionParams(
            energy_window=self.state.pipeline.reconstruction_params.energy_window,
            collimator_mode=mode,
            collimator_code=self.preset_combo.currentText(),
            intrinsic_fwhm_140kev_mm=self.preset_intrinsic.value(),
            manual_collimator=manual if mode == COLLIMATOR_MANUAL else None,
            photon_energy_kev=None if self.photon_auto.isChecked() else self.photon.value(),
            n_iters=self.iterations.value(),
            n_subsets=self.subsets.value(),
            postfilter_fwhm_mm=self.postfilter.value(),
            ror_override_mm=self.ror.value() if self.ror_check.isChecked() else None,
            device=self.state.device,
        )

    def set_params(self, params: ReconstructionParams) -> None:
        """Shows parameters (e.g. from a recipe)."""
        {COLLIMATOR_PRESET: self.mode_preset, COLLIMATOR_MANUAL: self.mode_manual}.get(
            params.collimator_mode, self.mode_none
        ).setChecked(True)
        self.preset_combo.setCurrentText(params.collimator_code)
        self.preset_intrinsic.setValue(params.intrinsic_fwhm_140kev_mm)
        if params.manual_collimator is not None:
            self._show_manual(params.manual_collimator)
        self.photon_auto.setChecked(params.photon_energy_kev is None)
        if params.photon_energy_kev is not None:
            self.photon.setValue(params.photon_energy_kev)
        self.iterations.setValue(params.n_iters)
        self.subsets.setValue(params.n_subsets)
        self.postfilter.setValue(params.postfilter_fwhm_mm)
        self.ror_check.setChecked(params.ror_override_mm is not None)
        if params.ror_override_mm is not None:
            self.ror.setValue(params.ror_override_mm)

    def _recipe_changed(self, recipe: object) -> None:
        params = getattr(recipe, "reconstruction", None)
        if params is not None:
            self.set_params(params)

    def load_mediso_preset(self) -> None:
        """Fills the manual collimator with the indicative Mediso LEHR values and selects the manual mode."""
        self._show_manual(ManualCollimator.from_preset(config.DEFAULT_MANUAL_COLLIMATOR))
        self.mode_manual.setChecked(True)

    def _show_manual(self, collimator: ManualCollimator) -> None:
        self._manual_label = collimator.label
        self.hole_diameter.setValue(collimator.hole_diameter_mm)
        self.hole_length.setValue(collimator.hole_length_mm)
        self.septal.setValue(collimator.septal_thickness_mm)
        self.material.setCurrentText(collimator.material)
        self.mu_auto.setChecked(collimator.septal_mu_per_mm is None)
        if collimator.septal_mu_per_mm is not None:
            self.mu.setValue(collimator.septal_mu_per_mm)
        self.manual_intrinsic.setValue(collimator.intrinsic_fwhm_140kev_mm)

    # ------------------------------------------------------------------ actions
    def run(self) -> TaskSignals | None:
        """Reconstructs in the background."""
        study = self.state.pipeline.study
        if study is None:
            return None
        params = self.params()
        try:
            signals = self.runner.submit("Reconstrucción OSEM", reconstruct_osem, study=study, params=params)
        except RuntimeError as error:
            logger.warning("%s", error)
            return None
        signals.finished.connect(self.state.set_reconstruction)
        return signals

    def export_transaxial(self, folder: str | Path) -> TaskSignals | None:
        """Exports the transaxial reconstruction (DICOM + NIfTI + manifest) in the background."""
        if self.state.pipeline.transaxial is None:
            return None
        selection = ExportSelection(
            dicom_transaxial=True, nifti_transaxial=True, dicom_reoriented=False, nifti_reoriented=False,
            tiff_axes=False, mosaic_png=False, mosaic_svg=False, manifest=True,
        )  # fmt: skip
        try:
            signals = self.runner.submit(
                "Exportar transaxial", self.state.pipeline.export, folder=Path(folder), selection=selection
            )
        except RuntimeError as error:
            logger.warning("%s", error)
            return None
        signals.finished.connect(self._exported)
        return signals

    def _exported(self, records: list) -> None:
        self.summary.setText(
            f"{self.summary.text()}\nExportados {len(records)} archivo(s), verificados al releer."
        )

    def _export_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Carpeta de exportación")
        if folder:
            self.export_transaxial(folder)

    # ------------------------------------------------------------------ display
    def refresh(self) -> None:
        """Adapts the form to the loaded study (suggested collimator, ROR, subsets)."""
        study = self.state.pipeline.study
        self.setEnabled(study is not None)
        if study is None:
            self.suggestion_label.setText("")
            self.ror_note.setText("")
            self.triplanar.set_volume(self.state.pipeline.transaxial)
            return
        acquisition = study.acquisition
        suggestion = suggest_collimator(acquisition.manufacturer, acquisition.collimator_name)
        if suggestion:
            self.preset_combo.setCurrentText(suggestion)
            self.mode_preset.setChecked(True)
            self.suggestion_label.setText(
                f"Sugerido: <b>{suggestion}</b> ({acquisition.manufacturer} + {acquisition.collimator_name})"
            )
        else:
            self.suggestion_label.setText(f"Colimador del archivo: {acquisition.collimator_name or '—'}")
        geometry = study.geometry
        if geometry.radii_source == "filled":
            self.ror_check.setChecked(True)
            self.ror.setValue(float(geometry.radii_mm[0]))
            self.ror.setStyleSheet(HIGHLIGHT)
            self.ror_note.setStyleSheet(HIGHLIGHT)
            self.ror_note.setText(
                "La cabecera trae RadialPosition = 0: el ROR no se conoce. Introduce el radio real si lo sabes "
                f"(se usa {geometry.radii_mm[0]:.0f} mm por defecto)."
            )
        else:
            self.ror_check.setChecked(False)
            self.ror.setStyleSheet("")
            self.ror_note.setStyleSheet("")
            self.ror_note.setText(
                f"Radios de la cabecera: {geometry.radii_mm.min():.1f}–{geometry.radii_mm.max():.1f} mm."
            )
        n_views = geometry.n_views
        self.subsets.setRange(1, n_views)
        if n_views % self.subsets.value() or self.subsets.value() == 1:
            self.subsets.setValue(config.DEFAULT_N_SUBSETS if n_views % config.DEFAULT_N_SUBSETS == 0 else 1)
        self._update_subset_warning()
        self._changed()
        self._show_reconstruction()

    def update_psf_table(self) -> None:
        """Recomputes σ(d) of the current collimator (explicit, from the same code as the reconstruction)."""
        study = self.state.pipeline.study
        params = self.params()
        energy = params.photon_energy_kev
        if energy is None:
            windows = study.acquisition.energy_windows if study is not None else ()
            energy = (
                windows[params.energy_window].photon_energy_kev
                if windows
                else config.DEFAULT_PHOTON_ENERGY_KEV
            )
        try:
            psf_meta, info = build_psf(params, energy)
        except (ValueError, KeyError) as error:
            self.psf_table.setRowCount(0)
            self.psf_note.setText(f"PSF no válida: {error}")
            return
        if psf_meta is None:
            self.psf_table.setRowCount(0)
            self.psf_note.setText("Sin modelado de PSF.")
            return
        rows = info["sigma_table"]
        self.psf_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for column, key in enumerate(("distance_mm", "sigma_mm", "fwhm_mm")):
                self.psf_table.setItem(index, column, QTableWidgetItem(f"{row[key]:.2f}"))
        extra = ""
        if "effective_length_mm" in info:
            extra = f", L_eff {info['effective_length_mm']:.2f} mm, μ {info['septal_mu_per_mm']:.3f}/mm"
        self.psf_note.setText(f"{energy:.1f} keV{extra}")

    def _changed(self, *_: Any) -> None:
        self.manual_box.setEnabled(self.mode_manual.isChecked())
        self.preset_combo.setEnabled(self.mode_preset.isChecked())
        self.preset_intrinsic.setEnabled(self.mode_preset.isChecked())
        self.mu.setEnabled(not self.mu_auto.isChecked())
        self.photon.setEnabled(not self.photon_auto.isChecked())
        self._psf_timer.start()

    def _update_subset_warning(self) -> None:
        study = self.state.pipeline.study
        while self.subset_buttons.count():
            item = self.subset_buttons.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if study is None:
            self.subset_warning.setText("")
            return
        n_views, subsets = study.geometry.n_views, self.subsets.value()
        if n_views % subsets == 0:
            self.subset_warning.setStyleSheet("")
            self.subset_warning.setText(
                f"{n_views} vistas / {subsets} = {n_views // subsets} vistas por subconjunto."
            )
            return
        valid = [d for d in valid_subset_counts(n_views) if 2 <= d <= 16]
        self.subset_warning.setStyleSheet(HIGHLIGHT)
        self.subset_warning.setText(
            f"{subsets} no divide las {n_views} vistas: subconjuntos desiguales. Divisores válidos:"
        )
        for value in valid:
            button = QPushButton(str(value))
            button.setObjectName(f"subset_{value}")
            button.clicked.connect(lambda _=False, v=value: self.subsets.setValue(v))
            self.subset_buttons.addWidget(button)

    def _show_reconstruction(self) -> None:
        pipeline = self.state.pipeline
        result = pipeline.reconstruction
        self.triplanar.set_volume(pipeline.transaxial)
        self.triplanar.set_display_smoothing(self.state.display_smoothing)
        if result is None:
            self.summary.setText("Sin reconstrucción." if pipeline.study is not None else "")
        else:
            p = result.params
            psf = p.collimator_code if p.collimator_mode == COLLIMATOR_PRESET else p.collimator_mode
            self.summary.setText(
                f"OSEM {p.n_iters} it × {p.n_subsets} ss, PSF {psf}, {result.photon_energy_kev:.1f} keV, ROR "
                f"{result.radii_used_mm[0]:.0f}–{result.radii_used_mm[1]:.0f} mm, filtro {p.postfilter_fwhm_mm:g} mm, "
                f"{result.elapsed_s:.1f} s en {result.device}."
            )
        self._update_buttons(self.runner.is_busy)

    def _update_buttons(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.state.pipeline.study is not None)
        self.export_button.setEnabled(not busy and self.state.pipeline.transaxial is not None)
