"""Step 4: cardiac reorientation (automatic estimate, apex arrows A and S, ASNC preview, circular mask)."""

from __future__ import annotations

import dataclasses
import logging
import re

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo import config
from cardiopytomo.core.models import AngleEstimate, AngleSearch, CardiacViews, ReorientationParams
from cardiopytomo.core.reorienter import (
    METHOD_PRINCIPAL_AXIS,
    METHOD_TUTORIAL,
    cardiac_views,
    reorient,
    rotate_volume,
    shift_volume,
)
from cardiopytomo.ui.state import SessionState
from cardiopytomo.ui.widgets.overlays import bind_angle_spinbox
from cardiopytomo.ui.widgets.slice_viewer import SliceViewer
from cardiopytomo.workers.qt_workers import TaskRunner

logger = logging.getLogger(__name__)
TITLE = "4 · Reorientación"
ASNC_SHORT = {
    "anterior": "ANT",
    "inferior": "INF",
    "septal": "SEP",
    "lateral": "LAT",
    "apex": "ÁPEX",
    "base": "BASE",
}
BADGE = {
    "ok": "background:#15803d; color:white; padding:3px; font-weight:bold;",
    "warn": "background:#c2410c; color:white; padding:3px; font-weight:bold;",
    "bad": "background:#b91c1c; color:white; padding:3px; font-weight:bold;",
    "manual": "background:#1d4ed8; color:white; padding:3px; font-weight:bold;",
}
VERY_ISOTROPIC = 1.2


def translate_note(note: str) -> str:
    """Spanish text of the estimator's notes (``core`` messages stay in English, the UI is in Spanish)."""
    if note.startswith("axial angle on a boundary"):
        return "Ángulo axial en un extremo del rango de búsqueda: el mínimo puede estar fuera. Revísalo."
    if note.startswith("sagittal angle on a boundary"):
        return "Ángulo sagital en un extremo del rango de búsqueda: el mínimo puede estar fuera. Revísalo."
    match = re.match(r"filled ventricle nearly isotropic \(eigenvalue ratio ([\d.]+) < ([\d.]+)\)", note)
    if match:
        return f"VI relleno casi isótropo (cociente {match.group(1)} < {match.group(2)}): revisa los ángulos a mano."
    return note


def wrap_delta(angle: float) -> float:
    """An angle difference in (-180, 180] degrees."""
    delta = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if delta == -180.0 else delta


def show_views(viewers: dict[str, SliceViewer], views: CardiacViews) -> None:
    """Shows SA / VLA / HLA stacks with their ASNC labels, keeping the current slices when shapes match."""
    for name, viewer in viewers.items():
        stack = views.stacks()[name]
        labels = views.orientation[name]
        order = [part.strip() for part in labels["order"].split("->")]
        same = viewer.volume_shape == stack.shape
        viewer.set_stack(
            stack,
            views.pixel_size_mm[name],
            views.slice_spacing_mm[name],
            tuple(ASNC_SHORT[labels[k]] for k in ("top", "bottom", "left", "right")),  # type: ignore[arg-type]
            tuple(ASNC_SHORT.get(o, o) for o in order),  # type: ignore[arg-type]
            slice_index=viewer.slice_index if same else None,
            reset=not same,
        )


class ReorientTab(QWidget):
    """Automatic estimate + manual adjustment of the two ``rotate_object`` angles, with immediate preview."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        self.estimate: AngleEstimate | None = None
        self.preview_views: CardiacViews | None = None
        self._pending: ReorientationParams | None = None
        self._shifted: np.ndarray | None = None
        self._loading = False

        # --- method
        self.method_pa = QRadioButton("principal_axis (VI relleno)")
        self.method_tutorial = QRadioButton("tutorial (get_angle)")
        self.method_manual = QRadioButton("Manual")
        self.method_group = QButtonGroup(self)
        for button in (self.method_pa, self.method_tutorial, self.method_manual):
            self.method_group.addButton(button)
        self.method_pa.setChecked(True)
        self.auto_slices = QCheckBox("Cortes en el centro de masas de la máscara")
        self.auto_slices.setChecked(True)
        self.axial_slice, self.sagittal_slice = QSpinBox(), QSpinBox()
        self.axial_search = [QDoubleSpinBox(), QDoubleSpinBox(), QSpinBox()]
        self.sagittal_search = [QDoubleSpinBox(), QDoubleSpinBox(), QSpinBox()]
        for spins, defaults in (
            (self.axial_search, config.DEFAULT_AXIAL_ANGLE_SEARCH),
            (self.sagittal_search, config.DEFAULT_SAGITTAL_ANGLE_SEARCH),
        ):
            for spin in spins[:2]:
                spin.setRange(-360.0, 720.0)
                spin.setDecimals(1)
            spins[2].setRange(2, 2000)
            for spin, value in zip(spins, defaults, strict=True):
                spin.setValue(value)
        self.estimate_button = QPushButton("Estimar de nuevo")
        self.badge = QLabel()
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        # --- angles
        self.axial_spin, self.sagittal_spin = QDoubleSpinBox(), QDoubleSpinBox()
        self.axial_info, self.sagittal_info = QLabel(), QLabel()
        self.reset_button = QPushButton("Restablecer automático")
        # --- circular mask, apply
        self.circular = QCheckBox("Máscara circular (masking)")
        self.radius = QSpinBox()
        self.radius.setRange(1, 200)
        self.radius.setValue(config.DEFAULT_CIRCULAR_MASK_RADIUS)
        self.radius.setSuffix(" vóx.")
        self.compare_button = QPushButton("Comparar con / sin máscara")
        self.compare_button.setCheckable(True)
        self.apply_button = QPushButton("Aplicar reorientación")
        self.status = QLabel()
        self.status.setWordWrap(True)
        # --- viewers
        self.axial_view = SliceViewer("Axial desplazado — flecha A")
        self.xz_view = SliceViewer("Plano x–z tras rotación axial — flecha S")
        names = config.CARDIAC_AXIS_NAMES
        self.previews = {n: SliceViewer(f"{names[n]} ({n.upper()})") for n in ("sa", "vla", "hla")}
        self.compare_previews = {
            n: SliceViewer(f"{names[n]} con máscara circular") for n in ("sa", "vla", "hla")
        }
        self.preview_label = QLabel("Vista previa")
        self.compare_label = QLabel("Con máscara circular")

        method_box = QGroupBox("Método")
        method_layout = QVBoxLayout(method_box)
        for button in (self.method_pa, self.method_tutorial, self.method_manual):
            method_layout.addWidget(button)
        self.tutorial_box = QGroupBox("Parámetros del tutorial")
        tutorial_form = QFormLayout(self.tutorial_box)
        tutorial_form.addRow(self.auto_slices)
        tutorial_form.addRow("Corte axial (z):", self.axial_slice)
        tutorial_form.addRow("Corte sagital (x):", self.sagittal_slice)
        for label, spins in (("Rango axial:", self.axial_search), ("Rango sagital:", self.sagittal_search)):
            row = QHBoxLayout()
            for spin in spins:
                row.addWidget(spin)
            tutorial_form.addRow(label, row)
        method_layout.addWidget(self.tutorial_box)
        method_layout.addWidget(self.estimate_button)
        reliability = QGroupBox("Fiabilidad de la estimación")
        reliability_layout = QVBoxLayout(reliability)
        reliability_layout.addWidget(self.badge)
        reliability_layout.addWidget(self.notes)
        angles = QGroupBox("Ángulos de rotate_object (flechas ↔ valores)")
        angles_form = QFormLayout(angles)
        angles_form.addRow("Axial A:", self.axial_spin)
        angles_form.addRow("", self.axial_info)
        angles_form.addRow("Sagital S:", self.sagittal_spin)
        angles_form.addRow("", self.sagittal_info)
        angles_form.addRow(self.reset_button)
        mask_box = QGroupBox("Máscara circular final")
        mask_form = QFormLayout(mask_box)
        mask_form.addRow(self.circular, self.radius)
        mask_form.addRow(self.compare_button)
        left = QVBoxLayout()
        for widget in (method_box, reliability, angles, mask_box, self.apply_button, self.status):
            left.addWidget(widget)
        left.addStretch(1)
        container = QWidget()
        container.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(container)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(440)
        grid = QGridLayout()
        grid.addWidget(self.axial_view, 0, 0, 1, 3)
        grid.addWidget(self.xz_view, 0, 3, 1, 3)
        grid.addWidget(self.preview_label, 1, 0, 1, 6)
        grid.addWidget(self.compare_label, 3, 0, 1, 6)
        for column, name in enumerate(("sa", "vla", "hla")):
            grid.addWidget(self.previews[name], 2, 2 * column, 1, 2)
            grid.addWidget(self.compare_previews[name], 4, 2 * column, 1, 2)
        self.grid = grid
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(grid, 1)
        self._set_compare_visible(False)
        self.tutorial_box.setVisible(False)  # principal_axis is the default method

        bind_angle_spinbox(self.axial_view, self.axial_spin)
        bind_angle_spinbox(self.xz_view, self.sagittal_spin)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.update_preview)
        self._xz_pending = False
        for button in (self.method_pa, self.method_tutorial, self.method_manual):
            button.toggled.connect(self._method_toggled)
        self.auto_slices.toggled.connect(self._tutorial_slices_toggled)
        self.estimate_button.clicked.connect(self.estimate_now)
        self.axial_view.sigArrowAngleFinished.connect(
            lambda _: self._angles_changed(axial=True, immediate=True)
        )
        self.xz_view.sigArrowAngleFinished.connect(
            lambda _: self._angles_changed(axial=False, immediate=True)
        )
        self.axial_spin.valueChanged.connect(lambda _: self._angles_changed(axial=True))
        self.sagittal_spin.valueChanged.connect(lambda _: self._angles_changed(axial=False))
        self.reset_button.clicked.connect(self.reset_automatic)
        self.circular.toggled.connect(lambda _: self.schedule_preview())
        self.radius.valueChanged.connect(lambda _: self.schedule_preview())
        self.compare_button.toggled.connect(self._compare_toggled)
        self.apply_button.clicked.connect(self.apply)
        self.state.mask_changed.connect(self.refresh)
        self.state.reorientation_changed.connect(self._update_status)
        self.state.recipe_changed.connect(self._recipe_changed)
        self.state.smoothing_changed.connect(self._smoothing)
        self.refresh()

    # ------------------------------------------------------------------ parameters
    def method(self) -> str:
        """``"principal_axis"``, ``"tutorial"`` or ``"manual"``."""
        if self.method_tutorial.isChecked():
            return METHOD_TUTORIAL
        return "manual" if self.method_manual.isChecked() else METHOD_PRINCIPAL_AXIS

    def estimation_params(self) -> ReorientationParams:
        """Parameters of the automatic estimate (manual mode centres with principal_axis)."""
        method = METHOD_TUTORIAL if self.method_tutorial.isChecked() else METHOD_PRINCIPAL_AXIS
        auto = self.auto_slices.isChecked()
        return ReorientationParams(
            method=method,
            axial_slice=None if auto else self.axial_slice.value(),
            sagittal_slice=None if auto else self.sagittal_slice.value(),
            axial_search=AngleSearch(*(s.value() for s in self.axial_search)),  # type: ignore[arg-type]
            sagittal_search=AngleSearch(*(s.value() for s in self.sagittal_search)),  # type: ignore[arg-type]
        )

    def params(self) -> ReorientationParams:
        """Everything that defines the reorientation shown: manual adjustments as deltas, or overrides (manual)."""
        base = self.estimation_params()
        radius = self.radius.value() if self.circular.isChecked() else None
        axial, sagittal = self.axial_spin.value() % 360.0, self.sagittal_spin.value() % 360.0
        if self.method_manual.isChecked() or self.estimate is None:
            return dataclasses.replace(
                base, axial_override_deg=axial, sagittal_override_deg=sagittal, circular_mask_radius=radius
            )
        return dataclasses.replace(
            base,
            axial_delta_deg=round(wrap_delta(axial - self.estimate.axial_deg), 6),
            sagittal_delta_deg=round(wrap_delta(sagittal - self.estimate.sagittal_deg), 6),
            circular_mask_radius=radius,
        )

    def set_params(self, params: ReorientationParams) -> None:
        """Shows parameters (method, tutorial settings, circular mask); angles follow at the next estimate."""
        self._loading = True
        try:
            if params.axial_override_deg is not None and params.sagittal_override_deg is not None:
                self.method_manual.setChecked(True)
            elif params.method == METHOD_TUTORIAL:
                self.method_tutorial.setChecked(True)
            else:
                self.method_pa.setChecked(True)
            self.auto_slices.setChecked(params.axial_slice is None and params.sagittal_slice is None)
            if params.axial_slice is not None:
                self.axial_slice.setValue(params.axial_slice)
            if params.sagittal_slice is not None:
                self.sagittal_slice.setValue(params.sagittal_slice)
            for spins, search in (
                (self.axial_search, params.axial_search),
                (self.sagittal_search, params.sagittal_search),
            ):
                for spin, value in zip(spins, (search.minimum, search.maximum, search.steps), strict=True):
                    spin.setValue(value)
            self.circular.setChecked(params.circular_mask_radius is not None)
            if params.circular_mask_radius is not None:
                self.radius.setValue(params.circular_mask_radius)
        finally:
            self._loading = False

    # ------------------------------------------------------------------ actions
    def refresh(self) -> None:
        """New mask: estimates again (keeping the applied or the recipe's adjustments when there are any)."""
        pipeline = self.state.pipeline
        self.setEnabled(pipeline.mask is not None)
        if pipeline.mask is None:
            self.estimate, self._shifted, self.preview_views = None, None, None
            for viewer in (
                self.axial_view,
                self.xz_view,
                *self.previews.values(),
                *self.compare_previews.values(),
            ):
                viewer.clear()
            self.badge.setText("")
            self.notes.setText("")
            self._update_status()
            return
        shape = pipeline.mask.shape
        self.axial_slice.setRange(0, shape[2] - 1)
        self.sagittal_slice.setRange(0, shape[0] - 1)
        params = pipeline.reorientation_params if pipeline.reorientation is not None else self._pending
        if params is not None:
            self.set_params(params)
        self.estimate_now(params)
        self._update_status()

    def estimate_now(self, adjustments: ReorientationParams | None = None) -> AngleEstimate | None:
        """Runs the automatic estimate and places the arrows (auto angle + adjustments, or overrides)."""
        pipeline = self.state.pipeline
        if pipeline.mask is None or pipeline.cropped is None:
            return None
        try:
            estimate = pipeline.estimate_angles(self.estimation_params())
        except ValueError as error:
            self.estimate = None
            self._badge("bad", f"Sin estimación: {error}")
            self.notes.setText("Revisa el recorte y la máscara (Paso 3), o usa el modo manual.")
            return None
        self.estimate = estimate
        volume = pipeline.cropped
        self._shifted = shift_volume(volume.array, estimate.shifts)
        self.axial_view.set_volume(
            self._shifted, volume.grid.voxel_size_mm, "axial", slice_index=self._shifted.shape[2] // 2
        )
        axial, sagittal = estimate.axial_deg, estimate.sagittal_deg
        if adjustments is not None:
            if adjustments.axial_override_deg is not None:
                axial = adjustments.axial_override_deg
            else:
                axial += adjustments.axial_delta_deg
            if adjustments.sagittal_override_deg is not None:
                sagittal = adjustments.sagittal_override_deg
            else:
                sagittal += adjustments.sagittal_delta_deg
        self._place_arrows(axial % 360.0, sagittal % 360.0)
        self._update_reliability()
        self.update_preview()
        return estimate

    def reset_automatic(self) -> None:
        """Arrows back to the automatic angles (no manual adjustment)."""
        if self.estimate is not None:
            self._place_arrows(self.estimate.axial_deg, self.estimate.sagittal_deg)
            self.update_preview()

    def apply(self) -> None:
        """Reorients with the angles shown and stores the result for step 5."""
        if self.state.pipeline.mask is None:
            return
        params = self.params()
        self.state.reorient(params)
        self._pending = None
        result = self.state.pipeline.reorientation
        logger.info(
            "Reorientation applied: axial %.2f, sagittal %.2f deg (%s)",
            result.axial_deg,
            result.sagittal_deg,
            self.method(),
        )

    def schedule_preview(self) -> None:
        """Recomputes the preview after a short pause."""
        if not self._loading:
            self._timer.start()

    def update_preview(self) -> None:
        """Reorients the cropped volume with the current angles and shows EJEC / ELV / ELH (and the comparison)."""
        self._timer.stop()
        if self._xz_pending:
            self._update_xz()
        pipeline = self.state.pipeline
        if self.estimate is None or pipeline.cropped is None:
            return
        params = self.params()
        comparing = self.compare_button.isChecked()
        if comparing and params.circular_mask_radius is None:
            params = dataclasses.replace(params, circular_mask_radius=self.radius.value())
        result = reorient(pipeline.cropped, self.estimate, params)
        plain = cardiac_views(result.volume)
        masked = cardiac_views(result.masked) if result.masked is not None else None
        if comparing and masked is not None:
            show_views(self.previews, plain)
            show_views(self.compare_previews, masked)
            self.preview_label.setText("Sin máscara circular")
            self.compare_label.setText(f"Con máscara circular (radio {params.circular_mask_radius} vóx.)")
            self.preview_views = masked if self.circular.isChecked() else plain
        else:
            self.preview_views = masked if masked is not None and self.circular.isChecked() else plain
            show_views(self.previews, self.preview_views)
            self.preview_label.setText(
                "Vista previa"
                + (
                    f" (máscara circular, radio {self.radius.value()} vóx.)"
                    if self.circular.isChecked()
                    else ""
                )
            )
        self._update_angle_info()

    # ------------------------------------------------------------------ internals
    def _place_arrows(self, axial: float, sagittal: float) -> None:
        self.axial_view.set_arrow_angle(axial)
        self.axial_spin.blockSignals(True)
        self.axial_spin.setValue(axial)
        self.axial_spin.blockSignals(False)
        self._update_xz(sagittal)
        self._update_angle_info()

    def _update_xz(self, sagittal: float | None = None) -> None:
        """The x–z plane after the axial rotation (where S acts), with the S arrow."""
        self._xz_pending = False
        if self._shifted is None or self.state.pipeline.cropped is None:
            return
        sagittal = (
            self.xz_view.arrow_angle
            if sagittal is None and self.xz_view.arrow_angle is not None
            else sagittal
        )
        rotated = rotate_volume(self._shifted, self.axial_view.arrow_angle or 0.0, 0.0)
        same = self.xz_view.volume_shape == rotated.shape
        self.xz_view.set_volume(
            rotated,
            self.state.pipeline.cropped.grid.voxel_size_mm,
            "coronal",
            slice_index=rotated.shape[1] // 2,
            reset=not same,
        )
        if sagittal is not None:
            self.xz_view.set_arrow_angle(sagittal)
            self.sagittal_spin.blockSignals(True)
            self.sagittal_spin.setValue(sagittal)
            self.sagittal_spin.blockSignals(False)

    def _angles_changed(self, *, axial: bool, immediate: bool = False) -> None:
        if self._loading:
            return
        if axial:
            self._xz_pending = True
        self._update_angle_info()
        if immediate:
            self.update_preview()
        else:
            self.schedule_preview()

    def _update_angle_info(self) -> None:
        if self.estimate is None:
            self.axial_info.setText("")
            self.sagittal_info.setText("")
            return
        manual = self.method_manual.isChecked()
        for label, value, auto in (
            (self.axial_info, self.axial_spin.value(), self.estimate.axial_deg),
            (self.sagittal_info, self.sagittal_spin.value(), self.estimate.sagittal_deg),
        ):
            delta = wrap_delta(value - auto)
            if manual:
                label.setText(f"manual {value % 360:.1f}° (automático sería {auto:.1f}°)")
            else:
                label.setText(f"automático {auto:.1f}° · ajuste manual {delta:+.1f}°")

    def _update_reliability(self) -> None:
        estimate = self.estimate
        if estimate is None:
            return
        notes = [translate_note(note) for note in estimate.notes]
        if self.method_manual.isChecked():
            self._badge("manual", "Modo manual: ángulos definidos por el usuario")
        elif estimate.reliable:
            detail = (
                f"anisotropía {estimate.anisotropy:.2f}"
                if estimate.anisotropy is not None
                else "dentro de los rangos"
            )
            self._badge("ok", f"Estimación fiable ({detail})")
        elif estimate.anisotropy is not None and estimate.anisotropy < VERY_ISOTROPIC:
            self._badge("bad", f"Poco fiable: anisotropía {estimate.anisotropy:.2f}")
        else:
            self._badge(
                "warn",
                "Revisar: "
                + ("anisotropía baja" if estimate.anisotropy is not None else "ángulo en un extremo"),
            )
        if estimate.anisotropy is not None:
            threshold = config.PRINCIPAL_AXIS_MIN_ANISOTROPY
            notes.append(f"Anisotropía del VI relleno: {estimate.anisotropy:.2f} (umbral {threshold}).")
        self.notes.setText("\n".join(notes) or "Sin observaciones.")

    def _badge(self, kind: str, text: str) -> None:
        self.badge.setStyleSheet(BADGE[kind])
        self.badge.setText(text)
        self.badge.setProperty("kind", kind)

    def _method_toggled(self, checked: bool) -> None:
        self.tutorial_box.setVisible(self.method_tutorial.isChecked())
        if checked and not self._loading and self.state.pipeline.mask is not None:
            if self.method_manual.isChecked():
                self._update_reliability()
                self._update_angle_info()
            else:
                self.estimate_now()

    def _tutorial_slices_toggled(self, auto: bool) -> None:
        self.axial_slice.setEnabled(not auto)
        self.sagittal_slice.setEnabled(not auto)

    def _compare_toggled(self, on: bool) -> None:
        self._set_compare_visible(on)
        self.update_preview()

    def _set_compare_visible(self, visible: bool) -> None:
        self.compare_label.setVisible(visible)
        for viewer in self.compare_previews.values():
            viewer.setVisible(visible)
        # a hidden comparison row must not keep its share of the height (the preview would shrink)
        self.grid.setRowStretch(0, 3)
        self.grid.setRowStretch(2, 3)
        self.grid.setRowStretch(4, 3 if visible else 0)

    def _recipe_changed(self, recipe: object) -> None:
        self._pending = getattr(recipe, "reorientation", None)
        if self._pending is not None:
            self.set_params(self._pending)
            if self.state.pipeline.mask is not None and self.state.pipeline.reorientation is None:
                self.estimate_now(self._pending)

    def _smoothing(self, enabled: bool) -> None:
        for viewer in (
            self.axial_view,
            self.xz_view,
            *self.previews.values(),
            *self.compare_previews.values(),
        ):
            viewer.set_display_smoothing(enabled)

    def _update_status(self) -> None:
        result = self.state.pipeline.reorientation
        if result is None:
            self.status.setStyleSheet("color: #c2410c;")
            self.status.setText("Pendiente de aplicar (necesario para el Paso 5).")
        else:
            mask = (
                f", máscara circular r={result.params.circular_mask_radius}"
                if result.params.circular_mask_radius
                else ""
            )
            self.status.setStyleSheet("color: #15803d;")
            self.status.setText(f"Aplicada: A {result.axial_deg:.1f}°, S {result.sagittal_deg:.1f}°{mask}.")
