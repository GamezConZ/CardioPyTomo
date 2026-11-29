"""Help → Self-test: report dialog and the test viewer that exercises every viewer interaction on the phantom."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo import config
from cardiopytomo.core.diagnostics import SelfTestReport
from cardiopytomo.core.models import ReorientationParams
from cardiopytomo.core.reorienter import cardiac_views, reorient, rotate_volume, shift_volume, suggest_crop
from cardiopytomo.ui.widgets.overlays import ViewerGroup, bind_angle_spinbox
from cardiopytomo.ui.widgets.slice_viewer import SliceViewer

ASNC_SHORT = {
    "anterior": "ANT",
    "inferior": "INF",
    "septal": "SEP",
    "lateral": "LAT",
    "apex": "ÁPEX",
    "base": "BASE",
}


class SelfTestDialog(QDialog):
    """Non-modal report of :func:`~cardiopytomo.core.diagnostics.run_self_test`."""

    open_viewer_requested = Signal(object)

    def __init__(self, report: SelfTestReport, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.report = report
        self.setWindowTitle("Autodiagnóstico — " + ("SUPERADO" if report.passed else "FALLIDO"))
        self.text = QPlainTextEdit("\n".join(report.summary_lines()))
        self.text.setReadOnly(True)
        self.viewer_button = QPushButton("Abrir visor de prueba")
        self.viewer_button.setEnabled(report.volume is not None and report.estimate is not None)
        self.viewer_button.clicked.connect(lambda: self.open_viewer_requested.emit(self.report))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        buttons.addButton(self.viewer_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout = QVBoxLayout(self)
        layout.addWidget(self.text)
        layout.addWidget(buttons)
        self.resize(640, 320)


class TestViewerWindow(QWidget):
    """Interactive check of Phase 2 on the self-test phantom (not part of the clinical workflow).

    Tab 1: synchronised triplanar viewers, mask overlay with opacity and the suggested crop box (editable).
    Tab 2: apex arrows on the shifted axial slice and on the x–z plane after the axial rotation, bound to spin
    boxes, with an ASNC SA / VLA / HLA preview recomputed when an arrow is released.
    """

    def __init__(self, report: SelfTestReport, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        if report.volume is None or report.mask is None or report.estimate is None:
            raise ValueError("The self-test report has no reconstruction")
        self.setWindowTitle(f"Visor de prueba (fantoma) — {config.DISCLAIMER}")
        self.volume, self.mask, self.estimate = report.volume, report.mask, report.estimate
        voxel = self.volume.grid.voxel_size_mm
        shape = self.volume.array.shape

        # --- tab 1: triplanar, mask, crop
        self.planes = [SliceViewer(title) for title in ("Axial", "Coronal", "Sagital")]
        for viewer, plane in zip(self.planes, ("axial", "coronal", "sagittal"), strict=True):
            viewer.set_volume(self.volume.array, voxel, plane)
            viewer.set_mask(self.mask, opacity=0.35)
        self.group = ViewerGroup(self.planes, self)
        suggestion = suggest_crop(self.volume.array)
        self.group.set_crop_box(suggestion.box)
        self.group.set_voxel(tuple(round(c) for c in suggestion.candidate_centre_vox))  # type: ignore[arg-type]
        self.crop_label = QLabel(self._crop_text(suggestion.box))
        self.group.crop_changed.connect(lambda box: self.crop_label.setText(self._crop_text(box)))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(35)
        self.opacity.valueChanged.connect(lambda v: [p.set_mask_opacity(v / 100) for p in self.planes])
        page1 = QWidget()
        grid1 = QGridLayout(page1)
        for column, viewer in enumerate(self.planes):
            grid1.addWidget(viewer, 0, column)
        bar1 = QHBoxLayout()
        bar1.addWidget(QLabel("Opacidad de la máscara:"))
        bar1.addWidget(self.opacity, 1)
        bar1.addWidget(self.crop_label, 2)
        grid1.addLayout(bar1, 1, 0, 1, 3)

        # --- tab 2: arrows and ASNC preview
        self.shifted = shift_volume(self.volume.array, self.estimate.shifts)
        self.axial_view = SliceViewer("Axial desplazado — flecha A")
        self.axial_view.set_volume(self.shifted, voxel, "axial", slice_index=shape[2] // 2)
        self.xz_view = SliceViewer("Plano x–z tras rotación axial — flecha S")
        self.axial_spin, self.sagittal_spin = QDoubleSpinBox(), QDoubleSpinBox()
        self.axial_view.set_arrow_angle(self.estimate.axial_deg)
        bind_angle_spinbox(self.axial_view, self.axial_spin)
        self._update_xz(reset=True)
        bind_angle_spinbox(self.xz_view, self.sagittal_spin)
        self.previews = {name: SliceViewer(name.upper()) for name in ("sa", "vla", "hla")}
        # Releasing an arrow recomputes at once; spin box changes (typing, arrows, wheel) after a short pause.
        self._pending_xz = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(250)
        self._debounce.timeout.connect(lambda: self._recompute(update_xz=self._pending_xz))
        self.axial_view.sigArrowAngleFinished.connect(lambda _: self._recompute(update_xz=True))
        self.xz_view.sigArrowAngleFinished.connect(lambda _: self._recompute(update_xz=False))
        self.axial_spin.valueChanged.connect(lambda _: self._schedule(update_xz=True))
        self.sagittal_spin.valueChanged.connect(lambda _: self._schedule(update_xz=False))
        page2 = QWidget()
        grid2 = QGridLayout(page2)
        grid2.addWidget(self.axial_view, 0, 0)
        grid2.addWidget(self.xz_view, 0, 1)
        angles = QHBoxLayout()
        angles.addWidget(QLabel("Axial A:"))
        angles.addWidget(self.axial_spin)
        angles.addWidget(QLabel("Sagital S:"))
        angles.addWidget(self.sagittal_spin)
        angles.addStretch(1)
        grid2.addLayout(angles, 1, 0, 1, 2)
        previews = QHBoxLayout()
        for viewer in self.previews.values():
            previews.addWidget(viewer)
        grid2.addLayout(previews, 2, 0, 1, 2)
        self._recompute(update_xz=False)

        tabs = QTabWidget()
        tabs.addTab(page1, "Triplanar · máscara · recorte")
        tabs.addTab(page2, "Flechas del ápex · ejes ASNC")
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(QLabel(config.DISCLAIMER))
        self.resize(1300, 900)

    def _schedule(self, update_xz: bool) -> None:
        """Recomputes after a short pause (an axial change also refreshes the x–z plane)."""
        self._pending_xz = self._pending_xz or update_xz
        self._debounce.start()

    @staticmethod
    def _crop_text(box: object) -> str:
        return f"Recorte: {box.bounds() if box is not None else '—'}"  # type: ignore[attr-defined]

    def _update_xz(self, reset: bool = False) -> None:
        axial = self.axial_view.arrow_angle or 0.0
        rotated = rotate_volume(self.shifted, axial, 0.0)
        sagittal = (
            self.xz_view.arrow_angle if self.xz_view.arrow_angle is not None else self.estimate.sagittal_deg
        )
        self.xz_view.set_volume(
            rotated, self.volume.grid.voxel_size_mm, "coronal", slice_index=rotated.shape[1] // 2, reset=reset
        )
        self.xz_view.set_arrow_angle(sagittal)

    def _recompute(self, update_xz: bool = True) -> None:
        """Re-applies the current arrow angles: x–z reference (after an axial change) and ASNC preview."""
        self._debounce.stop()
        if update_xz or self._pending_xz:
            self._update_xz()
        self._pending_xz = False
        params = ReorientationParams(
            method="principal_axis",
            axial_override_deg=self.axial_view.arrow_angle,
            sagittal_override_deg=self.xz_view.arrow_angle,
        )
        views = cardiac_views(reorient(self.volume, self.estimate, params).volume)
        for name, viewer in self.previews.items():
            labels = views.orientation[name]
            order = [part.strip() for part in labels["order"].split("->")]
            viewer.set_stack(
                views.stacks()[name],
                views.pixel_size_mm[name],
                views.slice_spacing_mm[name],
                tuple(ASNC_SHORT[labels[k]] for k in ("top", "bottom", "left", "right")),  # type: ignore[arg-type]
                tuple(ASNC_SHORT.get(o, o) for o in order),  # type: ignore[arg-type]
                reset=viewer.volume_shape is None,
            )
