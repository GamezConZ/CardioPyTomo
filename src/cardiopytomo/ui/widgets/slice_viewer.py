"""Reusable slice viewer: pyqtgraph 2D raster (no OpenGL), clinical mouse conventions and interactive overlays.

Mouse: wheel = previous/next slice, Ctrl + wheel = zoom, left drag = pan (overlays under the cursor take the drag
first), right drag = window/level (horizontal: window width, vertical: level), double click on the canvas or
``R`` = reset zoom and window/level. Overlays: crosshair (synchronisable with :class:`ViewerGroup`),
semi-transparent mask, crop box (:class:`~cardiopytomo.core.models.CropBox`) and the draggable apex arrow.

The viewer shows a 3D array through a :class:`~cardiopytomo.core.display.PlaneSpec` (radiological axial, coronal
or sagittal planes of an ``[x, y, z]`` volume, or a ``[slice, row, col]`` stack as is).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut, QTransform
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cardiopytomo import config
from cardiopytomo.core.display import (
    AXIAL,
    PLANES,
    PlaneSpec,
    crop_to_display,
    default_window,
    display_to_crop,
    display_to_voxel,
    pixel_size_mm,
    plane_image,
    plane_shape,
    stack_spec,
    upsample_for_display,
    voxel_to_display,
)
from cardiopytomo.core.models import CropBox
from cardiopytomo.ui.widgets.overlays import ArrowOverlay, CropOverlay, CrosshairOverlay, MaskOverlay

WINDOW_SENSITIVITY = 0.005
"""Fraction of the window width changed per screen pixel of horizontal right drag."""
LEVEL_SENSITIVITY = 0.002
"""Fraction of the data range the level moves per screen pixel of vertical right drag."""


def lut_colormap(name: str) -> pg.ColorMap:
    """A pyqtgraph colour map from :data:`config.LUTS`."""
    stops = config.LUTS[name]
    return pg.ColorMap([p for p, _ in stops], [rgb for _, rgb in stops], name=name)


class ClinicalViewBox(pg.ViewBox):
    """ViewBox with clinical mouse conventions (see the module docstring)."""

    sigSliceStep = Signal(int)
    sigWindowLevel = Signal(float, float)
    sigReset = Signal()

    def __init__(self) -> None:
        super().__init__(lockAspect=True, invertY=True, enableMenu=False, defaultPadding=0.02)

    def wheelEvent(self, ev, axis=None) -> None:
        """Wheel: next/previous slice; Ctrl + wheel: zoom."""
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(ev, axis)
            return
        delta = ev.delta()
        if delta:
            self.sigSliceStep.emit(1 if delta > 0 else -1)
        ev.accept()

    def mouseDragEvent(self, ev, axis=None) -> None:
        """Right drag: window/level; other buttons: pyqtgraph's pan."""
        if ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            delta = ev.screenPos() - ev.lastScreenPos()
            self.sigWindowLevel.emit(float(delta.x()), float(delta.y()))
            return
        super().mouseDragEvent(ev, axis)

    def mouseClickEvent(self, ev) -> None:
        """Double click with the left button: reset view."""
        if ev.double() and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self.sigReset.emit()
            return
        super().mouseClickEvent(ev)


class SliceViewer(QWidget):
    """One plane of a volume (or a stack of 2D images) with slice controls, LUTs, window/level and overlays."""

    sigSliceChanged = Signal(int)
    sigCrosshairMoved = Signal(object)
    """Voxel (x, y, z) of the volume, or (slice, row, col) of a stack, after a user move."""
    sigCropBoxChanged = Signal(object)
    sigArrowAngleChanged = Signal(float)
    sigArrowAngleFinished = Signal(float)
    sigLevelsChanged = Signal(float, float)

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._volume: npt.NDArray | None = None
        self._spec: PlaneSpec = AXIAL
        self._voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._index = 0
        self._data_range = (0.0, 1.0)
        self._default_levels = (0.0, 1.0)
        self._levels = (0.0, 1.0)
        self._lut = config.DEFAULT_LUT
        self._mask: npt.NDArray | None = None
        self._crop: CropBox | None = None
        self._crosshair_voxel: tuple[int, int, int] | None = None
        self._smooth_factor = 1

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-weight: bold;")
        self.lut_combo = QComboBox()
        self.lut_combo.addItems(list(config.LUTS))
        self.lut_combo.setCurrentText(self._lut)
        self.lut_combo.setToolTip("Tabla de colores (LUT)")
        self.reset_button = QToolButton()
        self.reset_button.setText("⟲")
        self.reset_button.setToolTip("Restablecer encuadre y ventana/nivel (R o doble clic)")

        self.view = pg.GraphicsView()
        self.view.setBackground("k")
        self.viewbox = ClinicalViewBox()
        self.view.setCentralItem(self.viewbox)
        self.image = pg.ImageItem()
        self.viewbox.addItem(self.image)
        self.edge_labels = [pg.TextItem(color=(255, 230, 80), anchor=anchor) for anchor in _EDGE_ANCHORS]
        for label in self.edge_labels:
            label.setZValue(40)
            self.viewbox.addItem(label, ignoreBounds=True)

        self.crosshair = CrosshairOverlay(self.viewbox)
        self.mask_overlay = MaskOverlay(self.viewbox)
        self.crop_overlay = CropOverlay(self.viewbox)
        self.arrow = ArrowOverlay(self.viewbox)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_spin = QSpinBox()
        self.position_label = QLabel()
        self.readout = QLabel()
        self.readout.setStyleSheet("font-family: monospace; font-size: 9pt;")

        header = QHBoxLayout()
        header.addWidget(self.title_label, 1)
        header.addWidget(self.lut_combo)
        header.addWidget(self.reset_button)
        controls = QHBoxLayout()
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.slice_spin)
        controls.addWidget(self.position_label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(header)
        layout.addWidget(self.view, 1)
        layout.addLayout(controls)
        layout.addWidget(self.readout)

        self.viewbox.sigSliceStep.connect(lambda step: self.set_slice(self._index + step))
        self.viewbox.sigWindowLevel.connect(self.adjust_window_level)
        self.viewbox.sigReset.connect(self.reset_view)
        self.reset_button.clicked.connect(self.reset_view)
        self.lut_combo.currentTextChanged.connect(self.set_lut)
        self.slider.valueChanged.connect(self.set_slice)
        self.slice_spin.valueChanged.connect(self.set_slice)
        self.crosshair.moved.connect(self._crosshair_dragged)
        self.crop_overlay.changed.connect(self._crop_edited)
        self.arrow.angle_changed.connect(self.sigArrowAngleChanged.emit)
        self.arrow.angle_finished.connect(self.sigArrowAngleFinished.emit)
        self.view.scene().sigMouseMoved.connect(self._mouse_moved)
        shortcut = QShortcut(QKeySequence("R"), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self.reset_view)
        self._set_controls_enabled(False)

    # ------------------------------------------------------------------ data
    @property
    def spec(self) -> PlaneSpec:
        """The plane shown."""
        return self._spec

    @property
    def volume_shape(self) -> tuple[int, int, int] | None:
        """Shape of the array shown, or None."""
        return None if self._volume is None else tuple(self._volume.shape)  # type: ignore[return-value]

    @property
    def n_slices(self) -> int:
        """Number of slices of the plane."""
        shape = self.volume_shape
        return 0 if shape is None else shape[self._spec.slice_axis]

    @property
    def slice_index(self) -> int:
        """Current slice."""
        return self._index

    @property
    def levels(self) -> tuple[float, float]:
        """Current (min, max) display levels."""
        return self._levels

    @property
    def lut(self) -> str:
        """Current LUT name."""
        return self._lut

    @property
    def arrow_angle(self) -> float | None:
        """Current apex arrow angle, or None."""
        return self.arrow.angle

    def set_volume(
        self,
        volume: npt.ArrayLike,
        voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
        plane: PlaneSpec | str = AXIAL,
        *,
        slice_index: int | None = None,
        reset: bool = True,
    ) -> None:
        """Shows a 3D array through a plane.

        Args:
            volume: ``[x, y, z]`` volume (or any 3D array the plane spec describes).
            voxel_size_mm: Voxel size along the array axes (for the pixel aspect ratio).
            plane: ``"axial"``, ``"coronal"``, ``"sagittal"`` or a :class:`PlaneSpec`.
            slice_index: Slice to show (default: the middle one).
            reset: Reset zoom and window/level to the new data.
        """
        array = np.asarray(volume)
        if array.ndim != 3:
            raise ValueError(f"Expected a 3D array, got shape {array.shape}")
        self._volume = array
        self._spec = PLANES[plane] if isinstance(plane, str) else plane
        self._voxel_size = tuple(float(v) for v in voxel_size_mm)  # type: ignore[assignment]
        n, rows, cols = plane_shape(self._spec, array.shape)
        finite = array[np.isfinite(array)]
        low = float(min(0.0, finite.min())) if finite.size else 0.0
        high = float(finite.max()) if finite.size else 1.0
        self._data_range = (low, high if high > low else low + 1.0)
        self._default_levels = default_window(array)
        self._index = min(max(n // 2 if slice_index is None else slice_index, 0), n - 1)
        for widget in (self.slider, self.slice_spin):
            widget.blockSignals(True)
            widget.setRange(0, n - 1)
            widget.setValue(self._index)
            widget.blockSignals(False)
        row_mm, col_mm = pixel_size_mm(self._spec, self._voxel_size)
        self.viewbox.setAspectLocked(True, ratio=col_mm / row_mm)
        self._set_controls_enabled(True)
        self._refresh()
        self.arrow.configure(self._spec, array.shape)
        self._place_edge_labels(rows, cols)
        if reset:
            self.reset_view()

    def set_stack(
        self,
        stack: npt.ArrayLike,
        pixel_size_mm: tuple[float, float] = (1.0, 1.0),
        slice_spacing_mm: float = 1.0,
        labels: tuple[str, str, str, str] = ("", "", "", ""),
        slice_labels: tuple[str, str] = ("", ""),
        **kwargs: object,
    ) -> None:
        """Shows a ``[slice, row, col]`` stack as is (e.g. SA / VLA / HLA views)."""
        spec = stack_spec(labels, slice_labels)
        voxel = (float(slice_spacing_mm), float(pixel_size_mm[0]), float(pixel_size_mm[1]))
        self.set_volume(stack, voxel, spec, **kwargs)  # type: ignore[arg-type]

    def clear(self) -> None:
        """Removes the data and every overlay."""
        self._volume = None
        self.image.clear()
        self.set_mask(None)
        self.set_crop_box(None)
        self.set_arrow_angle(None)
        self.crosshair.set_visible(False)
        for label in self.edge_labels:
            label.setText("")
        self.position_label.setText("")
        self.readout.setText("")
        self._set_controls_enabled(False)

    def current_image(self) -> npt.NDArray | None:
        """The 2D image of the current slice."""
        return None if self._volume is None else plane_image(self._volume, self._spec, self._index)

    def set_slice(self, index: int) -> None:
        """Shows slice ``index`` (clamped) and emits :attr:`sigSliceChanged` when it changes."""
        if self._volume is None:
            return
        index = min(max(int(index), 0), self.n_slices - 1)
        if index == self._index:
            return
        self._index = index
        for widget in (self.slider, self.slice_spin):
            widget.blockSignals(True)
            widget.setValue(index)
            widget.blockSignals(False)
        self._refresh()
        self.sigSliceChanged.emit(index)

    # ------------------------------------------------------------------ display
    def set_display_smoothing(self, enabled: bool, factor: int = config.DISPLAY_SMOOTH_FACTOR) -> None:
        """Visual smoothing: shows the slice upsampled (bicubic) by ``factor`` and scaled by ``1 / factor``.

        Display only: the data, the readout and every overlay keep their pixel coordinates.
        """
        self._smooth_factor = max(1, int(factor)) if enabled else 1
        self._refresh()

    @property
    def display_smoothing(self) -> bool:
        """True when the visual smoothing is on."""
        return self._smooth_factor > 1

    def set_lut(self, name: str) -> None:
        """Applies a LUT of :data:`config.LUTS`."""
        if name not in config.LUTS:
            raise ValueError(f"Unknown LUT {name!r}")
        self._lut = name
        self.image.setColorMap(lut_colormap(name))
        if self.lut_combo.currentText() != name:
            self.lut_combo.blockSignals(True)
            self.lut_combo.setCurrentText(name)
            self.lut_combo.blockSignals(False)

    def set_levels(self, low: float, high: float) -> None:
        """Sets the display window [low, high]."""
        if high <= low:
            high = low + max(abs(low) * 1e-6, 1e-12)
        self._levels = (float(low), float(high))
        self.image.setLevels(self._levels)
        self.sigLevelsChanged.emit(*self._levels)

    def adjust_window_level(self, dx: float, dy: float) -> None:
        """Right-drag window/level: ``dx`` widens the window, ``dy`` (downwards) lowers the level."""
        low, high = self._levels
        width = (high - low) * math.exp(dx * WINDOW_SENSITIVITY)
        level = (low + high) / 2 + dy * LEVEL_SENSITIVITY * (self._data_range[1] - self._data_range[0])
        self.set_levels(level - width / 2, level + width / 2)

    def set_default_levels(self, low: float, high: float, *, apply: bool = True) -> None:
        """Window that the reset (button, ``R``, double click) returns to; applied at once by default."""
        self._default_levels = (float(low), float(high) if high > low else float(low) + 1.0)
        if apply:
            self.set_levels(*self._default_levels)

    @property
    def default_levels(self) -> tuple[float, float]:
        """Window of the reset: the 99.5th percentile of the positive values unless set."""
        return self._default_levels

    def reset_view(self) -> None:
        """Default window/level and zoom (whole image)."""
        self.set_levels(*self._default_levels)
        self.viewbox.autoRange(items=[self.image])

    # ------------------------------------------------------------------ overlays
    def set_crosshair(self, voxel: tuple[int, int, int] | None, *, follow_slice: bool = False) -> None:
        """Places the crosshair on a voxel without emitting; with ``follow_slice`` also shows its slice."""
        if voxel is None or self._volume is None:
            self._crosshair_voxel = None
            self.crosshair.set_visible(False)
            return
        self._crosshair_voxel = tuple(int(v) for v in voxel)  # type: ignore[assignment]
        slice_index, row, col = voxel_to_display(self._spec, self._volume.shape, self._crosshair_voxel)
        self.crosshair.set_position(row, col)
        self.crosshair.set_visible(True)
        if follow_slice and int(slice_index) != self._index:
            self.blockSignals(True)
            try:
                self.set_slice(int(slice_index))
            finally:
                self.blockSignals(False)

    @property
    def crosshair_voxel(self) -> tuple[int, int, int] | None:
        """Voxel under the crosshair, or None."""
        return self._crosshair_voxel

    def set_mask(
        self,
        mask: npt.ArrayLike | None,
        *,
        opacity: float | None = None,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        """Overlays a mask of the same shape as the volume (or removes it)."""
        if mask is not None:
            mask = np.asarray(mask)
            if self._volume is None or mask.shape != self._volume.shape:
                raise ValueError("The mask must have the shape of the volume shown")
        self._mask = mask  # type: ignore[assignment]
        self.mask_overlay.set_style(opacity, color)
        self._refresh_mask()

    def set_mask_opacity(self, opacity: float) -> None:
        """Mask opacity, 0 (invisible) to 1."""
        self.mask_overlay.set_style(opacity=opacity)

    def set_crop_box(self, box: CropBox | None, *, editable: bool = True) -> None:
        """Shows a crop box's in-plane ranges as an editable rectangle (or removes it), without emitting."""
        self._crop = box
        if box is None or self._volume is None:
            self.crop_overlay.hide()
            return
        rows, cols = crop_to_display(self._spec, self._volume.shape, box)
        _, n_rows, n_cols = plane_shape(self._spec, self._volume.shape)
        self.crop_overlay.set_ranges(rows, cols, (n_rows, n_cols))
        self.crop_overlay.set_editable(editable)
        self._refresh_crop_activity()

    @property
    def crop_box(self) -> CropBox | None:
        """Crop box shown, or None."""
        return self._crop

    def set_arrow_angle(self, angle: float | None, *, editable: bool = True) -> None:
        """Shows the apex arrow at a ``rotate_object`` angle (or hides it), without emitting."""
        self.arrow.set_editable(editable)
        self.arrow.set_angle(angle)

    # ------------------------------------------------------------------ internals
    def _refresh(self) -> None:
        image = self.current_image()
        if image is None:
            return
        factor = self._smooth_factor
        shown = (
            upsample_for_display(image, factor)
            if factor > 1
            else np.ascontiguousarray(image, dtype=np.float32)
        )
        self.image.setImage(shown, autoLevels=False, levels=self._levels)
        # Data coordinates = image pixels: pixel (row, col) covers [col, col + 1) x [row, row + 1); overlays and
        # labels use the same system. The transform is set explicitly on every refresh: identity, or 1 / factor
        # for the smoothed image (never ImageItem.setRect, which scaled the first image 64x and collapsed every
        # overlay into a corner).
        self.image.setTransform(QTransform.fromScale(1.0 / factor, 1.0 / factor))
        self.image.setColorMap(lut_colormap(self._lut))
        self._refresh_mask()
        self._refresh_crop_activity()
        low, high = self._spec.slice_labels
        ends = f" ({low}→{high})" if low or high else ""
        self.position_label.setText(f"{self._index + 1}/{self.n_slices}{ends}")

    def _refresh_mask(self) -> None:
        if self._mask is None or self._volume is None:
            self.mask_overlay.set_image(None)
            return
        self.mask_overlay.set_image(plane_image(self._mask, self._spec, self._index))

    def _refresh_crop_activity(self) -> None:
        if self._crop is not None:
            low, high = self._crop.bounds()[self._spec.slice_axis]
            self.crop_overlay.set_active(low <= self._index < high)

    def image_rect(self) -> tuple[float, float, float, float]:
        """(x, y, width, height) of the image in data coordinates (should be (0, 0, cols, rows))."""
        rect = self.image.mapRectToView(self.image.boundingRect())
        return (rect.x(), rect.y(), rect.width(), rect.height())

    def _place_edge_labels(self, rows: int, cols: int) -> None:
        """Labels on the middle of each image edge, inside the image (data coordinates of the image)."""
        top, bottom, left, right = self._spec.labels
        positions = ((cols / 2, 0), (cols / 2, rows), (0, rows / 2), (cols, rows / 2))
        for label, text, (x, y) in zip(self.edge_labels, (top, bottom, left, right), positions, strict=True):
            label.setText(text)
            label.setPos(x, y)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (self.slider, self.slice_spin, self.lut_combo, self.reset_button):
            widget.setEnabled(enabled)

    def _crosshair_dragged(self, row: float, col: float) -> None:
        if self._volume is None:
            return
        _, n_rows, n_cols = plane_shape(self._spec, self._volume.shape)
        row_i = min(max(round(row), 0), n_rows - 1)
        col_i = min(max(round(col), 0), n_cols - 1)
        voxel = tuple(
            int(v) for v in display_to_voxel(self._spec, self._volume.shape, self._index, row_i, col_i)
        )
        self._crosshair_voxel = voxel  # type: ignore[assignment]
        self.sigCrosshairMoved.emit(voxel)

    def _crop_edited(self, row0: int, row1: int, col0: int, col1: int) -> None:
        if self._volume is None:
            return
        base = self._crop or CropBox.full(self._volume.shape)  # type: ignore[arg-type]
        self._crop = display_to_crop(self._spec, self._volume.shape, base, (row0, row1), (col0, col1))
        self._refresh_crop_activity()
        self.sigCropBoxChanged.emit(self._crop)

    def _mouse_moved(self, scene_pos: object) -> None:
        if self._volume is None or not self.viewbox.sceneBoundingRect().contains(scene_pos):
            return
        point = self.viewbox.mapSceneToView(scene_pos)
        row, col = math.floor(point.y()), math.floor(point.x())
        _, n_rows, n_cols = plane_shape(self._spec, self._volume.shape)
        if not (0 <= row < n_rows and 0 <= col < n_cols):
            self.readout.setText("")
            return
        self.readout.setText(self.describe_pixel(row, col))

    def describe_pixel(self, row: int, col: int) -> str:
        """Voxel index and value under a pixel of the current slice."""
        assert self._volume is not None
        voxel = tuple(int(v) for v in display_to_voxel(self._spec, self._volume.shape, self._index, row, col))
        value = float(self._volume[voxel])
        names = ("x", "y", "z") if self._spec.name in PLANES else ("k", "f", "c")
        position = "  ".join(f"{n}={v}" for n, v in zip(names, voxel, strict=True))
        return f"{position}   valor={value:.4g}"


_EDGE_ANCHORS = ((0.5, 0.0), (0.5, 1.0), (0.0, 0.5), (1.0, 0.5))
"""TextItem anchors of the top, bottom, left and right edge labels."""
