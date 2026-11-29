"""Review strip of step 5: EJEC / ELV / ELH rows of contiguous slices on pure black (CLAUDE.md §10).

One row per axis, in this order, each slice labelled in its top-left corner (``6 EJEC``). One colour scale is
common to the three rows (default 0 to the reoriented volume's maximum, QGS style) and changed with the right drag
(window/level) on any row; double click resets it. The wheel over a row shifts that row's slice range. The
visual smoothing upsamples each tile for display only.
"""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtGui import QFont, QTransform
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from cardiopytomo import config
from cardiopytomo.core.display import cardiac_strip, informative_indices, strip_indices, strip_range
from cardiopytomo.core.models import CardiacViews
from cardiopytomo.ui.widgets.slice_viewer import (
    LEVEL_SENSITIVITY,
    WINDOW_SENSITIVITY,
    ClinicalViewBox,
    lut_colormap,
)

AXES = ("sa", "vla", "hla")


class CardiacStripWidget(QWidget):
    """EJEC / ELV / ELH strip with per-row slice ranges, common levels, LUT and visual smoothing."""

    levels_changed = Signal(float, float)
    ranges_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.views: CardiacViews | None = None
        self._levels = (0.0, 1.0)
        self._data_range = (0.0, 1.0)
        self._lut = config.REVIEW_LUT
        self._smooth = False
        self._ranges: dict[str, tuple[int, int, int]] = {}
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setBackground("k")
        self.canvas.ci.layout.setSpacing(0)
        self.canvas.ci.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, ClinicalViewBox] = {}
        self.images: dict[str, pg.ImageItem] = {}
        self.labels: dict[str, list[pg.TextItem]] = {name: [] for name in AXES}
        self.tiles: dict[str, list] = {name: [] for name in AXES}
        self.range_spins: dict[str, tuple[QSpinBox, QSpinBox, QSpinBox]] = {}
        controls = QGridLayout()
        for row, name in enumerate(AXES):
            box = ClinicalViewBox()
            box.setDefaultPadding(0.0)
            self.canvas.addItem(box, row=row, col=0)
            image = pg.ImageItem()
            box.addItem(image)
            box.sigWindowLevel.connect(self.adjust_window_level)
            box.sigReset.connect(self.reset_levels)
            box.sigSliceStep.connect(lambda step, n=name: self.shift_range(n, step))
            self.boxes[name], self.images[name] = box, image
            first, last, step = QSpinBox(), QSpinBox(), QSpinBox()
            step.setRange(1, 50)
            for spin in (first, last, step):
                spin.valueChanged.connect(lambda _=0, n=name: self._range_edited(n))
            self.range_spins[name] = (first, last, step)
            controls.addWidget(QLabel(f"{config.CARDIAC_AXIS_NAMES[name]} ({name.upper()})"), row, 0)
            for column, (text, spin) in enumerate((("desde", first), ("hasta", last), ("paso", step))):
                controls.addWidget(QLabel(text), row, 1 + 2 * column)
                controls.addWidget(spin, row, 2 + 2 * column)
        self.lut_combo = QComboBox()
        self.lut_combo.addItems(list(config.LUTS))
        self.lut_combo.setCurrentText(self._lut)
        self.lut_combo.currentTextChanged.connect(self.set_lut)
        self.smooth_check = QCheckBox("Suavizado visual (interpolación)")
        self.smooth_check.toggled.connect(self.set_display_smoothing)
        controls.addWidget(QLabel("LUT"), 0, 8)
        controls.addWidget(self.lut_combo, 0, 9)
        controls.addWidget(self.smooth_check, 1, 8, 1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(controls)
        self.canvas.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Re-balances the row heights whenever the canvas is resized."""
        if watched is self.canvas and event.type() == QEvent.Type.Resize:
            self._balance_rows()
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------ data
    def set_views(self, views: CardiacViews | None, *, keep_ranges: bool = False) -> None:
        """Shows the three axes; default ranges run evenly through the ventricle, levels 0 to the maximum."""
        self.views = views
        if views is None:
            for name in AXES:
                self.images[name].clear()
                self._set_labels(name, [])
            return
        high = max(float(s.max()) for s in views.stacks().values()) or 1.0
        self._data_range = (0.0, high)
        self._levels = self._data_range
        for name, stack in views.stacks().items():
            n = stack.shape[0]
            first_spin, last_spin, _ = self.range_spins[name]
            for spin in (first_spin, last_spin):
                spin.blockSignals(True)
                spin.setRange(1, n)
                spin.blockSignals(False)
            if not keep_ranges or name not in self._ranges:
                self._ranges[name] = strip_range(informative_indices(stack, config.STRIP_SLICES_PER_ROW))
            self._sync_spins(name)
        self._render_all()

    def ranges(self) -> dict[str, tuple[int, int, int]]:
        """(first, last, step) of each row, 0-based, last inclusive."""
        return dict(self._ranges)

    def indices(self) -> dict[str, list[int]]:
        """Slices shown in each row (0-based)."""
        if self.views is None:
            return {}
        stacks = self.views.stacks()
        return {name: strip_indices(stacks[name].shape[0], *self._ranges[name]) for name in AXES}

    def set_range(self, name: str, first: int, last: int, step: int) -> None:
        """Sets a row's slices (0-based, last inclusive)."""
        if self.views is None:
            return
        n = self.views.stacks()[name].shape[0]
        first, last = sorted((max(0, min(first, n - 1)), max(0, min(last, n - 1))))
        self._ranges[name] = (first, last, max(1, int(step)))
        self._sync_spins(name)
        self._render(name)
        self._balance_rows()
        self.ranges_changed.emit(self.ranges())

    def shift_range(self, name: str, direction: int) -> None:
        """Moves a row's range by one step (mouse wheel), keeping its length inside the stack."""
        if self.views is None:
            return
        first, last, step = self._ranges[name]
        n = self.views.stacks()[name].shape[0]
        delta = direction * step
        if first + delta < 0 or last + delta > n - 1:
            return
        self.set_range(name, first + delta, last + delta, step)

    # ------------------------------------------------------------------ display
    @property
    def levels(self) -> tuple[float, float]:
        """Common (low, high) of the three rows."""
        return self._levels

    @property
    def lut(self) -> str:
        """LUT of the three rows."""
        return self._lut

    @property
    def display_smoothing(self) -> bool:
        """True when the visual smoothing is on."""
        return self._smooth

    def set_levels(self, low: float, high: float) -> None:
        """Common colour scale of the three rows."""
        if high <= low:
            high = low + 1e-9
        self._levels = (float(low), float(high))
        for image in self.images.values():
            image.setLevels(self._levels)
        self.levels_changed.emit(*self._levels)

    def adjust_window_level(self, dx: float, dy: float) -> None:
        """Right drag on any row: ``dx`` widens the window, ``dy`` moves the level (all rows together)."""
        low, high = self._levels
        width = (high - low) * math.exp(dx * WINDOW_SENSITIVITY)
        level = (low + high) / 2 + dy * LEVEL_SENSITIVITY * (self._data_range[1] - self._data_range[0])
        self.set_levels(level - width / 2, level + width / 2)

    def reset_levels(self) -> None:
        """Levels back to 0 .. maximum of the reoriented volume."""
        self.set_levels(*self._data_range)

    def set_lut(self, name: str) -> None:
        """LUT of the three rows (default ``Cool``)."""
        if name not in config.LUTS:
            raise ValueError(f"Unknown LUT {name!r}")
        self._lut = name
        if self.lut_combo.currentText() != name:
            self.lut_combo.blockSignals(True)
            self.lut_combo.setCurrentText(name)
            self.lut_combo.blockSignals(False)
        for image in self.images.values():
            image.setColorMap(lut_colormap(name))

    def set_display_smoothing(self, enabled: bool) -> None:
        """Visual smoothing of the tiles (display only)."""
        self._smooth = bool(enabled)
        if self.smooth_check.isChecked() != self._smooth:
            self.smooth_check.blockSignals(True)
            self.smooth_check.setChecked(self._smooth)
            self.smooth_check.blockSignals(False)
        self._render_all()

    # ------------------------------------------------------------------ internals
    def _range_edited(self, name: str) -> None:
        first, last, step = (spin.value() for spin in self.range_spins[name])
        self.set_range(name, first - 1, last - 1, step)  # spin boxes are 1-based, like the tile labels

    def _sync_spins(self, name: str) -> None:
        first, last, step = self._ranges[name]
        for spin, value in zip(self.range_spins[name], (first + 1, last + 1, step), strict=True):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _render_all(self) -> None:
        if self.views is None:
            return
        for name in AXES:
            self._render(name)
        self._balance_rows()

    def _balance_rows(self) -> None:
        """Fixes each row's height to its content (rows stacked without black bands; spare space at the bottom).

        A row's height / width is that of its composite image in mm. When the three rows at full width do not
        fit, they are scaled down together (then the spare black space is on the right).
        """
        if self.views is None:
            return
        area = (
            self.canvas.contentsRect()
        )  # already resized when the filter sees the event (the viewport is not)
        width, available = max(area.width(), 1), max(area.height(), 1)
        heights = []
        for name in AXES:
            stack = self.views.stacks()[name]
            row_mm, col_mm = self.views.pixel_size_mm[name]
            tiles = max(len(self.tiles[name]), 1)
            heights.append(width * (stack.shape[1] * row_mm) / (stack.shape[2] * col_mm * tiles))
        scale = min(1.0, available / sum(heights))
        layout = self.canvas.ci.layout
        for row, height in enumerate(heights):
            layout.setRowFixedHeight(row, max(1.0, math.floor(height * scale)))
        for name in AXES:
            self.boxes[name].autoRange(items=[self.images[name]], padding=0.0)

    def _render(self, name: str) -> None:
        if self.views is None:
            return
        stack = self.views.stacks()[name]
        factor = config.DISPLAY_SMOOTH_FACTOR if self._smooth else 1
        indices = strip_indices(stack.shape[0], *self._ranges[name])
        composite, tiles = cardiac_strip(
            stack, indices, config.CARDIAC_AXIS_NAMES[name], smooth_factor=factor
        )
        image = self.images[name]
        image.setImage(composite, autoLevels=False, levels=self._levels)
        image.setTransform(QTransform.fromScale(1.0 / factor, 1.0 / factor))  # data coords = original pixels
        image.setColorMap(lut_colormap(self._lut))
        row_mm, col_mm = self.views.pixel_size_mm[name]
        box = self.boxes[name]
        box.setAspectLocked(True, ratio=col_mm / row_mm)
        self.tiles[name] = tiles
        self._set_labels(name, tiles)
        box.autoRange(items=[image], padding=0.0)

    def _set_labels(self, name: str, tiles: list) -> None:
        labels = self.labels[name]
        box = self.boxes[name]
        while len(labels) < len(tiles):
            label = pg.TextItem(color=(255, 255, 255), anchor=(0, 0))
            font = QFont()
            font.setPointSize(7)
            label.setFont(font)
            label.setZValue(10)
            box.addItem(label, ignoreBounds=True)
            labels.append(label)
        for index, label in enumerate(labels):
            if index < len(tiles):
                label.setText(tiles[index].label)
                label.setPos(tiles[index].x0 + 0.3, 0.3)
                label.setVisible(True)
            else:
                label.setVisible(False)


def strip_image_rect(widget: CardiacStripWidget, name: str) -> tuple[float, float, float, float]:
    """(x, y, width, height) of a row's composite in data coordinates (original pixels)."""
    image = widget.images[name]
    rect = image.mapRectToView(image.boundingRect())
    return (rect.x(), rect.y(), rect.width(), rect.height())


__all__ = ["AXES", "CardiacStripWidget", "strip_image_rect"]
