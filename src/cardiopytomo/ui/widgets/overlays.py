"""Interactive overlays of the slice viewer, viewer synchronisation and angle spin box binding.

All overlays live in the viewer's data coordinates: x = image column, y = image row (row 0 at the top), pixel
``(row, col)`` covering ``[col, col + 1) x [row, row + 1)``. Programmatic updates never emit the user signals,
so two-way bindings cannot loop.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtWidgets import QDoubleSpinBox

from cardiopytomo.core.display import (
    PlaneSpec,
    arrow_angle_from_display,
    arrow_origin_display,
    display_direction_from_arrow_angle,
    plane_shape,
)

if TYPE_CHECKING:
    from cardiopytomo.core.models import CropBox
    from cardiopytomo.ui.widgets.slice_viewer import SliceViewer

CROSSHAIR_COLOR = (255, 220, 0, 170)
MASK_COLOR = (0, 230, 255)
CROP_COLOR = (0, 190, 255)
ARROW_COLOR = (255, 70, 70)
ARROW_LENGTH_FRACTION = 0.3
"""Arrow length as a fraction of the image's smaller side (origin at the centre, where shift_object puts the heart)."""
GUIDE_FRACTION = 0.45
"""Half-length of the dashed guide line through the ventricle, as a fraction of the image's smaller side."""
HANDLE_SIZE_PX = 16
"""Diameter of the drag handle in screen pixels (constant whatever the zoom)."""


class CrosshairOverlay(QObject):
    """Two draggable lines through a pixel centre."""

    moved = Signal(float, float)
    """(row, col) of the crosshair after a user drag."""

    def __init__(self, viewbox: pg.ViewBox) -> None:
        super().__init__()
        pen = pg.mkPen(CROSSHAIR_COLOR, width=1)
        hover = pg.mkPen((255, 255, 255, 230), width=2)
        self.vline = pg.InfiniteLine(angle=90, movable=True, pen=pen, hoverPen=hover)
        self.hline = pg.InfiniteLine(angle=0, movable=True, pen=pen, hoverPen=hover)
        for line in (self.vline, self.hline):
            line.setZValue(20)
            viewbox.addItem(line, ignoreBounds=True)
            line.sigDragged.connect(self._dragged)
        self.set_visible(False)

    def set_position(self, row: float, col: float) -> None:
        """Places the crosshair on pixel (row, col) without emitting :attr:`moved`."""
        self.vline.setValue(col + 0.5)
        self.hline.setValue(row + 0.5)

    def position(self) -> tuple[float, float]:
        """(row, col) of the crosshair."""
        return self.hline.value() - 0.5, self.vline.value() - 0.5

    def set_visible(self, visible: bool) -> None:
        """Shows or hides both lines."""
        self.vline.setVisible(visible)
        self.hline.setVisible(visible)

    def _dragged(self, *_: object) -> None:
        self.moved.emit(*self.position())


class MaskOverlay:
    """A binary mask drawn as a semi-transparent colour over the image."""

    def __init__(self, viewbox: pg.ViewBox) -> None:
        self.item = pg.ImageItem()
        self.item.setZValue(10)
        viewbox.addItem(self.item, ignoreBounds=True)
        self.color = MASK_COLOR
        self.opacity = 0.4
        self._image: npt.NDArray | None = None

    def set_image(self, mask: npt.NDArray | None) -> None:
        """Shows a 2D mask (values > 0.5 are inside), or nothing."""
        self._image = None if mask is None else np.asarray(mask) > 0.5
        self._render()

    def set_style(self, opacity: float | None = None, color: tuple[int, int, int] | None = None) -> None:
        """Changes opacity (0-1) and/or colour."""
        if opacity is not None:
            self.opacity = min(1.0, max(0.0, float(opacity)))
        if color is not None:
            self.color = color
        self._render()

    def rgba(self) -> npt.NDArray[np.uint8] | None:
        """The RGBA image currently drawn."""
        if self._image is None:
            return None
        rgba = np.zeros((*self._image.shape, 4), dtype=np.uint8)
        rgba[..., :3] = self.color
        rgba[..., 3] = (self._image * round(255 * self.opacity)).astype(np.uint8)
        return rgba

    def _render(self) -> None:
        rgba = self.rgba()
        if rgba is None:
            self.item.setVisible(False)
            return
        self.item.setImage(rgba, autoLevels=False)
        self.item.setVisible(True)


class CropOverlay(QObject):
    """A resizable rectangle snapped to whole pixels, for the in-plane ranges of a crop box."""

    changed = Signal(int, int, int, int)
    """(row0, row1, col0, col1), half-open, after a user edit."""

    def __init__(self, viewbox: pg.ViewBox) -> None:
        super().__init__()
        self.roi = pg.ROI(
            (0, 0),
            (1, 1),
            snapSize=1.0,
            translateSnap=True,
            scaleSnap=True,
            rotatable=False,
            pen=pg.mkPen(CROP_COLOR, width=1.5),
            hoverPen=pg.mkPen((255, 255, 255), width=2),
        )
        for handle, center in (([1, 1], [0, 0]), ([0, 0], [1, 1]), ([1, 0], [0, 1]), ([0, 1], [1, 0])):
            self.roi.addScaleHandle(handle, center)
        self.roi.setZValue(15)
        viewbox.addItem(self.roi, ignoreBounds=True)
        self.roi.sigRegionChangeFinished.connect(self._finished)
        self._updating = False
        self._shape = (1, 1)
        self.roi.setVisible(False)

    def set_ranges(self, rows: tuple[int, int], cols: tuple[int, int], image_shape: tuple[int, int]) -> None:
        """Shows the rectangle ``[row0, row1) x [col0, col1)`` without emitting :attr:`changed`."""
        self._updating = True
        try:
            self._shape = image_shape
            self.roi.maxBounds = QRectF(0, 0, image_shape[1], image_shape[0])
            self.roi.setPos((cols[0], rows[0]), update=False, finish=False)
            self.roi.setSize((cols[1] - cols[0], rows[1] - rows[0]), update=True, finish=False)
            self.roi.setVisible(True)
        finally:
            self._updating = False

    def ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Current (rows, cols) ranges, rounded to whole pixels and clipped to the image."""
        pos, size = self.roi.pos(), self.roi.size()
        n_rows, n_cols = self._shape
        col0 = min(max(round(pos.x()), 0), n_cols - 1)
        row0 = min(max(round(pos.y()), 0), n_rows - 1)
        col1 = min(max(col0 + max(1, round(size.x())), col0 + 1), n_cols)
        row1 = min(max(row0 + max(1, round(size.y())), row0 + 1), n_rows)
        return (row0, row1), (col0, col1)

    def set_active(self, active: bool) -> None:
        """Solid outline when the current slice is inside the box, dashed otherwise."""
        style = Qt.PenStyle.SolidLine if active else Qt.PenStyle.DashLine
        self.roi.setPen(pg.mkPen(CROP_COLOR, width=1.5, style=style))

    def set_editable(self, editable: bool) -> None:
        """Allows or forbids moving and resizing."""
        self.roi.translatable = editable
        for handle in self.roi.getHandles():
            handle.setVisible(editable)

    def hide(self) -> None:
        """Hides the rectangle."""
        self.roi.setVisible(False)

    def _finished(self, *_: object) -> None:
        if self._updating:
            return
        (row0, row1), (col0, col1) = self.ranges()
        self.changed.emit(row0, row1, col0, col1)


class ArrowOverlay(QObject):
    """The apex arrow of the reorientation step, with a handle dragged around its fixed origin.

    The angle is always the ``rotate_object`` angle (clockwise from up on the natural slice), converted from the
    screen with :mod:`cardiopytomo.core.display`. The origin is ``plot_arrow``'s, the image centre (where
    ``shift_object`` puts the heart); the arrow is :data:`ARROW_LENGTH_FRACTION` of the image's smaller side, with
    a dashed guide line along the whole axis, and the handle keeps :data:`HANDLE_SIZE_PX` screen pixels.
    """

    angle_changed = Signal(float)
    """New angle while the user drags the handle."""
    angle_finished = Signal(float)
    """Angle when the user releases the handle."""

    def __init__(self, viewbox: pg.ViewBox) -> None:
        super().__init__()
        self.guide = pg.PlotCurveItem(pen=pg.mkPen(ARROW_COLOR, width=1, style=Qt.PenStyle.DashLine))
        self.guide.setZValue(29)
        viewbox.addItem(self.guide, ignoreBounds=True)
        self.curve = pg.PlotCurveItem(pen=pg.mkPen(ARROW_COLOR, width=2.5), connect="pairs")
        self.curve.setZValue(30)
        viewbox.addItem(self.curve, ignoreBounds=True)
        self.handle = pg.TargetItem(
            pos=(0, 0),
            size=HANDLE_SIZE_PX,
            symbol="o",
            pen=pg.mkPen(ARROW_COLOR, width=2),
            hoverPen=pg.mkPen((255, 255, 255), width=2),
            brush=pg.mkBrush(255, 70, 70, 110),
        )
        self.handle.setZValue(31)
        viewbox.addItem(self.handle, ignoreBounds=True)
        self.handle.sigPositionChanged.connect(self._moved)
        self.handle.sigPositionChangeFinished.connect(self._finished)
        self.spec: PlaneSpec | None = None
        self.origin = (0.0, 0.0)
        self.length = 10.0
        self.guide_length = 15.0
        self.angle: float | None = None
        self._updating = False
        self._editable = True
        self._set_visible(False)

    def configure(self, spec: PlaneSpec, volume_shape: tuple[int, ...]) -> None:
        """Sets the plane and the volume shape: origin at the image centre, lengths from the image size."""
        self.spec = spec
        self.origin = arrow_origin_display(spec, volume_shape)
        _, rows, cols = plane_shape(spec, volume_shape)
        self.length = ARROW_LENGTH_FRACTION * min(rows, cols)
        self.guide_length = GUIDE_FRACTION * min(rows, cols)
        if self.angle is not None:
            self._redraw()

    def set_angle(self, angle: float | None) -> None:
        """Shows the arrow at ``angle`` (degrees) without emitting, or hides it (None)."""
        if angle is None or self.spec is None:
            self.angle = None
            self._set_visible(False)
            return
        self.angle = float(angle) % 360.0
        self._redraw()
        self._set_visible(True)

    def set_editable(self, editable: bool) -> None:
        """Shows or hides the drag handle."""
        self._editable = editable
        self.handle.setVisible(editable and self.angle is not None)

    def tip(self) -> tuple[float, float]:
        """(row, col) of the arrow tip, pixel-centre coordinates (as the origin)."""
        assert self.spec is not None and self.angle is not None
        drow, dcol = display_direction_from_arrow_angle(self.spec, self.angle)
        return self.origin[0] + self.length * drow, self.origin[1] + self.length * dcol

    def drag_to(self, row: float, col: float) -> None:
        """Moves the handle as a user drag would (used by tests and keyboard control)."""
        self.handle.setPos(QPointF(col + 0.5, row + 0.5))
        self.handle.sigPositionChangeFinished.emit(self.handle)

    def _set_visible(self, visible: bool) -> None:
        self.curve.setVisible(visible)
        self.guide.setVisible(visible)
        self.handle.setVisible(visible and self._editable)

    def _redraw(self) -> None:
        tip_row, tip_col = self.tip()
        ox, oy = self.origin[1] + 0.5, self.origin[0] + 0.5
        tx, ty = tip_col + 0.5, tip_row + 0.5
        ux, uy = (tx - ox) / self.length, (ty - oy) / self.length
        head = max(1.5, 0.18 * self.length)
        xs, ys = [ox, tx], [oy, ty]
        for sign in (1, -1):
            a = math.radians(155 * sign)
            hx = ux * math.cos(a) - uy * math.sin(a)
            hy = ux * math.sin(a) + uy * math.cos(a)
            xs += [tx, tx + head * hx]
            ys += [ty, ty + head * hy]
        self.curve.setData(np.asarray(xs), np.asarray(ys))
        g = self.guide_length
        self.guide.setData(np.array([ox - g * ux, ox + g * ux]), np.array([oy - g * uy, oy + g * uy]))
        self._updating = True
        try:
            self.handle.setPos(QPointF(tx, ty))
        finally:
            self._updating = False

    def _moved(self, *_: object) -> None:
        if self._updating or self.spec is None or self.angle is None:
            return
        position = self.handle.pos()
        drow = position.y() - (self.origin[0] + 0.5)
        dcol = position.x() - (self.origin[1] + 0.5)
        if math.hypot(drow, dcol) < 0.5:
            return
        self.angle = arrow_angle_from_display(self.spec, drow, dcol)
        self._redraw()
        self.angle_changed.emit(self.angle)

    def _finished(self, *_: object) -> None:
        if not self._updating and self.angle is not None:
            self.angle_finished.emit(self.angle)


class ViewerGroup(QObject):
    """Keeps viewers of one volume in step: shared crosshair (which drives the other planes' slices) and crop box."""

    crosshair_changed = Signal(object)
    crop_changed = Signal(object)

    def __init__(self, viewers: list[SliceViewer], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.viewers = list(viewers)
        self.voxel: tuple[int, int, int] | None = None
        self._busy = False
        for viewer in self.viewers:
            viewer.sigCrosshairMoved.connect(lambda voxel, source=viewer: self._crosshair_from(source, voxel))
            viewer.sigSliceChanged.connect(lambda index, source=viewer: self._slice_from(source, index))
            viewer.sigCropBoxChanged.connect(lambda box, source=viewer: self._crop_from(source, box))

    def set_voxel(self, voxel: tuple[int, int, int]) -> None:
        """Moves every viewer's crosshair (and slice) to a voxel."""
        self._crosshair_from(None, voxel)

    def set_crop_box(self, box: CropBox | None) -> None:
        """Shows a crop box on every viewer."""
        for viewer in self.viewers:
            viewer.set_crop_box(box)

    def _crosshair_from(self, source: SliceViewer | None, voxel: tuple[int, int, int]) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            self.voxel = tuple(int(v) for v in voxel)  # type: ignore[assignment]
            for viewer in self.viewers:
                viewer.set_crosshair(self.voxel, follow_slice=viewer is not source)
        finally:
            self._busy = False
        self.crosshair_changed.emit(self.voxel)

    def _slice_from(self, source: SliceViewer, index: int) -> None:
        if self._busy or self.voxel is None:
            return
        voxel = list(self.voxel)
        voxel[source.spec.slice_axis] = index
        self._crosshair_from(source, tuple(voxel))  # type: ignore[arg-type]

    def _crop_from(self, source: SliceViewer, box: CropBox) -> None:
        for viewer in self.viewers:
            if viewer is not source:
                viewer.set_crop_box(box)
        self.crop_changed.emit(box)


def bind_angle_spinbox(viewer: SliceViewer, spinbox: QDoubleSpinBox) -> None:
    """Two-way binding between a viewer's apex arrow and a spin box (degrees, wrapping 0-360).

    Typing in the spin box redraws the arrow; dragging the arrow updates the spin box. Neither direction echoes.
    """
    spinbox.setRange(0.0, 360.0)
    spinbox.setWrapping(True)
    spinbox.setDecimals(1)
    spinbox.setSingleStep(0.5)
    spinbox.setSuffix(" °")
    if viewer.arrow_angle is not None:
        spinbox.setValue(viewer.arrow_angle)

    def from_spinbox(value: float) -> None:
        viewer.set_arrow_angle(value % 360.0)

    def from_arrow(angle: float) -> None:
        spinbox.blockSignals(True)
        try:
            spinbox.setValue(angle)
        finally:
            spinbox.blockSignals(False)

    spinbox.valueChanged.connect(from_spinbox)
    viewer.sigArrowAngleChanged.connect(from_arrow)
