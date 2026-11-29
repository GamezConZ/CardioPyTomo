"""Slice viewer: planes, clinical mouse conventions, LUT, window/level and the interactive overlays."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QDoubleSpinBox

from cardiopytomo.core.display import AXIAL, CORONAL, display_direction_from_arrow_angle, plane_image
from cardiopytomo.core.models import CropBox
from cardiopytomo.ui.widgets.overlays import ViewerGroup, bind_angle_spinbox
from cardiopytomo.ui.widgets.slice_viewer import SliceViewer
from qt_helpers import SignalRecorder, process_events

pytestmark = pytest.mark.gui
SHAPE = (40, 44, 36)
VOLUME = np.random.default_rng(0).random(SHAPE).astype(np.float32) * 100


class FakeEvent:
    """Duck-typed pyqtgraph mouse/wheel event (positions are pyqtgraph Points, as in real events)."""

    def __init__(
        self,
        *,
        button: Qt.MouseButton = Qt.MouseButton.NoButton,
        delta: int = 0,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
        pos: tuple[float, float] = (100, 100),
        last: tuple[float, float] = (100, 100),
        double: bool = False,
    ) -> None:
        self._button, self._delta, self._modifiers = button, delta, modifiers
        self._pos, self._last, self._double = pg.Point(*pos), pg.Point(*last), double
        self.accepted = False

    def button(self) -> Qt.MouseButton:
        return self._button

    def delta(self) -> int:
        return self._delta

    def modifiers(self) -> Qt.KeyboardModifier:
        return self._modifiers

    def pos(self) -> pg.Point:
        return self._pos

    def lastPos(self) -> pg.Point:
        return self._last

    def screenPos(self) -> pg.Point:
        return self._pos

    def lastScreenPos(self) -> pg.Point:
        return self._last

    def double(self) -> bool:
        return self._double

    def isFinish(self) -> bool:
        return False

    def accept(self) -> None:
        self.accepted = True

    def ignore(self) -> None:
        self.accepted = False


@pytest.fixture
def viewer(qapp: Any) -> SliceViewer:
    widget = SliceViewer("test")
    widget.resize(420, 460)
    widget.set_volume(VOLUME, (5.31, 5.31, 5.31), "axial")
    widget.show()
    process_events()
    yield widget
    widget.close()


def test_planes_and_slices(viewer: SliceViewer) -> None:
    assert viewer.n_slices == SHAPE[2] and viewer.slice_index == SHAPE[2] // 2
    assert np.array_equal(viewer.current_image(), plane_image(VOLUME, AXIAL, SHAPE[2] // 2))
    assert [label.toPlainText() for label in viewer.edge_labels] == ["A", "P", "R", "L"]
    viewer.set_volume(VOLUME, (5.31,) * 3, "coronal", slice_index=3)
    assert viewer.n_slices == SHAPE[1] and viewer.slice_index == 3
    assert np.array_equal(viewer.current_image(), plane_image(VOLUME, CORONAL, 3))
    changed = SignalRecorder(viewer.sigSliceChanged)
    viewer.set_slice(999)
    assert viewer.slice_index == SHAPE[1] - 1 and changed.calls == [(SHAPE[1] - 1,)]


def test_wheel_changes_slice_and_ctrl_wheel_zooms(viewer: SliceViewer) -> None:
    start = viewer.slice_index
    viewer.viewbox.wheelEvent(FakeEvent(delta=120))
    viewer.viewbox.wheelEvent(FakeEvent(delta=120))
    viewer.viewbox.wheelEvent(FakeEvent(delta=-120))
    assert viewer.slice_index == start + 1
    before = viewer.viewbox.viewRange()
    event = FakeEvent(delta=240, modifiers=Qt.KeyboardModifier.ControlModifier)
    viewer.viewbox.wheelEvent(event)
    after = viewer.viewbox.viewRange()
    assert event.accepted and viewer.slice_index == start + 1
    assert (after[0][1] - after[0][0]) < (before[0][1] - before[0][0])  # zoomed in


def test_right_drag_is_window_level_and_left_drag_pans(viewer: SliceViewer) -> None:
    low, high = viewer.levels
    viewer.viewbox.mouseDragEvent(
        FakeEvent(button=Qt.MouseButton.RightButton, pos=(140, 100), last=(100, 100))
    )
    wide_low, wide_high = viewer.levels
    assert (wide_high - wide_low) > (high - low)  # horizontal drag widens the window
    viewer.viewbox.mouseDragEvent(
        FakeEvent(button=Qt.MouseButton.RightButton, pos=(100, 130), last=(100, 100))
    )
    assert sum(viewer.levels) / 2 > (wide_low + wide_high) / 2  # downward drag moves the level
    before = viewer.viewbox.viewRange()
    viewer.viewbox.mouseDragEvent(
        FakeEvent(button=Qt.MouseButton.LeftButton, pos=(120, 100), last=(100, 100))
    )
    assert viewer.viewbox.viewRange()[0] != before[0]  # panned


def test_double_click_and_r_reset_view_and_levels(viewer: SliceViewer) -> None:
    default = viewer.levels
    viewer.set_levels(10, 20)
    viewer.viewbox.mouseClickEvent(FakeEvent(button=Qt.MouseButton.LeftButton, double=True))
    assert viewer.levels == default
    viewer.set_levels(10, 20)
    shortcuts = [s for s in viewer.findChildren(QShortcut) if s.key() == QKeySequence("R")]
    assert len(shortcuts) == 1
    shortcuts[0].activated.emit()
    assert viewer.levels == default


def test_lut_and_readout(viewer: SliceViewer) -> None:
    viewer.set_lut("Hot")
    assert viewer.lut == "Hot" and viewer.lut_combo.currentText() == "Hot"
    with pytest.raises(ValueError):
        viewer.set_lut("Nope")
    text = viewer.describe_pixel(2, 3)
    assert "x=3" in text and "y=2" in text and f"z={viewer.slice_index}" in text
    assert f"{VOLUME[3, 2, viewer.slice_index]:.4g}" in text


def test_mask_overlay(viewer: SliceViewer) -> None:
    mask = VOLUME > 50
    viewer.set_mask(mask, opacity=0.5)
    rgba = viewer.mask_overlay.rgba()
    expected = plane_image(mask, AXIAL, viewer.slice_index)
    assert rgba.shape == (*expected.shape, 4) and np.array_equal(rgba[..., 3] > 0, expected)
    assert rgba[..., 3].max() == 128
    viewer.set_mask_opacity(0.0)
    assert viewer.mask_overlay.rgba()[..., 3].max() == 0
    with pytest.raises(ValueError, match="shape"):
        viewer.set_mask(np.zeros((2, 2, 2)))
    viewer.set_mask(None)
    assert viewer.mask_overlay.rgba() is None


def test_crop_box_two_way_without_echo(qapp: Any) -> None:
    viewers = [SliceViewer() for _ in range(3)]
    for widget, plane in zip(viewers, ("axial", "coronal", "sagittal"), strict=True):
        widget.set_volume(VOLUME, (5.31,) * 3, plane)
    group = ViewerGroup(viewers)
    box = CropBox((5, 30), (6, 40), (8, 28))
    emitted = [SignalRecorder(w.sigCropBoxChanged) for w in viewers]
    group.set_crop_box(box)
    assert all(w.crop_box == box for w in viewers) and all(r.count == 0 for r in emitted)
    (rows, cols) = viewers[0].crop_overlay.ranges()
    assert rows == (6, 40) and cols == (5, 30)  # axial: rows y, cols x
    viewers[1].crop_overlay.roi.setPos((2, 3))  # user moves the coronal rectangle (cols x, rows z flipped)
    expected = CropBox((2, 27), (6, 40), (13, 33))
    assert emitted[1].calls == [(expected,)] and emitted[0].count == 0 and emitted[2].count == 0
    assert viewers[0].crop_box == expected and viewers[2].crop_box == expected


def test_crosshair_synchronises_planes(qapp: Any) -> None:
    viewers = [SliceViewer() for _ in range(3)]
    for widget, plane in zip(viewers, ("axial", "coronal", "sagittal"), strict=True):
        widget.set_volume(VOLUME, (5.31,) * 3, plane)
    group = ViewerGroup(viewers)
    group.set_voxel((10, 20, 30))
    assert [w.slice_index for w in viewers] == [30, 20, 10]
    axial = viewers[0]
    axial.crosshair.vline.setValue(5.5)  # user drags the vertical line of the axial view to x = 5
    axial.crosshair.vline.sigDragged.emit(axial.crosshair.vline)
    assert group.voxel == (5, 20, 30) and viewers[2].slice_index == 5
    axial.set_slice(12)  # scrolling the axial view moves z in the other planes
    assert group.voxel == (5, 20, 12) and viewers[1].crosshair_voxel == (5, 20, 12)
    assert viewers[1].slice_index == 20


def test_arrow_follows_angle_and_drag(viewer: SliceViewer) -> None:
    viewer.set_arrow_angle(90.0)
    origin = viewer.arrow.origin
    drow, dcol = display_direction_from_arrow_angle(AXIAL, 90.0)
    length = viewer.arrow.length
    assert length == pytest.approx(0.3 * min(SHAPE[0], SHAPE[1]))  # 30 % of the image's smaller side
    assert viewer.arrow.tip() == pytest.approx((origin[0] + length * drow, origin[1] + length * dcol))
    changed, finished = (
        SignalRecorder(viewer.sigArrowAngleChanged),
        SignalRecorder(viewer.sigArrowAngleFinished),
    )
    viewer.arrow.drag_to(origin[0], origin[1] - 8)  # left on the radiological axial = −x on the natural slice
    assert changed.calls[-1][0] == pytest.approx(0.0) and finished.calls[-1][0] == pytest.approx(0.0)
    assert viewer.arrow_angle == pytest.approx(0.0)
    viewer.set_arrow_angle(45.0, editable=False)
    assert not viewer.arrow.handle.isVisible()
    viewer.set_arrow_angle(None)
    assert viewer.arrow_angle is None and not viewer.arrow.curve.isVisible()


def test_angle_spinbox_binding_is_two_way_without_echo(viewer: SliceViewer) -> None:
    viewer.set_arrow_angle(225.0)
    spin = QDoubleSpinBox()
    bind_angle_spinbox(viewer, spin)
    assert spin.value() == pytest.approx(225.0)
    emitted, spin_changes = SignalRecorder(viewer.sigArrowAngleChanged), SignalRecorder(spin.valueChanged)
    spin.setValue(300.5)
    assert viewer.arrow_angle == pytest.approx(300.5) and emitted.count == 0
    origin = viewer.arrow.origin
    viewer.arrow.drag_to(origin[0] + 6, origin[1])  # down on the axial = +y on the natural slice = 90°
    assert spin.value() == pytest.approx(90.0) and spin_changes.count == 1  # only the user's setValue echoed
    assert spin.wrapping() and spin.maximum() == 360.0


def test_stack_mode_and_clear(viewer: SliceViewer) -> None:
    stack = VOLUME[:, :, :10]
    viewer.set_stack(stack, (5.0, 4.0), 6.0, ("ANT", "INF", "SEP", "LAT"), ("ÁPEX", "BASE"))
    assert viewer.n_slices == 40 and [label.toPlainText() for label in viewer.edge_labels] == [
        "ANT",
        "INF",
        "SEP",
        "LAT",
    ]
    assert "ÁPEX→BASE" in viewer.position_label.text()
    viewer.clear()
    assert viewer.current_image() is None and not viewer.slider.isEnabled()


# ---------------------------------------------------------------------------------------------- screen geometry
# Regression tests for the collapsed-overlay bug (ImageItem.setRect before the first image scaled it 64x): they
# check where things are drawn on screen (scene coordinates), not only their data coordinates.


def _scene_point(viewer: SliceViewer, x: float, y: float) -> tuple[float, float]:
    from PySide6.QtCore import QPointF

    point = viewer.viewbox.mapViewToScene(QPointF(x, y))
    return point.x(), point.y()


def _image_scene_rect(viewer: SliceViewer) -> Any:
    return viewer.image.mapRectToScene(viewer.image.boundingRect())


def _shown(qapp: Any, volume: np.ndarray, plane: str = "axial", *, before_show: bool = True) -> SliceViewer:
    widget = SliceViewer("geometry")
    widget.resize(480, 520)
    if before_show:
        widget.set_volume(volume, (5.31, 5.31, 5.31), plane)
        widget.show()
    else:
        widget.show()
        process_events(0.05)
        widget.set_volume(volume, (5.31, 5.31, 5.31), plane)
    process_events(0.1)
    return widget


@pytest.mark.parametrize("before_show", [True, False])
def test_image_keeps_identity_transform_from_the_first_volume(qapp: Any, before_show: bool) -> None:
    widget = _shown(qapp, VOLUME, before_show=before_show)
    assert widget.image_rect() == pytest.approx((0, 0, SHAPE[0], SHAPE[1]))  # axial: cols x, rows y
    small = np.ones((20, 16, 12), np.float32)  # a different shape must not keep a stale scale either
    widget.set_volume(small, (5.31,) * 3, "axial")
    assert widget.image_rect() == pytest.approx((0, 0, 20, 16))
    widget.close()


@pytest.mark.parametrize("plane", ["axial", "coronal", "sagittal"])
def test_edge_labels_sit_on_the_image_edges_from_the_first_frame(qapp: Any, plane: str) -> None:
    widget = _shown(qapp, VOLUME, plane)
    rect = _image_scene_rect(widget)
    assert rect.width() > 150 and rect.height() > 150  # the image fills the view, not a few pixels
    centres = [label.mapToScene(label.boundingRect().center()) for label in widget.edge_labels]
    top, bottom, left, right = centres
    tol_x, tol_y = 0.15 * rect.width(), 0.15 * rect.height()
    assert abs(top.x() - rect.center().x()) < tol_x and rect.top() <= top.y() < rect.top() + tol_y
    assert abs(bottom.x() - rect.center().x()) < tol_x and rect.bottom() - tol_y < bottom.y() <= rect.bottom()
    assert abs(left.y() - rect.center().y()) < tol_y and rect.left() <= left.x() < rect.left() + tol_x
    assert abs(right.y() - rect.center().y()) < tol_y and rect.right() - tol_x < right.x() <= rect.right()
    assert right.x() - left.x() > 0.6 * rect.width() and bottom.y() - top.y() > 0.6 * rect.height()
    widget.close()


@pytest.mark.parametrize("plane", ["axial", "coronal"])
def test_arrow_is_centred_and_proportional_on_screen(qapp: Any, plane: str) -> None:
    widget = _shown(qapp, VOLUME, plane)
    widget.set_arrow_angle(30.0)
    process_events(0.05)
    rect = _image_scene_rect(widget)
    origin = widget.arrow.origin
    ox, oy = _scene_point(widget, origin[1] + 0.5, origin[0] + 0.5)
    pixel = rect.width() / widget.image_rect()[2]
    assert abs(ox - rect.center().x()) <= 1.5 * pixel and abs(oy - rect.center().y()) <= 1.5 * pixel
    handle = widget.arrow.handle.mapToScene(widget.arrow.handle.boundingRect().center())
    length_px = float(np.hypot(handle.x() - ox, handle.y() - oy))
    expected = 0.3 * min(rect.width(), rect.height())
    assert length_px == pytest.approx(expected, rel=0.05)  # ~30 % of the image, never ~1 unit
    widget.close()


def test_small_handle_drags_give_small_monotonic_angle_changes(qapp: Any) -> None:
    widget = _shown(qapp, VOLUME, "axial")
    widget.set_arrow_angle(40.0)
    process_events(0.05)
    angles = [widget.arrow_angle]
    for _ in range(6):  # move the handle 3 screen pixels at a time, perpendicular to the arrow
        handle = widget.arrow.handle.mapToScene(widget.arrow.handle.boundingRect().center())
        ox, oy = _scene_point(widget, widget.arrow.origin[1] + 0.5, widget.arrow.origin[0] + 0.5)
        ux, uy = (handle.x() - ox), (handle.y() - oy)
        norm = float(np.hypot(ux, uy))
        target = widget.viewbox.mapSceneToView(handle + pg.Point(-uy / norm * 3, ux / norm * 3))
        widget.arrow.drag_to(target.y() - 0.5, target.x() - 0.5)
        angles.append(widget.arrow_angle)
    steps = np.diff(np.unwrap(np.radians(angles)))
    assert np.all(np.sign(steps) == np.sign(steps[0]))  # monotonic
    assert np.all(np.abs(np.degrees(steps)) < 4.0) and np.all(np.abs(np.degrees(steps)) > 0.5)  # small, real
    widget.close()


def _overlay_geometry(widget: SliceViewer) -> dict[str, tuple[float, ...]]:
    """Scene geometry of the image and every overlay."""
    rect = _image_scene_rect(widget)
    roi = widget.crop_overlay.roi.mapRectToScene(widget.crop_overlay.roi.boundingRect())
    handle = widget.arrow.handle.mapToScene(widget.arrow.handle.boundingRect().center())
    return {
        "image": (rect.x(), rect.y(), rect.width(), rect.height()),
        "vline": _scene_point(widget, widget.crosshair.vline.value(), 0)[:1],
        "hline": _scene_point(widget, 0, widget.crosshair.hline.value())[1:],
        "crop": (roi.x(), roi.y(), roi.width(), roi.height()),
        "arrow": (handle.x(), handle.y()),
    }


@pytest.mark.parametrize("plane", ["axial", "coronal"])
def test_visual_smoothing_keeps_every_overlay_in_place(qapp: Any, plane: str) -> None:
    """Toggling the smoothing (x4 upsampling with inverse scale) moves nothing on screen."""
    widget = _shown(qapp, VOLUME, plane)
    widget.set_crosshair((12, 20, 25), follow_slice=True)
    widget.set_crop_box(CropBox((5, 30), (6, 40), (8, 28)))
    widget.set_arrow_angle(57.0)
    process_events(0.05)
    before = _overlay_geometry(widget)
    image_before = widget.image_rect()
    widget.set_display_smoothing(True)
    process_events(0.05)
    assert widget.display_smoothing and widget.image.image.shape[0] == 4 * widget.current_image().shape[0]
    on = _overlay_geometry(widget)
    widget.set_display_smoothing(False)
    process_events(0.05)
    off = _overlay_geometry(widget)
    for name in before:
        assert on[name] == pytest.approx(before[name], abs=0.01), name
        assert off[name] == pytest.approx(before[name], abs=0.01), name
    assert widget.image_rect() == pytest.approx(image_before)
    assert widget.describe_pixel(3, 4) == SliceViewer.describe_pixel(
        widget, 3, 4
    )  # readout in original pixels
    widget.close()


def test_smoothing_survives_slice_and_volume_changes(qapp: Any) -> None:
    widget = _shown(qapp, VOLUME, "axial")
    widget.set_display_smoothing(True)
    widget.set_slice(widget.slice_index + 3)
    assert widget.image.image.shape == (4 * SHAPE[1], 4 * SHAPE[0])
    widget.set_volume(np.ones((20, 16, 12), np.float32), (5.31,) * 3, "axial")
    assert widget.image_rect() == pytest.approx((0, 0, 20, 16)) and widget.image.image.shape == (64, 80)
    widget.close()


def test_reset_returns_to_the_default_window_not_the_hot_maximum(qapp: Any) -> None:
    volume = np.ones((30, 30, 30), np.float32) * 5
    volume[0, 0, :] = 300.0  # hot extracardiac focus
    widget = SliceViewer()
    widget.set_volume(volume, (5.0,) * 3, "axial")
    assert widget.levels == widget.default_levels and widget.default_levels[1] < 300.0
    widget.set_default_levels(0, 42)
    assert widget.levels == (0.0, 42.0)
    widget.set_levels(1, 2)
    widget.reset_view()
    assert widget.levels == (0.0, 42.0)
