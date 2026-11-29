"""Phase 3 widgets: triplanar viewer, review strip (screen geometry) and load report panel."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardiopytomo import config
from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.models import CropBox
from cardiopytomo.ui.widgets.cardiac_strip import CardiacStripWidget, strip_image_rect
from cardiopytomo.ui.widgets.report_panel import LoadReportPanel
from cardiopytomo.ui.widgets.triplanar import TriplanarViewer
from dicom_mocks import MEDISO_INTERVIEWXP, MOCK_PATIENT_NAME, WELL_FORMED, ramp_projections, write_nm_file
from qt_helpers import SignalRecorder, process_events
from test_slice_viewer import FakeEvent

pytestmark = pytest.mark.gui


# ---------------------------------------------------------------------------------------------- triplanar
def test_triplanar_shares_lut_levels_crop_and_crosshair(qapp: Any, phantom_study: Any) -> None:
    _, phantom, _ = phantom_study
    widget = TriplanarViewer()
    widget.set_volume(phantom)
    axial, coronal, sagittal = widget.viewers
    assert [v.slice_index for v in widget.viewers] == [32, 32, 32]
    widget.viewers[1].set_lut("Hot")
    widget.viewers[1].lut_combo.currentTextChanged.emit("Hot")
    assert all(v.lut == "Hot" for v in widget.viewers)
    levels = SignalRecorder(axial.sigLevelsChanged)
    coronal.set_levels(5.0, 50.0)
    assert (
        axial.levels == (5.0, 50.0) and sagittal.levels == (5.0, 50.0) and levels.count == 1
    )  # no ping-pong
    box = CropBox((10, 50), (12, 52), (20, 44))
    changed = SignalRecorder(widget.crop_changed)
    widget.set_crop_box(box)
    assert widget.crop_box == box and changed.count == 0
    sagittal.crop_overlay.roi.setPos((5, 2))  # user moves the sagittal rectangle (cols y, rows z flipped)
    assert changed.count == 1 and axial.crop_box == changed.calls[0][0]
    mask = np.zeros(phantom.array.shape, np.float32)
    mask[30:34, 30:34, 30:34] = 1
    widget.set_mask(mask, opacity=0.5)
    assert axial.mask_overlay.rgba() is not None
    widget.set_volume(None)
    assert axial.current_image() is None


# ---------------------------------------------------------------------------------------------- strip
@pytest.fixture
def strip(qapp: Any, phantom_session: Any) -> CardiacStripWidget:
    widget = CardiacStripWidget()
    widget.resize(1100, 620)
    widget.set_views(phantom_session.views)
    widget.show()
    process_events(0.15)
    yield widget
    widget.close()


def _tile_scene_rects(widget: CardiacStripWidget, name: str) -> list[Any]:
    from PySide6.QtCore import QRectF

    box = widget.boxes[name]
    return [box.mapViewToScene(QRectF(t.x0, 0, t.width, t.height)).boundingRect() for t in widget.tiles[name]]


def test_strip_rows_are_ejec_elv_elh_top_to_bottom(strip: CardiacStripWidget) -> None:
    tops = [_tile_scene_rects(strip, name)[0].top() for name in ("sa", "vla", "hla")]
    assert tops == sorted(tops)
    assert [t.label.split()[1] for t in strip.tiles["sa"]][:1] == ["EJEC"]
    assert strip.tiles["vla"][0].label.endswith("ELV") and strip.tiles["hla"][0].label.endswith("ELH")
    assert strip.lut == config.REVIEW_LUT == "Cool"


def test_strip_tiles_are_contiguous_and_labelled_top_left(strip: CardiacStripWidget) -> None:
    for name in ("sa", "vla", "hla"):
        stack = strip.views.stacks()[name]
        tiles = strip.tiles[name]
        assert 8 <= len(tiles) <= 12
        assert strip_image_rect(strip, name) == pytest.approx(
            (0, 0, len(tiles) * stack.shape[2], stack.shape[1])
        )
        rects = _tile_scene_rects(strip, name)
        assert rects[0].width() > 20  # visible tiles, not collapsed
        for left, right in itertools.pairwise(rects):
            assert right.left() == pytest.approx(left.right(), abs=0.5)  # no gap between tiles
        for rect, label in zip(rects, strip.labels[name], strict=False):
            corner = label.mapToScene(label.boundingRect().topLeft())
            assert rect.left() <= corner.x() < rect.left() + 0.35 * rect.width()
            assert rect.top() <= corner.y() < rect.top() + 0.35 * rect.height()


def test_strip_labels_are_one_based_and_follow_ranges(strip: CardiacStripWidget) -> None:
    strip.set_range("sa", 2, 11, 3)
    assert strip.indices()["sa"] == [2, 5, 8, 11]
    assert [t.label for t in strip.tiles["sa"]] == ["3 EJEC", "6 EJEC", "9 EJEC", "12 EJEC"]
    first, last, step = strip.range_spins["sa"]
    assert (first.value(), last.value(), step.value()) == (3, 12, 3)
    last.setValue(9)  # user edits the 1-based spin box
    assert strip.indices()["sa"] == [2, 5, 8]
    strip.boxes["sa"].wheelEvent(FakeEvent(delta=120))  # wheel shifts the row by one step
    assert strip.indices()["sa"] == [5, 8, 11]


def test_strip_common_levels_and_window_level(strip: CardiacStripWidget) -> None:
    maximum = max(float(s.max()) for s in strip.views.stacks().values())
    assert strip.levels == (0.0, pytest.approx(maximum))
    assert all(
        image.levels is not None and tuple(image.levels) == pytest.approx(strip.levels)
        for image in strip.images.values()
    )
    from PySide6.QtCore import Qt

    strip.boxes["hla"].mouseDragEvent(
        FakeEvent(button=Qt.MouseButton.RightButton, pos=(150, 100), last=(100, 100))
    )
    widened = strip.levels
    assert widened[1] - widened[0] > maximum
    assert all(tuple(image.levels) == pytest.approx(widened) for image in strip.images.values())  # all rows
    strip.boxes["sa"].mouseClickEvent(FakeEvent(button=Qt.MouseButton.LeftButton, double=True))
    assert strip.levels == (0.0, pytest.approx(maximum))


def test_strip_smoothing_is_visual_only_and_keeps_geometry(strip: CardiacStripWidget) -> None:
    def flat(name: str) -> list[float]:
        return [value for rect in _tile_scene_rects(strip, name) for value in rect.getRect()]

    before = {name: flat(name) for name in ("sa", "vla", "hla")}
    labels = [label.mapToScene(label.boundingRect().topLeft()) for label in strip.labels["sa"]]
    strip.smooth_check.setChecked(True)
    process_events(0.05)
    assert strip.display_smoothing
    stack = strip.views.stacks()["sa"]
    assert strip.images["sa"].image.shape == (4 * stack.shape[1], 4 * stack.shape[2] * len(strip.tiles["sa"]))
    for name in before:
        assert flat(name) == pytest.approx(before[name], abs=0.01)
        assert (
            strip_image_rect(strip, name)[2] == len(strip.tiles[name]) * strip.views.stacks()[name].shape[2]
        )
    after = [label.mapToScene(label.boundingRect().topLeft()) for label in strip.labels["sa"]]
    assert [c for p in after for c in (p.x(), p.y())] == pytest.approx(
        [c for p in labels for c in (p.x(), p.y())], abs=0.01
    )
    np.testing.assert_array_equal(strip.views.sa, stack)  # the data are untouched


# ---------------------------------------------------------------------------------------------- report panel
def test_report_panel_badges_for_the_mediso_profile(qapp: Any, tmp_path: Path) -> None:
    study = load_projections(write_nm_file(tmp_path / "m.dcm", ramp_projections(), MEDISO_INTERVIEWXP))
    panel = LoadReportPanel()
    panel.show_study(study)
    assert {"fallback", "ror_filled", "position:FFS", "intensity_mismatch", "orientation_assumed"} <= set(
        panel.badges
    )
    text = panel.toPlainText()
    assert "sugerido ME-LEHR" in text and study.acquisition.anonymized_id in text and "653" in text
    assert MOCK_PATIENT_NAME.split("^")[0] not in text


def test_report_panel_for_native_reader_and_volume(qapp: Any, tmp_path: Path, phantom_study: Any) -> None:
    study = load_projections(write_nm_file(tmp_path / "ok.dcm", ramp_projections(), WELL_FORMED))
    panel = LoadReportPanel()
    panel.show_study(study)
    assert "reader" in panel.badges and "fallback" not in panel.badges and "ror_filled" not in panel.badges
    panel.show_volume(phantom_study[1])
    assert panel.badges == ["volume", "frame:scanner"] and "se salta el Paso 2" in panel.toPlainText()
    panel.clear_report()
    assert panel.badges == []


def test_strip_rows_share_the_height_without_black_bands(strip: CardiacStripWidget) -> None:
    """Each row's height follows its content, so consecutive rows of tiles nearly touch."""
    rows = {name: _tile_scene_rects(strip, name) for name in ("sa", "vla", "hla")}
    height = strip.canvas.height()
    for upper, lower in (("sa", "vla"), ("vla", "hla")):
        gap = rows[lower][0].top() - rows[upper][0].bottom()
        assert -0.5 <= gap < 0.08 * height, (upper, lower, gap)
