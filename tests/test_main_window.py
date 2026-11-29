"""Main window: disclaimer, tabs, device selector, console, themes, recipe import, self-test and test viewer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QTabWidget

from cardiopytomo import config
from cardiopytomo.core import privacy, runtime
from cardiopytomo.core.models import CropBox, PipelineManifest, ReconstructionParams, to_dict
from cardiopytomo.ui.logging_bridge import setup_logging
from cardiopytomo.ui.main_window import MainWindow
from qt_helpers import SignalRecorder, process_events, wait_until

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qapp: Any, qsettings: Any, tmp_path: Path) -> Any:
    setup = setup_logging(logging.INFO, log_dir=tmp_path)
    main = MainWindow(logging_setup=setup, settings=qsettings)
    main.show()
    process_events()
    yield main
    main.close()
    setup.close()
    privacy.clear()


def test_disclaimer_tabs_and_console(window: MainWindow) -> None:
    assert config.DISCLAIMER in window.windowTitle()
    assert window.disclaimer_label.text() == config.DISCLAIMER
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
        "1 · Importación",
        "2 · Reconstrucción",
        "3 · Recorte y máscara",
        "4 · Reorientación",
        "5 · Ejes y exportación",
    ]
    wait_until(lambda: "Main window ready" in window.console.text())
    toggle = window.console_dock.toggleViewAction()
    toggle.trigger()
    assert window.console_dock.isHidden()
    toggle.trigger()
    assert not window.console_dock.isHidden()


def test_device_selector(window: MainWindow) -> None:
    items = [window.device_combo.itemText(i) for i in range(window.device_combo.count())]
    assert items == runtime.available_devices()
    assert window.state.device == "cpu" and "cpu" in window.device_label.text()


def test_theme_switch_is_applied_and_remembered(window: MainWindow, qsettings: Any) -> None:
    app = QApplication.instance()
    window.set_theme("dark")
    assert app.property("cardiopytomo_theme") == "dark" and qsettings.value("theme") == "dark"
    assert app.palette().window().color().lightness() < 100
    window.set_theme("light")
    assert app.property("cardiopytomo_theme") == "light" and window.theme_actions["light"].isChecked()


def test_recipe_import(window: MainWindow, tmp_path: Path) -> None:
    folder = tmp_path / "Perez_Garcia_Juan"
    folder.mkdir()
    manifest = PipelineManifest(
        reconstruction={"params": to_dict(ReconstructionParams(n_iters=6, collimator_code="ME-LEHR"))},
        crop={"params": to_dict(CropBox((1, 60), (2, 61), (20, 44)))},
    )
    path = folder / config.MANIFEST_FILENAME
    path.write_text(manifest.to_json(), encoding="utf-8")
    changed = SignalRecorder(window.state.recipe_changed)
    recipe = window.load_recipe(path)
    assert changed.count == 1 and recipe.reconstruction.n_iters == 6 and recipe.crop.z == (20, 44)
    wait_until(lambda: "Recipe imported: steps reconstruction, crop" in window.console.text())
    assert "Perez_Garcia_Juan" not in window.console.text()


def test_close_saves_layout(window: MainWindow, qsettings: Any) -> None:
    window.close()
    assert qsettings.value("geometry") is not None and qsettings.value("console_visible") in (True, "true")


@pytest.mark.slow
def test_self_test_and_test_viewer(window: MainWindow) -> None:
    busy = SignalRecorder(window.runner.busy_changed)
    signals = window.run_self_test()
    assert signals is not None and not window.self_test_action.isEnabled()
    wait_until(lambda: window.last_self_test is not None, timeout_s=120)
    wait_until(lambda: busy.count >= 2)
    report = window.last_self_test
    assert report.passed, report.summary_lines()
    assert window.self_test_action.isEnabled() and window.self_test_dialog.isVisible()
    assert "PASSED" in window.self_test_dialog.text.toPlainText()

    viewer = window.open_test_viewer()
    assert viewer is not None and viewer.isVisible()
    viewer.findChild(QTabWidget).setCurrentIndex(1)
    process_events(0.2)
    for view in (
        viewer.axial_view,
        viewer.xz_view,
    ):  # first frame: labels on the edges, arrow centred and long
        rect = view.image.mapRectToScene(view.image.boundingRect())
        top = view.edge_labels[0].mapToScene(view.edge_labels[0].boundingRect().center())
        left = view.edge_labels[2].mapToScene(view.edge_labels[2].boundingRect().center())
        assert rect.width() > 150 and abs(top.x() - rect.center().x()) < 0.15 * rect.width()
        assert abs(left.y() - rect.center().y()) < 0.15 * rect.height()
        assert view.arrow.length == pytest.approx(0.3 * min(view.image_rect()[2:]))
    assert all(p.crop_box is not None for p in viewer.planes)
    assert viewer.axial_spin.value() == pytest.approx(report.estimate.axial_deg, abs=0.05)
    before = viewer.previews["sa"].current_image().copy()
    origin = viewer.axial_view.arrow.origin
    viewer.axial_view.arrow.drag_to(origin[0] + 10, origin[1])  # drag the axial apex arrow
    assert viewer.axial_spin.value() == pytest.approx(viewer.axial_view.arrow_angle, abs=0.05)
    assert not (viewer.previews["sa"].current_image() == before).all()  # ASNC preview recomputed
    # changing Axial A with the spin box refreshes the x–z plane (top right) and the previews
    xz_before = viewer.xz_view.current_image().copy()
    sa_before = viewer.previews["sa"].current_image().copy()
    viewer.axial_spin.setValue((viewer.axial_spin.value() + 25) % 360)
    wait_until(lambda: not np.array_equal(viewer.xz_view.current_image(), xz_before), timeout_s=10)
    wait_until(lambda: not np.array_equal(viewer.previews["sa"].current_image(), sa_before), timeout_s=10)
    viewer.close()
