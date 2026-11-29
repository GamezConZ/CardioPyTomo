"""Whole 5-step workflow in the main window, then the saved recipe replayed in a new session (block 3B)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardiopytomo.core import privacy
from cardiopytomo.core.collimator import preset_psf_meta
from cardiopytomo.core.synthetic_phantom import cardiac_orbit, make_cardiac_phantom, simulate_projections
from cardiopytomo.ui.logging_bridge import setup_logging
from cardiopytomo.ui.main_window import MainWindow
from dicom_mocks import MEDISO_INTERVIEWXP, write_nm_file
from qt_helpers import SignalRecorder, process_events

pytestmark = [pytest.mark.gui, pytest.mark.slow]


def _wait(signals: Any, timeout_s: float = 180) -> None:
    assert signals is not None
    SignalRecorder(signals.done).wait(timeout_s=timeout_s)
    process_events(0.1)


@pytest.fixture
def make_window(qapp: Any, tmp_path: Path) -> Any:
    windows, setups = [], []

    def factory() -> MainWindow:
        from PySide6.QtCore import QSettings

        setup = setup_logging(logging.INFO, log_dir=tmp_path / f"logs{len(windows)}")
        settings = QSettings(str(tmp_path / f"settings{len(windows)}.ini"), QSettings.Format.IniFormat)
        window = MainWindow(logging_setup=setup, settings=settings)
        window.show()
        windows.append(window)
        setups.append(setup)
        return window

    yield factory
    for window in windows:
        window.runner.wait(30000)
        window.close()
    for setup in setups:
        setup.close()
    privacy.clear()


def _run_five_steps(window: MainWindow, load: Any, tmp_path: Path, axial_adjustment: float) -> Path:
    import_tab, recon_tab, crop_tab, reorient_tab, export_tab = window.tab_widgets
    _wait(load(import_tab))
    assert window.tabs.isTabEnabled(1)
    recon_tab.iterations.setValue(2)
    recon_tab.subsets.setValue(8)
    _wait(recon_tab.run())
    assert window.tabs.isTabEnabled(2)
    crop_tab.suggest()
    assert crop_tab.confirm() and window.tabs.isTabEnabled(3)
    reorient_tab.axial_spin.setValue(reorient_tab.axial_spin.value() + axial_adjustment)
    reorient_tab.update_preview()
    reorient_tab.apply()
    assert window.tabs.isTabEnabled(4) and window.save_recipe_action.isEnabled()
    _wait(export_tab.export(tmp_path / "export"))
    assert export_tab.records and all(
        all(status.startswith("ok") for _, status in record.checks) for record in export_tab.records
    )
    recipe = tmp_path / "receta.json"
    window.save_recipe(recipe)
    return recipe


def _replay_and_compare(
    first: MainWindow, second: MainWindow, load: Any, recipe: Path, adjustment: float
) -> None:
    _wait(load(second.tab_widgets[0]))
    assert not second.run_recipe_action.isEnabled()
    second.load_recipe(recipe)
    assert second.run_recipe_action.isEnabled() and "Receta cargada" in second.recipe_label.text()
    assert second.tab_widgets[1].iterations.value() == 2  # the recipe fills the tabs
    _wait(second.run_recipe())
    a, b = first.state.pipeline, second.state.pipeline
    assert b.reorientation is not None and second.tabs.currentIndex() == 4
    assert all(second.tabs.isTabEnabled(i) for i in range(5))  # every step open for review
    assert b.crop == a.crop and b.mask_params == a.mask_params
    assert b.reorientation.axial_deg == pytest.approx(a.reorientation.axial_deg, abs=1e-6)
    assert b.reorientation.sagittal_deg == pytest.approx(a.reorientation.sagittal_deg, abs=1e-6)
    np.testing.assert_allclose(b.views.sa, a.views.sa, rtol=1e-5, atol=1e-6)
    reorient_tab = second.tab_widgets[3]
    assert f"{adjustment:+.1f}°" in reorient_tab.axial_info.text()  # the manual adjustment was kept
    assert second.tab_widgets[4].strip.views is b.views


def test_phantom_workflow_and_recipe_replay(make_window: Any, tmp_path: Path) -> None:
    first = make_window()
    recipe = _run_five_steps(first, lambda tab: tab.load_phantom(), tmp_path, 4.0)
    _replay_and_compare(first, make_window(), lambda tab: tab.load_phantom(), recipe, 4.0)


def test_mediso_mock_workflow_and_recipe_replay(make_window: Any, tmp_path: Path) -> None:
    phantom, _ = make_cardiac_phantom()
    canonical = simulate_projections(phantom, cardiac_orbit(), preset_psf_meta("ME-LEHR", 140.5), seed=3)
    source = write_nm_file(tmp_path / "interviewxp.dcm", canonical, MEDISO_INTERVIEWXP)
    first = make_window()
    recipe = _run_five_steps(first, lambda tab: tab.open_projections(source), tmp_path, -3.0)
    assert first.state.pipeline.study.report.reader == "fallback"
    assert first.state.pipeline.reconstruction.radii_used_mm == (230.0, 230.0)
    _replay_and_compare(first, make_window(), lambda tab: tab.open_projections(source), recipe, -3.0)
