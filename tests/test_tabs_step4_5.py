"""Steps 4-5 of the UI (block 3B): reorientation with arrows and preview; review strip, export and recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardiopytomo.core.exporter import read_manifest
from cardiopytomo.ui.tabs.tab_export import ExportTab
from cardiopytomo.ui.tabs.tab_reorient import ReorientTab, wrap_delta
from qt_helpers import SignalRecorder, process_events, wait_until

pytestmark = pytest.mark.gui


@pytest.fixture
def masked_state(ui_env: Any, phantom_session: Any) -> Any:
    """State with the phantom reconstructed, cropped and masked (step 4 ready)."""
    state, runner = ui_env
    state.set_study(phantom_session.study)
    state.set_reconstruction(phantom_session.reconstruction)
    state.set_crop(phantom_session.crop)
    state.set_mask(phantom_session.mask_params, phantom_session.mask)
    return state, runner


def test_notes_are_translated() -> None:
    from cardiopytomo.ui.tabs.tab_reorient import translate_note

    assert translate_note("axial angle on a boundary of its search range: x").startswith("Ángulo axial")
    assert "casi isótropo (cociente 1.46 < 1.5)" in translate_note(
        "filled ventricle nearly isotropic (eigenvalue ratio 1.46 < 1.5): review manually"
    )
    assert translate_note("otra") == "otra"


def test_wrap_delta() -> None:
    assert wrap_delta(370.0) == 10.0 and wrap_delta(-190.0) == 170.0 and wrap_delta(180.0) == 180.0


# ---------------------------------------------------------------------------------------------- step 4
def test_default_principal_axis_estimate_and_arrows(masked_state: Any) -> None:
    state, runner = masked_state
    tab = ReorientTab(state, runner)
    assert tab.isEnabled() and tab.method() == "principal_axis" and not tab.tutorial_box.isVisibleTo(tab)
    estimate = tab.estimate
    assert estimate is not None and estimate.method == "principal_axis"
    assert tab.badge.property("kind") == "ok" and "anisotropía" in tab.notes.text().lower()
    assert tab.axial_view.arrow_angle == pytest.approx(estimate.axial_deg)
    assert tab.xz_view.arrow_angle == pytest.approx(estimate.sagittal_deg)
    assert tab.axial_spin.value() == pytest.approx(estimate.axial_deg, abs=0.05)
    assert "ajuste manual +0.0°" in tab.axial_info.text()
    assert all(v.current_image() is not None for v in tab.previews.values())
    assert [label.toPlainText() for label in tab.previews["vla"].edge_labels] == [
        "ANT",
        "INF",
        "BASE",
        "ÁPEX",
    ]


def test_manual_adjustment_updates_xz_plane_and_preview(masked_state: Any) -> None:
    state, runner = masked_state
    tab = ReorientTab(state, runner)
    xz_before = tab.xz_view.current_image().copy()
    sa_before = tab.previews["sa"].current_image().copy()
    tab.axial_spin.setValue(tab.axial_spin.value() + 5.0)  # spin box -> arrow, debounced preview
    assert tab.axial_view.arrow_angle == pytest.approx(tab.axial_spin.value())
    wait_until(lambda: not np.array_equal(tab.previews["sa"].current_image(), sa_before), timeout_s=5)
    assert not np.array_equal(tab.xz_view.current_image(), xz_before)  # the x–z plane follows the axial angle
    assert tab.params().axial_delta_deg == pytest.approx(5.0, abs=0.06) and "+5.0°" in tab.axial_info.text()
    origin = tab.xz_view.arrow.origin
    tab.xz_view.arrow.drag_to(origin[0] - 3, origin[1] + 4)  # arrow -> spin box, immediate preview
    assert tab.sagittal_spin.value() == pytest.approx(tab.xz_view.arrow_angle, abs=0.05)
    tab.reset_automatic()
    assert tab.params().axial_delta_deg == pytest.approx(
        0, abs=0.06
    ) and tab.params().sagittal_delta_deg == pytest.approx(0, abs=0.06)


def test_tutorial_and_manual_modes(masked_state: Any) -> None:
    state, runner = masked_state
    tab = ReorientTab(state, runner)
    tab.method_tutorial.setChecked(True)
    assert tab.tutorial_box.isVisibleTo(tab) and tab.estimate.method == "tutorial"
    assert tab.badge.property("kind") == "warn" and "extremo" in tab.notes.text()  # default ranges saturate
    tab.auto_slices.setChecked(False)
    assert tab.axial_slice.isEnabled()
    tab.method_manual.setChecked(True)
    assert tab.badge.property("kind") == "manual"
    params = tab.params()
    assert params.axial_override_deg == pytest.approx(tab.axial_spin.value() % 360)
    assert params.sagittal_override_deg is not None


def test_circular_mask_and_comparison(masked_state: Any) -> None:
    state, runner = masked_state
    tab = ReorientTab(state, runner)
    tab.circular.setChecked(True)
    tab.radius.setValue(6)
    tab.update_preview()
    assert "radio 6" in tab.preview_label.text() and tab.params().circular_mask_radius == 6
    tab.compare_button.setChecked(True)
    assert all(v.isVisibleTo(tab) for v in tab.compare_previews.values())
    plain, masked = tab.previews["sa"].volume_shape, tab.compare_previews["sa"].volume_shape
    assert plain == masked
    plain_sum = float(tab.previews["sa"]._volume.sum())
    masked_sum = float(tab.compare_previews["sa"]._volume.sum())
    assert masked_sum < plain_sum
    tab.compare_button.setChecked(False)
    assert not any(v.isVisibleTo(tab) for v in tab.compare_previews.values())


def test_apply_stores_the_reorientation(masked_state: Any) -> None:
    state, runner = masked_state
    tab = ReorientTab(state, runner)
    changed = SignalRecorder(state.reorientation_changed)
    tab.axial_spin.setValue(tab.axial_spin.value() + 2.0)
    tab.apply()
    result = state.pipeline.reorientation
    assert changed.count == 1 and result is not None and state.pipeline.views is not None
    assert result.params.axial_delta_deg == pytest.approx(2.0, abs=0.06)
    assert result.axial_deg == pytest.approx(tab.axial_spin.value() % 360, abs=1e-3)
    assert "Aplicada" in tab.status.text()


# ---------------------------------------------------------------------------------------------- step 5
@pytest.fixture
def reoriented_state(masked_state: Any) -> Any:
    state, runner = masked_state
    state.reorient(state.pipeline.reorientation_params)
    return state, runner


def test_review_strip_and_smoothing_sync(reoriented_state: Any) -> None:
    state, runner = reoriented_state
    tab = ExportTab(state, runner)
    assert tab.isEnabled() and tab.strip.views is state.pipeline.views and tab.strip.lut == "Cool"
    assert tab.strip.tiles["sa"][0].label.endswith("EJEC")
    tab.strip.smooth_check.setChecked(True)
    assert state.display_smoothing and tab.strip.display_smoothing
    state.display_smoothing = False  # e.g. View → Visual smoothing
    assert not tab.strip.smooth_check.isChecked() and not tab.strip.display_smoothing
    selection = tab.selection()
    assert (
        selection.lut == "Cool"
        and selection.slice_indices == tab.strip.indices()
        and not selection.smooth_mosaic
    )


def test_export_everything_with_checks(reoriented_state: Any, tmp_path: Path) -> None:
    state, runner = reoriented_state
    tab = ExportTab(state, runner)
    for checkbox in tab.options.values():
        checkbox.setChecked(True)
    tab.strip.set_range("sa", 1, 12, 1)
    signals = tab.export(tmp_path / "out")
    SignalRecorder(signals.done).wait(timeout_s=120)
    process_events(0.1)
    out = tmp_path / "out"
    names = {p.name for p in out.iterdir()}
    assert {"EJEC_SA.tif", "ELV_VLA.tif", "ELH_HLA.tif", "EJEC_SA.nii.gz", "transaxial.nii.gz"} <= names
    assert {"mosaico_EJEC_ELV_ELH.png", "mosaico_EJEC_ELV_ELH.svg", "pipeline_manifest.json"} <= names
    assert {"DICOM_EJEC_SA", "DICOM_transaxial"} <= names
    assert tab.results.rowCount() == len(tab.records) == 10
    assert all(
        tab.results.item(r, 2).text().split("/")[0] == tab.results.item(r, 2).text().split("/")[1].split()[0]
        for r in range(10)
    )
    assert "verificados" in tab.summary.text()


def test_save_recipe_from_step_5(reoriented_state: Any, tmp_path: Path) -> None:
    state, runner = reoriented_state
    tab = ExportTab(state, runner)
    record = tab.save_recipe(tmp_path / "mi_receta.json")
    recipe = read_manifest(record.path).recipe()
    assert recipe.reorientation == state.pipeline.reorientation_params and recipe.crop == state.pipeline.crop
    assert "mi_receta.json" in tab.summary.text()
