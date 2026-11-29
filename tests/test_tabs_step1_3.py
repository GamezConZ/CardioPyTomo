"""Steps 1-3 of the UI (block 3A): import and QC, OSEM reconstruction, crop and mask; tab gating."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtWidgets import QPushButton

from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.exporter import export_nifti
from cardiopytomo.core.models import CropBox
from cardiopytomo.core.reorienter import compute_mask, crop_volume
from cardiopytomo.ui.tabs.tab_crop_mask import CropMaskTab
from cardiopytomo.ui.tabs.tab_import import ImportTab
from cardiopytomo.ui.tabs.tab_reconstruct import ReconstructTab
from dicom_mocks import MEDISO_INTERVIEWXP, ramp_projections, write_nm_file
from qt_helpers import SignalRecorder, process_events, wait_until

pytestmark = pytest.mark.gui


def _wait(signals: Any) -> None:
    assert signals is not None
    SignalRecorder(signals.done).wait(timeout_s=120)
    process_events(0.05)


@pytest.fixture
def mediso_file(tmp_path: Path) -> Path:
    return write_nm_file(tmp_path / "mediso.dcm", ramp_projections(), MEDISO_INTERVIEWXP)


# ---------------------------------------------------------------------------------------------- step 1
def test_import_phantom_shows_report_cine_and_sinogram(ui_env: Any) -> None:
    state, runner = ui_env
    tab = ImportTab(state, runner)
    _wait(tab.load_phantom())
    study = state.pipeline.study
    assert study is not None and "reader" in tab.report.badges
    assert tab.cine.n_slices == study.geometry.n_views == 32
    assert "β = 45.00° OAD 45°" in tab.angle_label.text()  # first acquired view of the 225° CW orbit
    tab.step_cine()
    assert tab.cine.slice_index == 1 and "β = 39.38°" in tab.angle_label.text()
    tab.play_button.setChecked(True)
    assert tab.timer.isActive()
    wait_until(lambda: tab.cine.slice_index > 1, timeout_s=5)
    tab.play_button.setChecked(False)
    assert not tab.timer.isActive()
    assert tab.sinogram.n_slices == 64 and tab.sinogram.current_image().shape == (32, 64)
    assert not tab.flip_r.isEnabled()  # synthetic: known orientation


def test_import_mediso_and_reload_with_flips(ui_env: Any, mediso_file: Path) -> None:
    state, runner = ui_env
    tab = ImportTab(state, runner)
    _wait(tab.open_projections(mediso_file))
    assert {"fallback", "ror_filled", "position:FFS", "intensity_mismatch"} <= set(tab.report.badges)
    assert tab.flip_r.isEnabled() and not tab.flip_r.isChecked() and tab.flip_z.isChecked()
    original = state.pipeline.study.window(0).copy()
    tab.flip_r.setChecked(True)
    _wait(tab.reload_with_orientation())
    study = state.pipeline.study
    assert study.orientation.flip_r and np.array_equal(study.window(0), original[:, ::-1, :])
    assert "flip_r=True" in study.report.assumed["orientation"]


def test_import_reconstructed_volume_skips_step_2(ui_env: Any, tmp_path: Path, phantom_study: Any) -> None:
    state, runner = ui_env
    record = export_nifti(phantom_study[1], tmp_path / "recon.nii.gz")
    tab = ImportTab(state, runner)
    _wait(tab.open_volume(record.path))
    assert state.pipeline.source_volume is not None and state.pipeline.study is None
    assert "volume" in tab.report.badges and tab.cine.current_image() is None
    assert state.pipeline.transaxial.array.shape == phantom_study[1].array.shape


# ---------------------------------------------------------------------------------------------- step 2
def test_reconstruct_tab_adapts_to_the_mediso_study(ui_env: Any, mediso_file: Path) -> None:
    state, runner = ui_env
    tab = ReconstructTab(state, runner)
    assert not tab.isEnabled()
    state.set_study(load_projections(mediso_file))
    assert tab.isEnabled() and tab.preset_combo.currentText() == "ME-LEHR" and tab.mode_preset.isChecked()
    assert "ME-LEHR" in tab.suggestion_label.text() and "MEDISO" in tab.suggestion_label.text()
    assert tab.ror_check.isChecked() and tab.ror.value() == 230.0 and "fed7aa" in tab.ror.styleSheet()
    assert "RadialPosition = 0" in tab.ror_note.text()
    params = tab.params()
    assert params.ror_override_mm == 230.0 and params.n_subsets == 8 and params.collimator_code == "ME-LEHR"


def test_subset_warning_suggests_divisors(ui_env: Any, mediso_file: Path) -> None:
    state, runner = ui_env
    tab = ReconstructTab(state, runner)
    state.set_study(load_projections(mediso_file))
    tab.subsets.setValue(5)
    assert "no divide" in tab.subset_warning.text()
    buttons = {
        b.objectName(): b for b in tab.findChildren(QPushButton) if b.objectName().startswith("subset_")
    }
    assert set(buttons) == {"subset_2", "subset_4", "subset_8", "subset_16"}
    buttons["subset_4"].click()
    assert tab.subsets.value() == 4 and "8 vistas por subconjunto" in tab.subset_warning.text()


def test_collimator_modes_and_live_psf_table(ui_env: Any, mediso_file: Path) -> None:
    state, runner = ui_env
    tab = ReconstructTab(state, runner)
    state.set_study(load_projections(mediso_file))
    tab.update_psf_table()
    assert tab.psf_table.rowCount() == 7 and "140.5 keV" in tab.psf_note.text()
    preset_fwhm_0 = float(tab.psf_table.item(0, 2).text())
    tab.load_mediso_preset()
    tab.update_psf_table()
    params = tab.params()
    assert (
        params.collimator_mode == "manual" and params.manual_collimator.label == "Mediso LEHR (orientativo)"
    )
    assert (
        params.manual_collimator.hole_diameter_mm == 1.5
        and params.manual_collimator.intrinsic_fwhm_140kev_mm == 3.9
    )
    assert float(tab.psf_table.item(0, 2).text()) > preset_fwhm_0  # intrinsic resolution added
    assert "L_eff" in tab.psf_note.text()
    tab.mode_none.setChecked(True)
    tab.update_psf_table()
    assert tab.psf_table.rowCount() == 0 and "Sin modelado" in tab.psf_note.text()
    assert tab.params().collimator_mode == "none"


def test_reconstruct_and_export_transaxial(ui_env: Any, small_study: Any, tmp_path: Path) -> None:
    state, runner = ui_env
    tab = ReconstructTab(state, runner)
    state.set_study(small_study[0])
    tab.iterations.setValue(1)
    tab.subsets.setValue(4)
    _wait(tab.run())
    result = state.pipeline.reconstruction
    assert result is not None and result.params.n_iters == 1
    assert tab.triplanar.volume is result.volume and "OSEM 1 it × 4 ss" in tab.summary.text()
    _wait(tab.export_transaxial(tmp_path / "out"))
    assert list((tmp_path / "out" / "DICOM_transaxial").glob("*.dcm"))
    assert (tmp_path / "out" / "transaxial.nii.gz").is_file() and (
        tmp_path / "out" / "pipeline_manifest.json"
    ).is_file()
    assert "verificados" in tab.summary.text()


# ---------------------------------------------------------------------------------------------- step 3
@pytest.fixture
def crop_tab(ui_env: Any, phantom_session: Any) -> Any:
    state, runner = ui_env
    tab = CropMaskTab(state, runner)
    state.set_source_volume(phantom_session.transaxial)
    return tab, state


def test_crop_suggestion_and_two_way_sync(crop_tab: Any) -> None:
    tab, state = crop_tab
    assert tab.isEnabled() and tab.crop_box() == CropBox.full(state.pipeline.transaxial.grid.shape)
    suggestion = tab.suggest()
    assert tab.crop_box() == suggestion.box == tab.triplanar.crop_box
    assert f"{suggestion.candidate_voxels} vóxeles" in tab.suggestion_label.text()
    crop_max = float(state.pipeline.transaxial.array[suggestion.box.slices()].max())
    assert all(
        v.default_levels == (0.0, pytest.approx(crop_max)) for v in tab.triplanar.viewers
    )  # window = heart
    tab.bound_spins["z"][0].setValue(suggestion.box.z[0] + 2)  # spin box -> rectangles
    assert tab.triplanar.crop_box.z == (suggestion.box.z[0] + 2, suggestion.box.z[1])
    coronal = tab.triplanar.viewers[1]
    coronal.crop_overlay.roi.setPos((3, 4))  # rectangle (user) -> spin boxes
    assert tab.crop_box() == coronal.crop_box and tab.crop_box().x[0] == 3
    tab.z_only()
    full = CropBox.full(state.pipeline.transaxial.grid.shape)
    assert tab.crop_box().x == full.x and tab.crop_box().y == full.y


def test_mask_preview_follows_thresholds_and_confirm(crop_tab: Any) -> None:
    tab, state = crop_tab
    tab.suggest()
    tab.lower.setValue(0.5)
    tab.upper.setValue(1.01)
    tab.update_preview()
    volume = crop_volume(state.pipeline.transaxial, tab.crop_box())
    expected = int(compute_mask(volume.array, tab.mask_params()).sum())
    assert tab.mask_info.text().startswith(f"{expected} vóxeles")
    assert tab.triplanar.viewers[0].mask_overlay.rgba() is not None
    tab.lower.setValue(0.7)  # debounced preview
    wait_until(lambda: not tab.mask_info.text().startswith(f"{expected} vóxeles"), timeout_s=5)
    invalidated = SignalRecorder(state.invalidated)
    assert tab.confirm()
    assert state.pipeline.crop == tab.crop_box() and int(state.pipeline.mask.sum()) == int(
        tab.preview_mask.sum()
    )
    assert "Confirmado" in tab.status.text()
    tab.bound_spins["x"][1].setValue(tab.crop_box().x[1] - 1)
    assert tab.confirm()
    assert ["mask"] in [list(call[0]) for call in invalidated.calls]  # the old mask was discarded
    tab.upper.setValue(0.1)
    tab.lower.setValue(0.05)
    tab.lower.setValue(0.95)
    tab.update_preview()
    assert "no válida" in tab.mask_info.text() and not tab.confirm()  # lower >= upper


# ---------------------------------------------------------------------------------------------- main window
def test_tab_gating_and_visual_smoothing(
    qapp: Any, qsettings: Any, tmp_path: Path, phantom_session: Any
) -> None:
    from cardiopytomo.ui.logging_bridge import setup_logging
    from cardiopytomo.ui.main_window import MainWindow

    setup = setup_logging(logging.INFO, log_dir=tmp_path)
    window = MainWindow(logging_setup=setup, settings=qsettings)
    try:
        enabled = lambda: [window.tabs.isTabEnabled(i) for i in range(5)]  # noqa: E731
        assert enabled() == [True, False, False, False, False]
        window.state.set_study(phantom_session.study)
        assert enabled() == [True, True, False, False, False]
        window.state.set_reconstruction(phantom_session.reconstruction)
        assert enabled() == [True, True, True, False, False]
        crop_tab = window.tab_widgets[2]
        crop_tab.suggest()
        assert crop_tab.confirm()
        assert enabled() == [True, True, True, True, False]
        window.state.set_source_volume(phantom_session.transaxial)
        assert enabled() == [True, False, True, False, False]  # loaded volume: step 2 skipped, mask discarded
        assert "Se descartó" in window.statusBar().currentMessage()
        window.smoothing_action.setChecked(True)
        assert window.state.display_smoothing
        assert all(v.display_smoothing for v in crop_tab.triplanar.viewers)
        window.smoothing_action.setChecked(False)
        assert not any(v.display_smoothing for v in crop_tab.triplanar.viewers)
    finally:
        window.close()
        setup.close()
