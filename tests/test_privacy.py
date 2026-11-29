"""Logs above DEBUG never contain file names or paths (CLAUDE.md §6)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from cardiopytomo.core import privacy
from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.exporter import export_dicom, export_nifti
from cardiopytomo.core.models import ObjectGrid, VolumeData
from dicom_mocks import MEDISO_INTERVIEWXP, ramp_projections, write_nm_file

SENSITIVE_NAME = "Perez_Garcia_Juan"


def test_redaction_replaces_registered_paths(tmp_path: Path) -> None:
    privacy.clear()
    path = tmp_path / f"{SENSITIVE_NAME}.dcm"
    privacy.register_sensitive_path(path, "source abc")
    text = privacy.redact(f"error reading {path} ({path.name}) in {tmp_path}")
    assert SENSITIVE_NAME not in text and str(tmp_path) not in text and "<source abc>" in text
    privacy.clear()
    assert privacy.redact(str(path)) == str(path)


def test_info_logs_show_only_anonymised_ids(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = tmp_path / f"{SENSITIVE_NAME}_study"
    folder.mkdir()
    source = write_nm_file(folder / f"{SENSITIVE_NAME}.dcm", ramp_projections(), MEDISO_INTERVIEWXP)
    with caplog.at_level(logging.DEBUG, logger="cardiopytomo"):
        study = load_projections(source)
        volume = VolumeData(study.window(0)[:, :, :20].copy(), ObjectGrid((5.0, 5.0, 5.0), (32, 64, 20)))
        export_dicom(volume, folder / "out_dicom")
        export_nifti(volume, folder / "out.nii.gz")
    above_debug = [r.getMessage() for r in caplog.records if r.levelno > logging.DEBUG]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert above_debug and not any(SENSITIVE_NAME in m or str(tmp_path) in m for m in above_debug)
    assert any(study.acquisition.anonymized_id in m for m in above_debug)
    assert any(SENSITIVE_NAME in m for m in debug)  # paths stay available for DEBUG
    privacy.clear()
