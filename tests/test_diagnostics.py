"""Self-test of the engine (Help → Self-test, cardiopytomo --self-test)."""

from __future__ import annotations

import threading

import pytest

from cardiopytomo.core.diagnostics import run_self_test
from cardiopytomo.core.progress import OperationCancelled

pytestmark = pytest.mark.slow


def test_self_test_passes_on_cpu() -> None:
    fractions: list[float] = []
    report = run_self_test("cpu", progress=lambda f, _m: fractions.append(f))
    assert report.passed, report.summary_lines()
    assert [name for name, _, _ in report.checks] == [
        "device",
        "phantom",
        "OSEM",
        "reorientation",
        "DICOM export",
        "NIfTI export",
    ]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert report.volume is not None and report.mask is not None and report.estimate is not None
    assert "PASSED" in report.summary_lines()[0]


def test_self_test_reports_unusable_device() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available here")
    report = run_self_test("cuda")
    assert not report.passed and report.checks[0][0] == "device"


def test_self_test_can_be_cancelled() -> None:
    event = threading.Event()

    def progress(fraction: float, _message: str) -> None:
        if fraction > 0.2:
            event.set()

    with pytest.raises(OperationCancelled):
        run_self_test("cpu", progress=progress, cancel_event=event)
