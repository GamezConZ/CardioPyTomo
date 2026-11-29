"""Background tasks: progress, log, result, error, cancellation, one task at a time."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest

from cardiopytomo.core.progress import check_cancelled
from cardiopytomo.workers.qt_workers import TaskRunner
from qt_helpers import SignalRecorder, wait_until

pytestmark = pytest.mark.gui
log = logging.getLogger("cardiopytomo.tests.worker")
log.setLevel(logging.INFO)  # INFO records must exist even without the app's logging setup


def _work(n: int, progress: Any = None, cancel_event: threading.Event | None = None) -> dict[str, Any]:
    thread = threading.get_ident()
    for i in range(n):
        check_cancelled(cancel_event, "test loop")
        log.info("step %d", i)
        if progress:
            progress((i + 1) / n, f"step {i + 1}/{n}")
        time.sleep(0.01)
    return {"steps": n, "thread": thread}


def test_task_reports_progress_log_and_result(qapp: Any) -> None:
    runner = TaskRunner()
    busy = SignalRecorder(runner.busy_changed)
    signals = runner.submit("demo", _work, n=5)
    progress, logs = SignalRecorder(signals.progress), SignalRecorder(signals.log)
    finished, done = SignalRecorder(signals.finished), SignalRecorder(signals.done)
    done.wait()
    result = finished.calls[0][0]
    assert result["steps"] == 5 and result["thread"] != threading.get_ident()  # ran in the pool thread
    assert [round(f, 2) for f, _ in progress.calls] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert any("step 3" in text for _, text in logs.calls)
    wait_until(lambda: busy.count == 2)
    assert busy.calls == [(True,), (False,)] and not runner.is_busy


def test_task_cancellation(qapp: Any) -> None:
    runner = TaskRunner()
    signals = runner.submit("long", _work, n=500)
    cancelled, finished, progress = (
        SignalRecorder(signals.cancelled),
        SignalRecorder(signals.finished),
        SignalRecorder(signals.progress),
    )
    progress.wait(2)
    runner.cancel()
    cancelled.wait()
    assert finished.count == 0
    wait_until(lambda: not runner.is_busy)


def test_task_failure_carries_traceback(qapp: Any, caplog: pytest.LogCaptureFixture) -> None:
    def broken() -> None:
        raise ValueError("bad parameter")

    runner = TaskRunner()
    signals = runner.submit("broken", broken)
    failed = SignalRecorder(signals.failed)
    failed.wait()
    message, trace = failed.calls[0]
    assert message == "ValueError: bad parameter" and "Traceback" in trace and "bad parameter" in trace
    wait_until(lambda: not runner.is_busy)


def test_one_task_at_a_time(qapp: Any) -> None:
    runner = TaskRunner()
    signals = runner.submit("first", _work, n=50)
    with pytest.raises(RuntimeError, match="already running"):
        runner.submit("second", _work, n=1)
    runner.cancel()
    SignalRecorder(signals.done).wait()
    wait_until(lambda: not runner.is_busy)
    SignalRecorder(runner.submit("third", _work, n=1).done).wait()


@pytest.mark.slow
def test_runner_executes_a_real_reconstruction(qapp: Any, small_study: Any) -> None:
    from cardiopytomo.core.models import ReconstructionParams
    from cardiopytomo.core.reconstructor import reconstruct_osem

    study, _, _ = small_study
    runner = TaskRunner()
    signals = runner.submit(
        "OSEM",
        reconstruct_osem,
        study=study,
        params=ReconstructionParams(collimator_code="ME-LEHR", n_iters=1, n_subsets=4),
    )
    progress, finished = SignalRecorder(signals.progress), SignalRecorder(signals.finished)
    finished.wait()
    assert finished.calls[0][0].volume.array.shape == study.grid.shape
    assert progress.calls[-1][0] == pytest.approx(1.0)
