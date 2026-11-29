"""Clean Qt shutdown: ordered teardown, task runner shutdown, logging bridge close and the GUI self-test.

Regression tests for the exit crashes found before packaging (Phase 4): PySide6 deleted, at interpreter exit,
widgets that Python still held (and pyqtgraph scenes in the C++ cascade), which crashed the process *after* every
test had passed. The subprocess tests check the exit code and stderr of the real entry points.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from cardiopytomo.core.progress import check_cancelled
from qt_helpers import SignalRecorder, process_events, wait_until

pytestmark = pytest.mark.gui
REPO_SRC = Path(__file__).resolve().parents[1] / "src"
CRASH_MARKERS = ("QObject:", "Traceback", "Fatal Python error", "Segmentation", "terminate called")


def _env(tmp_path: Path) -> dict[str, str]:
    """Environment of a child process: off-screen Qt, temporary settings and log folders."""
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        LOCALAPPDATA=str(tmp_path / "data"),
        APPDATA=str(tmp_path / "config"),
        PYTHONPATH=os.pathsep.join([str(REPO_SRC), env.get("PYTHONPATH", "")]),
    )
    return env


def _assert_clean_exit(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, (result.returncode, result.stdout[-2000:], result.stderr[-4000:])
    for marker in CRASH_MARKERS:
        assert marker not in result.stderr, (marker, result.stderr[-4000:])


def _slow_work(cancel_event: threading.Event | None = None) -> str:
    for _ in range(500):
        check_cancelled(cancel_event, "slow test work")
        time.sleep(0.01)
    return "not cancelled"


@pytest.mark.slow
def test_self_test_with_gui_exits_cleanly(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cardiopytomo", "--self-test", "--gui"],
        env=_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=300,
    )
    _assert_clean_exit(result)
    assert "self-test: PASSED" in result.stdout
    for name in ("data tables", "Qt platform", "icon", "steps 3-5", "review strip", "shutdown"):
        assert f"[OK] {name}:" in result.stdout, name


@pytest.mark.slow
def test_closing_the_window_while_a_task_runs_exits_cleanly(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import sys
        import cardiopytomo.core
        from PySide6.QtCore import QTimer
        from cardiopytomo import main as entry
        from cardiopytomo.ui.application import create_application
        from cardiopytomo.ui.main_window import MainWindow

        app = create_application()

        def drive():
            window = next(w for w in app.topLevelWidgets() if isinstance(w, MainWindow))
            window.tab_widgets[0].load_phantom()  # still running when the window closes
            QTimer.singleShot(100, window.close)

        QTimer.singleShot(300, drive)
        sys.exit(entry.run_gui(20))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=_env(tmp_path), capture_output=True, text=True, timeout=300
    )
    _assert_clean_exit(result)


def test_gui_check_in_process(qapp: Any, phantom_session: Any) -> None:
    from PySide6.QtWidgets import QApplication

    from cardiopytomo.core.diagnostics import SelfTestReport
    from cardiopytomo.ui.application import create_application
    from cardiopytomo.ui.gui_check import run_gui_check

    create_application()  # same instance; sets the names and the icon
    report = SelfTestReport(volume=phantom_session.transaxial)
    checks = run_gui_check(report)
    failed = [check for check in checks if not check[1]]
    assert not failed, failed
    assert report.checks == checks
    assert not QApplication.topLevelWidgets()


def test_logging_setup_close_is_idempotent_and_disconnects(qapp: Any, tmp_path: Path) -> None:
    from cardiopytomo.ui.logging_bridge import setup_logging
    from cardiopytomo.ui.widgets.log_console import LogConsole

    setup = setup_logging(logging.INFO, log_dir=tmp_path)
    console = LogConsole()
    setup.emitter.record_emitted.connect(console.append_record)
    log = logging.getLogger("cardiopytomo.tests.shutdown")
    log.info("before close")
    wait_until(lambda: "before close" in console.text())
    setup.close()
    setup.close()  # second call (after aboutToQuit) does nothing
    assert setup.qt_handler not in logging.getLogger().handlers and setup.qt_handler.closed
    setup.qt_handler.emit(log.makeRecord(log.name, logging.INFO, __file__, 1, "after close", None, None))
    log.warning("after close")
    process_events(0.1)
    assert "after close" not in console.text()


def test_runner_shutdown_cancels_waits_and_refuses_new_tasks(qapp: Any) -> None:
    from cardiopytomo.workers.qt_workers import TaskRunner

    runner = TaskRunner()
    signals = runner.submit("slow", _slow_work)
    started, cancelled = SignalRecorder(signals.started), SignalRecorder(signals.cancelled)
    started.wait()
    assert runner.shutdown(timeout_ms=10_000)
    cancelled.wait()
    with pytest.raises(RuntimeError, match="shut down"):
        runner.submit("late", _slow_work)
    runner.deleteLater()


def test_task_cancelled_before_it_starts_never_runs(qapp: Any) -> None:
    from cardiopytomo.workers.qt_workers import TaskRunner

    calls: list[int] = []
    runner = TaskRunner()
    signals = runner.submit("never", lambda: calls.append(1))
    runner.cancel()  # before control returns to the event loop
    cancelled, done = SignalRecorder(signals.cancelled), SignalRecorder(signals.done)
    done.wait()
    assert cancelled.count == 1 and not calls
    wait_until(lambda: not runner.is_busy)
    runner.deleteLater()


def test_slots_connected_after_submit_see_an_instant_task(qapp: Any) -> None:
    """The task starts when control returns to the event loop, so no emission can precede the connections."""
    from cardiopytomo.workers.qt_workers import TaskRunner

    runner = TaskRunner()
    for _ in range(20):
        signals = runner.submit("instant", lambda: 42)
        time.sleep(0.01)  # a task started inside submit() would already be done here
        finished, done = SignalRecorder(signals.finished), SignalRecorder(signals.done)
        done.wait()
        assert finished.calls == [(42,)]
        wait_until(lambda: not runner.is_busy)
    runner.deleteLater()


def test_dispose_closes_pyqtgraph_views_and_deletes_windows(qapp: Any) -> None:
    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

    from cardiopytomo.ui.lifecycle import dispose_top_level_widgets

    window = QWidget()
    view = pg.GraphicsLayoutWidget()
    view.addViewBox().addItem(pg.ImageItem())
    layout = QVBoxLayout(window)
    layout.addWidget(view)
    button = QPushButton("close", window)
    button.clicked.connect(lambda: window.close())  # a lambda capturing the window: Python never frees it
    layout.addWidget(button)
    window.show()
    process_events(0.05)
    assert dispose_top_level_widgets() >= 1
    assert view.closed  # pyqtgraph cleared the scene from Python before the C++ cascade
    assert not QApplication.topLevelWidgets()
    assert not shiboken6.isValid(window)
