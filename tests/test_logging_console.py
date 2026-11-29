"""Logging bridge and technical console: records from any thread, Python warnings, redaction, filters."""

from __future__ import annotations

import logging
import threading
import warnings
from pathlib import Path
from typing import Any

import pytest

from cardiopytomo.core import privacy
from cardiopytomo.ui.logging_bridge import setup_logging
from cardiopytomo.ui.widgets.log_console import LogConsole
from qt_helpers import wait_until

pytestmark = pytest.mark.gui
log = logging.getLogger("cardiopytomo.tests.console")


@pytest.fixture
def console(qapp: Any, tmp_path: Path) -> Any:
    setup = setup_logging(logging.DEBUG, log_dir=tmp_path)
    widget = LogConsole()
    setup.emitter.record_emitted.connect(widget.append_record)
    yield widget, setup
    setup.close()
    privacy.clear()


def test_records_from_worker_threads_reach_the_console(console: Any) -> None:
    widget, _ = console
    thread = threading.Thread(target=lambda: log.info("message from a worker thread"))
    thread.start()
    thread.join()
    wait_until(lambda: "message from a worker thread" in widget.text())


def test_python_warnings_are_captured(console: Any) -> None:
    widget, _ = console
    warnings.warn("visible warning for the console", UserWarning, stacklevel=1)
    wait_until(lambda: "visible warning for the console" in widget.text())
    assert "py.warnings" in widget.text()


def test_paths_are_redacted_above_debug(console: Any, tmp_path: Path) -> None:
    widget, setup = console
    widget.set_min_level(logging.DEBUG)
    path = tmp_path / "Perez_Garcia_Juan.dcm"
    privacy.register_sensitive_path(path, "source x1")
    log.info("opened %s", path)
    log.debug("debug path %s", path)
    wait_until(lambda: "debug path" in widget.text())
    lines = widget.text().splitlines()
    assert any("opened <source x1>" in line for line in lines)
    assert any("debug path" in line and "Perez_Garcia_Juan" in line for line in lines)
    for handler in (setup.file_handler,):
        handler.flush()
    file_text = setup.log_file.read_text(encoding="utf-8")
    assert "opened <source x1>" in file_text and "opened " + str(path) not in file_text


def test_level_filter_clear_and_save(console: Any, tmp_path: Path) -> None:
    widget, _ = console
    log.info("info line")
    log.warning("warning line")
    wait_until(lambda: "warning line" in widget.text())
    widget.set_min_level(logging.WARNING)
    assert "warning line" in widget.text() and "info line" not in widget.text()
    widget.set_min_level(logging.INFO)
    assert "info line" in widget.text()
    widget.save_to(tmp_path / "console.log")
    assert "warning line" in (tmp_path / "console.log").read_text(encoding="utf-8")
    widget.clear()
    assert widget.text() == ""
