"""Minimal Qt test helpers (no pytest-qt): process events and wait for conditions or signals offscreen."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QCoreApplication, QEventLoop


def process_events(duration_s: float = 0.0) -> None:
    """Processes pending Qt events, optionally for ``duration_s`` seconds."""
    deadline = time.monotonic() + duration_s
    while True:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if time.monotonic() >= deadline:
            return
        time.sleep(0.005)


def wait_until(predicate: Callable[[], bool], timeout_s: float = 20.0) -> None:
    """Processes events until ``predicate()`` is true.

    Raises:
        TimeoutError: If it does not become true in time.
    """
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("Condition not met in time")
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


class SignalRecorder:
    """Records every emission of a signal: ``recorder.calls`` is a list of argument tuples."""

    def __init__(self, signal: Any) -> None:
        self.calls: list[tuple[Any, ...]] = []
        signal.connect(self._record)

    def _record(self, *args: Any) -> None:
        self.calls.append(args)

    @property
    def count(self) -> int:
        """Number of emissions."""
        return len(self.calls)

    def wait(self, count: int = 1, timeout_s: float = 20.0) -> list[tuple[Any, ...]]:
        """Waits for at least ``count`` emissions and returns the recorded calls."""
        wait_until(lambda: self.count >= count, timeout_s)
        return self.calls
