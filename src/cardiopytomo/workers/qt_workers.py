"""Background execution of ``core/`` operations with progress, log, result, error and cancellation signals.

``core`` functions take Qt-agnostic ``progress(fraction, message)`` callables and ``cancel_event``
(``threading.Event``) flags; :class:`CoreTask` passes them in when the function accepts them and turns them into
Qt signals. :class:`TaskRunner` runs **one task at a time** on its own single-thread pool, because PyTomography's
device and dtype are global state (CLAUDE.md §4). Signals are emitted from the worker thread and delivered queued
to the UI thread.

A queued signal only reaches the slots connected *when it is emitted*, so a task starts when control returns to the
event loop: the caller of :meth:`TaskRunner.submit` connects its slots first, even for tasks that finish at once.
Before the application quits, :meth:`TaskRunner.shutdown` cancels and waits for the running task (a worker thread
is never left running while the widgets and the interpreter are torn down).
"""

from __future__ import annotations

import inspect
import logging
import threading
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from cardiopytomo.core.privacy import redact
from cardiopytomo.core.progress import OperationCancelled

logger = logging.getLogger(__name__)


class TaskSignals(QObject):
    """Signals of one task (live in the UI thread)."""

    started = Signal(str)
    progress = Signal(float, str)
    log = Signal(int, str)
    finished = Signal(object)
    failed = Signal(str, str)
    """(short message, full traceback)."""
    cancelled = Signal()
    done = Signal()
    """Always emitted last, after finished, failed or cancelled."""


class _ThreadLogHandler(logging.Handler):
    """Forwards the records of one thread to its task's ``log`` signal."""

    def __init__(self, thread_id: int, signals: TaskSignals) -> None:
        super().__init__(logging.NOTSET)
        self.thread_id = thread_id
        self.signals = signals
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread_id:
            try:
                text = self.format(record)
                self.signals.log.emit(
                    record.levelno, text if record.levelno <= logging.DEBUG else redact(text)
                )
            except RuntimeError:
                pass


class CoreTask(QRunnable):
    """Runs one callable in a pool thread and reports through :class:`TaskSignals`."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        kwargs: dict[str, Any],
        signals: TaskSignals,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.name = name
        self.fn = fn
        self.kwargs = kwargs
        self.signals = signals
        self.cancel_event = cancel_event

    def run(self) -> None:
        """Executes the callable (in the pool thread)."""
        handler = _ThreadLogHandler(threading.get_ident(), self.signals)
        root = logging.getLogger()
        root.addHandler(handler)
        self.signals.started.emit(self.name)
        try:
            kwargs = dict(self.kwargs)
            parameters = inspect.signature(self.fn).parameters
            if "progress" in parameters:
                kwargs["progress"] = self.signals.progress.emit
            if "cancel_event" in parameters:
                kwargs["cancel_event"] = self.cancel_event
            logger.info("Task started: %s", self.name)
            result = self.fn(**kwargs)
        except OperationCancelled:
            logger.info("Task cancelled: %s", self.name)
            self.signals.cancelled.emit()
        except Exception as error:
            logger.error("Task failed: %s: %s: %s", self.name, type(error).__name__, error, exc_info=True)
            self.signals.failed.emit(f"{type(error).__name__}: {error}", traceback.format_exc())
        else:
            logger.info("Task finished: %s", self.name)
            self.signals.finished.emit(result)
        finally:
            root.removeHandler(handler)
            self.signals.done.emit()


class TaskRunner(QObject):
    """Runs ``core`` operations one at a time in a background thread."""

    busy_changed = Signal(bool)
    task_started = Signal(str, object)
    """(task name, its :class:`TaskSignals`), for status widgets."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._cancel_event = threading.Event()
        self._task: CoreTask | None = None
        self._signals: TaskSignals | None = None
        self._closing = False

    @property
    def is_busy(self) -> bool:
        """True while a task runs."""
        return self._task is not None

    @property
    def current_name(self) -> str | None:
        """Name of the running task."""
        return self._task.name if self._task else None

    def submit(self, name: str, fn: Callable[..., Any], /, **kwargs: Any) -> TaskSignals:
        """Starts ``fn(**kwargs)`` in the background (with ``progress`` and ``cancel_event`` if it takes them).

        Args:
            name: Human-readable task name.
            fn: The callable (usually a ``core`` function).
            **kwargs: Its arguments.

        Returns:
            TaskSignals: Connect to them before control returns to the event loop (the task starts then).

        Raises:
            RuntimeError: If another task is running, or the runner was shut down.
        """
        if self._closing:
            raise RuntimeError("The task runner was shut down")
        if self.is_busy:
            raise RuntimeError(f"A task is already running: {self.current_name}")
        signals = TaskSignals(self)
        self._cancel_event = threading.Event()
        task = CoreTask(name, fn, kwargs, signals, self._cancel_event)
        self._task, self._signals = task, signals
        signals.done.connect(self._on_done)
        self.busy_changed.emit(True)
        self.task_started.emit(name, signals)
        QTimer.singleShot(0, self, lambda: self._start(task))
        return signals

    def _start(self, task: CoreTask) -> None:
        if task is not self._task:
            return
        if self._closing or task.cancel_event.is_set():  # cancelled before it started
            logger.info("Task cancelled before it started: %s", task.name)
            task.signals.cancelled.emit()
            task.signals.done.emit()
            return
        self._pool.start(task)

    def cancel(self) -> None:
        """Asks the running task to stop at its next checkpoint."""
        if self.is_busy:
            logger.info("Cancellation requested: %s", self.current_name)
            self._cancel_event.set()

    def wait(self, timeout_ms: int = -1) -> bool:
        """Blocks until the pool is idle (True) or the timeout expires (False)."""
        return self._pool.waitForDone(timeout_ms)

    def shutdown(self, timeout_ms: int = -1) -> bool:
        """Refuses new tasks, cancels the running one and waits for the pool (call before the application quits).

        Cancellation takes effect at the task's next checkpoint (an OSEM subiteration, an export step); a step that
        cannot be interrupted, such as ``rotate_object``, is waited for.

        Args:
            timeout_ms: Maximum wait in milliseconds; -1 waits until the task ends.

        Returns:
            bool: True when no task is left running.
        """
        self._closing = True
        self.cancel()
        self._pool.clear()
        done = self._pool.waitForDone(timeout_ms)
        logger.debug("Task runner shut down (%s)", "idle" if done else "a task is still running")
        return done

    def _on_done(self) -> None:
        signals = self._signals
        self._task, self._signals = None, None
        if signals is not None:
            signals.deleteLater()
        self.busy_changed.emit(False)
