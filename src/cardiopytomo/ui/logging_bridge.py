"""Logging for the UI: thread-safe Qt handler, rotating log file, Python warnings and path redaction.

Records from any thread reach the log console through a Qt signal (queued across threads). Every record above
DEBUG is passed through :func:`cardiopytomo.core.privacy.redact`, so file names and paths only ever appear at
DEBUG (CLAUDE.md §6). Python warnings, which PyTomography would otherwise silence at import, are routed to the
``py.warnings`` logger (:func:`cardiopytomo.core.runtime.configure_warning_capture`).
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import warnings
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from cardiopytomo import config
from cardiopytomo.core import privacy, runtime

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
CONSOLE_DATE_FORMAT = "%H:%M:%S"
LOG_FILE_NAME = "cardiopytomo.log"
QUIET_LOGGERS = ("matplotlib", "PIL", "numba", "h5py", "asyncio", "fsspec")
_MARKER = "_cardiopytomo_handler"


class RedactingFormatter(logging.Formatter):
    """Formats records and removes registered paths and file names from everything above DEBUG."""

    def format(self, record: logging.LogRecord) -> str:
        """Formats ``record`` (message, exception and stack) and redacts it unless it is DEBUG."""
        text = super().format(record)
        return text if record.levelno <= logging.DEBUG else privacy.redact(text)


class LogEmitter(QObject):
    """Carries formatted log records to the UI thread."""

    record_emitted = Signal(int, str, str)
    """(level number, logger name, formatted text)."""


class QtLogHandler(logging.Handler):
    """``logging`` handler that emits every record through a :class:`LogEmitter` signal."""

    def __init__(self, emitter: LogEmitter, level: int = logging.NOTSET) -> None:
        super().__init__(level)
        self.emitter = emitter
        self.closed = False
        self.setFormatter(RedactingFormatter(LOG_FORMAT, CONSOLE_DATE_FORMAT))

    def close(self) -> None:
        """Stops emitting (records still in flight from other threads are dropped)."""
        self.closed = True
        super().close()

    def emit(self, record: logging.LogRecord) -> None:
        """Formats and emits a record (safe from any thread)."""
        if self.closed:
            return
        try:
            text = self.format(record)
            self.emitter.record_emitted.emit(record.levelno, record.name, text)
        except RuntimeError:  # the emitter was deleted while the application closes
            pass
        except Exception:
            self.handleError(record)


@dataclass(slots=True)
class LoggingSetup:
    """The handlers installed by :func:`setup_logging`."""

    emitter: LogEmitter
    qt_handler: QtLogHandler
    file_handler: logging.Handler | None
    log_file: Path | None
    level: int
    closed: bool = False

    def close(self) -> None:
        """Removes the handlers, closes the file, disconnects the console and stops capturing warnings.

        Called on ``QApplication.aboutToQuit`` and again after the event loop; the second call does nothing.
        """
        if self.closed:
            return
        self.closed = True
        root = logging.getLogger()
        for handler in (self.qt_handler, self.file_handler):
            if handler is not None:
                root.removeHandler(handler)
                handler.close()
        logging.captureWarnings(False)
        # PySide6 warns when nothing is connected, and raises when the emitter was already deleted
        with warnings.catch_warnings(), contextlib.suppress(RuntimeError, TypeError):
            warnings.simplefilter("ignore", RuntimeWarning)
            self.emitter.record_emitted.disconnect()


def _remove_previous_handlers(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if getattr(handler, _MARKER, False):
            root.removeHandler(handler)
            handler.close()


def setup_logging(
    level: int = logging.INFO, *, log_dir: Path | None = None, to_file: bool = True
) -> LoggingSetup:
    """Installs the console (Qt) and file handlers on the root logger.

    Args:
        level: Minimum level recorded (the console can filter further).
        log_dir: Folder of the rotating log file (default: :func:`config.user_log_dir`).
        to_file: Write the log file.

    Returns:
        LoggingSetup: The handlers, to connect the console and to close them.
    """
    root = logging.getLogger()
    _remove_previous_handlers(root)
    root.setLevel(level)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    emitter = LogEmitter()
    qt_handler = QtLogHandler(emitter)
    setattr(qt_handler, _MARKER, True)
    root.addHandler(qt_handler)

    file_handler: logging.Handler | None = None
    log_file: Path | None = None
    if to_file:
        folder = log_dir or config.user_log_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            log_file = folder / LOG_FILE_NAME
            file_handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(RedactingFormatter(LOG_FORMAT))
            setattr(file_handler, _MARKER, True)
            root.addHandler(file_handler)
        except OSError as error:
            logging.getLogger(__name__).warning("Log file disabled: %s", error)
            file_handler, log_file = None, None

    runtime.configure_warning_capture()
    logging.getLogger(__name__).info(
        "%s %s logging at %s%s — %s",
        config.APP_NAME,
        config.APP_VERSION,
        logging.getLevelName(level),
        ", file enabled" if file_handler else "",
        config.DISCLAIMER,
    )
    if log_file is not None:
        logging.getLogger(__name__).debug("Log file: %s", log_file)
    return LoggingSetup(emitter, qt_handler, file_handler, log_file, level)
