"""Qt-agnostic progress reporting and cooperative cancellation for long ``core/`` operations.

``workers/`` adapts these to Qt signals: a :data:`ProgressCallback` becomes a ``progress`` signal, and a
``threading.Event`` set from the UI thread makes the running operation raise :class:`OperationCancelled` at its
next checkpoint (for OSEM, after the current subiteration).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

ProgressCallback = Callable[[float, str], None]
"""``progress(fraction, message)`` with ``fraction`` in [0, 1]."""

logger = logging.getLogger(__name__)


class OperationCancelled(Exception):
    """Raised inside a ``core/`` operation when its cancellation event is set."""


def check_cancelled(cancel_event: threading.Event | None, where: str = "") -> None:
    """Raises :class:`OperationCancelled` if cancellation was requested.

    Args:
        cancel_event: The event the caller sets to cancel, or None (never cancelled).
        where: Description of the checkpoint, for the log and the exception message.

    Raises:
        OperationCancelled: If ``cancel_event`` is set.
    """
    if cancel_event is not None and cancel_event.is_set():
        logger.info("Operation cancelled%s", f" ({where})" if where else "")
        raise OperationCancelled(f"Cancelled{f' during {where}' if where else ''}")


def scaled(progress: ProgressCallback | None, start: float, end: float) -> ProgressCallback | None:
    """A callback that maps a sub-task's [0, 1] onto [start, end] of the caller's progress."""
    if progress is None:
        return None

    def callback(fraction: float, message: str) -> None:
        progress(start + (end - start) * min(1.0, max(0.0, fraction)), message)

    return callback


def report(progress: ProgressCallback | None, fraction: float, message: str) -> None:
    """Sends a progress update, clamping ``fraction`` to [0, 1].

    Args:
        progress: The callback, or None (nothing is sent).
        fraction: Completed fraction of the operation.
        message: Short human-readable description of the current step.
    """
    fraction = min(1.0, max(0.0, float(fraction)))
    logger.debug("progress %.3f %s", fraction, message)
    if progress is not None:
        progress(fraction, message)
