"""Deterministic Qt teardown: every top-level widget is deleted while the QApplication still exists.

At interpreter exit, PySide6 deletes the Qt objects that Python still holds (``PySide::destroyQCoreApplication``,
an ``atexit`` function). Widgets kept alive by a signal connected to a lambda that captures ``self`` are never
collected by Python, and deleting them that late can crash inside ``QObject::~QObject`` (verified with gdb on
PySide6 6.12: segmentation fault, bus error or heap corruption *after* a clean run). Deleting them earlier, from a
normal Python frame, avoids it.

pyqtgraph views need one more step: deleting a ``GraphicsView`` in the C++ cascade of its parent widget destroys
its scene while the items' Python wrappers are half torn down, which crashed in ``QGraphicsScene::clear`` (gdb).
``pyqtgraph.GraphicsView.close()`` clears the scene from Python first, so every view is closed before any widget
is deleted. :func:`dispose_top_level_widgets` is called at the end of the GUI (:func:`cardiopytomo.main.run_gui`),
by ``--self-test --gui`` and after every test.
"""

from __future__ import annotations

import gc
import logging

import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)


def flush_deferred_deletes() -> None:
    """Runs the pending ``deleteLater`` requests now (outside an event loop they would never run)."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def close_graphics_views(widgets: list[QWidget]) -> int:
    """Closes every pyqtgraph view inside ``widgets`` (its scene is cleared while everything is still alive).

    Returns:
        int: How many views were closed.
    """
    closed = 0
    for widget in widgets:
        if not shiboken6.isValid(widget):  # closing a previous view may delete other widgets
            continue
        views = widget.findChildren(pg.GraphicsView)
        if isinstance(widget, pg.GraphicsView):
            views.append(widget)
        for view in views:
            if shiboken6.isValid(view) and not getattr(view, "closed", False):
                view.close()
                closed += 1
    return closed


def dispose_top_level_widgets() -> int:
    """Closes the pyqtgraph views, deletes every top-level widget (with its children) and collects the wrappers.

    Returns:
        int: How many top-level widgets were scheduled for deletion (0 without a QApplication).
    """
    if QApplication.instance() is None:
        return 0
    close_graphics_views(QApplication.topLevelWidgets())
    flush_deferred_deletes()
    widgets = [widget for widget in QApplication.topLevelWidgets() if shiboken6.isValid(widget)]
    for widget in widgets:
        widget.deleteLater()
    flush_deferred_deletes()
    gc.collect()
    flush_deferred_deletes()  # objects whose last owner was a Python wrapper collected just now
    logger.debug("Disposed of %d top-level widget(s)", len(widgets))
    return len(widgets)
