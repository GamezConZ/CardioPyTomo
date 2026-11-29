"""The Qt half of ``cardiopytomo --self-test --gui``: platform plugin, icon, main window, viewers and shutdown.

The engine self-test (:func:`cardiopytomo.core.diagnostics.run_self_test`) never loads Qt, so a packaged build
missing a Qt plugin would pass it and still fail to open its window. This check opens the main window on the
self-test reconstruction, takes steps 3 to 5 in the UI thread (crop, mask, reorientation), renders every step and
the review strip off-screen, and closes everything in the application's shutdown order. It writes no file outside
a temporary folder and never touches the user's settings.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEventLoop, QSettings, qVersion
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import QApplication

from cardiopytomo.core.diagnostics import SelfTestReport
from cardiopytomo.core.models import MaskParams, ReorientationParams
from cardiopytomo.ui.lifecycle import dispose_top_level_widgets
from cardiopytomo.ui.logging_bridge import setup_logging
from cardiopytomo.ui.main_window import MainWindow

logger = logging.getLogger(__name__)

Check = tuple[str, bool, str]
Step = Callable[[str, bool, str], None]
MIN_DISTINCT_COLOURS = 16
"""A rendered window with fewer colours than this is blank (no widgets were painted)."""


def settle(seconds: float = 0.2) -> None:
    """Processes Qt events for a while (layouts, timers, queued signals)."""
    deadline = time.monotonic() + seconds
    while True:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if time.monotonic() >= deadline:
            return
        time.sleep(0.005)


def distinct_colours(image: QImage, step: int = 4) -> int:
    """Number of distinct colours on a sampling grid (a cheap test that something was painted)."""
    return len(
        {image.pixel(x, y) for y in range(0, image.height(), step) for x in range(0, image.width(), step)}
    )


def coloured_fraction(image: QImage, step: int = 2) -> float:
    """Fraction of sampled pixels that are not black (the review strip draws its tiles on pure black)."""
    samples = coloured = 0
    for y in range(0, image.height(), step):
        for x in range(0, image.width(), step):
            pixel = image.pixel(x, y)
            samples += 1
            coloured += max((pixel >> 16) & 0xFF, (pixel >> 8) & 0xFF, pixel & 0xFF) > 24
    return coloured / samples if samples else 0.0


def run_gui_check(report: SelfTestReport) -> list[Check]:
    """Runs the GUI check and appends its results to ``report.checks``.

    Needs a QApplication (:func:`cardiopytomo.ui.application.create_application`). Every top-level widget is
    deleted at the end (:func:`~cardiopytomo.ui.lifecycle.dispose_top_level_widgets`).

    Args:
        report: The engine self-test report; its reconstruction feeds steps 3 to 5.

    Returns:
        list[Check]: (name, passed, detail) of every GUI step (also appended to ``report.checks``).
    """
    checks: list[Check] = []

    def step(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        (logger.info if ok else logger.error)("GUI check %s: %s (%s)", name, "OK" if ok else "FAILED", detail)

    app = QApplication.instance()
    if not isinstance(app, QApplication):
        step("Qt application", False, "no QApplication")
        report.checks.extend(checks)
        return checks
    step("Qt platform", True, f"{QGuiApplication.platformName()} plugin, Qt {qVersion()}")
    icon = app.windowIcon()
    step("icon", not icon.isNull(), f"{len(icon.availableSizes())} sizes from the SVG")

    with tempfile.TemporaryDirectory(prefix="cardiopytomo-guicheck-") as folder:
        settings = QSettings(str(Path(folder) / "settings.ini"), QSettings.Format.IniFormat)
        logging_setup = setup_logging(logging.INFO, to_file=False)
        window: MainWindow | None = None
        try:
            window = MainWindow(logging_setup=logging_setup, settings=settings)
            window.show()
            settle(0.3)
            _check_render(step, "main window", window.grab().toImage())
            step("log console", "Main window ready" in window.console.text(), "records reach the console")
            if report.volume is None:
                step("steps 3-5", False, "the engine self-test produced no reconstruction")
            else:
                _walk_steps(window, report, step)
        except Exception as error:  # a broken UI must be reported, not crash the self-test
            logger.exception("GUI check failed")
            step("GUI", False, f"{type(error).__name__}: {error}")
        finally:
            if window is not None:
                window.close()
            logging_setup.close()
            left = dispose_top_level_widgets()
            step(
                "shutdown", not QApplication.topLevelWidgets(), f"{left} top-level widget(s) deleted in order"
            )
    report.checks.extend(checks)
    return checks


def _walk_steps(window: MainWindow, report: SelfTestReport, step: Step) -> None:
    state = window.state
    state.set_source_volume(report.volume)  # type: ignore[arg-type]
    suggestion = state.pipeline.suggest_crop()
    state.set_crop(suggestion.box)
    state.set_mask(MaskParams(0.5, 1.01, largest_component=True))
    state.reorient(ReorientationParams(method="principal_axis"))
    enabled = [window.tabs.isTabEnabled(index) for index in range(window.tabs.count())]
    step("steps 3-5", all(enabled[2:]), f"crop {suggestion.box.bounds()}, tabs enabled {enabled}")
    for index in (0, 2, 3, 4):
        window.tabs.setCurrentIndex(index)
        settle(0.2)
        _check_render(step, f"step {index + 1}", window.grab().toImage())
    strip = window.tab_widgets[4].strip  # type: ignore[attr-defined]
    fraction = coloured_fraction(strip.canvas.grab().toImage())
    step("review strip", fraction > 0.02, f"{100 * fraction:.1f} % coloured pixels (LUT {strip.lut})")


def _check_render(step: Step, name: str, image: QImage) -> None:
    colours = distinct_colours(image) if not image.isNull() else 0
    step(
        name,
        colours >= MIN_DISTINCT_COLOURS,
        f"rendered {image.width()}x{image.height()}, {colours} colours",
    )
