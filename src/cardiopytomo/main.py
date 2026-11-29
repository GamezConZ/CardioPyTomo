"""Entry point of CardioPyTomo: the GUI, or a self-test without GUI (``--self-test``, optionally ``--gui``).

PyTomography is imported first, through ``cardiopytomo.core`` (CLAUDE.md §5), so that its import-time
``warnings.simplefilter("ignore")`` does not silence the application's warnings; then Qt, logging and the theme
are set up. The platform plugin is Qt's choice (Wayland or X11 on Linux); ``QT_QPA_PLATFORM=xcb`` forces X11.

A Windows build without a console (and the ``gui-scripts`` launcher) has ``sys.stdout`` and ``sys.stderr`` set
to ``None``: :func:`ensure_standard_streams` replaces them, and ``--self-test`` then writes its report to a file
(``--report``, by default in the log folder). The GUI shuts down in a fixed order: the log console is disconnected
on ``aboutToQuit``, the main window waits for the running task, and every widget is deleted while the
QApplication still exists (:mod:`cardiopytomo.ui.lifecycle`).
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from cardiopytomo import __version__
from cardiopytomo.config import APP_ID, APP_NAME, DISCLAIMER, ORGANIZATION, user_log_dir

SELF_TEST_REPORT_NAME = "self_test_report.txt"


def build_parser() -> argparse.ArgumentParser:
    """Builds the command line parser.

    Returns:
        argparse.ArgumentParser: The parser of the ``cardiopytomo`` command.
    """
    parser = argparse.ArgumentParser(
        prog=APP_ID,
        description=f"{APP_NAME}: SPECT reconstruction and cardiac reorientation. {DISCLAIMER}",
        formatter_class=argparse.RawDescriptionHelpFormatter,  # never wrap the disclaimer
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__} — {DISCLAIMER}")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="INFO",
        help="minimum level logged (INFO)",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="run the engine self-test without GUI and exit (0 = passed)"
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="with --self-test: also open the main window on the result, render every step and close it in order",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="PATH",
        help="with --self-test: also write the report to PATH (default without a console: the log folder)",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="device of --self-test (cpu)"
    )
    return parser


def ensure_standard_streams() -> bool:
    """Gives the process usable ``sys.stdout`` and ``sys.stderr``.

    Both are ``None`` in a Windows GUI build without a console; anything that writes to them (``logging``
    stream handlers, libraries that print) would then fail or be lost. They are replaced by ``os.devnull``.

    Returns:
        bool: True when both streams existed (a console is attached).
    """
    attached = sys.stdout is not None and sys.stderr is not None
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 (open for the whole process)
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    return attached


def write_report(lines: Sequence[str], path: Path) -> Path:
    """Writes the self-test report (UTF-8 text).

    Returns:
        Path: The file written.
    """
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_self_test_cli(
    device: str, level: int, *, gui: bool = False, report_path: Path | None = None, console: bool = True
) -> int:
    """Runs the self-test (and, with ``gui``, the GUI check) and prints or writes its report.

    Args:
        device: ``"cpu"`` or ``"cuda"``.
        level: Logging level of the stderr handler.
        gui: Also run :func:`cardiopytomo.ui.gui_check.run_gui_check`.
        report_path: File for the report (default: ``self_test_report.txt`` in the log folder when there is no
            console).
        console: Whether a console is attached.

    Returns:
        int: 0 when every check passed, 1 otherwise.
    """
    import cardiopytomo.core  # noqa: F401  (guarded PyTomography import first)
    from cardiopytomo.core.diagnostics import run_self_test

    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    report = run_self_test(device)
    if gui:
        from cardiopytomo.ui.application import create_application
        from cardiopytomo.ui.gui_check import run_gui_check

        app = create_application()
        run_gui_check(report)
        app.shutdown()  # every widget is already deleted: destroy the QApplication now, not at interpreter exit
    lines = report.summary_lines()
    print("\n".join(lines))
    target = report_path or (None if console else user_log_dir() / SELF_TEST_REPORT_NAME)
    if target is not None:
        written = write_report(lines, target)
        print(f"Report written to {written}")
    return 0 if report.passed else 1


def run_gui(level: int) -> int:
    """Starts the Qt application and the main window, and shuts them down in order.

    Returns:
        int: The application's exit code.
    """
    from PySide6.QtCore import QSettings

    import cardiopytomo.core  # noqa: F401  (guarded PyTomography import first)
    from cardiopytomo.ui.application import create_application
    from cardiopytomo.ui.lifecycle import dispose_top_level_widgets
    from cardiopytomo.ui.logging_bridge import setup_logging
    from cardiopytomo.ui.main_window import MainWindow

    app = create_application()
    logging_setup = setup_logging(level)
    app.aboutToQuit.connect(logging_setup.close)
    window = MainWindow(logging_setup=logging_setup, settings=QSettings(ORGANIZATION, APP_NAME))
    window.show()
    try:
        return int(app.exec())
    finally:
        logging_setup.close()
        del window
        dispose_top_level_widgets()
        app.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    """Runs CardioPyTomo.

    Args:
        argv: Command line arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        int: The process exit code.
    """
    multiprocessing.freeze_support()  # no-op unless frozen on Windows and re-launched as a worker
    console = ensure_standard_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.gui or args.report) and not args.self_test:
        parser.error("--gui and --report require --self-test")
    level = getattr(logging, args.log_level)
    if args.self_test:
        return run_self_test_cli(args.device, level, gui=args.gui, report_path=args.report, console=console)
    return run_gui(level)


if __name__ == "__main__":
    raise SystemExit(main())
