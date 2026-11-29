"""Entry point of CardioPyTomo: the GUI, or a headless self-test (``--self-test``).

PyTomography is imported first, through ``cardiopytomo.core`` (CLAUDE.md §5), so that its import-time
``warnings.simplefilter("ignore")`` does not silence the application's warnings; then Qt, logging and the theme
are set up. The platform plugin is Qt's choice (Wayland or X11 on Linux); ``QT_QPA_PLATFORM=xcb`` forces X11.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from cardiopytomo import __version__
from cardiopytomo.config import APP_ID, APP_NAME, DISCLAIMER, ORGANIZATION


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
        "--device", choices=("cpu", "cuda"), default="cpu", help="device of --self-test (cpu)"
    )
    return parser


def run_self_test_cli(device: str, level: int) -> int:
    """Runs the self-test without GUI and prints its report.

    Returns:
        int: 0 when every check passed, 1 otherwise.
    """
    import cardiopytomo.core  # noqa: F401  (guarded PyTomography import first)
    from cardiopytomo.core.diagnostics import run_self_test

    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    report = run_self_test(device)
    print("\n".join(report.summary_lines()))
    return 0 if report.passed else 1


def run_gui(level: int) -> int:
    """Starts the Qt application and the main window.

    Returns:
        int: The application's exit code.
    """
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import cardiopytomo.core  # noqa: F401  (guarded PyTomography import first)
    from cardiopytomo.ui.logging_bridge import setup_logging
    from cardiopytomo.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setOrganizationName(ORGANIZATION)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    logging_setup = setup_logging(level)
    window = MainWindow(logging_setup=logging_setup, settings=QSettings(ORGANIZATION, APP_NAME))
    window.show()
    try:
        return int(app.exec())
    finally:
        logging_setup.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Runs CardioPyTomo.

    Args:
        argv: Command line arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        int: The process exit code.
    """
    args = build_parser().parse_args(argv)
    level = getattr(logging, args.log_level)
    if args.self_test:
        return run_self_test_cli(args.device, level)
    return run_gui(level)


if __name__ == "__main__":
    raise SystemExit(main())
