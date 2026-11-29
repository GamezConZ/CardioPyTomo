"""The QApplication of CardioPyTomo: names, Wayland/X11 desktop-file id and window icon.

The platform plugin is Qt's choice (Wayland or X11 on Linux); ``QT_QPA_PLATFORM`` overrides it (``xcb`` forces
X11, ``offscreen`` runs without a display, as in the tests and the packaging smoke tests).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication

from cardiopytomo import __version__, config
from cardiopytomo.ui.icons import app_icon


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    """Creates (or reuses) the QApplication and sets the application's identity.

    The desktop-file name (``cardiopytomo``) is the Wayland app id and must match ``cardiopytomo.desktop`` so that
    the desktop shows the application's icon and groups its windows.

    Args:
        argv: Arguments for Qt (default: the program name only; CardioPyTomo parses its own options).

    Returns:
        QApplication: The application.
    """
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(list(argv) if argv is not None else sys.argv[:1])
    app.setOrganizationName(config.ORGANIZATION)
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(__version__)
    app.setDesktopFileName(config.APP_ID)
    app.setWindowIcon(app_icon())
    return app
