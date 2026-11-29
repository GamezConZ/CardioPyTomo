"""Light and dark themes (Fusion style). Image views stay black in both, as clinical viewers do."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from cardiopytomo import config

_DARK = {
    QPalette.ColorRole.Window: "#2b2b2b",
    QPalette.ColorRole.WindowText: "#e6e6e6",
    QPalette.ColorRole.Base: "#1e1e1e",
    QPalette.ColorRole.AlternateBase: "#2f2f2f",
    QPalette.ColorRole.ToolTipBase: "#3a3a3a",
    QPalette.ColorRole.ToolTipText: "#e6e6e6",
    QPalette.ColorRole.Text: "#e6e6e6",
    QPalette.ColorRole.Button: "#353535",
    QPalette.ColorRole.ButtonText: "#e6e6e6",
    QPalette.ColorRole.BrightText: "#ff5555",
    QPalette.ColorRole.Highlight: "#3d7cc9",
    QPalette.ColorRole.HighlightedText: "#ffffff",
    QPalette.ColorRole.PlaceholderText: "#8a8a8a",
}
DISCLAIMER_STYLE = {"light": "color: #9a3412; font-size: 9pt;", "dark": "color: #fdba74; font-size: 9pt;"}


def apply_theme(app: QApplication, name: str) -> str:
    """Applies a theme to the whole application.

    Args:
        app: The application.
        name: ``"light"`` or ``"dark"`` (anything else falls back to light).

    Returns:
        str: The theme applied.
    """
    name = name if name in config.THEMES else "light"
    app.setStyle("Fusion")
    if name == "dark":
        palette = QPalette()
        for role, color in _DARK.items():
            palette.setColor(role, QColor(color))
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#7a7a7a"))
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#7a7a7a"))
    else:
        palette = app.style().standardPalette()
    app.setPalette(palette)
    app.setProperty("cardiopytomo_theme", name)
    return name
