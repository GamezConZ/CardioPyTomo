"""Application icon: ``resources/cardiopytomo.svg`` (package data), rendered with QtSvg.

The SVG is the single source of the icon: the window icon (here), the AppImage icon and the Windows ``.ico`` are
all made from it. It is rasterised with :class:`QSvgRenderer` at several sizes instead of being loaded through the
SVG icon-engine plugin, so the icon does not depend on which Qt plugins a packaged build contains.
"""

from __future__ import annotations

from importlib.resources import files

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def icon_svg() -> bytes:
    """The icon's SVG source.

    Returns:
        bytes: The contents of ``cardiopytomo/resources/cardiopytomo.svg``.
    """
    return files("cardiopytomo").joinpath("resources", "cardiopytomo.svg").read_bytes()


def render_icon(size: int) -> QImage:
    """Rasterises the icon.

    Args:
        size: Width and height in pixels.

    Returns:
        QImage: ARGB image (transparent outside the rounded square).

    Raises:
        ValueError: If QtSvg cannot parse the icon.
    """
    renderer = QSvgRenderer(QByteArray(icon_svg()))
    if not renderer.isValid():
        raise ValueError("The application icon (SVG) could not be parsed")
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    return image


def app_icon() -> QIcon:
    """The window icon at every size in :data:`ICON_SIZES` (needs a QGuiApplication)."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(QPixmap.fromImage(render_icon(size)))
    return icon
