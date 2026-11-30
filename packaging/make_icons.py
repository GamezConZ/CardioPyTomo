"""Builds the Windows ``.ico`` (and a PNG) from the application's SVG icon (Phase 4).

    python packaging/make_icons.py [--ico build/icons/cardiopytomo.ico] [--png PATH]

The single source is ``src/cardiopytomo/resources/cardiopytomo.svg``. Every size is rasterised by QtSvg (the same
:func:`cardiopytomo.ui.icons.render_icon` as the window icon, so small sizes are drawn, not downscaled) and Pillow
writes them into one multi-resolution ICO. Pillow is already a run-time dependency (matplotlib requires it).
The PyInstaller spec picks ``build/icons/cardiopytomo.ico`` up for the Windows executable and the installer.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
"""Windows uses 16-48 in lists and title bars, 256 in large icon views (and the installer)."""


def render_png_images(sizes: tuple[int, ...]) -> dict[int, bytes]:
    """Rasterises the SVG icon at every size.

    Returns:
        dict[int, bytes]: PNG bytes by size.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT / "src"))
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QGuiApplication

    from cardiopytomo.ui.icons import render_icon

    _app = QGuiApplication.instance() or QGuiApplication(["make_icons"])
    images: dict[int, bytes] = {}
    for size in sizes:
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not render_icon(size).save(buffer, "PNG"):
            raise RuntimeError(f"Could not encode the {size} px icon")
        buffer.close()
        images[size] = bytes(data.data())
    return images


def write_ico(path: Path, sizes: tuple[int, ...] = ICO_SIZES) -> Path:
    """Writes a multi-resolution ICO with one drawn image per size.

    Returns:
        Path: The file written.
    """
    import io

    from PIL import Image

    pngs = render_png_images(sizes)
    images = [Image.open(io.BytesIO(pngs[size])).convert("RGBA") for size in sizes]
    largest = images[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    largest.save(path, format="ICO", sizes=[(size, size) for size in sizes], append_images=images[:-1])
    return path


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ico", type=Path, default=ROOT / "build" / "icons" / "cardiopytomo.ico")
    parser.add_argument("--png", type=Path, help="also write a 256 px PNG")
    args = parser.parse_args(argv)
    written = write_ico(args.ico)
    print(f"Icon written: {written} ({', '.join(str(size) for size in ICO_SIZES)} px)")
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        args.png.write_bytes(render_png_images((256,))[256])
        print(f"Icon written: {args.png} (256 px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
