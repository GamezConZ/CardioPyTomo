"""PySide6 user interface. No scientific logic lives here (it is in ``core/``).

pyqtgraph is configured once, on import: 2D raster rendering without OpenGL (maximum compatibility with Wayland,
X11 and Windows) and row-major images (``array[row, col]``, as ``core/display.py`` produces them).
"""

import pyqtgraph as pg

pg.setConfigOptions(useOpenGL=False, imageAxisOrder="row-major", antialias=True)
