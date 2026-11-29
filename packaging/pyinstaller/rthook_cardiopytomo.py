"""PyInstaller runtime hook: process settings needed before any application module is imported.

matplotlib is imported by PyTomography but never draws in CardioPyTomo (the viewers are pyqtgraph). Only its
``Agg`` backend is bundled, so it is selected explicitly instead of letting matplotlib probe for Qt or Tk.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
