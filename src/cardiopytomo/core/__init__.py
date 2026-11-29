"""Scientific engine of CardioPyTomo (Qt-free).

Nothing in this package may import PySide6, shiboken6 or pyqtgraph: it must run headless (tests, CI, scripts).
This is enforced by ruff (TID251) and ``tests/test_architecture.py``. Long operations take Qt-agnostic
``progress`` callables and ``threading.Event`` cancellation flags; ``workers/`` adapts them to Qt signals.
"""
