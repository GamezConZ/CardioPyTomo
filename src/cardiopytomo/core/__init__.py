"""Scientific engine of CardioPyTomo (Qt-free).

Nothing in this package may import PySide6, shiboken6 or pyqtgraph: it must run headless (tests, CI, scripts).
This is enforced by ruff (TID251) and ``tests/test_architecture.py``. Long operations take Qt-agnostic
``progress`` callables and ``threading.Event`` cancellation flags (``core/progress.py``); ``workers/`` adapts
them to Qt signals.

PyTomography is imported here first, through :func:`cardiopytomo.core.runtime.import_pytomography`, so that its
import-time ``warnings.simplefilter("ignore")`` does not silence the process' warnings.
"""

from cardiopytomo.core.runtime import import_pytomography as _import_pytomography

_import_pytomography()
