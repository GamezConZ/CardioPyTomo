"""Architecture rules: ``core/`` and ``config.py`` stay Qt-free so the engine runs headless."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"

PACKAGE_DIR = SRC_DIR / "cardiopytomo"
FORBIDDEN_ROOTS = ("PySide6", "shiboken6", "pyqtgraph", "PyQt5", "PyQt6")
QT_FREE_FILES = [
    PACKAGE_DIR / "__init__.py",
    PACKAGE_DIR / "config.py",
    *sorted((PACKAGE_DIR / "core").rglob("*.py")),
]


def _imported_roots(path: Path) -> set[str]:
    """Top-level names of every module a source file imports (anywhere in the file)."""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("path", QT_FREE_FILES, ids=lambda p: str(p.relative_to(PACKAGE_DIR)))
def test_qt_free_module_does_not_import_qt(path: Path) -> None:
    assert not _imported_roots(path) & set(FORBIDDEN_ROOTS)


def test_importing_core_does_not_load_qt() -> None:
    code = (
        "import importlib, pkgutil, sys\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "import cardiopytomo.config, cardiopytomo.core as core\n"
        "for info in pkgutil.walk_packages(core.__path__, 'cardiopytomo.core.'):\n"
        "    importlib.import_module(info.name)\n"
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {FORBIDDEN_ROOTS!r}))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    # last line: on a machine without a GPU, importing PyTomography prints a notice to stdout first
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_expected_skeleton_exists() -> None:
    expected = [
        "main.py",
        "config.py",
        "core/models.py",
        "core/dicom_loader.py",
        "core/reconstructor.py",
        "core/reorienter.py",
        "core/exporter.py",
        "core/synthetic_phantom.py",
        "workers/qt_workers.py",
        "ui/main_window.py",
        "ui/widgets/slice_viewer.py",
        "ui/tabs/tab_import.py",
        "ui/tabs/tab_reconstruct.py",
        "ui/tabs/tab_crop_mask.py",
        "ui/tabs/tab_reorient.py",
        "ui/tabs/tab_export.py",
        "ui/widgets/overlays.py",
        "ui/widgets/log_console.py",
        "ui/logging_bridge.py",
        "ui/theme.py",
        "ui/state.py",
        "ui/self_test.py",
        "core/display.py",
        "core/diagnostics.py",
        "core/privacy.py",
    ]
    missing = [name for name in expected if not (PACKAGE_DIR / name).is_file()]
    assert not missing


PYSIDE6_ESSENTIALS_ALLOWED = {
    "PySide6",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
}


def _pyside_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("PySide6"):
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names if alias.name.startswith("PySide6"))
    return modules


@pytest.mark.parametrize(
    "path", sorted(PACKAGE_DIR.rglob("*.py")), ids=lambda p: str(p.relative_to(PACKAGE_DIR))
)
def test_only_pyside6_essentials_modules(path: Path) -> None:
    """PySide6-Essentials keeps the AppImage and the Windows installer light (no WebEngine, Addons...)."""
    assert _pyside_modules(path) <= PYSIDE6_ESSENTIALS_ALLOWED


def test_no_opengl_rendering() -> None:
    """2D raster rendering only, for Wayland / X11 / Windows compatibility."""
    import re

    pattern = re.compile(r"useOpenGL\s*=\s*True|setUseOpenGL\(\s*True")
    offenders = [p.name for p in PACKAGE_DIR.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert not offenders


def test_workers_do_not_use_pyqtgraph() -> None:
    for path in (PACKAGE_DIR / "workers").rglob("*.py"):
        assert "pyqtgraph" not in _imported_roots(path)
