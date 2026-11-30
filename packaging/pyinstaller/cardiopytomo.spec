# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec of CardioPyTomo: one-folder build with PyTorch CPU, shared by Linux and Windows.

Build from the repository root, in the clean build environment (requirements-build.txt), never in the
development .venv (it may hold the PySide6 metapackage, torchvision, opencv...):

    .venv-build/bin/python -m PyInstaller packaging/pyinstaller/cardiopytomo.spec --noconfirm

Output: dist/CardioPyTomo/ with the executable (CardioPyTomo / CardioPyTomo.exe), _internal/ and
bundle-manifest.json (what was bundled; read by packaging/check_bundle.py and packaging/collect_licenses.py).

Decisions (CLAUDE.md, Phase 4):
- PyTomography opens its tables with os.path joins such as dirname(__file__)/../data. Modules inside the PYZ
  archive have no folder on disk, and on Linux a path through a missing folder fails, so pytomography is
  collected as "pyz+py" (its .py files and folders are on disk as well).
- Exclusions were measured: the whole test suite (every code path of the application) never imports numba,
  llvmlite, pandas, cv2, rt_utils, spectarf, torchrbf, torchvision, sympy or networkx. matplotlib, h5py,
  uproot and awkward are imported by PyTomography at start-up and stay.
- Only the Qt modules the application uses are bundled (PySide6-Essentials; pyqtgraph also needs QtOpenGL,
  QtOpenGLWidgets and QtTest). console=False only affects Windows: there sys.stdout / sys.stderr are None and
  cardiopytomo.main handles it (--report).
- On Linux, packaging/bundle_filter.py drops unused Qt plugins (the GTK3 theme pulled in GTK, Pango and Cairo
  from the build system), the libraries that must come from the host (X11/xcb core, GL, Wayland, fontconfig,
  libstdc++...) and every dependency library no remaining binary needs.
"""

import json
import re
import sys
from pathlib import Path

import PyInstaller
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).resolve().parents[1]  # noqa: F821 (SPECPATH is defined by PyInstaller)
sys.path.insert(0, str(ROOT / "packaging"))
sys.path.insert(0, str(ROOT / "src"))
from bundle_filter import filter_linux_binaries  # noqa: E402

from cardiopytomo import config  # noqa: E402  (pure constants: names and the disclaimer)
NAME = "CardioPyTomo"
VERSION = re.search(
    r'__version__\s*=\s*"([^"]+)"', (ROOT / "src" / "cardiopytomo" / "__init__.py").read_text(encoding="utf-8")
).group(1)
WINDOWS = sys.platform == "win32"

UNUSED_QT = [
    f"PySide6.{module}"
    for module in (
        "QtNetwork", "QtDBus", "QtSql", "QtXml", "QtPrintSupport", "QtConcurrent", "QtHelp", "QtDesigner",
        "QtUiTools", "QtQml", "QtQuick", "QtQuickWidgets", "QtQuickControls2", "QtQuick3D", "QtSvgWidgets",
        "QtMultimedia", "QtMultimediaWidgets", "QtWebEngineCore", "QtWebEngineWidgets", "QtWebEngineQuick",
        "QtWebChannel", "QtWebSockets", "QtCharts", "QtDataVisualization", "QtGraphs", "Qt3DCore",
        "Qt3DRender", "Qt3DInput", "Qt3DLogic", "Qt3DAnimation", "Qt3DExtras", "QtPdf", "QtPdfWidgets",
        "QtBluetooth", "QtNfc", "QtPositioning", "QtLocation", "QtSensors", "QtSerialPort", "QtSerialBus",
        "QtRemoteObjects", "QtScxml", "QtStateMachine", "QtTextToSpeech", "QtSpatialAudio", "QtHttpServer",
    )
]
NEVER_IMPORTED = [  # measured with the full test suite (see the module docstring)
    "numba", "llvmlite", "pandas", "cv2", "rt_utils", "spectarf", "torchrbf", "torchvision", "sympy",
    "networkx",
]
DEV_AND_OTHER_TOOLKITS = [
    "tkinter", "_tkinter", "pytest", "_pytest", "ruff", "IPython", "jupyter", "notebook", "PyQt5", "PyQt6",
    "PySide2", "pyqtgraph.opengl", "pyqtgraph.examples", "pyqtgraph.jupyter", "matplotlib.tests", "numpy.tests",
    "scipy.tests", "pytomography.tests", "PyInstaller",
]
EXCLUDES = UNUSED_QT + NEVER_IMPORTED + DEV_AND_OTHER_TOOLKITS

datas = []
datas += collect_data_files("cardiopytomo")  # resources/cardiopytomo.svg
datas += collect_data_files("pytomography", excludes=["tests/**", "datasets/files/**"])
datas += collect_data_files("pyqtgraph", excludes=["examples/**", "opengl/**", "jupyter/**"])
for distribution in (
    "cardiopytomo", "pytomography", "torch", "numpy", "scipy", "pydicom", "SimpleITK", "nibabel", "tifffile",
    "matplotlib", "PySide6-Essentials", "pyqtgraph",
):  # importlib.metadata.version() of these feeds the environment report and the manifest
    datas += copy_metadata(distribution)

# Native libraries loaded with ctypes from a path computed at run time (PyInstaller cannot see them): awkward_cpp
# (awkward is imported by uproot, which PyTomography imports at start-up) loads libawkward-cpu-kernels.
binaries = collect_dynamic_libs("awkward_cpp")

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "pyinstaller" / "launcher.py")],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
    runtime_hooks=[str(ROOT / "packaging" / "pyinstaller" / "rthook_cardiopytomo.py")],
    excludes=EXCLUDES,
    module_collection_mode={"pytomography": "pyz+py"},
    noarchive=False,
    optimize=0,
)

# Files never needed at run time: C++ headers and CMake files of torch, import / static libraries (hundreds of MB
# on Windows), test data (pydicom's test files are DICOM samples) and Qt translations other than Spanish/English.
DROP = [
    re.compile(pattern)
    for pattern in (
        r"^torch/(include|share)/",
        r"^torch/bin/(?!torch_shm_manager$)",  # C++ test programs and models
        r"\.(lib|a)$",
        r"^pydicom/data/(test_files|charset_files|palettes)/",  # DICOM samples; pydicom needs only its .json
        r"/tests?/",
        r"^PySide6/(Qt/)?translations/(?!qt(base)?_(es|en)\.qm$)",  # Qt/translations on Linux, translations on Windows
    )
]


def keep(entry):
    """True unless the destination path matches a DROP pattern."""
    dest = entry[0].replace("\\", "/")
    return not any(pattern.search(dest) for pattern in DROP)


a.datas = [entry for entry in a.datas if keep(entry)]
a.binaries = [entry for entry in a.binaries if keep(entry)]
removed_binaries = []
if sys.platform.startswith("linux"):
    a.binaries, removed_binaries = filter_linux_binaries(a.binaries)
    print(f"bundle_filter: {len(removed_binaries)} Linux binaries removed")

pyz = PYZ(a.pure)  # noqa: F821
icon = ROOT / "build" / "icons" / "cardiopytomo.ico"  # made by packaging/make_icons.py (Windows build)
version_file = None
if WINDOWS:  # file properties of CardioPyTomo.exe: version, publisher and the disclaimer
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    numbers = (*(int(part) for part in re.findall(r"\d+", VERSION)[:3]), 0, 0, 0, 0)[:4]
    strings = {
        "CompanyName": config.ORGANIZATION,
        "FileDescription": f"{NAME}: SPECT reconstruction and cardiac reorientation",
        "FileVersion": VERSION,
        "InternalName": NAME,
        "OriginalFilename": f"{NAME}.exe",
        "ProductName": NAME,
        "ProductVersion": VERSION,
        "LegalCopyright": "MIT License",
        "Comments": config.DISCLAIMER,
    }
    info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
        kids=[
            StringFileInfo([StringTable("040904B0", [StringStruct(k, v) for k, v in strings.items()])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )
    version_file = ROOT / "build" / "windows-version-info.txt"
    version_file.parent.mkdir(parents=True, exist_ok=True)
    version_file.write_text(str(info), encoding="utf-8")
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(icon) if WINDOWS and icon.is_file() else None,
    version=str(version_file) if version_file else None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=NAME)  # noqa: F821
BUNDLE = Path(DISTPATH) / NAME  # noqa: F821 (DISTPATH is defined by PyInstaller)

# COLLECT adds top-level links to libraries kept in sub-folders (e.g. libQt6Network.so.6 -> PySide6/Qt/lib/...)
# after the filter ran, also for the ones it removed: drop those dangling links.
for link in (BUNDLE / "_internal").glob("*"):
    if link.is_symlink() and not link.exists():
        link.unlink()

# What was bundled (top-level module and folder names only: no build-machine paths), for the license collector and
# the bundle check.
top_level = {name.split(".")[0] for name, *_ in a.pure}
top_level |= {entry[0].replace("\\", "/").split("/")[0] for entry in a.datas + a.binaries}
manifest = {
    "name": NAME,
    "version": VERSION,
    "platform": sys.platform,
    "python": ".".join(map(str, sys.version_info[:3])),
    "pyinstaller": PyInstaller.__version__,
    "excluded_modules": sorted(EXCLUDES),
    "removed_binaries": sorted(f"{dest} ({reason})" for dest, reason in removed_binaries),
    "top_level": sorted(top_level),
}
(BUNDLE / "bundle-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
