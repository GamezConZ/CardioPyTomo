"""Packaging (Phase 4), without building: spec, Linux files, bundle filter, bundle check and licenses."""

from __future__ import annotations

import configparser
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from cardiopytomo import config

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
sys.path.insert(0, str(PACKAGING))

import bundle_filter  # noqa: E402
import check_bundle  # noqa: E402
import collect_licenses  # noqa: E402

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux packaging")


# ---------------------------------------------------------------- spec and requirements
def test_spec_compiles_and_keeps_the_measured_decisions() -> None:
    source = (PACKAGING / "pyinstaller" / "cardiopytomo.spec").read_text(encoding="utf-8")
    compile(source, "cardiopytomo.spec", "exec")
    assert '"pytomography": "pyz+py"' in source  # PyTomography opens io/../data
    for module in ("numba", "llvmlite", "pandas", "cv2", "rt_utils", "torchvision", "sympy", "networkx"):
        assert f'"{module}"' in source, module
    for module in ("QtWebEngineCore", "QtQuick", "QtQml", "QtMultimedia", "QtSql"):
        assert f'"{module}"' in source, module
    assert "console=False" in source and "filter_linux_binaries" in source


def test_no_excluded_module_is_imported_at_run_time() -> None:
    """Every module the spec excludes must stay unimported by the application (GUI included)."""
    source = (PACKAGING / "pyinstaller" / "cardiopytomo.spec").read_text(encoding="utf-8")
    block = source[source.index("UNUSED_QT = ") : source.index("EXCLUDES = ")]
    qt = re.findall(r'"(Qt\w+)"', block[: block.index("NEVER_IMPORTED")])
    others = re.findall(r'"([A-Za-z_][\w.]*)"', block[block.index("NEVER_IMPORTED") :])
    excluded = [f"PySide6.{name}" for name in qt] + others
    script = (
        "import sys, json\n"
        "import cardiopytomo.core, cardiopytomo.main\n"
        "import cardiopytomo.ui.main_window, cardiopytomo.ui.gui_check, cardiopytomo.core.diagnostics\n"
        "import cardiopytomo.core.pipeline, cardiopytomo.core.exporter, cardiopytomo.core.dicom_loader\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-3000:]
    loaded = set(json.loads(result.stdout.splitlines()[-1]))
    offending = [name for name in excluded if name in loaded or any(m.startswith(name + ".") for m in loaded)]
    assert not offending, offending


def test_requirements_split() -> None:
    common = (ROOT / "requirements-common.txt").read_text(encoding="utf-8")
    dev = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    build = (ROOT / "requirements-build.txt").read_text(encoding="utf-8")
    assert "pytest" not in common and "ruff" not in common  # run-time pins only
    assert (
        "-r requirements-cpu.txt" in dev
        and re.search(r"^pytest==", dev, re.M)
        and re.search(r"^ruff==", dev, re.M)
    )
    assert re.search(r"^pyinstaller==\d", build, re.M) and re.search(
        r"^pyinstaller-hooks-contrib==\d", build, re.M
    )


def test_icon_is_package_data() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "resources/*.svg" in pyproject["tool"]["setuptools"]["package-data"]["cardiopytomo"]
    assert (ROOT / "src" / "cardiopytomo" / "resources" / "cardiopytomo.svg").is_file()


@pytest.mark.gui
def test_icon_renders(qapp: Any) -> None:
    from cardiopytomo.ui.icons import ICON_SIZES, app_icon, render_icon

    image = render_icon(32)
    assert not image.isNull() and image.pixelColor(16, 16).alpha() == 255
    assert len(app_icon().availableSizes()) == len(ICON_SIZES)


# ---------------------------------------------------------------- Linux files
def test_apprun_respects_the_platform_choice() -> None:
    apprun = (PACKAGING / "linux" / "AppRun").read_text(encoding="utf-8")
    code = [line for line in apprun.splitlines() if not line.lstrip().startswith("#")]
    assert not any("QT_QPA_PLATFORM" in line for line in code)  # Wayland / X11 is Qt's (or the user's) choice
    assert any(line.startswith("exec ") and line.endswith('"$@"') for line in code)
    assert "usr/lib/cardiopytomo/CardioPyTomo" in apprun
    if os.name == "posix":
        assert os.access(PACKAGING / "linux" / "AppRun", os.X_OK)


def test_desktop_entry() -> None:
    path = PACKAGING / "linux" / "cardiopytomo.desktop"
    assert path.stem == config.APP_ID  # the Wayland app id set by QApplication.setDesktopFileName
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read(path, encoding="utf-8")
    entry = parser["Desktop Entry"]
    assert entry["Type"] == "Application" and entry["Name"] == config.APP_NAME
    assert entry["Icon"] == config.APP_ID and entry["Terminal"] == "false"
    assert "Science" in entry["Categories"].split(";")
    assert config.DISCLAIMER in entry["Comment"] and config.DISCLAIMER in entry["Comment[es]"]


@linux_only
@pytest.mark.parametrize("script", ["build_appimage.sh", "build_in_container.sh"])
def test_shell_scripts_parse_and_are_executable(script: str) -> None:
    path = PACKAGING / "linux" / script
    subprocess.run(["bash", "-n", str(path)], check=True)
    assert os.access(path, os.X_OK)
    assert "set -euo pipefail" in path.read_text(encoding="utf-8")


def test_appimage_tools_are_pinned() -> None:
    script = (PACKAGING / "linux" / "build_appimage.sh").read_text(encoding="utf-8")
    for name in ("APPIMAGETOOL", "RUNTIME"):
        assert re.search(rf'^{name}_VERSION="[\w.]+"$', script, re.M)
        assert re.search(rf'^{name}_SHA256="[0-9a-f]{{64}}"$', script, re.M)
    assert "continuous" not in script
    assert "--appimage-extract-and-run" in script and "sha256sum --check" in script
    assert "ubuntu:22.04" in (PACKAGING / "linux" / "build_in_container.sh").read_text(encoding="utf-8")


def test_license_texts_are_the_canonical_ones() -> None:
    import hashlib

    digests = {
        "LGPL-3.0.txt": "da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768",
        "GPL-3.0.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    }
    for name, digest in digests.items():
        assert hashlib.sha256((PACKAGING / "licenses" / name).read_bytes()).hexdigest() == digest, name


# ---------------------------------------------------------------- bundle filter
@linux_only
def test_needed_libraries_reads_dt_needed() -> None:
    import _ctypes

    assert any(name.startswith("libffi") for name in bundle_filter.needed_libraries(_ctypes.__file__))
    assert bundle_filter.needed_libraries(__file__) == []  # not an ELF file


def _entry(
    tmp_path: Path, dest: str, typecode: str = "BINARY", target: str | None = None
) -> tuple[str, str, str]:
    if typecode == "SYMLINK":
        return dest, target or "", typecode
    source = tmp_path / "src" / dest.replace("/", "__")
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(b"")
    return dest, str(source), typecode


def test_filter_drops_plugins_host_and_orphan_libraries(tmp_path: Path) -> None:
    entries = {
        "extension": _entry(tmp_path, "PySide6/QtGui.abi3.so", "EXTENSION"),
        "gtk_theme": _entry(tmp_path, "PySide6/Qt/plugins/platformthemes/libqgtk3.so"),
        "xcb": _entry(tmp_path, "PySide6/Qt/plugins/platforms/libqxcb.so"),
        "qtgui": _entry(tmp_path, "PySide6/Qt/lib/libQt6Gui.so.6"),
        "qtgui_link": _entry(tmp_path, "libQt6Gui.so.6", "SYMLINK", "PySide6/Qt/lib/libQt6Gui.so.6"),
        "network": _entry(tmp_path, "PySide6/Qt/lib/libQt6Network.so.6"),
        "network_link": _entry(
            tmp_path, "libQt6Network.so.6", "SYMLINK", "PySide6/Qt/lib/libQt6Network.so.6"
        ),
        "gtk": _entry(tmp_path, "libgtk-3.so.0"),
        "cairo": _entry(tmp_path, "libcairo.so.2"),
        "xkb": _entry(tmp_path, "libxkbcommon.so.0"),
        "x11": _entry(tmp_path, "libX11.so.6"),
        "stdcxx": _entry(tmp_path, "libstdc++.so.6"),
        "hip": _entry(tmp_path, "libamdhip64.so"),
        "python": _entry(tmp_path, "libpython3.12.so.1.0"),
        "torch_ctypes": _entry(tmp_path, "torch/lib/libtorch_global_deps.so"),
    }
    needs = {
        "PySide6/QtGui.abi3.so": ["libQt6Gui.so.6", "libstdc++.so.6"],
        "PySide6/Qt/plugins/platforms/libqxcb.so": ["libQt6Gui.so.6", "libxkbcommon.so.0", "libX11.so.6"],
        "PySide6/Qt/plugins/platformthemes/libqgtk3.so": ["libgtk-3.so.0", "libQt6Network.so.6"],
        "libgtk-3.so.0": ["libcairo.so.2"],
    }
    by_source = {entry[1]: needs.get(entry[0], []) for entry in entries.values()}
    kept, removed = bundle_filter.filter_linux_binaries(entries.values(), needed=lambda path: by_source[path])
    kept_dest = {entry[0] for entry in kept}
    reasons = dict(removed)
    assert reasons["PySide6/Qt/plugins/platformthemes/libqgtk3.so"] == "unused Qt plugin"
    assert reasons["libX11.so.6"] == reasons["libstdc++.so.6"] == "provided by the host"
    assert reasons["libamdhip64.so"] == "unused ctypes reference"
    for orphan in (
        "libgtk-3.so.0",
        "libcairo.so.2",
        "PySide6/Qt/lib/libQt6Network.so.6",
        "libQt6Network.so.6",
    ):
        assert reasons[orphan] == "no remaining binary needs it", orphan
    for needed in (
        "PySide6/Qt/lib/libQt6Gui.so.6",
        "libQt6Gui.so.6",
        "libxkbcommon.so.0",
        "libpython3.12.so.1.0",
    ):
        assert needed in kept_dest, needed
    assert "torch/lib/libtorch_global_deps.so" in kept_dest  # loaded with ctypes: never swept


# ---------------------------------------------------------------- bundle check and licenses
def _fake_bundle(root: Path, top_level: list[str]) -> Path:
    bundle = root / "CardioPyTomo"
    for item in (*check_bundle.REQUIRED_COMMON, *check_bundle.REQUIRED_LINUX):
        path = bundle / item
        if item.endswith(("SPECT", "maps")):
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    manifest = {"name": "CardioPyTomo", "version": "0.0.0", "platform": "linux", "python": "3.12.0"}
    manifest |= {"excluded_modules": ["pandas", "PySide6.QtQml"], "top_level": top_level}
    (bundle / "bundle-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle


def test_check_bundle_passes_and_fails(tmp_path: Path) -> None:
    bundle = _fake_bundle(tmp_path, ["numpy", "PySide6"])
    assert check_bundle.audit(bundle, licenses=False).failures == []
    assert any("licenses" in failure for failure in check_bundle.audit(bundle, licenses=True).failures)
    (bundle / "_internal" / "pandas").mkdir()
    (bundle / "_internal" / "palette.dcm").write_bytes(b"")
    (bundle / "_internal" / "libQt6Qml.so.6").write_bytes(b"")
    failures = check_bundle.audit(bundle, licenses=False).failures
    assert "excluded module bundled: pandas" in failures
    assert any(f.startswith("DICOM file") for f in failures) and any(
        f.startswith("unused Qt") for f in failures
    )


def test_collect_licenses(tmp_path: Path) -> None:
    bundle = _fake_bundle(tmp_path, ["numpy", "PySide6", "json", "numpy.libs", "base_library.zip"])
    lines = collect_licenses.collect(bundle)
    licenses = bundle / "licenses"
    assert (licenses / "CardioPyTomo" / "LICENSE").is_file()
    assert (licenses / "PySide6_Essentials" / "LGPL-3.0.txt").is_file()
    assert (licenses / "PySide6_Essentials" / "GPL-3.0.txt").is_file()
    assert any((licenses / "numpy").iterdir())
    readme = (licenses / "README.txt").read_text(encoding="utf-8")
    assert config.DISCLAIMER in readme and "LGPL-3.0" in readme
    assert "base_library.zip" not in readme and "Other bundled" not in readme  # everything was attributed
    assert not any(line.startswith("json") for line in lines)  # standard library: covered by Python's license
    assert check_bundle.audit(bundle, licenses=True).failures == []
