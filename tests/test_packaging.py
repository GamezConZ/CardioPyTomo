"""Packaging (Phase 4), without building: spec, Linux files, bundle filter, bundle check and licenses."""

from __future__ import annotations

import configparser
import json
import os
import re
import shutil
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
WINDOWS = PACKAGING / "windows"
WORKFLOWS = ROOT / ".github" / "workflows"
ACTION_PIN = re.compile(r"^(actions/(checkout|setup-python|upload-artifact|download-artifact))@[0-9a-f]{40}$")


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
    import PySide6

    qtcore = next(Path(PySide6.__file__).parent.glob("QtCore*.so"))
    assert "libQt6Core.so.6" in bundle_filter.needed_libraries(qtcore)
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
    kernels = bundle / "_internal" / "awkward_cpp" / "lib" / "libawkward-cpu-kernels.so"
    kernels.parent.mkdir(parents=True, exist_ok=True)
    kernels.write_bytes(b"")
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


# ---------------------------------------------------------------- Windows
@pytest.mark.gui
def test_make_icons_writes_every_ico_size(qapp: Any, tmp_path: Path) -> None:
    import make_icons
    from PIL import Image

    ico = make_icons.write_ico(tmp_path / "icons" / "cardiopytomo.ico")
    with Image.open(ico) as image:
        assert set(image.info["sizes"]) == {(size, size) for size in make_icons.ICO_SIZES}
        image.size = (16, 16)
        image.load()
        assert image.getpixel((8, 8))[3] == 255  # drawn at 16 px, opaque inside the rounded square


def _iss() -> tuple[str, dict[str, str]]:
    raw = (WINDOWS / "installer.iss").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 with BOM: Inno Setup reads the em dash of the disclaimer
    text = raw.decode("utf-8-sig")
    setup = text.split("[Setup]", 1)[1].split("\n[", 1)[0]
    directives = dict(
        line.strip().split("=", 1)
        for line in setup.splitlines()
        if "=" in line and not line.lstrip().startswith(";")
    )
    return text, directives


def test_installer_script() -> None:
    text, setup = _iss()
    assert setup["PrivilegesRequired"] == "lowest"
    assert set(setup["PrivilegesRequiredOverridesAllowed"].split()) == {"commandline", "dialog"}
    assert re.fullmatch(r"\{\{[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}\}", setup["AppId"])
    assert setup["Compression"].startswith("lzma2") and setup["SolidCompression"] == "yes"
    assert setup["ArchitecturesInstallIn64BitMode"] == "x64compatible"
    assert setup["DefaultDirName"].startswith("{autopf}")
    assert (WINDOWS / setup["LicenseFile"].replace("\\", "/")).resolve() == (ROOT / "LICENSE").resolve()
    assert setup["AppVersion"] == "{#AppVersion}" and "#error" in text  # injected with /DAppVersion=
    assert setup["OutputBaseFilename"] == "{#AppName}-{#AppVersion}-win64-setup"
    assert f'#define Disclaimer "{config.DISCLAIMER}"' in text
    assert "{autoprograms}\\{#AppName}" in text  # Start menu shortcut
    assert "[UninstallDelete]" not in text  # preferences and logs are kept on purpose
    disclaimer = (WINDOWS / setup["InfoBeforeFile"]).read_bytes()
    assert disclaimer.startswith(b"\xef\xbb\xbf") and config.DISCLAIMER in disclaimer.decode("utf-8-sig")


def test_powershell_scripts_are_ascii_and_strict() -> None:
    for script in WINDOWS.glob("*.ps1"):
        raw = script.read_bytes()
        assert raw.isascii(), script.name  # Windows PowerShell 5.1 reads BOM-less scripts as ANSI
        text = raw.decode()
        assert '$ErrorActionPreference = "Stop"' in text and "Set-StrictMode -Version Latest" in text, (
            script.name
        )


def test_windows_build_script_smoke_tests_the_frozen_executable() -> None:
    text = (WINDOWS / "build_windows.ps1").read_text(encoding="ascii")
    assert "Start-Process" in text and "-PassThru" in text and "ExitCode" in text and "WaitForExit" in text
    assert '@("--self-test")' in text and '@("--self-test", "--gui")' in text and '"--report"' in text
    assert 'QT_QPA_PLATFORM = "offscreen"' in text
    assert "make_icons.py" in text and "collect_licenses.py" in text and "check_bundle.py" in text
    assert '"/DAppVersion=$Version"' in text and "win64-portable.zip" in text and "SHA256SUMS" in text


def test_installer_test_matches_the_installer() -> None:
    _, setup = _iss()
    text = (WINDOWS / "test_installer.ps1").read_text(encoding="ascii")
    assert f'$AppId = "{setup["AppId"][1:]}"' in text  # the {{ of the .iss escapes one brace
    assert '"/CURRENTUSER"' in text and '"/VERYSILENT"' in text and "--self-test" in text
    assert "kept-after-uninstall" in text  # user data must survive the uninstallation


def test_inno_setup_is_pinned() -> None:
    text = (WINDOWS / "get_innosetup.ps1").read_text(encoding="ascii")
    assert re.search(r'^\$Sha256 = "[0-9a-f]{64}"$', text, re.M)
    assert '$Version = "6.7.4"' in text and "Get-FileHash" in text


def test_powershell_scripts_parse() -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell (pwsh) is not installed")
    for script in WINDOWS.glob("*.ps1"):
        command = (
            "$errors = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
            f"'{script}', [ref]$null, [ref]$errors); if ($errors) {{ $errors | Out-String; exit 1 }}"
        )
        result = subprocess.run([pwsh, "-NoProfile", "-Command", command], capture_output=True, text=True)
        assert result.returncode == 0, (script.name, result.stdout, result.stderr)


# ---------------------------------------------------------------- GitHub Actions
def _workflow(name: str) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads the key "on" as true
    return data


def _steps_text(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job["steps"])


def _uses(workflow: dict[str, Any]) -> list[str]:
    return [step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step]


def test_ci_workflow() -> None:
    ci = _workflow("ci.yml")
    assert ci["on"]["push"]["branches"] == ["main"] and "pull_request" in ci["on"]
    assert ci["on"]["push"]["paths-ignore"] == ci["on"]["pull_request"]["paths-ignore"] == ["**.md"]
    assert ci["permissions"] == {"contents": "read"}
    job = ci["jobs"]["test"]
    assert job["runs-on"] == "ubuntu-22.04" and job["env"]["QT_QPA_PLATFORM"] == "offscreen"
    setup_python = next(step for step in job["steps"] if "setup-python" in step.get("uses", ""))
    assert setup_python["with"]["python-version"] == "3.12" and setup_python["with"]["cache"] == "pip"
    text = _steps_text(job)
    for package in ("fonts-dejavu-core", "libegl1", "libxkbcommon0", "libxcb-cursor0", "libfontconfig1"):
        assert package in text, package
    assert "requirements-dev.txt" in text and "ruff check ." in text and "ruff format --check ." in text
    assert "python -m pytest" in text and 'exit "$status"' in text
    assert all(ACTION_PIN.match(uses) for uses in _uses(ci)), _uses(ci)


def _step_index(job: dict[str, Any], needle: str) -> int:
    return next(i for i, step in enumerate(job["steps"]) if needle in str(step.get("run", "")))


def test_release_workflow() -> None:
    release = _workflow("release.yml")
    assert release["on"]["push"]["tags"] == ["v*.*.*"] and "workflow_dispatch" in release["on"]
    assert release["permissions"] == {"contents": "read"}
    assert release["env"]["TEST_DRAFT"] == "ci-test"
    assert "'ci-test'" in release["concurrency"]["group"]  # manual runs share the test draft
    jobs = release["jobs"]
    assert set(jobs) == {"check", "linux", "windows", "publish"}
    assert jobs["linux"]["runs-on"] == "ubuntu-22.04" and jobs["windows"]["runs-on"] == "windows-latest"
    assert jobs["linux"]["needs"] == jobs["windows"]["needs"] == "check"
    assert set(jobs["publish"]["needs"]) == {"check", "linux", "windows"}

    # Every job writes to the draft release, but only the "gh release" steps get the token.
    assert all(job["permissions"] == {"contents": "write"} for job in jobs.values())
    assert "secrets." not in (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    for name, job in jobs.items():
        assert "github.token" not in str(job.get("env", {})), name
        for step in job["steps"]:
            if "github.token" in str(step):
                assert step["env"]["GH_TOKEN"] == "${{ github.token }}", (name, step.get("name"))
                assert "gh release" in step["run"] and "uses" not in step, (name, step.get("name"))

    check = _steps_text(jobs["check"])
    assert '"$GITHUB_EVENT_NAME" == "push"' in check and 'GITHUB_REF_NAME" != "v$version"' in check
    assert 'tag="$TEST_DRAFT"' in check and "release=false" in check
    assert "--draft --verify-tag" in check  # tag runs: the draft of the existing tag
    assert '--draft --prerelease --target "$GITHUB_SHA"' in check  # manual runs: a fresh ci-test draft
    assert 'gh release delete "$TAG"' in check

    # The packages go straight to the draft release, after their smoke tests; never through artifacts.
    linux, windows = jobs["linux"], jobs["windows"]
    linux_text, windows_text = _steps_text(linux), _steps_text(windows)
    assert "libxcb-cursor0" in linux_text and "build_appimage.sh" in linux_text
    assert '"$appimage" --appimage-extract-and-run --self-test' in linux_text
    assert 'QT_QPA_PLATFORM=offscreen "$appimage" --appimage-extract-and-run --self-test --gui' in linux_text
    for script in ("get_innosetup.ps1", "build_windows.ps1", "test_installer.ps1"):
        assert script in windows_text, script
    for job, packages, tested_by in (
        (linux, ["x86_64.AppImage"], "--self-test --gui"),
        (windows, ["win64-setup.exe", "win64-portable.zip"], "test_installer.ps1"),
    ):
        upload = _step_index(job, "gh release upload")
        assert upload > _step_index(job, tested_by)
        step = job["steps"][upload]
        assert step["env"]["TAG"] == "${{ needs.check.outputs.tag }}" and "--clobber" in step["run"]
        assert all(package in step["run"] for package in packages)
    assert windows["steps"][_step_index(windows, "gh release upload")]["shell"] == "bash"
    uploads = [
        step for job in jobs.values() for step in job["steps"] if "upload-artifact" in step.get("uses", "")
    ]
    assert sorted(step["with"]["name"] for step in uploads) == ["sha256sums-linux", "sha256sums-windows"]
    assert all(str(step["with"]["path"]).endswith("/SHA256SUMS") for step in uploads)  # one small file each
    assert all(str(step["with"]["retention-days"]).endswith("3 }}") for step in uploads)

    publish = jobs["publish"]
    download = next(step for step in publish["steps"] if "download-artifact" in step.get("uses", ""))
    assert download["with"]["pattern"] == "sha256sums-*"
    publish_text = _steps_text(publish)
    assert 'gh release download "$TAG"' in publish_text and "sha256sum --check ../SHA256SUMS" in publish_text
    assert 'gh release upload "$TAG" SHA256SUMS' in publish_text
    # Only one step publishes, and only on tag runs: the ci-test draft is never published.
    publishers = [
        step for job in jobs.values() for step in job["steps"] if "--draft=false" in str(step.get("run", ""))
    ]
    assert len(publishers) == 1 and publishers[0]["if"] == "needs.check.outputs.release == 'true'"
    assert publishers[0] in publish["steps"]
    assert all(ACTION_PIN.match(uses) for uses in _uses(release)), _uses(release)
