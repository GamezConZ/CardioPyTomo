"""Audits a PyInstaller one-folder build of CardioPyTomo before it is packaged (AppImage, installer, zip).

    python packaging/check_bundle.py dist/CardioPyTomo [--no-licenses] [--json report.json]

Required: the executable, ``bundle-manifest.json``, the application icon, PyTomography's tables *and* module
folders (collected as ``pyz+py``, because the library opens ``io/../data``), the Qt platform plugins of the
operating system and, unless ``--no-licenses``, the ``licenses/`` folder written by ``collect_licenses.py``.

Forbidden: the modules excluded by the spec, Qt libraries the application never uses (WebEngine, Quick, QML,
Multimedia, 3D...), torch headers, import/static libraries, Tcl/Tk and any DICOM file.

Reported: total size, size per top-level folder, the largest files and, on Linux, the minimum glibc (and
libstdc++ ABI) that the bundled ELF files require, which is what README.md states for the AppImage.

Only the standard library is used. Exit code 1 when a check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

INTERNAL = "_internal"
REQUIRED_COMMON = (
    "bundle-manifest.json",
    f"{INTERNAL}/cardiopytomo/resources/cardiopytomo.svg",
    f"{INTERNAL}/pytomography/data/collimators.csv",
    f"{INTERNAL}/pytomography/data/cameras.json",
    f"{INTERNAL}/pytomography/data/NIST_attenuation_data/lead.csv",
    f"{INTERNAL}/pytomography/io/SPECT",  # folders on disk: pyz+py collection
    f"{INTERNAL}/pyqtgraph/colors/maps",
    f"{INTERNAL}/pydicom/data/urls.json",  # read when pydicom is imported (pydicom.examples)
)
REQUIRED_LINUX = (
    "CardioPyTomo",
    f"{INTERNAL}/PySide6/Qt/plugins/platforms/libqxcb.so",
    f"{INTERNAL}/PySide6/Qt/plugins/platforms/libqwayland.so",
    f"{INTERNAL}/PySide6/Qt/plugins/platforms/libqoffscreen.so",
    f"{INTERNAL}/PySide6/Qt/plugins/wayland-shell-integration/libxdg-shell.so",
)
REQUIRED_WINDOWS = (
    "CardioPyTomo.exe",
    f"{INTERNAL}/PySide6/plugins/platforms/qwindows.dll",
    f"{INTERNAL}/PySide6/plugins/platforms/qoffscreen.dll",
)
REQUIRED_GLOBS = (
    f"{INTERNAL}/awkward_cpp/lib/*awkward-cpu-kernels*",  # loaded with ctypes by awkward (via uproot)
)
REQUIRED_LICENSES = ("licenses/README.txt", "licenses/CardioPyTomo/LICENSE")
FORBIDDEN_FILE_PATTERNS = {
    "unused Qt library": re.compile(
        r"Qt6?(WebEngine|Quick|Qml|Multimedia|3D|Pdf|Charts|DataVisualization|Graphs|Designer|Sql|Bluetooth)",
    ),
    "torch headers / CMake": re.compile(r"/torch/(include|share)/"),
    "import or static library": re.compile(r"\.(lib|a)$"),
    "Tcl/Tk": re.compile(r"(^|/)(_tkinter|tcl\d|tk\d|libtcl|libtk)"),
    "DICOM file": re.compile(r"\.(dcm|ima)$", re.IGNORECASE),
}
GLIBC = re.compile(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?")
GLIBCXX = re.compile(rb"GLIBCXX_3\.4\.(\d+)")


def human(size: float) -> str:
    """Bytes as a readable size."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def files_of(root: Path) -> list[Path]:
    """Every regular file under ``root`` (symbolic links are not followed)."""
    return [Path(folder) / name for folder, _, names in os.walk(root) for name in names]


@dataclass(slots=True)
class ElfRequirements:
    """Highest symbol versions the bundled ELF files need from the system."""

    glibc: str
    glibc_file: str
    glibcxx: str | None
    glibcxx_file: str
    libstdcxx_bundled: bool


@dataclass(slots=True)
class BundleReport:
    """Result of :func:`audit`."""

    root: str
    version: str | None
    platform: str | None
    files: int
    total_bytes: int
    groups: dict[str, int]
    largest: list[tuple[str, int]]
    failures: list[str] = field(default_factory=list)
    elf: ElfRequirements | None = None


def elf_requirements(paths: list[Path]) -> ElfRequirements:
    """Highest glibc and GLIBCXX symbol versions referenced by the ELF files."""
    best_glibc, glibc_file = (0, 0, 0), ""
    best_cxx, cxx_file = -1, ""
    for path in paths:
        if path.is_symlink():
            continue
        with path.open("rb") as handle:
            if handle.read(4) != b"\x7fELF":
                continue
            data = handle.read()
        for match in GLIBC.finditer(data):
            version = tuple(int(part or 0) for part in match.groups())
            if version > best_glibc:
                best_glibc, glibc_file = version, path.name
        for match in GLIBCXX.finditer(data):
            if int(match.group(1)) > best_cxx:
                best_cxx, cxx_file = int(match.group(1)), path.name
    major, minor, patch = best_glibc
    return ElfRequirements(
        glibc=f"{major}.{minor}" + (f".{patch}" if patch else ""),
        glibc_file=glibc_file,
        glibcxx=f"3.4.{best_cxx}" if best_cxx >= 0 else None,
        glibcxx_file=cxx_file,
        libstdcxx_bundled=any(path.name.startswith("libstdc++.so") for path in paths),
    )


def audit(root: Path, *, licenses: bool) -> BundleReport:
    """Runs every check on the one-folder build in ``root``."""
    failures: list[str] = []
    windows = (root / "CardioPyTomo.exe").exists()
    required = REQUIRED_COMMON + (REQUIRED_WINDOWS if windows else REQUIRED_LINUX)
    if licenses:
        required += REQUIRED_LICENSES
    failures += [f"missing: {item}" for item in required if not (root / item).exists()]
    failures += [f"missing: {pattern}" for pattern in REQUIRED_GLOBS if not list(root.glob(pattern))]
    if licenses and not list(root.glob("licenses/PySide6*/LGPL-3.0.txt")):
        failures.append("missing: the LGPL-3.0 text of Qt for Python in licenses/")

    manifest_path = root / "bundle-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    top_level = set(manifest.get("top_level", ()))
    for module in manifest.get("excluded_modules", ()):
        parts = module.split(".")
        if parts[0] == "PySide6":
            continue  # checked by library name below
        on_disk = root / INTERNAL / Path(*parts)
        if (len(parts) == 1 and module in top_level) or on_disk.exists():
            failures.append(f"excluded module bundled: {module}")

    paths = files_of(root)
    relative = {path: path.relative_to(root).as_posix() for path in paths}
    failures += [
        f"dangling link: {relative[path]}" for path in paths if path.is_symlink() and not path.exists()
    ]
    for reason, pattern in FORBIDDEN_FILE_PATTERNS.items():
        hits = sorted(name for name in relative.values() if pattern.search("/" + name))
        failures += [f"{reason}: {name}" for name in hits[:10]]
        if len(hits) > 10:
            failures.append(f"{reason}: ... {len(hits) - 10} more")

    sizes = {path: path.stat().st_size for path in paths if not path.is_symlink()}
    groups: dict[str, int] = defaultdict(int)
    for path, size in sizes.items():
        parts = relative[path].split("/")
        groups["/".join(parts[:2]) if parts[0] == INTERNAL and len(parts) > 2 else parts[0]] += size
    return BundleReport(
        root=root.name,
        version=manifest.get("version"),
        platform=manifest.get("platform"),
        files=len(paths),
        total_bytes=sum(sizes.values()),
        groups=dict(sorted(groups.items(), key=lambda item: -item[1])[:15]),
        largest=[
            (relative[path], size) for path, size in sorted(sizes.items(), key=lambda item: -item[1])[:20]
        ],
        failures=failures,
        elf=None if windows else elf_requirements(paths),
    )


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="one-folder build (e.g. dist/CardioPyTomo)")
    parser.add_argument("--no-licenses", action="store_true", help="do not require licenses/ (yet)")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)
    if not args.bundle.is_dir():
        parser.error(f"not a folder: {args.bundle}")
    report = audit(args.bundle, licenses=not args.no_licenses)
    print(
        f"Bundle {report.root} {report.version} ({report.platform}): {report.files} files, "
        f"{human(report.total_bytes)}"
    )
    print("Largest groups:")
    for name, size in report.groups.items():
        print(f"  {human(size):>10}  {name}")
    print("Largest files:")
    for name, size in report.largest[:10]:
        print(f"  {human(size):>10}  {name}")
    if report.elf is not None:
        elf = report.elf
        print(
            f"Minimum glibc: {elf.glibc} (from {elf.glibc_file}); libstdc++ ABI GLIBCXX_{elf.glibcxx} "
            f"(from {elf.glibcxx_file}), libstdc++ {'bundled' if elf.libstdcxx_bundled else 'from the system'}"
        )
    if args.json:
        args.json.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    for failure in report.failures:
        print(f"FAIL {failure}")
    print("Bundle check: " + ("PASSED" if not report.failures else f"FAILED ({len(report.failures)})"))
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
