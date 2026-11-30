"""Copies the licenses of everything bundled into ``<bundle>/licenses/`` (Phase 4).

    python packaging/collect_licenses.py dist/CardioPyTomo

Run it with the interpreter of the build environment: distributions are looked up there with
``importlib.metadata``, and the bundled top-level modules come from ``bundle-manifest.json`` (written by the spec).

For each bundled distribution, its license files (``*.dist-info/licenses/`` or files named LICENSE, COPYING,
NOTICE, AUTHORS, COPYRIGHT) are copied; without any, a ``NOTICE.txt`` records the license its metadata declares.
Qt for Python (PySide6-Essentials, shiboken6) ships no license file: the LGPL-3.0 and GPL-3.0 texts kept in
``packaging/licenses/`` are copied with a note on where Qt's source code is published. CardioPyTomo's LICENSE and
Python's license are added, and ``licenses/README.txt`` indexes everything, including the shared libraries that
PyInstaller took from the build system.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiopytomo import config  # noqa: E402  (the disclaimer, without importing the application)

LICENSE_NAME = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT)([._-].*)?$", re.IGNORECASE)
QT_DISTRIBUTIONS = {"pyside6-essentials", "shiboken6"}
VENDORED = re.compile(r"-[0-9a-f]{8}[.-]")
"""Hash-suffixed libraries vendored by a wheel (auditwheel): covered by that wheel's licenses."""
OWN_LIBRARIES = re.compile(r"^(lib)?(python\d|pyside6|shiboken6)", re.IGNORECASE)
PYINSTALLER_INTERNALS = re.compile(r"^(_pyi|_sysconfigdata|pyimod|pyi_)")
QT_NOTE = """Qt for Python ({name}) and the Qt libraries it contains are used under the GNU Lesser General Public
License version 3 (LGPL-3.0; it incorporates the GPL-3.0, both texts are in this folder).

CardioPyTomo loads the Qt libraries dynamically from this folder: they can be replaced by other builds of the
same Qt version. The corresponding source code is published by The Qt Company:
  https://download.qt.io/official_releases/QtForPython/
  https://code.qt.io/
"""


def normalise(name: str) -> str:
    """Distribution name in PEP 503 normal form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def bundled_distributions(top_level: set[str]) -> tuple[dict[str, metadata.Distribution], list[str]]:
    """Maps the bundle's top-level names to installed distributions.

    Returns:
        tuple: (distributions by normalised name, top-level names of no distribution and not in the stdlib).
    """
    owners = metadata.packages_distributions()
    found: dict[str, metadata.Distribution] = {}
    unmapped: list[str] = []
    for name in sorted(top_level):
        module = name.removesuffix(".libs")  # libraries vendored by a wheel (numpy.libs, scipy.libs...)
        stdlib = module in sys.stdlib_module_names or module.removeprefix("_") in sys.stdlib_module_names
        if stdlib or not module.isidentifier() or PYINSTALLER_INTERNALS.match(module):
            continue  # the standard library, shared libraries and dist-info folders are listed elsewhere
        distributions = owners.get(module, [])
        if (
            not distributions
        ):  # e.g. pillow.libs: the folder is named after the distribution, not the module (PIL)
            try:
                distributions = [metadata.distribution(module).metadata["Name"]]
            except metadata.PackageNotFoundError:
                unmapped.append(name)
        for distribution in distributions:
            found.setdefault(normalise(distribution), metadata.distribution(distribution))
    return found, unmapped


def license_files(distribution: metadata.Distribution) -> list[Path]:
    """License files recorded for a distribution (dist-info, or the top of its packages)."""
    paths: list[Path] = []
    for entry in distribution.files or ():
        parts = entry.parts
        in_dist_info = parts[0].endswith(".dist-info")
        if (in_dist_info and "licenses" in parts[1:-1]) or (
            LICENSE_NAME.match(parts[-1]) and (in_dist_info or len(parts) <= 2)
        ):
            path = Path(str(distribution.locate_file(entry)))
            if path.is_file():
                paths.append(path)
    return paths


def declared_license(distribution: metadata.Distribution) -> str:
    """The license its metadata declares: the SPDX expression, else the classifiers, else the License field."""
    meta = distribution.metadata
    classifiers = [
        c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License")
    ]
    field_lines = [
        line.strip() for line in (meta.get("License") or "").splitlines() if re.search(r"\w", line)
    ]
    declared = meta.get("License-Expression") or ", ".join(classifiers) or next(iter(field_lines), "")
    return (declared or "not declared")[:160]


def copy_into(sources: list[Path], folder: Path) -> list[str]:
    """Copies files into ``folder`` (prefixing duplicate names with their parent folder)."""
    folder.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for source in sources:
        name = source.name if source.name not in names else f"{source.parent.name}-{source.name}"
        shutil.copyfile(source, folder / name)
        names.append(name)
    return names


def python_license() -> Path | None:
    """The license file of the Python that the bundle embeds, when the installation has one."""
    candidates = [Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt"]
    candidates += sorted(Path("/usr/share/licenses").glob(f"python{sys.version_info[0]}*/LICENSE"))
    return next((path for path in candidates if path.is_file()), None)


def collect(bundle: Path) -> list[str]:
    """Writes ``bundle/licenses``.

    Returns:
        list[str]: The lines of ``licenses/README.txt``.
    """
    manifest = json.loads((bundle / "bundle-manifest.json").read_text(encoding="utf-8"))
    target = bundle / "licenses"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    lines = [
        f"{config.APP_NAME} {manifest['version']}: licenses of the bundled software",
        config.DISCLAIMER,
        "",
        f"{config.APP_NAME}: MIT (CardioPyTomo/LICENSE)",
    ]
    copy_into([ROOT / "LICENSE"], target / "CardioPyTomo")
    found, unmapped = bundled_distributions(set(manifest["top_level"]))
    python = python_license()
    if python is not None:
        copy_into([python], target / "Python")
    lines.append(f"Python {manifest['python']}: PSF-2.0 (Python/{python.name if python else 'not found'})")
    for key, distribution in sorted(found.items()):
        name, version = distribution.metadata["Name"], distribution.version
        if key == normalise(config.APP_NAME):
            continue
        folder = target / name
        if key in QT_DISTRIBUTIONS:
            copied = copy_into(
                [ROOT / "packaging" / "licenses" / f for f in ("LGPL-3.0.txt", "GPL-3.0.txt")], folder
            )
            (folder / "NOTICE.txt").write_text(QT_NOTE.format(name=name), encoding="utf-8")
            lines.append(f"{name} {version}: LGPL-3.0 ({', '.join([*copied, 'NOTICE.txt'])})")
            continue
        files = license_files(distribution)
        copied = copy_into(files, folder) if files else []
        if not copied:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "NOTICE.txt").write_text(
                f"{name} {version}\nLicense declared in its metadata: {declared_license(distribution)}\n",
                encoding="utf-8",
            )
            copied = ["NOTICE.txt"]
        lines.append(f"{name} {version}: {declared_license(distribution)} ({', '.join(copied)})")
    internal = bundle / "_internal"
    system_libraries = sorted(
        path.name
        for path in (
            sorted(internal.glob("*.so*")) + sorted(internal.glob("*.dll")) if internal.is_dir() else ()
        )
        if not path.is_symlink() and not VENDORED.search(path.name) and not OWN_LIBRARIES.match(path.name)
    )
    if system_libraries:
        lines += ["", "Shared libraries taken from the build system (each under its own license):"]
        lines += [f"  {name}" for name in system_libraries]
    if unmapped:
        lines += ["", "Other bundled top-level entries (no Python distribution):"]
        lines += [f"  {name}" for name in unmapped]
    (target / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="one-folder build (e.g. dist/CardioPyTomo)")
    args = parser.parse_args(argv)
    if not (args.bundle / "bundle-manifest.json").is_file():
        parser.error(f"no bundle-manifest.json in {args.bundle} (build it with the spec first)")
    lines = collect(args.bundle)
    print(
        f"Licenses collected: {sum(1 for line in lines if ': ' in line) - 1} entries in {args.bundle / 'licenses'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
