"""Filters the shared libraries of the Linux one-folder build (used by the PyInstaller spec; Phase 4).

PyInstaller collects every plugin of the Qt modules in use, and every library that those plugins need, from the
build system. Measured on Fedora 45, that pulled in half a desktop: Qt's GTK3 platform theme brought GTK, GDK,
Pango, Cairo, glycin and TinySPARQL; the VNC and TUIO plugins brought QtNetwork, Kerberos and a second OpenSSL;
and a ``ctypes`` reference inside torch brought AMD's HIP runtime. The filter:

1. drops the Qt plugins that CardioPyTomo does not need (:data:`UNWANTED_QT_PLUGINS`);
2. drops the libraries that must come from the host (:data:`HOST_LIBRARIES`, the relevant part of the AppImage
   project's exclude list: X11/xcb core, GL/EGL/DRM, Wayland, fontconfig/freetype, D-Bus, libstdc++/libgcc_s),
   so that they always match the host's graphics drivers and configuration;
3. drops libraries collected through ``ctypes`` references that are never used (:data:`UNWANTED_LIBRARIES`);
4. removes, until nothing changes, every dependency library that no remaining binary needs (``DT_NEEDED``).

The ELF reader uses only the standard library and never runs the files.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Callable, Iterable
from pathlib import Path

TocEntry = tuple[str, str, str]
"""PyInstaller TOC entry: (destination, source, typecode)."""

UNWANTED_QT_PLUGINS = re.compile(
    r"^PySide6/Qt/plugins/("
    r"platformthemes/libqgtk3\.so"
    r"|platforms/libq(eglfs|linuxfb|minimalegl|vnc|vkkhrdisplay)\.so"
    r"|egldeviceintegrations/"
    r"|generic/"
    r")"
)
HOST_LIBRARIES = re.compile(
    r"^(libX11|libX11-xcb|libxcb|libGL|libEGL|libGLX|libGLdispatch|libOpenGL|libGLESv2|libdrm|libgbm"
    r"|libwayland-(client|cursor|egl|server)|libfontconfig|libfreetype|libharfbuzz|libexpat|libz|libdbus-1"
    r"|libstdc\+\+|libgcc_s|libuuid|libcom_err|libthai|libasound|libICE|libSM|libusb-1\.0)\.so(\.\d+)*$"
)
UNWANTED_LIBRARIES = re.compile(r"^lib(amdhip64|hiprtc|hsa-runtime64|drm_amdgpu|numa|elf)\.so(\.\d+)*$")
KEEP_ALWAYS = re.compile(r"^libpython\d")
"""Loaded by the bootloader with ``dlopen``: no binary lists it in ``DT_NEEDED``."""

SHT_DYNAMIC = 6
DT_NEEDED = 1


def needed_libraries(path: str | Path) -> list[str]:
    """The ``DT_NEEDED`` entries of a 64-bit little-endian ELF file (empty for anything else).

    Args:
        path: The file.

    Returns:
        list[str]: Sonames the file links against, in order.
    """
    with open(path, "rb") as handle:
        ident = handle.read(16)
        if len(ident) < 16 or ident[:4] != b"\x7fELF" or ident[4] != 2 or ident[5] != 1:
            return []
        header = handle.read(48)
        section_offset = struct.unpack_from("<Q", header, 24)[0]
        entry_size, count = struct.unpack_from("<HH", header, 42)
        if not section_offset or not count:
            return []
        handle.seek(section_offset)
        table = handle.read(entry_size * count)
        sections = [struct.unpack_from("<IIQQQQIIQQ", table, index * entry_size) for index in range(count)]
        names: list[str] = []
        for section in sections:
            if section[1] != SHT_DYNAMIC:
                continue
            strings = sections[section[6]]  # sh_link: the string table of the dynamic section
            handle.seek(strings[4])
            strtab = handle.read(strings[5])
            handle.seek(section[4])
            dynamic = handle.read(section[5])
            for offset in range(0, len(dynamic) - 15, 16):
                tag, value = struct.unpack_from("<qQ", dynamic, offset)
                if tag == 0:
                    break
                if tag == DT_NEEDED:
                    names.append(strtab[value : strtab.index(b"\0", value)].decode())
        return names


def is_dependency_library(dest: str) -> bool:
    """True for libraries collected as dependencies (top level, or Qt's own ``lib`` folder).

    Python extension modules, Qt plugins and package-internal libraries (e.g. ``torch/lib``, some loaded with
    ``ctypes``) are never removed by the dependency sweep.
    """
    parts = dest.replace("\\", "/").split("/")
    in_qt_lib = parts[:3] == ["PySide6", "Qt", "lib"] and len(parts) == 4
    return (len(parts) == 1 or in_qt_lib) and ".so" in parts[-1] and not KEEP_ALWAYS.match(parts[-1])


def filter_linux_binaries(
    binaries: Iterable[TocEntry], needed: Callable[[str], list[str]] = needed_libraries
) -> tuple[list[TocEntry], list[tuple[str, str]]]:
    """Applies the four steps of the module docstring.

    Args:
        binaries: PyInstaller's ``Analysis.binaries``.
        needed: ``DT_NEEDED`` reader (replaceable in tests).

    Returns:
        tuple: (kept entries, [(destination, reason)] of the removed ones).
    """
    kept: list[TocEntry] = []
    removed: list[tuple[str, str]] = []
    for entry in binaries:
        dest = entry[0].replace("\\", "/")
        name = dest.rsplit("/", 1)[-1]
        if UNWANTED_QT_PLUGINS.match(dest):
            removed.append((dest, "unused Qt plugin"))
        elif is_dependency_library(dest) and HOST_LIBRARIES.match(name):
            removed.append((dest, "provided by the host"))
        elif is_dependency_library(dest) and UNWANTED_LIBRARIES.match(name):
            removed.append((dest, "unused ctypes reference"))
        else:
            kept.append(entry)

    cache: dict[str, list[str]] = {}

    def needs(entry: TocEntry) -> list[str]:
        if entry[2] == "SYMLINK" or not Path(entry[1]).is_file():
            return []
        if entry[1] not in cache:
            cache[entry[1]] = needed(entry[1])
        return cache[entry[1]]

    while True:
        required = {soname for entry in kept for soname in needs(entry)}
        # a needed symbolic link (e.g. libQt6Core.so.6 -> PySide6/Qt/lib/libQt6Core.so.6) keeps its target
        required |= {
            _basename(entry[1]) for entry in kept if entry[2] == "SYMLINK" and _basename(entry[0]) in required
        }
        orphans = [
            entry for entry in kept if is_dependency_library(entry[0]) and _basename(entry[0]) not in required
        ]
        if not orphans:
            break
        kept = [entry for entry in kept if entry not in orphans]
        removed += [(entry[0], "no remaining binary needs it") for entry in orphans]
    destinations = {entry[0].replace("\\", "/") for entry in kept if entry[2] != "SYMLINK"}
    dangling = [
        entry for entry in kept if entry[2] == "SYMLINK" and entry[1].replace("\\", "/") not in destinations
    ]
    kept = [entry for entry in kept if entry not in dangling]
    removed += [(entry[0], "link to a removed library") for entry in dangling]
    return kept, removed


def _basename(dest: str) -> str:
    return dest.replace("\\", "/").rsplit("/", 1)[-1]
