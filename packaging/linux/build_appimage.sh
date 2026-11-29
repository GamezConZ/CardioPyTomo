#!/usr/bin/env bash
# Builds dist/CardioPyTomo-<version>-x86_64.AppImage and dist/SHA256SUMS (Phase 4).
#
#   packaging/linux/build_appimage.sh [--python PATH] [--dist-dir DIR] [--work-dir DIR] [--skip-pyinstaller]
#
#   --python            interpreter of the clean build environment (default: .venv-build/bin/python; see
#                       requirements-build.txt). Never the development .venv.
#   --dist-dir          output folder (default: dist/)
#   --work-dir          temporary build folder (default: build/)
#   --skip-pyinstaller  reuse <dist-dir>/CardioPyTomo instead of rebuilding it
#
# Steps: reinstall the current source into the build environment, PyInstaller one-folder build, licenses,
# bundle check, smoke test of the one-folder build, AppDir, appimagetool, smoke test of the AppImage itself
# (--appimage-extract-and-run: no FUSE needed) and checksums. appimagetool and the AppImage runtime are pinned by
# version and SHA-256, downloaded once into <work-dir>/appimage-tools and verified before every use.
#
# An AppImage built on a recent distribution (e.g. Fedora) needs that distribution's glibc: it is for local
# validation. The release AppImage is built on Ubuntu 22.04 (CI, or packaging/linux/build_in_container.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$ROOT/.venv-build/bin/python"
DIST="$ROOT/dist"
WORK="$ROOT/build"
SKIP_PYINSTALLER=0

APPIMAGETOOL_VERSION="1.9.1"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/${APPIMAGETOOL_VERSION}/appimagetool-x86_64.AppImage"
RUNTIME_VERSION="20251108"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/${RUNTIME_VERSION}/runtime-x86_64"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PYTHON="$2"; shift 2 ;;
        --dist-dir) DIST="$2"; shift 2 ;;
        --work-dir) WORK="$2"; shift 2 ;;
        --skip-pyinstaller) SKIP_PYINSTALLER=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ "$(uname -m)" == "x86_64" ]] || { echo "Only x86_64 is supported" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Build interpreter not found: $PYTHON (see requirements-build.txt)" >&2; exit 1; }
mkdir -p "$DIST" "$WORK"
DIST="$(cd "$DIST" && pwd)"
WORK="$(cd "$WORK" && pwd)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/src/cardiopytomo/__init__.py")"
BUNDLE="$DIST/CardioPyTomo"
APPIMAGE="$DIST/CardioPyTomo-${VERSION}-x86_64.AppImage"
step() { printf '\n==> %s\n' "$*"; }

fetch() {  # fetch URL SHA256 FILE: download once, verify every time
    local url="$1" sha="$2" file="$3"
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 3 -o "$file.part" "$url"
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum --check --quiet || { echo "Checksum mismatch: $file" >&2; rm -f "$file"; exit 1; }
}

smoke() {  # smoke COMMAND...: engine self-test, then the GUI check off-screen; both must exit 0
    "$@" --self-test
    QT_QPA_PLATFORM=offscreen "$@" --self-test --gui
}

if [[ $SKIP_PYINSTALLER -eq 0 ]]; then
    step "Installing the current source into the build environment"
    "$PYTHON" -m pip install --quiet --disable-pip-version-check --no-deps --force-reinstall "$ROOT"
    step "PyInstaller one-folder build"
    "$PYTHON" -m PyInstaller "$ROOT/packaging/pyinstaller/cardiopytomo.spec" --noconfirm --clean \
        --distpath "$DIST" --workpath "$WORK/pyinstaller"
fi
[[ -d "$BUNDLE" ]] || { echo "No one-folder build in $BUNDLE" >&2; exit 1; }

step "Licenses"
"$PYTHON" "$ROOT/packaging/collect_licenses.py" "$BUNDLE"
step "Bundle check"
"$PYTHON" "$ROOT/packaging/check_bundle.py" "$BUNDLE" --json "$WORK/bundle-check.json"
step "Smoke test of the one-folder build"
smoke "$BUNDLE/CardioPyTomo"

step "AppDir"
APPDIR="$WORK/appimage/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
    "$APPDIR/usr/share/icons/hicolor/scalable/apps" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$BUNDLE" "$APPDIR/usr/lib/cardiopytomo"
install -m 755 "$ROOT/packaging/linux/AppRun" "$APPDIR/AppRun"
cp "$ROOT/packaging/linux/cardiopytomo.desktop" "$APPDIR/cardiopytomo.desktop"
cp "$ROOT/packaging/linux/cardiopytomo.desktop" "$APPDIR/usr/share/applications/cardiopytomo.desktop"
ICON="$ROOT/src/cardiopytomo/resources/cardiopytomo.svg"
cp "$ICON" "$APPDIR/cardiopytomo.svg"
cp "$ICON" "$APPDIR/usr/share/icons/hicolor/scalable/apps/cardiopytomo.svg"
QT_QPA_PLATFORM=offscreen "$PYTHON" - "$APPDIR/usr/share/icons/hicolor/256x256/apps/cardiopytomo.png" <<'EOF'
import sys
from PySide6.QtGui import QGuiApplication
app = QGuiApplication(["icon"])
from cardiopytomo.ui.icons import render_icon
assert render_icon(256).save(sys.argv[1]), "could not write the PNG icon"
EOF
cp "$APPDIR/usr/share/icons/hicolor/256x256/apps/cardiopytomo.png" "$APPDIR/.DirIcon"

step "appimagetool ${APPIMAGETOOL_VERSION} (runtime ${RUNTIME_VERSION})"
TOOLS="$WORK/appimage-tools"
mkdir -p "$TOOLS"
fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" "$TOOLS/appimagetool-${APPIMAGETOOL_VERSION}-x86_64.AppImage"
fetch "$RUNTIME_URL" "$RUNTIME_SHA256" "$TOOLS/runtime-${RUNTIME_VERSION}-x86_64"
chmod +x "$TOOLS/appimagetool-${APPIMAGETOOL_VERSION}-x86_64.AppImage"
rm -f "$APPIMAGE"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOLS/appimagetool-${APPIMAGETOOL_VERSION}-x86_64.AppImage" \
    --no-appstream --runtime-file "$TOOLS/runtime-${RUNTIME_VERSION}-x86_64" "$APPDIR" "$APPIMAGE"

step "Smoke test of the AppImage (--appimage-extract-and-run)"
(cd "$WORK" && smoke "$APPIMAGE" --appimage-extract-and-run)

step "Checksums"
(cd "$DIST" && sha256sum "$(basename "$APPIMAGE")" > SHA256SUMS && cat SHA256SUMS)
du -h "$APPIMAGE"
