#!/usr/bin/env bash
# Builds the release AppImage inside Ubuntu 22.04 (glibc 2.35), the base of CI, with podman (or docker).
#
#   packaging/linux/build_in_container.sh
#
# Output: dist/ubuntu-22.04/CardioPyTomo-<version>-x86_64.AppImage and SHA256SUMS. An AppImage built directly on
# a recent distribution needs that distribution's glibc; this one runs on Ubuntu 22.04 and newer distributions.
#
# Only the files needed to build are copied into the container (src/, packaging/, pyproject.toml, README.md,
# LICENSE, requirements-*.txt): never local_data/, .venv*/, dist/ or build/. The pip cache and the pinned
# AppImage tools persist in build/container-cache/ between runs. Python 3.12 comes from the deadsnakes PPA (the
# CI job uses actions/setup-python instead). Environment: CONTAINER_ENGINE (podman | docker), BASE_IMAGE.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENGINE="${CONTAINER_ENGINE:-$(command -v podman || command -v docker || true)}"
IMAGE="${BASE_IMAGE:-docker.io/library/ubuntu:22.04}"
OUT="$ROOT/dist/ubuntu-22.04"
CACHE="$ROOT/build/container-cache"
[[ -n "$ENGINE" ]] || { echo "podman or docker is required" >&2; exit 1; }
mkdir -p "$OUT" "$CACHE/pip" "$CACHE/work"
# Owner of the outputs inside the container: the calling user for rootful docker. With rootless podman the
# container's root already IS the calling user (other ids map to sub-ids the user cannot manage), so 0:0.
OWNER="$(id -u):$(id -g)"
if [[ "$(basename "$ENGINE")" == podman && "$("$ENGINE" info --format '{{.Host.Security.Rootless}}')" == true ]]; then
    OWNER="0:0"
fi

# label=disable: read the repository without relabelling it for SELinux (Fedora)
"$ENGINE" run --rm --security-opt label=disable \
    -v "$ROOT:/repo:ro" -v "$OUT:/out" -v "$CACHE:/cache" \
    -e OWNER="$OWNER" \
    "$IMAGE" bash -euo pipefail -c '
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# file: required by appimagetool. Qt runtime libraries: bundled by PyInstaller (xcb utilities, xkbcommon) or
# needed by the smoke tests
apt-get install -y -qq --no-install-recommends \
    software-properties-common gpg-agent curl ca-certificates binutils file \
    libegl1 libgl1 libopengl0 libglib2.0-0 libdbus-1-3 libfontconfig1 libfreetype6 fonts-dejavu-core \
    libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxcb-xfixes0 \
    libxcb-sync1 libxcb-shm0 libxcb-glx0 libwayland-client0 libwayland-cursor0 libwayland-egl1 > /dev/null
add-apt-repository -y ppa:deadsnakes/ppa > /dev/null
apt-get install -y -qq --no-install-recommends python3.12 python3.12-venv python3.12-dev > /dev/null
mkdir -p /work
cp -a /repo/src /repo/packaging /repo/pyproject.toml /repo/README.md /repo/LICENSE /work/
cp -a /repo/requirements-*.txt /work/
python3.12 -m venv /opt/venv
/opt/venv/bin/python -m pip install --quiet --disable-pip-version-check --cache-dir /cache/pip \
    -r /work/requirements-cpu.txt -r /work/requirements-build.txt
/work/packaging/linux/build_appimage.sh --python /opt/venv/bin/python --dist-dir /out --work-dir /cache/work
chown -R "$OWNER" /out /cache
'
ls -lh "$OUT"
