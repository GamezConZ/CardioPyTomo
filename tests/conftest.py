"""Shared pytest configuration for CardioPyTomo."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Qt must never need a display in tests or CI.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
LOCAL_DATA_DIR = REPO_ROOT / "local_data"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """The repository's root folder."""
    return REPO_ROOT


@pytest.fixture
def pytomography_cpu() -> Iterator[object]:
    """PyTomography on the CPU for the test, restoring its previous (global) device afterwards."""
    import pytomography

    previous = pytomography.device
    pytomography.set_device("cpu")
    try:
        yield pytomography
    finally:
        pytomography.set_device(previous)
