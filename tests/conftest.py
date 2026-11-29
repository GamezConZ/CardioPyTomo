"""Shared pytest configuration for CardioPyTomo."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Qt must never need a display in tests or CI.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
LOCAL_DATA_DIR = REPO_ROOT / "local_data"
TUTORIAL_FILE = LOCAL_DATA_DIR / "pytomography_data" / "SPECT" / "Tc99m-Cardiac" / "anonymized_file.dcm"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skips ``realdata`` tests when the tutorial dataset is not in local_data/."""
    if TUTORIAL_FILE.is_file():
        return
    skip = pytest.mark.skip(
        reason="tutorial dataset missing (see README: datasets.fetch('SPECT/Tc99m-Cardiac', data_dir=...))"
    )
    for item in items:
        if "realdata" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """The repository's root folder."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def tutorial_file() -> Path:
    """PyTomography's public cardiac tutorial NM file (Siemens, anonymised)."""
    return TUTORIAL_FILE


@pytest.fixture
def pytomography_cpu() -> Iterator[Any]:
    """PyTomography on the CPU for the test, restoring its previous (global) device afterwards."""
    from cardiopytomo.core.runtime import import_pytomography

    pytomography = import_pytomography()
    previous = pytomography.device
    pytomography.set_device("cpu")
    try:
        yield pytomography
    finally:
        pytomography.set_device(previous)


@pytest.fixture(scope="session")
def phantom_study() -> Any:
    """(study, phantom, truth) of the default 64^3 synthetic phantom, Mediso-like orbit, ME-LEHR PSF."""
    from cardiopytomo.core.synthetic_phantom import make_phantom_study

    return make_phantom_study()


@pytest.fixture(scope="session")
def small_study() -> Any:
    """(study, phantom, truth) of a fast 32^3 phantom (10.62 mm voxels) for reconstruction tests."""
    from cardiopytomo.core.synthetic_phantom import PhantomSpec, cardiac_orbit, make_phantom_study

    spec = PhantomSpec(shape=(32, 32, 32), voxel_mm=10.62)
    return make_phantom_study(spec, geometry=cardiac_orbit(pixel_mm=10.62, matrix=32), total_counts=5e5)


@pytest.fixture(scope="session")
def qapp() -> Any:
    """The QApplication (offscreen), created once for the GUI tests."""
    from PySide6.QtWidgets import QApplication

    import cardiopytomo.core
    import cardiopytomo.ui  # noqa: F401  (pyqtgraph configuration)

    app = QApplication.instance() or QApplication(["cardiopytomo-tests"])
    yield app
    from cardiopytomo.ui.lifecycle import dispose_top_level_widgets

    dispose_top_level_widgets()


@pytest.fixture(autouse=True)
def _dispose_qt_widgets() -> Iterator[None]:
    """After every test, deletes the top-level widgets it left behind.

    Qt objects must not outlive the QApplication: PySide6 would delete them at interpreter exit, which can crash
    the process after every test has passed (see ``cardiopytomo.ui.lifecycle``).
    """
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from cardiopytomo.ui.lifecycle import dispose_top_level_widgets

    dispose_top_level_widgets()


@pytest.fixture
def qsettings(tmp_path: Path) -> Any:
    """Isolated QSettings in a temporary INI file (never the user's real settings)."""
    from PySide6.QtCore import QSettings

    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture(scope="session")
def phantom_session(phantom_study: Any) -> Any:
    """A PipelineSession with every stage done on the 64^3 phantom (manual axial adjustment of +3°)."""
    from cardiopytomo.core.models import MaskParams, ReconstructionParams, ReorientationParams
    from cardiopytomo.core.pipeline import PipelineSession
    from cardiopytomo.core.reconstructor import reconstruct_osem

    study, _, _ = phantom_study
    session = PipelineSession()
    session.set_study(study)
    session.set_reconstruction(
        reconstruct_osem(study, ReconstructionParams(collimator_code="ME-LEHR", n_iters=2, n_subsets=8))
    )
    session.set_crop(session.suggest_crop().box)
    session.set_mask(MaskParams(0.5, 1.01, largest_component=True))
    session.reorient(ReorientationParams(method="principal_axis", axial_delta_deg=3.0))
    return session


@pytest.fixture
def ui_env(qapp: Any) -> Any:
    """(SessionState, TaskRunner) for testing tabs without the main window."""
    from cardiopytomo.ui.state import SessionState
    from cardiopytomo.workers.qt_workers import TaskRunner

    runner = TaskRunner()
    state = SessionState()
    yield state, runner
    runner.shutdown()
    for qobject in (state, runner):  # parentless QObjects must not outlive the QApplication
        qobject.deleteLater()
