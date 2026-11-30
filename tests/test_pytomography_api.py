"""Contract with the PyTomography 4.0 API that CardioPyTomo's ``core/`` wrappers rely on.

These tests pin down signatures and behaviours verified against PyTomography 4.0.0 (see CLAUDE.md §5).
If one fails after upgrading PyTomography, re-verify the API before touching the wrappers.
"""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from importlib.metadata import version

import numpy as np
import pytest
import torch

from cardiopytomo.config import COLLIMATOR_PRESETS, DEFAULT_COLLIMATOR, DEFAULT_PHOTON_ENERGY_KEV

SIGNATURES: list[tuple[str, str, set[str]]] = [
    ("pytomography.io.SPECT", "read_dicom", {"file", "energy_window", "time_slot"}),
    ("pytomography.io.SPECT.dicom", "read_metadata", {"file"}),  # not re-exported by io.SPECT
    (
        "pytomography.io.SPECT",
        "collimator_psf",
        {"collimator", "photon_energy", "intrinsic_fwhm", "intrinsic_fwhm_140keV", "material", "min_sigmas"},
    ),
    ("pytomography.io.SPECT", "collimators", set()),
    (
        "pytomography.io.SPECT",
        "energy_window_scatter",
        {"projections", "proj_meta", "peak", "lower", "upper"},
    ),
    ("pytomography.io", "attenuation_map", {"source", "object_meta", "energy"}),
    ("pytomography.io", "load_image", {"source"}),
    (
        "pytomography.io",
        "save_dicom",
        {"image", "folder", "object_meta", "reference", "series_description", "series_number", "overwrite"},
    ),
    ("pytomography.io", "save_nifti", {"image", "path", "object_meta", "units", "description"}),
    ("pytomography.metadata.SPECT", "SPECTObjectMeta", {"dr", "shape"}),
    ("pytomography.metadata.SPECT", "SPECTProjMeta", {"projection_shape", "dr", "angles", "radii"}),
    ("pytomography.metadata.SPECT", "SPECTPSFMeta", {"sigma_fit_params", "sigma_fit", "min_sigmas", "shape"}),
    ("pytomography.transforms.SPECT", "SPECTPSFTransform", {"psf_meta"}),
    ("pytomography.transforms.SPECT", "SPECTAttenuationTransform", {"attenuation_map"}),
    ("pytomography.transforms.shared", "GaussianFilter", {"fwhm", "n_sigmas"}),
    (
        "pytomography.projectors.SPECT",
        "SPECTSystemMatrix",
        {"obj2obj_transforms", "proj2proj_transforms", "object_meta", "proj_meta"},
    ),
    ("pytomography.likelihoods", "PoissonLogLikelihood", {"system_matrix", "projections", "additive_term"}),
    ("pytomography.algorithms", "OSEM", {"likelihood", "object_initial"}),
    ("pytomography.utils.cardiac_spect", "get_mask", {"object", "lowerThreshold", "upperThreshold"}),
    ("pytomography.utils.cardiac_spect", "get_shift_values", {"slice"}),
    ("pytomography.utils.cardiac_spect", "get_angle", {"slice", "angle_range"}),
    ("pytomography.utils.cardiac_spect", "shift_object", {"object", "tx", "ty", "tz"}),
    (
        "pytomography.utils.cardiac_spect",
        "rotate_object",
        {"object", "transaxial_angle", "transsagittal_angle"},
    ),
    ("pytomography.utils.cardiac_spect", "create_circular_mask", {"height", "width", "radius"}),
    ("pytomography.utils.cardiac_spect", "masking", {"object", "radius"}),
    ("pytomography.io.SPECT", "collimator", {"code", "material"}),
    ("pytomography.io.SPECT.dicom", "photon_energy", {"ranges", "nuclide"}),
    ("pytomography.io.SPECT.dicom", "patient_position", {"ds"}),
    ("pytomography.utils", "get_mu_from_spectrum_interp", {"file", "energy"}),
    ("pytomography.metadata", "ObjectMeta", {"dr", "shape", "centre", "frame", "units", "modality"}),
    ("pytomography.metadata.SPECT", "EnergyWindow", {"name", "ranges", "photon_energy"}),
    ("pytomography.datasets", "fetch", {"name", "data_dir"}),
]
# No private PyTomography module (``_name``) may appear here: the app does not depend on them (CLAUDE.md §2).
assert not any(part.startswith("_") for module, _, _ in SIGNATURES for part in module.split("."))


def test_pytomography_version_is_supported() -> None:
    major, minor = (int(part) for part in version("pytomography").split(".")[:2])
    assert (major, minor) == (4, 0)


@pytest.mark.parametrize(("module", "name", "params"), SIGNATURES, ids=[f"{m}.{n}" for m, n, _ in SIGNATURES])
def test_signature(module: str, name: str, params: set[str]) -> None:
    obj = getattr(importlib.import_module(module), name)
    assert params <= set(inspect.signature(obj).parameters)


def test_osem_call_accepts_callback() -> None:
    from pytomography.algorithms import OSEM

    assert {"n_iters", "n_subsets", "callback"} <= set(inspect.signature(OSEM.__call__).parameters)


def test_collimator_presets_exist_in_table() -> None:
    from pytomography.io.SPECT import collimators

    table = {row["code"]: row for row in collimators()}
    missing = [code for code in COLLIMATOR_PRESETS if code not in table]
    assert not missing
    assert all(table[code]["kind"] == "parallel" for code in COLLIMATOR_PRESETS)


def test_collimator_psf_returns_psf_meta() -> None:
    from pytomography.io.SPECT import collimator_psf
    from pytomography.metadata.SPECT import SPECTPSFMeta

    assert isinstance(collimator_psf(DEFAULT_COLLIMATOR, DEFAULT_PHOTON_ENERGY_KEV), SPECTPSFMeta)


def test_shift_object_v4_semantics() -> None:
    """Since 4.0 the result at (i, j, k) samples the input at (i + tx, j + ty, k + tz)."""
    from pytomography.utils.cardiac_spect import shift_object

    obj = torch.zeros(20, 16, 12)
    obj[5, 9, 3] = 1.0
    shifted = shift_object(obj, 2.0, -3.0, 1.0).cpu()
    assert tuple(torch.nonzero(shifted > 0.5)[0].tolist()) == (3, 12, 2)


def test_get_angle_finds_line_orientation() -> None:
    """Columns are x and rows are y; the angle is the slope angle of the best line through the centre."""
    from pytomography.utils.cardiac_spect import get_angle

    image = torch.zeros(41, 41)
    for t in range(-15, 16):
        image[20 + t, 20 + t] = 1.0  # slope +1 in (column, row) coordinates -> 45 degrees
    assert get_angle(image, torch.linspace(0, 179, 180)) == pytest.approx(45.0, abs=1.0)


def _tiny_system(pyt: object) -> tuple[object, torch.Tensor]:
    from pytomography.io.SPECT import collimator_psf
    from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from pytomography.transforms.SPECT import SPECTPSFTransform

    n, nz, views = 32, 8, 12
    object_meta = SPECTObjectMeta(dr=(6.8, 6.8, 6.8), shape=(n, n, nz))
    proj_meta = SPECTProjMeta(
        projection_shape=(n, nz),
        dr=(6.8, 6.8),
        angles=np.linspace(0, 360, views, endpoint=False),
        radii=np.full(views, 250.0),
    )
    system_matrix = SPECTSystemMatrix(
        [SPECTPSFTransform(collimator_psf(DEFAULT_COLLIMATOR, DEFAULT_PHOTON_ENERGY_KEV))],
        [],
        object_meta,
        proj_meta,
    )
    phantom = torch.ones(n, n, nz, device=pyt.device)
    phantom[12:20, 12:20, 2:6] = 20.0
    return system_matrix, system_matrix.forward(phantom)


def test_osem_runs_and_calls_callback_per_subiteration(pytomography_cpu: object) -> None:
    from pytomography.algorithms import OSEM
    from pytomography.callbacks import Callback
    from pytomography.likelihoods import PoissonLogLikelihood

    class Recorder(Callback):
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def run(self, obj: torch.Tensor, n_iter: int, n_subset: int) -> torch.Tensor:
            self.calls.append((n_iter, n_subset))
            return obj

    system_matrix, projections = _tiny_system(pytomography_cpu)
    assert tuple(projections.shape) == (12, 32, 8)  # [θ, r, z]
    recorder = Recorder()
    recon = OSEM(PoissonLogLikelihood(system_matrix, projections))(n_iters=2, n_subsets=3, callback=recorder)
    assert tuple(recon.shape) == (32, 32, 8)  # [x, y, z]
    assert recorder.calls == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert torch.isfinite(recon).all() and (recon >= 0).all()


def test_exception_in_callback_aborts_osem(pytomography_cpu: object) -> None:
    """Cancellation strategy of core/reconstructor.py: raise from the callback."""
    from pytomography.algorithms import OSEM
    from pytomography.callbacks import Callback
    from pytomography.likelihoods import PoissonLogLikelihood

    class Cancelled(Exception):
        pass

    class CancelAfterFirst(Callback):
        def __init__(self) -> None:
            pass

        def run(self, obj: torch.Tensor, n_iter: int, n_subset: int) -> torch.Tensor:
            raise Cancelled

    system_matrix, projections = _tiny_system(pytomography_cpu)
    with pytest.raises(Cancelled):
        OSEM(PoissonLogLikelihood(system_matrix, projections))(
            n_iters=3, n_subsets=3, callback=CancelAfterFirst()
        )


def test_import_silences_warnings_globally() -> None:
    """Side effect documented in CLAUDE.md §5: the app must restore warning filters after importing it."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    code = "import warnings, pytomography; f = warnings.filters[0]; print(f[0], f[2].__name__)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    # last line: on a machine without a GPU, importing PyTomography prints a notice to stdout first
    assert result.stdout.strip().splitlines()[-1] == "ignore Warning"


def test_nist_tables_ship_with_pytomography() -> None:
    from importlib.resources import files

    folder = files("pytomography") / "data" / "NIST_attenuation_data"
    assert (folder / "lead.csv").is_file() and (folder / "tungsten.csv").is_file()


def test_photon_energy_of_the_mediso_nuclide_name() -> None:
    from pytomography.io.SPECT.dicom import photon_energy

    assert photon_energy([(126.0, 154.0)], "^99m^Technetium") == pytest.approx(140.5)


def test_read_dicom_fails_with_type_error_on_empty_geometry(tmp_path) -> None:
    """CLAUDE.md §8: why the loader checks the header first. If this changes, update §8 and dicom_loader."""
    from pytomography.io.SPECT import read_dicom

    from dicom_mocks import MEDISO_INTERVIEWXP, ramp_projections, write_nm_file

    path = write_nm_file(tmp_path / "m.dcm", ramp_projections(), MEDISO_INTERVIEWXP)
    with pytest.raises(TypeError):
        read_dicom(str(path))


@pytest.mark.filterwarnings("ignore:Mediso NM projections")
def test_read_dicom_accepts_zero_radial_position(tmp_path) -> None:
    """CLAUDE.md §8: RadialPosition = 0 reaches proj_meta.radii silently, hence the ROR completion."""
    import dataclasses

    from pytomography.io.SPECT import read_dicom

    from dicom_mocks import WELL_FORMED, ramp_projections, write_nm_file

    path = write_nm_file(
        tmp_path / "r0.dcm", ramp_projections(), dataclasses.replace(WELL_FORMED, radial_mm=0.0)
    )
    _, _, proj_meta = read_dicom(str(path), energy_window=0)
    assert np.all(proj_meta.radii == 0)
