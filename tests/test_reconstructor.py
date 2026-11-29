"""OSEM wrapper: PSF modes, ROR, progress, cancellation, post-filter, memory hygiene."""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.models import ManualCollimator, ReconstructionParams
from cardiopytomo.core.progress import OperationCancelled
from cardiopytomo.core.reconstructor import (
    build_psf,
    effective_radii,
    fwhm_to_sigma_voxels,
    gaussian_postfilter,
    reconstruct_osem,
)
from dicom_mocks import MEDISO_INTERVIEWXP, ramp_projections, write_nm_file

FAST = ReconstructionParams(collimator_code="ME-LEHR", n_iters=2, n_subsets=4)


def test_reconstruction_output_and_progress(small_study: Any) -> None:
    study, _, _ = small_study
    updates: list[tuple[float, str]] = []
    result = reconstruct_osem(study, FAST, progress=lambda f, m: updates.append((f, m)))
    array = result.volume.array
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    assert array.shape == study.grid.shape and np.all(np.isfinite(array)) and array.min() >= 0
    assert result.device == "cpu" and result.photon_energy_kev == pytest.approx(140.5)
    assert result.psf["mode"] == "preset" and result.psf["code"] == "ME-LEHR"
    fractions = [f for f, _ in updates]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert sum("OSEM iteration" in m for _, m in updates) == FAST.n_iters * FAST.n_subsets
    assert result.volume.grid == study.grid and result.volume.source == "reconstruction"


def test_cancellation_stops_after_a_subiteration(small_study: Any) -> None:
    study, _, _ = small_study
    event = threading.Event()
    seen: list[str] = []

    def progress(fraction: float, message: str) -> None:
        seen.append(message)
        if "subset 1/" in message:
            event.set()

    with pytest.raises(OperationCancelled):
        reconstruct_osem(study, FAST, progress=progress, cancel_event=event)
    assert sum("OSEM iteration" in m for m in seen) == 1


def test_psf_modes_change_the_result(small_study: Any) -> None:
    study, _, _ = small_study
    preset = reconstruct_osem(study, FAST).volume.array
    no_psf = reconstruct_osem(study, dataclasses.replace(FAST, collimator_mode="none"))
    manual = reconstruct_osem(
        study,
        dataclasses.replace(FAST, collimator_mode="manual", manual_collimator=ManualCollimator.from_preset()),
    )
    assert no_psf.psf == {"mode": "none"}
    assert manual.psf["mode"] == "manual" and manual.psf["effective_length_mm"] == pytest.approx(
        35 - 2 / 2.834, 1e-3
    )
    assert not np.allclose(preset, no_psf.volume.array)
    assert not np.allclose(preset, manual.volume.array)


def test_manual_without_intrinsic_equals_preset(small_study: Any) -> None:
    """Same physics: the explicit model with the table's dimensions reproduces the preset reconstruction."""
    from pytomography.io.SPECT import collimator

    study, _, _ = small_study
    dims = collimator("ME-LEHR")
    manual = ManualCollimator(dims["hole_diameter"], dims["hole_length"], dims["septal_thickness"])
    a = reconstruct_osem(study, FAST).volume.array
    b = reconstruct_osem(study, dataclasses.replace(FAST, collimator_mode="manual", manual_collimator=manual))
    assert np.allclose(a, b.volume.array, rtol=1e-5, atol=1e-6)


def test_ror_override(small_study: Any) -> None:
    study, _, _ = small_study
    params = dataclasses.replace(FAST, ror_override_mm=260.0)
    assert np.all(effective_radii(study, params) == 260.0)
    assert reconstruct_osem(study, params).radii_used_mm == (260.0, 260.0)
    with pytest.raises(ValueError, match="positive"):
        effective_radii(study, dataclasses.replace(FAST, ror_override_mm=-1.0))


def test_mediso_study_uses_completed_ror(tmp_path: Path) -> None:
    study = load_projections(write_nm_file(tmp_path / "m.dcm", ramp_projections(), MEDISO_INTERVIEWXP))
    result = reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1))
    assert result.radii_used_mm == (230.0, 230.0)
    assert result.volume.grid.frame == "scanner"


def test_small_radius_is_warned(small_study: Any) -> None:
    study, _, _ = small_study
    result = reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1, ror_override_mm=100.0))
    assert any("half the field of view" in w for w in result.warnings)


def test_uneven_subsets_are_warned(small_study: Any) -> None:
    study, _, _ = small_study
    result = reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1, n_subsets=5))
    assert any("not divisible" in w for w in result.warnings)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"n_iters": 0}, "n_iters"),
        ({"n_subsets": 33}, "n_subsets"),
        ({"postfilter_fwhm_mm": -1.0}, "FWHM"),
        ({"collimator_mode": "bogus"}, "collimator mode"),
        ({"device": "tpu"}, "device"),
    ],
)
def test_invalid_parameters(small_study: Any, change: dict[str, Any], message: str) -> None:
    study, _, _ = small_study
    with pytest.raises(ValueError, match=message):
        reconstruct_osem(study, dataclasses.replace(FAST, **change))


def test_build_psf_description_is_json_ready() -> None:
    import json

    _, info = build_psf(ReconstructionParams(collimator_mode="manual"), 140.5)
    assert json.loads(json.dumps(info))["collimator"]["label"] == "Mediso LEHR (orientativo)"
    assert len(info["sigma_table"]) == 7


def test_gaussian_postfilter_has_requested_fwhm() -> None:
    volume = np.zeros((41, 41, 41), dtype=np.float32)
    volume[20, 20, 20] = 1.0
    filtered = gaussian_postfilter(volume, 12.0, (4.0, 4.0, 4.0))
    profile = filtered[:, 20, 20] / filtered[:, 20, 20].sum()
    positions = (np.arange(41) - 20) * 4.0
    measured_fwhm = np.sqrt((profile * positions**2).sum()) * 2.3548
    assert measured_fwhm == pytest.approx(12.0, rel=0.03)
    assert filtered.sum() == pytest.approx(1.0, rel=1e-3)
    assert gaussian_postfilter(volume, 0.0, (4.0, 4.0, 4.0)) is volume
    assert fwhm_to_sigma_voxels(12.0, 4.0) == pytest.approx(12.0 / 2.3548 / 4.0, rel=1e-4)


def test_postfilter_is_applied_and_described(small_study: Any) -> None:
    study, _, _ = small_study
    plain = reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1)).volume
    smooth = reconstruct_osem(study, dataclasses.replace(FAST, n_iters=1, postfilter_fwhm_mm=15.0)).volume
    assert smooth.array.max() < plain.array.max()
    assert smooth.array.sum() == pytest.approx(plain.array.sum(), rel=0.05)
    assert "Gauss 15 mm" in smooth.description


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_reconstruction_returns_cpu_numpy(small_study: Any) -> None:  # pragma: no cover - needs a GPU
    study, _, _ = small_study
    result = reconstruct_osem(study, dataclasses.replace(FAST, device="cuda"))
    assert result.device.startswith("cuda") and isinstance(result.volume.array, np.ndarray)
    cpu = reconstruct_osem(study, FAST).volume.array
    assert np.allclose(result.volume.array, cpu, rtol=1e-3, atol=1e-3 * cpu.max())


def test_valid_subset_counts() -> None:
    from cardiopytomo.core.reconstructor import valid_subset_counts

    assert valid_subset_counts(32) == [1, 2, 4, 8, 16, 32]
    assert valid_subset_counts(30) == [1, 2, 3, 5, 6, 10, 15, 30]
