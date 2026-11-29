"""Explicit parallel-hole PSF model versus PyTomography's collimator table."""

from __future__ import annotations

import numpy as np
import pytest

from cardiopytomo import config
from cardiopytomo.core.collimator import (
    FWHM_TO_SIGMA,
    ParallelHoleModel,
    intrinsic_fwhm_at,
    manual_psf_meta,
    parallel_hole_sigma,
    septal_mu_per_mm,
    sigma_table,
    suggest_collimator,
)
from cardiopytomo.core.models import ManualCollimator

DISTANCES = np.linspace(0, 400, 41)


@pytest.mark.parametrize("code", ["ME-LEHR", "SY-LEHR", "GE-LEHR", "SY-ME"])
@pytest.mark.parametrize("intrinsic_140", [0.0, 3.9])
@pytest.mark.parametrize("energy", [140.5, 171.3])
def test_manual_model_matches_pytomography_preset(code: str, intrinsic_140: float, energy: float) -> None:
    from pytomography.io.SPECT import collimator, collimator_psf

    dims = collimator(code)
    manual = ManualCollimator(
        dims["hole_diameter"], dims["hole_length"], dims["septal_thickness"], "lead", None, intrinsic_140
    )
    ours, _ = manual_psf_meta(manual, energy)
    if intrinsic_140:
        reference = collimator_psf(code, energy, intrinsic_fwhm_140keV=intrinsic_140)
    else:
        reference = collimator_psf(code, energy)
    expected = reference.sigma_fit(DISTANCES, *reference.sigma_fit_params)
    assert np.allclose(ours.sigma_fit(DISTANCES, *ours.sigma_fit_params), expected, rtol=1e-9, atol=1e-12)


def test_sigma_fit_is_a_named_module_function() -> None:
    psf_meta, _ = manual_psf_meta(ManualCollimator.from_preset(), 140.5)
    assert psf_meta.sigma_fit is parallel_hole_sigma
    assert psf_meta.shape == "gaussian"


def test_septal_attenuation_from_nist_tables() -> None:
    lead = septal_mu_per_mm("lead", 140.5)
    assert lead == pytest.approx(2.834, abs=0.01)
    assert septal_mu_per_mm("tungsten", 140.5) > lead
    assert septal_mu_per_mm("lead", 364.5) < lead
    with pytest.raises(ValueError, match="NIST"):
        septal_mu_per_mm("unobtainium", 140.5)


def test_model_quantities_are_explicit() -> None:
    model = ParallelHoleModel(1.5, 35.0, 2.834, 3.9, 140.5)
    assert model.effective_length_mm == pytest.approx(35.0 - 2 / 2.834)
    assert model.geometric_fwhm_mm(0.0) == pytest.approx(1.5)
    assert model.geometric_fwhm_mm(model.effective_length_mm) == pytest.approx(3.0)
    _, b, c = model.sigma_params
    assert b == pytest.approx(1.5 * FWHM_TO_SIGMA) and c == pytest.approx(3.9 * FWHM_TO_SIGMA)
    assert model.sigma_mm(100.0) == pytest.approx(
        np.hypot(model.geometric_fwhm_mm(100.0), 3.9) * FWHM_TO_SIGMA
    )


def test_intrinsic_resolution_scaling() -> None:
    assert intrinsic_fwhm_at(3.9, 140.0) == pytest.approx(3.9)
    assert intrinsic_fwhm_at(3.9, 560.0) == pytest.approx(1.95)


def test_mediso_preset() -> None:
    collimator = ManualCollimator.from_preset(config.DEFAULT_MANUAL_COLLIMATOR)
    assert (collimator.hole_diameter_mm, collimator.hole_length_mm, collimator.septal_thickness_mm) == (
        1.5,
        35.0,
        0.16,
    )
    assert collimator.intrinsic_fwhm_140kev_mm == 3.9 and collimator.material == "lead"
    psf_meta, model = manual_psf_meta(collimator, 140.5)
    rows = sigma_table(psf_meta)
    sigmas = [row["sigma_mm"] for row in rows]
    assert sigmas == sorted(sigmas) and all(np.isfinite(sigmas))
    assert rows[0]["fwhm_mm"] == pytest.approx(np.hypot(1.5, intrinsic_fwhm_at(3.9, 140.5)), rel=1e-6)
    assert model.septal_mu_per_mm == pytest.approx(septal_mu_per_mm("lead", 140.5))


def test_user_supplied_attenuation_is_used() -> None:
    collimator = ManualCollimator(1.5, 35.0, septal_mu_per_mm=4.0)
    _, model = manual_psf_meta(collimator, 140.5)
    assert model.septal_mu_per_mm == 4.0 and model.effective_length_mm == pytest.approx(34.5)


@pytest.mark.parametrize(
    "collimator",
    [
        ManualCollimator(-1.5, 35.0),
        ManualCollimator(1.5, 0.0),
        ManualCollimator(1.5, 0.5, septal_mu_per_mm=2.0),
    ],
)
def test_invalid_collimators_are_rejected(collimator: ManualCollimator) -> None:
    with pytest.raises(ValueError):
        manual_psf_meta(collimator, 140.5)


def test_collimator_suggestion() -> None:
    assert suggest_collimator("Mediso", "LEHR") == "ME-LEHR"
    assert suggest_collimator("MEDISO Medical Imaging Systems", "lehr") == "ME-LEHR"
    assert suggest_collimator("SIEMENS", "LEHR") == "SY-LEHR"
    assert suggest_collimator("Mediso", "MEGP") is None
    assert suggest_collimator("Mediso", None) is None
