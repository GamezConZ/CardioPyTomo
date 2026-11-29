r"""Collimator-detector response (PSF) models for OSEM: PyTomography presets and our explicit parallel-hole model.

Explicit model (glass-box; same physics as ``pytomography.io.SPECT.collimator_psf``, without its private helpers):

.. math::

    L_\text{eff} = L - \frac{2}{\mu}, \qquad
    \text{FWHM}_\text{geo}(d) = D\,\frac{L_\text{eff} + d}{L_\text{eff}}, \qquad
    \text{FWHM}_\text{int}(E) = \text{FWHM}_\text{int}(140\,\text{keV})\,\left(\frac{E}{140}\right)^{-1/2}

.. math::

    \sigma(d) = \sqrt{(a\,d + b)^2 + c^2}, \quad a = \frac{D}{L_\text{eff}}\,k, \quad b = D\,k,
    \quad c = \text{FWHM}_\text{int}\,k, \quad k = \frac{1}{2\sqrt{2\ln 2}}

with D the hole diameter, L the hole length, μ the septal linear attenuation at the photon energy E (NIST table
shipped with PyTomography, read through the public ``pytomography.utils.get_mu_from_spectrum_interp``) and d the
distance from the collimator face in mm. The result is PyTomography's public ``SPECTPSFMeta``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np
import numpy.typing as npt

from cardiopytomo import config
from cardiopytomo.core.models import ManualCollimator

logger = logging.getLogger(__name__)

FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
"""σ = FWHM · k for a Gaussian (k ≈ 0.4247)."""
INTRINSIC_REFERENCE_KEV = 140.0
"""Energy at which data sheets give the intrinsic resolution (same reference as PyTomography)."""


def parallel_hole_sigma(distance_mm: npt.ArrayLike, a: float, b: float, c: float) -> npt.NDArray[np.float64]:
    """Gaussian PSF width σ(d) = sqrt((a d + b)^2 + c^2), in mm (``SPECTPSFMeta.sigma_fit``).

    Args:
        distance_mm: Distances from the collimator face, in mm.
        a: Slope of the geometric σ (D / L_eff · k, dimensionless).
        b: Geometric σ at the collimator face (D · k, mm).
        c: Intrinsic σ (FWHM_int · k, mm).

    Returns:
        npt.NDArray[np.float64]: σ at every distance, in mm.
    """
    d = np.asarray(distance_mm, dtype=np.float64)
    return np.sqrt((a * d + b) ** 2 + c**2)


def septal_mu_per_mm(material: str, photon_energy_kev: float) -> float:
    """Linear attenuation coefficient of the septal material, from the NIST table shipped with PyTomography.

    Args:
        material: ``"lead"`` or ``"tungsten"`` (any table in ``pytomography/data/NIST_attenuation_data``).
        photon_energy_kev: Photon energy in keV (the tables cover 50–550 keV).

    Returns:
        float: μ in 1/mm.

    Raises:
        ValueError: If there is no table for ``material``.
    """
    from pytomography.utils import get_mu_from_spectrum_interp

    table = files("pytomography") / "data" / "NIST_attenuation_data" / f"{material.lower()}.csv"
    if not table.is_file():
        raise ValueError(f"No NIST attenuation table for material {material!r}")
    return float(get_mu_from_spectrum_interp(str(table), photon_energy_kev)) / 10.0  # table gives 1/cm


def intrinsic_fwhm_at(fwhm_140kev_mm: float, photon_energy_kev: float) -> float:
    """Intrinsic resolution at ``photon_energy_kev`` from its value at 140 keV, scaled as E^-1/2."""
    return fwhm_140kev_mm * (photon_energy_kev / INTRINSIC_REFERENCE_KEV) ** -0.5


@dataclass(frozen=True, slots=True)
class ParallelHoleModel:
    """The explicit parallel-hole PSF at one photon energy, with every intermediate quantity exposed."""

    hole_diameter_mm: float
    hole_length_mm: float
    septal_mu_per_mm: float
    intrinsic_fwhm_mm: float
    photon_energy_kev: float

    @property
    def effective_length_mm(self) -> float:
        """L_eff = L − 2/μ."""
        return self.hole_length_mm - 2.0 / self.septal_mu_per_mm

    @property
    def sigma_params(self) -> tuple[float, float, float]:
        """(a, b, c) of :func:`parallel_hole_sigma`."""
        a = self.hole_diameter_mm / self.effective_length_mm * FWHM_TO_SIGMA
        b = self.hole_diameter_mm * FWHM_TO_SIGMA
        c = self.intrinsic_fwhm_mm * FWHM_TO_SIGMA
        return (a, b, c)

    def geometric_fwhm_mm(self, distance_mm: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """FWHM_geo(d) = D (L_eff + d) / L_eff."""
        d = np.asarray(distance_mm, dtype=np.float64)
        return self.hole_diameter_mm * (self.effective_length_mm + d) / self.effective_length_mm

    def sigma_mm(self, distance_mm: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Total σ(d) in mm."""
        return parallel_hole_sigma(distance_mm, *self.sigma_params)

    @classmethod
    def from_collimator(cls, collimator: ManualCollimator, photon_energy_kev: float) -> ParallelHoleModel:
        """The model of a :class:`ManualCollimator` at a photon energy.

        Raises:
            ValueError: If the dimensions are not positive or L_eff is not positive.
        """
        if collimator.hole_diameter_mm <= 0 or collimator.hole_length_mm <= 0:
            raise ValueError("Hole diameter and length must be positive")
        mu = collimator.septal_mu_per_mm
        if mu is None:
            mu = septal_mu_per_mm(collimator.material, photon_energy_kev)
        if mu <= 0:
            raise ValueError("The septal attenuation coefficient must be positive")
        model = cls(
            hole_diameter_mm=collimator.hole_diameter_mm,
            hole_length_mm=collimator.hole_length_mm,
            septal_mu_per_mm=mu,
            intrinsic_fwhm_mm=intrinsic_fwhm_at(collimator.intrinsic_fwhm_140kev_mm, photon_energy_kev),
            photon_energy_kev=photon_energy_kev,
        )
        if model.effective_length_mm <= 0:
            raise ValueError(f"Effective hole length {model.effective_length_mm:.3f} mm is not positive")
        return model


def manual_psf_meta(
    collimator: ManualCollimator, photon_energy_kev: float, min_sigmas: float = 3
) -> tuple[Any, ParallelHoleModel]:
    """PyTomography PSF metadata from the explicit parallel-hole model.

    Args:
        collimator: The collimator's dimensions and intrinsic resolution.
        photon_energy_kev: Photon energy in keV.
        min_sigmas: Kernel half-width in σ.

    Returns:
        tuple[SPECTPSFMeta, ParallelHoleModel]: The metadata for ``SPECTPSFTransform`` and the model behind it.
    """
    from pytomography.metadata.SPECT import SPECTPSFMeta

    model = ParallelHoleModel.from_collimator(collimator, photon_energy_kev)
    a, b, c = model.sigma_params
    logger.info(
        "Manual collimator %s at %.1f keV: D=%.3f mm, L=%.3f mm, mu=%.4f /mm, L_eff=%.3f mm, "
        "FWHM_int=%.3f mm -> sigma(d)=sqrt((%.5f d + %.5f)^2 + %.5f^2)",
        collimator.label or "(custom)",
        photon_energy_kev,
        model.hole_diameter_mm,
        model.hole_length_mm,
        model.septal_mu_per_mm,
        model.effective_length_mm,
        model.intrinsic_fwhm_mm,
        a,
        b,
        c,
    )
    psf_meta = SPECTPSFMeta(sigma_fit_params=[a, b, c], sigma_fit=parallel_hole_sigma, min_sigmas=min_sigmas)
    return psf_meta, model


def preset_psf_meta(code: str, photon_energy_kev: float, intrinsic_fwhm_140kev_mm: float = 0.0) -> Any:
    """PSF metadata of a collimator in PyTomography's table (``io.SPECT.collimator_psf``).

    Args:
        code: Collimator code, e.g. ``"ME-LEHR"``.
        photon_energy_kev: Photon energy in keV.
        intrinsic_fwhm_140kev_mm: Intrinsic resolution at 140 keV (0: none, as in the tutorial).

    Returns:
        SPECTPSFMeta: The metadata.
    """
    from pytomography.io.SPECT import collimator_psf

    if intrinsic_fwhm_140kev_mm > 0:
        psf_meta = collimator_psf(code, photon_energy_kev, intrinsic_fwhm_140keV=intrinsic_fwhm_140kev_mm)
    else:
        psf_meta = collimator_psf(code, photon_energy_kev)
    logger.info(
        "Preset collimator %s at %.1f keV (intrinsic FWHM at 140 keV: %.2f mm): sigma params %s",
        code,
        photon_energy_kev,
        intrinsic_fwhm_140kev_mm,
        np.round(np.asarray(psf_meta.sigma_fit_params, dtype=float), 5).tolist(),
    )
    return psf_meta


def sigma_table(
    psf_meta: Any, distances_mm: npt.ArrayLike = (0, 50, 100, 150, 200, 250, 300)
) -> list[dict[str, float]]:
    """σ and FWHM of a PSF at a few distances, for the log and the manifest.

    Args:
        psf_meta: A ``SPECTPSFMeta``.
        distances_mm: Distances from the collimator face.

    Returns:
        list[dict[str, float]]: ``{"distance_mm", "sigma_mm", "fwhm_mm"}`` rows.
    """
    d = np.asarray(distances_mm, dtype=np.float64)
    sigma = np.asarray(psf_meta.sigma_fit(d, *psf_meta.sigma_fit_params), dtype=np.float64)
    return [
        {"distance_mm": float(di), "sigma_mm": float(si), "fwhm_mm": float(si / FWHM_TO_SIGMA)}
        for di, si in zip(d, sigma, strict=True)
    ]


def suggest_collimator(manufacturer: str, collimator_name: str | None) -> str | None:
    """A preset code for a file's Manufacturer and CollimatorGridName, from :data:`config.COLLIMATOR_HINTS`.

    Args:
        manufacturer: The file's Manufacturer.
        collimator_name: The file's CollimatorGridName (e.g. ``"LEHR"``).

    Returns:
        str | None: The suggested code, or None.
    """
    if not collimator_name:
        return None
    vendor = manufacturer.strip().upper()
    name = collimator_name.strip().upper()
    for (prefix, grid_name), code in config.COLLIMATOR_HINTS.items():
        if vendor.startswith(prefix) and name == grid_name:
            return code
    return None
