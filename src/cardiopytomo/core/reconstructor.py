"""OSEM reconstruction around PyTomography 4.0.

Pipeline: PSF (``io.SPECT.collimator_psf`` preset, explicit manual model from ``core/collimator.py``, or none) ->
optional attenuation (``io.attenuation_map`` -> ``SPECTAttenuationTransform``, before the PSF as in PyTomography's
example) -> ``SPECTSystemMatrix`` -> ``PoissonLogLikelihood`` (optional energy-window scatter as additive term)
-> ``OSEM`` with a callback that reports progress and honours cancellation after every subiteration -> optional
Gaussian post-filter (FWHM in mm).

Memory hygiene (CLAUDE.md §8, RTX 3050 6 GB): everything runs under ``torch.no_grad()``, the result is copied to
the CPU as a NumPy array, intermediate tensors are released and the CUDA cache is emptied.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from cardiopytomo import config
from cardiopytomo.core import runtime
from cardiopytomo.core.collimator import FWHM_TO_SIGMA, manual_psf_meta, preset_psf_meta, sigma_table
from cardiopytomo.core.models import (
    COLLIMATOR_MANUAL,
    COLLIMATOR_NONE,
    COLLIMATOR_PRESET,
    ManualCollimator,
    ProjectionStudy,
    ReconstructionParams,
    ReconstructionResult,
    VolumeData,
)
from cardiopytomo.core.progress import ProgressCallback, check_cancelled, report

logger = logging.getLogger(__name__)


def resolve_photon_energy(study: ProjectionStudy, params: ReconstructionParams) -> float:
    """Photon energy for the PSF and attenuation: the parameter, else the window's, else the Tc-99m default."""
    if params.photon_energy_kev is not None:
        return float(params.photon_energy_kev)
    windows = study.acquisition.energy_windows
    if 0 <= params.energy_window < len(windows):
        return float(windows[params.energy_window].photon_energy_kev)
    return config.DEFAULT_PHOTON_ENERGY_KEV


def build_psf(params: ReconstructionParams, photon_energy_kev: float) -> tuple[Any | None, dict[str, Any]]:
    """The collimator PSF chosen by ``params`` and a JSON-ready description of it.

    Args:
        params: Reconstruction parameters.
        photon_energy_kev: Photon energy in keV.

    Returns:
        tuple[SPECTPSFMeta | None, dict]: The PSF metadata (None without PSF modelling) and its description.

    Raises:
        ValueError: For an unknown collimator mode.
    """
    mode = params.collimator_mode
    if mode == COLLIMATOR_NONE:
        logger.info("PSF modelling disabled")
        return None, {"mode": COLLIMATOR_NONE}
    if mode == COLLIMATOR_PRESET:
        psf_meta = preset_psf_meta(params.collimator_code, photon_energy_kev, params.intrinsic_fwhm_140kev_mm)
        info: dict[str, Any] = {
            "mode": COLLIMATOR_PRESET,
            "code": params.collimator_code,
            "intrinsic_fwhm_140kev_mm": params.intrinsic_fwhm_140kev_mm,
        }
    elif mode == COLLIMATOR_MANUAL:
        collimator = params.manual_collimator or ManualCollimator.from_preset()
        psf_meta, model = manual_psf_meta(collimator, photon_energy_kev)
        info = {
            "mode": COLLIMATOR_MANUAL,
            "collimator": dataclasses.asdict(collimator),
            "septal_mu_per_mm": model.septal_mu_per_mm,
            "effective_length_mm": model.effective_length_mm,
            "intrinsic_fwhm_mm": model.intrinsic_fwhm_mm,
            "formula": "sigma(d) = sqrt((a*d + b)^2 + c^2); a = D/L_eff*k, b = D*k, c = FWHM_int*k, k = 1/2.3548",
        }
    else:
        raise ValueError(f"Unknown collimator mode {mode!r}")
    info["photon_energy_kev"] = photon_energy_kev
    info["sigma_params"] = [float(p) for p in psf_meta.sigma_fit_params]
    info["sigma_table"] = sigma_table(psf_meta)
    return psf_meta, info


def valid_subset_counts(n_views: int) -> list[int]:
    """Subset counts that split ``n_views`` into equal subsets (divisors), e.g. 1, 2, 4, 8, 16, 32 for 32 views."""
    return [d for d in range(1, n_views + 1) if n_views % d == 0]


def effective_radii(study: ProjectionStudy, params: ReconstructionParams) -> npt.NDArray[np.float64]:
    """Radii used for the reconstruction: the manual override if given, else the study's (possibly filled)."""
    if params.ror_override_mm is not None:
        if params.ror_override_mm <= 0:
            raise ValueError("The radius of rotation must be positive")
        logger.info("Radius of rotation overridden: %.1f mm for every view", params.ror_override_mm)
        return np.full(study.geometry.n_views, float(params.ror_override_mm))
    return np.asarray(study.geometry.radii_mm, dtype=np.float64)


def _validate(study: ProjectionStudy, params: ReconstructionParams, warnings_out: list[str]) -> None:
    if params.n_iters < 1:
        raise ValueError("n_iters must be at least 1")
    n_views = study.geometry.n_views
    if not 1 <= params.n_subsets <= n_views:
        raise ValueError(f"n_subsets must be between 1 and the number of views ({n_views})")
    if n_views % params.n_subsets:
        warnings_out.append(
            f"{n_views} views are not divisible by {params.n_subsets} subsets: unequal subsets"
        )
    if study.grid.shape[0] != study.grid.shape[1]:
        raise ValueError(f"The reconstruction grid must have Lx == Ly (got {study.grid.shape})")
    if params.postfilter_fwhm_mm < 0:
        raise ValueError("The post-filter FWHM cannot be negative")


class _OSEMProgress:
    """PyTomography callback: progress after every subiteration and cooperative cancellation."""

    def __init__(
        self,
        progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        n_iters: int,
        n_subsets: int,
    ) -> None:
        self.progress = progress
        self.cancel_event = cancel_event
        self.n_iters = n_iters
        self.n_subsets = n_subsets
        self.subiterations = 0

    def run(self, obj: Any, n_iter: int, n_subset: int = 0) -> Any:
        """Called by OSEM after each subiteration; returns the object unchanged."""
        self.subiterations += 1
        check_cancelled(self.cancel_event, f"OSEM iteration {n_iter + 1}, subset {n_subset + 1}")
        done = n_iter * self.n_subsets + n_subset + 1
        report(
            self.progress,
            0.1 + 0.85 * done / (self.n_iters * self.n_subsets),
            f"OSEM iteration {n_iter + 1}/{self.n_iters}, subset {n_subset + 1}/{self.n_subsets}",
        )
        return obj

    def finalize(self, obj: Any) -> None:
        """Called once at the end; nothing to do."""


def _make_callback(base: _OSEMProgress) -> Any:
    """Wraps the progress object in a ``pytomography.callbacks.Callback`` subclass instance."""
    from pytomography.callbacks import Callback

    class OSEMProgressCallback(Callback):
        def __init__(self) -> None:
            self.base = base

        def run(self, obj: Any, n_iter: int, n_subset: int = 0) -> Any:
            return self.base.run(obj, n_iter, n_subset)

        def finalize(self, obj: Any) -> None:
            self.base.finalize(obj)

    return OSEMProgressCallback()


def gaussian_postfilter(
    array: npt.NDArray[np.float32], fwhm_mm: float, voxel_size_mm: tuple[float, float, float]
) -> npt.NDArray[np.float32]:
    """Separable Gaussian filter of FWHM ``fwhm_mm``: σ_i = FWHM / (2√(2 ln 2) · voxel_i), zeros outside, ±3σ.

    Args:
        array: Volume ``[x, y, z]``.
        fwhm_mm: Full width at half maximum in mm (0 returns the input).
        voxel_size_mm: Voxel size along x, y, z.

    Returns:
        npt.NDArray[np.float32]: The filtered volume.
    """
    if fwhm_mm <= 0:
        return array
    sigmas = [fwhm_mm * FWHM_TO_SIGMA / d for d in voxel_size_mm]
    logger.info("Gaussian post-filter FWHM %.2f mm -> sigma %s voxels", fwhm_mm, np.round(sigmas, 4).tolist())
    return ndimage.gaussian_filter(array, sigma=sigmas, mode="constant", cval=0.0, truncate=3.0).astype(
        np.float32
    )


def reconstruct_osem(
    study: ProjectionStudy,
    params: ReconstructionParams,
    *,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ReconstructionResult:
    """Reconstructs one energy window of a study with OSEM.

    Args:
        study: The projections and their geometry.
        params: Reconstruction parameters.
        progress: Progress callback.
        cancel_event: Cancellation flag, checked after every OSEM subiteration.

    Returns:
        ReconstructionResult: The volume (NumPy, CPU) and how it was made.

    Raises:
        ValueError: For invalid parameters.
        OperationCancelled: If ``cancel_event`` is set.
    """
    import torch
    from pytomography.algorithms import OSEM
    from pytomography.likelihoods import PoissonLogLikelihood
    from pytomography.metadata.SPECT import EnergyWindow
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform

    pytomography = runtime.import_pytomography()
    run_warnings: list[str] = []
    _validate(study, params, run_warnings)
    report(progress, 0.0, "Preparing reconstruction")
    device = runtime.use_device(params.device)
    photon_energy = resolve_photon_energy(study, params)
    radii = effective_radii(study, params)
    half_fov = study.grid.shape[0] * study.grid.voxel_size_mm[0] / 2
    if radii.min() < half_fov:
        run_warnings.append(
            f"Radius of rotation {radii.min():.1f} mm is smaller than half the field of view ({half_fov:.1f} mm): "
            "the PSF distances are negative near the detector"
        )
    psf_meta, psf_info = build_psf(params, photon_energy)
    for message in run_warnings:
        logger.warning(message)

    started = time.perf_counter()
    tensors: dict[str, Any] = {}
    memory_estimate = None
    try:
        with torch.no_grad():
            windows = [
                EnergyWindow(w.name, w.ranges_kev, w.photon_energy_kev)
                for w in study.acquisition.energy_windows
            ]
            object_meta = study.grid.to_object_meta(spect=True)
            proj_meta = study.geometry.to_proj_meta(
                radii_mm=radii, energy_windows=windows or None, nuclide=study.acquisition.nuclide
            )
            tensors["projections"] = torch.from_numpy(
                np.ascontiguousarray(study.window(params.energy_window))
            ).to(device=pytomography.device, dtype=pytomography.dtype)
            transforms: list[Any] = []
            if params.attenuation_map_path:
                from pytomography.io import attenuation_map

                tensors["mu"] = attenuation_map(params.attenuation_map_path, object_meta, photon_energy)
                transforms.append(SPECTAttenuationTransform(tensors["mu"]))
                logger.info("Attenuation correction enabled (map %s)", tuple(tensors["mu"].shape))
                logger.debug("Attenuation map: %s", params.attenuation_map_path)
            if psf_meta is not None:
                transforms.append(SPECTPSFTransform(psf_meta))
            additive = None
            if params.scatter_lower_window is not None:
                from pytomography.io.SPECT import energy_window_scatter

                tensors["all_windows"] = torch.from_numpy(study.projections).to(
                    device=pytomography.device, dtype=pytomography.dtype
                )
                additive = energy_window_scatter(
                    tensors["all_windows"],
                    proj_meta,
                    params.energy_window,
                    params.scatter_lower_window,
                    params.scatter_upper_window,
                )
                tensors["scatter"] = additive
                logger.info(
                    "Energy-window scatter: peak %d, lower %s, upper %s",
                    params.energy_window,
                    params.scatter_lower_window,
                    params.scatter_upper_window,
                )
            system_matrix = SPECTSystemMatrix(transforms, [], object_meta, proj_meta)
            likelihood = PoissonLogLikelihood(system_matrix, tensors["projections"], additive_term=additive)
            algorithm = OSEM(likelihood)
            try:
                memory_estimate = str(algorithm.estimate_memory(n_subsets=params.n_subsets))
                logger.debug("PyTomography memory estimate:\n%s", memory_estimate)
            except Exception as error:  # an estimate must never stop a reconstruction
                logger.debug("Memory estimate unavailable: %s", error)
            logger.info(
                "OSEM start: projections %s on %s (%s), %d views, %d iterations x %d subsets, energy %.1f keV, "
                "radii %.1f..%.1f mm, PSF %s, grid %s voxel %s mm",
                tuple(tensors["projections"].shape),
                device,
                pytomography.dtype,
                study.geometry.n_views,
                params.n_iters,
                params.n_subsets,
                photon_energy,
                radii.min(),
                radii.max(),
                psf_info["mode"],
                study.grid.shape,
                tuple(round(v, 4) for v in study.grid.voxel_size_mm),
            )
            report(progress, 0.1, "OSEM running")
            callback = _make_callback(_OSEMProgress(progress, cancel_event, params.n_iters, params.n_subsets))
            recon = algorithm(n_iters=params.n_iters, n_subsets=params.n_subsets, callback=callback)
            array = recon.detach().cpu().numpy().astype(np.float32)
            del recon, algorithm, likelihood, system_matrix
    finally:
        tensors.clear()
        runtime.release_device_memory()
    elapsed = time.perf_counter() - started

    array = gaussian_postfilter(array, params.postfilter_fwhm_mm, study.grid.voxel_size_mm)
    if not np.all(np.isfinite(array)):
        raise RuntimeError("The reconstruction contains non-finite values")
    logger.info(
        "OSEM done in %.2f s on %s: volume %s, min %.4g, max %.4g, sum %.6g",
        elapsed,
        device,
        array.shape,
        float(array.min()),
        float(array.max()),
        float(array.sum()),
    )
    report(progress, 1.0, "Reconstruction finished")
    description = f"OSEM {params.n_iters}it x {params.n_subsets}ss"
    if params.postfilter_fwhm_mm > 0:
        description += f", Gauss {params.postfilter_fwhm_mm:g} mm"
    return ReconstructionResult(
        volume=VolumeData(array, study.grid, "counts", description, "reconstruction"),
        params=params,
        device=str(device),
        elapsed_s=elapsed,
        photon_energy_kev=photon_energy,
        radii_used_mm=(float(radii.min()), float(radii.max())),
        psf=psf_info,
        memory_estimate=memory_estimate,
        warnings=run_warnings,
    )


def fwhm_to_sigma_voxels(fwhm_mm: float, voxel_mm: float) -> float:
    """σ in voxels of a Gaussian of FWHM ``fwhm_mm`` (helper for the UI and tests)."""
    return fwhm_mm / (2.0 * math.sqrt(2.0 * math.log(2.0))) / voxel_mm
