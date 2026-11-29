"""Synthetic cardiac phantom for tests and demo mode, with simulated SPECT projections.

The left ventricle is a hollow half-ellipsoid (open base, closed apex) whose long axis points along a known apex
direction, inside an elliptical body cylinder, with an optional liver. Projections are simulated with
PyTomography's own ``SPECTSystemMatrix`` (optionally with a collimator PSF) and Poisson noise with a fixed seed,
on a cardiac 180° orbit like the Mediso InterViewXP acquisitions (225° start, CW, 32 × 5.625°).

Index axes are PyTomography's (x, y, z) = patient left, posterior, superior, so the default apex direction
(0.6, −0.6, −0.5) points left, anterior and inferior, as in a real heart.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from cardiopytomo import config
from cardiopytomo.core import runtime
from cardiopytomo.core.dicom_loader import nm_view_angles
from cardiopytomo.core.models import (
    AcquisitionInfo,
    EnergyWindowInfo,
    FloatArray,
    IntensityStats,
    LoadReport,
    ObjectGrid,
    PatientPosition,
    ProjectionGeometry,
    ProjectionStudy,
    VolumeData,
)

logger = logging.getLogger(__name__)

PHANTOM_READER = "synthetic_phantom"


@dataclass(frozen=True, slots=True)
class PhantomSpec:
    """Geometry and activities of the synthetic phantom (lengths in mm, activities in arbitrary units).

    Attributes:
        shape: Grid shape (Lx = Ly).
        voxel_mm: Isotropic voxel size.
        base_offset_mm: Centre of the LV base plane relative to the grid centre (x left, y posterior, z superior).
        apex_direction: Direction from the base centre to the apex (normalised internally).
        long_axis_mm: Distance from the base plane to the outer apex.
        outer_radius_mm: Outer radius of the LV at the base.
        wall_mm: Myocardial wall thickness.
        myocardium: Myocardial activity.
        blood_pool: LV cavity activity.
        liver: Liver activity (0: no liver).
        background: Body background activity.
    """

    shape: tuple[int, int, int] = (64, 64, 64)
    voxel_mm: float = 5.31
    base_offset_mm: tuple[float, float, float] = (12.0, -12.0, 18.0)
    apex_direction: tuple[float, float, float] = (0.6, -0.6, -0.5)
    long_axis_mm: float = 85.0
    outer_radius_mm: float = 28.0
    wall_mm: float = 10.0
    myocardium: float = 100.0
    blood_pool: float = 8.0
    liver: float = 40.0
    background: float = 3.0


@dataclass(frozen=True, slots=True)
class PhantomTruth:
    """Ground truth of a phantom, in voxel index coordinates.

    Attributes:
        apex_direction: Unit vector from the base centre to the apex.
        base_centre_vox: Centre of the LV base plane.
        lv_centre_vox: Centre of mass of the myocardium.
        myocardium_mask: Boolean mask of the myocardium.
    """

    apex_direction: tuple[float, float, float]
    base_centre_vox: tuple[float, float, float]
    lv_centre_vox: tuple[float, float, float]
    myocardium_mask: npt.NDArray[np.bool_]


def _coordinates(shape: tuple[int, int, int]) -> npt.NDArray[np.float64]:
    return np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij"), axis=-1)


def make_cardiac_phantom(spec: PhantomSpec = PhantomSpec()) -> tuple[VolumeData, PhantomTruth]:
    """Builds the activity phantom.

    Args:
        spec: Phantom parameters.

    Returns:
        tuple[VolumeData, PhantomTruth]: The activity volume ``[x, y, z]`` and its ground truth.
    """
    shape = spec.shape
    voxel = spec.voxel_mm
    centre = (np.asarray(shape, dtype=np.float64) - 1) / 2
    points_mm = (_coordinates(shape) - centre) * voxel  # mm from the grid centre
    direction = np.asarray(spec.apex_direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    base = np.asarray(spec.base_offset_mm, dtype=np.float64)

    relative = points_mm - base
    along = relative @ direction
    radial = np.linalg.norm(relative - along[..., None] * direction, axis=-1)
    a, b, w = spec.long_axis_mm, spec.outer_radius_mm, spec.wall_mm
    outer = (along / a) ** 2 + (radial / b) ** 2 <= 1
    inner = (along / (a - w)) ** 2 + (radial / (b - w)) ** 2 <= 1
    front = along >= 0
    myocardium = outer & ~inner & front
    cavity = inner & front

    x, y, z = (points_mm[..., i] for i in range(3))
    body = (x / 160.0) ** 2 + (y / 115.0) ** 2 <= 1
    volume = np.where(body, spec.background, 0.0)
    if spec.liver > 0:
        liver = ((x + 55.0) / 75.0) ** 2 + ((y - 5.0) / 65.0) ** 2 + ((z + 75.0) / 50.0) ** 2 <= 1
        volume = np.where(liver & body, spec.liver, volume)
    volume = np.where(cavity, spec.blood_pool, volume)
    volume = np.where(myocardium, spec.myocardium, volume)

    base_vox = centre + base / voxel
    lv_centre = np.argwhere(myocardium).mean(axis=0)
    truth = PhantomTruth(
        apex_direction=tuple(float(v) for v in direction),  # type: ignore[arg-type]
        base_centre_vox=tuple(float(v) for v in base_vox),  # type: ignore[arg-type]
        lv_centre_vox=tuple(float(v) for v in lv_centre),  # type: ignore[arg-type]
        myocardium_mask=myocardium,
    )
    grid = ObjectGrid((voxel, voxel, voxel), shape, (0.0, 0.0, 0.0), "scanner")
    logger.info(
        "Synthetic phantom %s, voxel %.2f mm, apex direction %s, myocardium %d voxels",
        shape,
        voxel,
        np.round(direction, 3).tolist(),
        int(myocardium.sum()),
    )
    phantom = VolumeData(
        volume.astype(np.float32), grid, "activity (a.u.)", "Synthetic cardiac phantom", "phantom"
    )
    return phantom, truth


def cardiac_orbit(
    n_views: int = 32,
    start_deg: float = 225.0,
    step_deg: float = 5.625,
    direction: str = "CW",
    ror_mm: float = config.DEFAULT_ROR_MM,
    pixel_mm: float = 5.31,
    matrix: int = 64,
) -> ProjectionGeometry:
    """Geometry of a single-detector 180° cardiac orbit (Mediso InterViewXP-like), views sorted by β."""
    beta = nm_view_angles(start_deg, step_deg, n_views, direction)
    order = np.argsort(beta, kind="stable")
    return ProjectionGeometry(
        angles_deg=beta[order],
        radii_mm=np.full(n_views, float(ror_mm)),
        pixel_size_mm=(pixel_mm, pixel_mm),
        shape=(n_views, matrix, matrix),
    )


def simulate_projections(
    volume: VolumeData,
    geometry: ProjectionGeometry,
    psf_meta: Any | None = None,
    *,
    total_counts: float | None = 2.0e6,
    poisson: bool = True,
    seed: int = 0,
) -> FloatArray:
    """Projects a volume with PyTomography's SPECT system matrix (on the current PyTomography device).

    Args:
        volume: Activity ``[x, y, z]`` on a grid with Lx = Ly = Lr and Lz equal to the projection rows.
        geometry: The views.
        psf_meta: Collimator PSF (``SPECTPSFMeta``), or None for none.
        total_counts: Scale the noiseless projections to this total (None: keep the activity units).
        poisson: Draw Poisson counts.
        seed: Random seed of the Poisson draw.

    Returns:
        FloatArray: Projections ``[θ, r, z]``.
    """
    import torch
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from pytomography.transforms.SPECT import SPECTPSFTransform

    pytomography = runtime.import_pytomography()
    transforms = [SPECTPSFTransform(psf_meta)] if psf_meta is not None else []
    system_matrix = SPECTSystemMatrix(
        transforms, [], volume.grid.to_object_meta(spect=True), geometry.to_proj_meta()
    )
    with torch.no_grad():
        activity = torch.from_numpy(volume.array).to(device=pytomography.device, dtype=pytomography.dtype)
        projections = system_matrix.forward(activity)
        if total_counts is not None:
            projections = projections * (total_counts / projections.sum())
        if poisson:
            generator = torch.Generator(device=projections.device).manual_seed(seed)
            projections = torch.poisson(projections, generator=generator)
        result = projections.detach().cpu().numpy().astype(np.float32)
    del activity, projections, system_matrix
    return result


def make_phantom_study(
    spec: PhantomSpec = PhantomSpec(),
    *,
    geometry: ProjectionGeometry | None = None,
    collimator_code: str | None = "ME-LEHR",
    total_counts: float | None = 2.0e6,
    poisson: bool = True,
    seed: int = 0,
) -> tuple[ProjectionStudy, VolumeData, PhantomTruth]:
    """A complete synthetic study for demo mode and tests (no DICOM involved).

    Args:
        spec: Phantom parameters.
        geometry: Orbit (default: :func:`cardiac_orbit` matching the phantom's grid).
        collimator_code: Preset collimator for the simulated PSF (None: no PSF).
        total_counts: Total counts of the projections.
        poisson: Add Poisson noise.
        seed: Random seed.

    Returns:
        tuple[ProjectionStudy, VolumeData, PhantomTruth]: The study, the true activity and the ground truth.
    """
    from cardiopytomo.core.collimator import preset_psf_meta

    phantom, truth = make_cardiac_phantom(spec)
    if geometry is None:
        geometry = cardiac_orbit(pixel_mm=spec.voxel_mm, matrix=spec.shape[0])
    energy = config.DEFAULT_PHOTON_ENERGY_KEV
    psf_meta = preset_psf_meta(collimator_code, energy) if collimator_code else None
    projections = simulate_projections(
        phantom, geometry, psf_meta, total_counts=total_counts, poisson=poisson, seed=seed
    )
    fingerprint = hashlib.sha256(
        json.dumps(
            {"spec": asdict(spec), "seed": seed, "counts": total_counts, "collimator": collimator_code}
        ).encode()
    ).hexdigest()
    acquisition = AcquisitionInfo(
        manufacturer="CardioPyTomo",
        model="synthetic phantom",
        modality="NM",
        image_type=("DERIVED", "SECONDARY", "TOMO", "EMISSION"),
        nuclide="Tc99m",
        energy_windows=(EnergyWindowInfo("Tc99m", ((126.0, 154.0),), energy),),
        rows=spec.shape[2],
        columns=spec.shape[0],
        n_frames=geometry.n_views,
        pixel_spacing_mm=geometry.pixel_size_mm,
        zoom_factor=None,
        n_detectors_header=1,
        detector_ids=(1,),
        views_per_detector=geometry.n_views,
        start_angles_deg=(225.0,),
        angular_step_deg=float(np.diff(np.sort(geometry.angles_deg)).min()) if geometry.n_views > 1 else 0.0,
        scan_arc_deg=None,
        rotation_direction="CW",
        detector_motion="STEP AND SHOOT",
        radial_positions_mm=tuple(float(r) for r in geometry.radii_mm),
        collimator_name=collimator_code,
        collimator_type="PARA",
        patient_position=PatientPosition("FFS", "feet-first", "recumbent", "supine", "synthetic"),
        frame_duration_s=None,
        acquisition_start=None,
        anonymized_id="phantom",
        source_name="synthetic phantom",
        source_sha256=fingerprint,
    )
    study = ProjectionStudy(
        projections=projections[None],
        geometry=geometry,
        grid=ObjectGrid(phantom.grid.voxel_size_mm, phantom.grid.shape, (0.0, 0.0, 0.0), "scanner"),
        acquisition=acquisition,
        stats=IntensityStats.from_array(projections),
        report=LoadReport(reader=PHANTOM_READER, reasons=["synthetic phantom (demo / tests)"]),
        orientation=None,
    )
    return study, phantom, truth
