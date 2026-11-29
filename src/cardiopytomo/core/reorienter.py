r"""Cardiac reorientation around ``pytomography.utils.cardiac_spect``.

Steps (as in PyTomography's ``t_CardiacReorientation`` tutorial): crop -> ``get_mask`` -> centring shifts
(``get_shift_values``) and angles -> ``shift_object(volume, -tx, -ty, -tz)`` -> ``rotate_object(axial, sagittal)``
-> ``clamp(min=0)`` -> ``permute(2, 1, 0)`` -> optional ``masking`` (three cylinders) -> SA / HLA / VLA stacks.

Meaning of the angles (verified with a tracer rod to < 0.2°): ``rotate_object(A, S)`` turns the volume about z by
A (``scipy.ndimage.rotate`` axes (1, 0)) and then by S in the x–z plane (axes (2, 0)). It brings an apex direction
:math:`d = (d_x, d_y, d_z)` (voxel index axes) to −x when

.. math::

    A = \operatorname{atan2}(d_y, -d_x), \qquad S = \operatorname{atan2}\big(d_z, \sqrt{d_x^2 + d_y^2}\big),

i.e. A is the clockwise-from-up angle (``plot_arrow`` convention) of the apex in the axial slice image
(rows x, columns y), and S the same angle in the x–z image (rows x, columns z) of the axially rotated volume. After
``permute(2, 1, 0)`` the long axis lies along the last axis, so short-axis slices are ``volume[:, :, k]``.

Two automatic estimators:

* ``tutorial``: PyTomography's ``get_angle`` on 2D mask slices within user ranges, its result passed to
  ``rotate_object`` unchanged, exactly as the tutorial. ``get_angle`` returns the angle of the *line* through the
  slice centre that minimises the sum of perpendicular distances to the mask pixels; on hollow (ring or U-shaped)
  slices that minimum leans towards the diagonal, so the search ranges effectively decide the result (on the
  tutorial's own data both angles land on a range boundary). The estimate is flagged when that happens.
* ``principal_axis`` (experimental): apex direction from the principal axis of the largest mask component, the
  apex being its tapered end, converted with the formulas above. Its anisotropy (ratio of the two largest
  eigenvalues) is reported; near-isotropic masks (coarse voxels, partial myocardium) are flagged unreliable.

Manual adjustment (deltas or absolute angles) always uses the verified meaning above.
"""

from __future__ import annotations

import contextlib
import logging
import math
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError

from cardiopytomo import config
from cardiopytomo.core import runtime
from cardiopytomo.core.models import (
    AngleEstimate,
    CardiacViews,
    CropBox,
    CropSuggestion,
    FloatArray,
    MaskParams,
    ObjectGrid,
    ReorientationParams,
    ReorientationResult,
    VolumeData,
)

logger = logging.getLogger(__name__)

METHOD_TUTORIAL = "tutorial"
METHOD_PRINCIPAL_AXIS = "principal_axis"


@contextlib.contextmanager
def _quiet_copy_warning() -> Iterator[None]:
    """Hides PyTomography's harmless 'To copy construct from a tensor' warning (get_mask, masking)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="To copy construct from a tensor", category=UserWarning)
        yield


def _to_tensor(array: npt.ArrayLike) -> Any:
    import torch

    pytomography = runtime.import_pytomography()
    return torch.as_tensor(np.ascontiguousarray(array)).to(
        device=pytomography.device, dtype=pytomography.dtype
    )


# ============================================================================ crop and mask
def crop_volume(volume: VolumeData, box: CropBox) -> VolumeData:
    """The sub-volume inside ``box`` (``recon[x0:x1, y0:y1, z0:z1]``), with its grid moved accordingly."""
    grid = volume.grid.cropped(box)
    logger.info("Crop %s -> shape %s (from %s)", box.bounds(), grid.shape, volume.grid.shape)
    return VolumeData(
        np.array(volume.array[box.slices()], dtype=np.float32),
        grid,
        volume.units,
        f"{volume.description} (cropped)".strip(),
        "cropped",
    )


def largest_component(mask: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """The largest 26-connected component of a binary mask."""
    binary = np.asarray(mask) > 0
    labels, count = ndimage.label(binary, structure=np.ones((3, 3, 3)))
    if count <= 1:
        return binary
    sizes = ndimage.sum(binary, labels, range(1, count + 1))
    return labels == int(np.argmax(sizes)) + 1


def fill_convex_hull(mask: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """The mask plus every voxel inside its convex hull: the "filled" ventricle (myocardium + cavity).

    The convex hull of the open, cup-shaped myocardium is a solid cup, so its principal axis is the long axis even
    when the wall alone is nearly isotropic. Degenerate (flat) masks are returned unchanged.
    """
    binary = np.asarray(mask) > 0
    points = np.argwhere(binary)
    if len(points) < 4:
        return binary
    try:
        hull = Delaunay(points)
    except QhullError:
        return binary
    lo, hi = points.min(axis=0), points.max(axis=0) + 1
    grid = np.stack(
        np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi, strict=True)], indexing="ij"), axis=-1
    )
    grid = grid.reshape(-1, 3)
    inside = grid[hull.find_simplex(grid) >= 0]
    filled = binary.copy()
    filled[tuple(inside.T)] = True
    return filled


def compute_mask(array: npt.ArrayLike, params: MaskParams = MaskParams()) -> FloatArray:
    """Myocardial mask with ``cardiac_spect.get_mask``: 1 where ``lower * max < v < upper * max``.

    Args:
        array: Volume ``[x, y, z]`` (usually cropped).
        params: Thresholds and component filtering.

    Returns:
        FloatArray: The mask (0/1, float32).

    Raises:
        ValueError: If the thresholds are invalid or the mask is empty.
    """
    from pytomography.utils.cardiac_spect import get_mask

    if not 0 <= params.lower < params.upper:
        raise ValueError(f"Invalid mask thresholds {params.lower}, {params.upper}")
    with _quiet_copy_warning():
        mask = get_mask(_to_tensor(array), params.lower, params.upper).detach().cpu().numpy() > 0.5
    if params.largest_component:
        mask = largest_component(mask)
    if not mask.any():
        raise ValueError("The mask is empty: adjust the thresholds or the crop")
    logger.info(
        "Mask %.2f < v/max < %.2f%s: %d voxels",
        params.lower,
        params.upper,
        " (largest component)" if params.largest_component else "",
        int(mask.sum()),
    )
    return mask.astype(np.float32)


def default_slices(mask: npt.ArrayLike) -> tuple[int, int]:
    """(axial z index, sagittal x index) through the mask's centre of mass."""
    com = np.argwhere(np.asarray(mask) > 0).mean(axis=0)
    return round(float(com[2])), round(float(com[0]))


def suggest_crop(
    array: npt.ArrayLike,
    *,
    z_fraction: float = config.AUTO_CROP_Z_FRACTION,
    threshold: float = config.AUTO_CROP_THRESHOLD,
    margin: int = config.AUTO_CROP_MARGIN,
) -> CropSuggestion:
    """Suggested 3D crop around the heart, for the "automatic crop" button.

    Rule: cardiac acquisitions centre the heart axially, so only the central ``z_fraction`` of the slices is
    searched; there, voxels above ``threshold`` times the region's maximum are kept and the largest 26-connected
    component is taken as the heart candidate; the crop is its bounding box plus ``margin`` voxels (clipped to the
    volume). Hot extracardiac activity outside the central slab (gallbladder, bowel) cannot capture the crop.

    Args:
        array: Reconstructed volume ``[x, y, z]``.
        z_fraction: Fraction of the slices, centred, that is searched.
        threshold: Fraction of the region's maximum that defines the candidate.
        margin: Voxels added on every side of the candidate's bounding box.

    Returns:
        CropSuggestion: The box and how it was found.

    Raises:
        ValueError: For invalid parameters or an empty search region.
    """
    volume = np.asarray(array, dtype=np.float32)
    if not 0 < z_fraction <= 1 or not 0 < threshold < 1 or margin < 0:
        raise ValueError("Invalid automatic crop parameters")
    n_z = volume.shape[2]
    z0 = round(n_z * (1 - z_fraction) / 2)
    z1 = max(n_z - z0, z0 + 1)
    region = volume[:, :, z0:z1]
    if region.max() <= 0:
        raise ValueError("The central slab of the volume is empty")
    candidate = largest_component(region > threshold * region.max())
    points = np.argwhere(candidate) + np.array([0, 0, z0])
    lo = np.maximum(points.min(axis=0) - margin, 0)
    hi = np.minimum(points.max(axis=0) + 1 + margin, volume.shape)
    box = CropBox((int(lo[0]), int(hi[0])), (int(lo[1]), int(hi[1])), (int(lo[2]), int(hi[2])))
    suggestion = CropSuggestion(
        box=box,
        candidate_voxels=int(candidate.sum()),
        candidate_centre_vox=tuple(float(c) for c in points.mean(axis=0)),  # type: ignore[arg-type]
        search_z=(z0, z1),
        threshold=threshold,
        margin=margin,
    )
    logger.info(
        "Suggested crop %s: heart candidate of %d voxels centred at %s (search z [%d, %d), threshold %.2f of the "
        "slab maximum, margin %d voxels)",
        box.bounds(),
        suggestion.candidate_voxels,
        tuple(round(c, 1) for c in suggestion.candidate_centre_vox),
        z0,
        z1,
        threshold,
        margin,
    )
    return suggestion


# ============================================================================ angle meaning
def angles_from_apex_direction(direction: npt.ArrayLike) -> tuple[float, float]:
    """``rotate_object`` angles (A, S) that bring an apex direction (index axes x, y, z) to −x.

    Args:
        direction: Apex direction (need not be normalised).

    Returns:
        tuple[float, float]: (axial, sagittal) in degrees, in [0, 360).
    """
    dx, dy, dz = (float(v) for v in np.asarray(direction, dtype=np.float64))
    axial = math.degrees(math.atan2(dy, -dx)) % 360.0
    sagittal = math.degrees(math.atan2(dz, math.hypot(dx, dy))) % 360.0
    return axial, sagittal


def apex_direction_from_angles(axial_deg: float, sagittal_deg: float) -> tuple[float, float, float]:
    """Inverse of :func:`angles_from_apex_direction`: the unit apex direction that (A, S) brings to −x."""
    a, s = math.radians(axial_deg), math.radians(sagittal_deg)
    return (-math.cos(s) * math.cos(a), math.cos(s) * math.sin(a), math.sin(s))


def arrow_endpoints(
    shape: tuple[int, int], angle_deg: float, length: float | None = None
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Start and end, as (column, row), of ``cardiac_spect.plot_arrow``'s arrow on a 2D slice.

    The arrow starts at ``(N1 // 2, N0 // 2)`` and points ``angle_deg`` clockwise from up (rows grow downwards):
    ``end = (cx + L sin a, cy − L cos a)``, with L = min(shape) // 2 by default.
    """
    cx, cy = shape[1] // 2, shape[0] // 2
    length = float(min(shape) // 2) if length is None else float(length)
    a = math.radians(angle_deg)
    return (float(cx), float(cy)), (cx + length * math.sin(a), cy - length * math.cos(a))


def axis_line_endpoints(
    shape: tuple[int, int], line_angle_deg: float, length: float | None = None
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Ends, as (column, row), of ``get_angle``'s line: through ``(N1 // 2, N0 // 2)`` along (cos θ, sin θ)."""
    cx, cy = shape[1] // 2, shape[0] // 2
    length = float(min(shape) // 2) if length is None else float(length)
    t = math.radians(line_angle_deg)
    dx, dy = length * math.cos(t), length * math.sin(t)
    return (cx - dx, cy - dy), (cx + dx, cy + dy)


# ============================================================================ estimators
def _near_boundary(value: float, low: float, high: float, steps: int) -> bool:
    tolerance = (high - low) / max(steps - 1, 1) / 2 + 1e-9
    return abs(value - low) <= tolerance or abs(value - high) <= tolerance


def estimate_angles_tutorial(
    mask: npt.ArrayLike, params: ReorientationParams = ReorientationParams()
) -> AngleEstimate:
    """Centring shifts and angles exactly as PyTomography's tutorial.

    ``get_shift_values`` on the axial slice ``mask[:, :, k]`` gives (tx, ty) and on the sagittal slice
    ``mask[i, :, :]`` gives tz; ``get_angle`` on the shifted slices within ``params``' ranges gives the angles.

    Args:
        mask: Myocardial mask ``[x, y, z]``.
        params: Slice indices and search ranges.

    Returns:
        AngleEstimate: The estimate; ``reliable`` is False when an angle lies on a range boundary.

    Raises:
        ValueError: If a slice index is out of range or the slice is empty.
    """
    import torch
    from pytomography.utils.cardiac_spect import get_angle, get_shift_values

    mask = np.asarray(mask, dtype=np.float32)
    default_k, default_i = default_slices(mask)
    k = default_k if params.axial_slice is None else params.axial_slice
    i = default_i if params.sagittal_slice is None else params.sagittal_slice
    if not 0 <= k < mask.shape[2] or not 0 <= i < mask.shape[0]:
        raise ValueError(f"Slice indices out of range: axial {k}, sagittal {i} for shape {mask.shape}")
    if not mask[:, :, k].any() or not mask[i, :, :].any():
        raise ValueError(f"The mask is empty on the axial slice {k} or the sagittal slice {i}")
    tensor = _to_tensor(mask)
    shifted_axial, tx, ty = get_shift_values(tensor[:, :, k])
    shifted_sagittal, _, tz = get_shift_values(tensor[i, :, :])
    search_a, search_s = params.axial_search, params.sagittal_search
    candidates_a = torch.as_tensor(search_a.values(), dtype=shifted_axial.dtype, device=shifted_axial.device)
    candidates_s = torch.as_tensor(
        search_s.values(), dtype=shifted_sagittal.dtype, device=shifted_sagittal.device
    )
    axial = float(get_angle(shifted_axial, candidates_a))
    sagittal = float(get_angle(shifted_sagittal, candidates_s))
    notes = []
    if _near_boundary(axial, search_a.minimum, search_a.maximum, search_a.steps):
        notes.append("axial angle on a boundary of its search range: the minimum may lie outside; review it")
    if _near_boundary(sagittal, search_s.minimum, search_s.maximum, search_s.steps):
        notes.append(
            "sagittal angle on a boundary of its search range: the minimum may lie outside; review it"
        )
    estimate = AngleEstimate(
        method=METHOD_TUTORIAL,
        axial_deg=axial,
        sagittal_deg=sagittal,
        shifts=(float(tx), float(ty), float(tz)),
        axial_slice=k,
        sagittal_slice=i,
        reliable=not notes,
        notes=notes,
    )
    _log_estimate(estimate)
    return estimate


def estimate_angles_principal_axis(
    mask: npt.ArrayLike, min_anisotropy: float = config.PRINCIPAL_AXIS_MIN_ANISOTROPY
) -> AngleEstimate:
    """Angles from the 3D principal axis of the filled left ventricle.

    The largest mask component (the myocardium) is filled with its convex hull (:func:`fill_convex_hull`), which
    adds the cavity: the filled cup is clearly elongated even when the wall alone is not. The apex is the end of
    the principal axis where the filled ventricle is narrower (it tapers towards the apex and is widest at the
    base). Shifts centre the filled ventricle (``get_shift_values`` convention: centre of the array,
    ``shape / 2``, minus the centre of mass).

    Measured (2026-11-29): apex error 0.4-1.3° on reconstructed phantoms (2.3-2.8° with the wall alone);
    anisotropy 1.61 on a real Mediso study whose wall alone gives 1.46.

    Args:
        mask: Myocardial mask ``[x, y, z]``.
        min_anisotropy: Below this ratio of the two largest eigenvalues the estimate is flagged unreliable.

    Returns:
        AngleEstimate: The estimate with the apex direction and the anisotropy.
    """
    component = fill_convex_hull(largest_component(mask))
    points = np.argwhere(component).astype(np.float64)
    if len(points) < 10:
        raise ValueError("The mask has too few voxels to estimate an axis")
    com = points.mean(axis=0)
    centred = points - com
    eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred / len(points))
    axis = eigenvectors[:, -1]
    along = centred @ axis
    radial = np.linalg.norm(centred - along[:, None] * axis, axis=1)
    upper, lower = along >= np.quantile(along, 0.75), along <= np.quantile(along, 0.25)
    if radial[upper].mean() > radial[lower].mean():
        axis = -axis
    anisotropy = float(eigenvalues[-1] / max(eigenvalues[-2], 1e-12))
    axial, sagittal = angles_from_apex_direction(axis)
    shifts = tuple(float(c) for c in np.asarray(component.shape) / 2 - com)
    notes = []
    if anisotropy < min_anisotropy:
        notes.append(
            f"filled ventricle nearly isotropic (eigenvalue ratio {anisotropy:.2f} < {min_anisotropy}): "
            "review manually"
        )
    estimate = AngleEstimate(
        method=METHOD_PRINCIPAL_AXIS,
        axial_deg=axial,
        sagittal_deg=sagittal,
        shifts=shifts,  # type: ignore[arg-type]
        apex_direction=tuple(float(v) for v in axis),  # type: ignore[arg-type]
        anisotropy=anisotropy,
        reliable=not notes,
        notes=notes,
    )
    _log_estimate(estimate)
    return estimate


def estimate_angles(
    mask: npt.ArrayLike, params: ReorientationParams = ReorientationParams()
) -> AngleEstimate:
    """Dispatches to the estimator named by ``params.method``."""
    if params.method == METHOD_TUTORIAL:
        return estimate_angles_tutorial(mask, params)
    if params.method == METHOD_PRINCIPAL_AXIS:
        return estimate_angles_principal_axis(mask)
    raise ValueError(f"Unknown angle method {params.method!r} (expected one of {config.ANGLE_METHODS})")


def _log_estimate(estimate: AngleEstimate) -> None:
    logger.info(
        "Automatic estimate (%s): axial %.2f deg, sagittal %.2f deg, shifts (tx, ty, tz) = (%.3f, %.3f, %.3f) "
        "voxels%s%s",
        estimate.method,
        estimate.axial_deg,
        estimate.sagittal_deg,
        *estimate.shifts,
        f", anisotropy {estimate.anisotropy:.2f}" if estimate.anisotropy is not None else "",
        f"; {'; '.join(estimate.notes)}" if estimate.notes else "",
    )
    for note in estimate.notes:
        logger.warning("Reorientation: %s", note)


# ============================================================================ reorientation
def final_angles(estimate: AngleEstimate, params: ReorientationParams) -> tuple[float, float]:
    """Angles to apply: overrides when given, else automatic + manual deltas (degrees, [0, 360))."""
    axial = params.axial_override_deg if params.axial_override_deg is not None else estimate.axial_deg
    sagittal = (
        params.sagittal_override_deg if params.sagittal_override_deg is not None else estimate.sagittal_deg
    )
    if params.axial_override_deg is None:
        axial += params.axial_delta_deg
    if params.sagittal_override_deg is None:
        sagittal += params.sagittal_delta_deg
    return axial % 360.0, sagittal % 360.0


def shift_volume(array: npt.ArrayLike, shifts: tuple[float, float, float]) -> FloatArray:
    """``shift_object(volume, -tx, -ty, -tz)``: moves the centre of mass to the centre of the array."""
    from pytomography.utils.cardiac_spect import shift_object

    tx, ty, tz = shifts
    return shift_object(_to_tensor(array), -tx, -ty, -tz).detach().cpu().numpy().astype(np.float32)


def rotate_volume(array: npt.ArrayLike, axial_deg: float, sagittal_deg: float) -> FloatArray:
    """``clamp(rotate_object(volume, axial, sagittal), min=0)`` (cubic spline; overshoot clamped)."""
    import torch
    from pytomography.utils.cardiac_spect import rotate_object

    rotated = rotate_object(
        torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32)), axial_deg, sagittal_deg
    )
    return torch.clamp(rotated, min=0).detach().cpu().numpy().astype(np.float32)


def apply_circular_mask(array: npt.ArrayLike, radius: int) -> FloatArray:
    """``cardiac_spect.masking``: zero outside three cylinders of ``radius`` voxels about the centre."""
    from pytomography.utils.cardiac_spect import masking

    if radius <= 0:
        raise ValueError("The circular mask radius must be positive")
    with _quiet_copy_warning():
        masked = masking(_to_tensor(array), int(radius))
    return masked.detach().cpu().numpy().astype(np.float32)


def axial_rotated_reference(array: npt.ArrayLike, estimate: AngleEstimate, axial_deg: float) -> FloatArray:
    """The x–z slice (rows x, columns z) through the centre of the shifted, axially rotated volume.

    This is the plane where the sagittal angle acts, so the UI draws the sagittal arrow on it.
    """
    shifted = shift_volume(array, estimate.shifts)
    rotated = rotate_volume(shifted, axial_deg, 0.0)
    return np.ascontiguousarray(rotated[:, rotated.shape[1] // 2, :])


def reorient(volume: VolumeData, estimate: AngleEstimate, params: ReorientationParams) -> ReorientationResult:
    """Applies the centring shift and the final angles, as the tutorial (``permute(2, 1, 0)`` at the end).

    The reoriented volume gets an axis-aligned grid in the ``"scanner"`` frame centred at the origin (approved
    option (a)); every shift and angle is kept in the result for the manifest.

    Args:
        volume: The (cropped) volume ``[x, y, z]``.
        estimate: Automatic shifts and angles.
        params: Manual adjustments and the optional circular mask.

    Returns:
        ReorientationResult: The reoriented volume (and its circularly masked version, if requested).
    """
    voxel = volume.grid.voxel_size_mm
    if max(voxel) - min(voxel) > 0.01 * max(voxel):
        logger.warning("Anisotropic voxels %s: rotations in index space distort the geometry", voxel)
    axial, sagittal = final_angles(estimate, params)
    shifted = shift_volume(volume.array, estimate.shifts)
    rotated = rotate_volume(shifted, axial, sagittal)
    reoriented = np.ascontiguousarray(np.transpose(rotated, (2, 1, 0)))
    grid = ObjectGrid((voxel[2], voxel[1], voxel[0]), reoriented.shape, (0.0, 0.0, 0.0), "scanner")  # type: ignore[arg-type]
    description = f"Reoriented (axial {axial:.2f}, sagittal {sagittal:.2f} deg)"
    result_volume = VolumeData(reoriented, grid, volume.units, description, "reoriented")
    masked = None
    if params.circular_mask_radius:
        masked = VolumeData(
            apply_circular_mask(reoriented, params.circular_mask_radius),
            grid,
            volume.units,
            f"{description}, circular mask r={params.circular_mask_radius}",
            "reoriented",
        )
    logger.info(
        "Reoriented with shift_object(-tx, -ty, -tz) = (%.3f, %.3f, %.3f), rotate_object(%.3f, %.3f) "
        "[automatic %.3f, %.3f; manual axial %s, sagittal %s], permute(2, 1, 0) -> %s%s",
        *(-s for s in estimate.shifts),
        axial,
        sagittal,
        estimate.axial_deg,
        estimate.sagittal_deg,
        _manual_text(params.axial_override_deg, params.axial_delta_deg),
        _manual_text(params.sagittal_override_deg, params.sagittal_delta_deg),
        reoriented.shape,
        f", circular mask radius {params.circular_mask_radius}" if masked is not None else "",
    )
    return ReorientationResult(result_volume, estimate, params, axial, sagittal, masked)


def _manual_text(override: float | None, delta: float) -> str:
    if override is not None:
        return f"override {override:.2f}"
    return f"delta {delta:+.2f}" if delta else "none"


# ============================================================================ cardiac views
ASNC_ORIENTATION: dict[str, dict[str, str]] = {
    "sa": {
        "order": "apex -> base",
        "top": "anterior",
        "bottom": "inferior",
        "left": "septal",
        "right": "lateral",
    },
    "vla": {
        "order": "septal -> lateral",
        "top": "anterior",
        "bottom": "inferior",
        "left": "base",
        "right": "apex",
    },
    "hla": {
        "order": "inferior -> anterior",
        "top": "apex",
        "bottom": "base",
        "left": "septal",
        "right": "lateral",
    },
}
"""ASNC display convention of each stack (slice order and image edges)."""


def cardiac_views(volume: VolumeData) -> CardiacViews:
    """SA / VLA / HLA stacks of a reoriented volume in the ASNC display convention.

    After :func:`reorient` (``rotate_object`` brings the apex to −x, then ``permute(2, 1, 0)``) the axes of
    ``t[a0, a1, a2]`` are, for a normally oriented heart: a0 inferior -> anterior (the rotated patient superior),
    a1 lateral -> septal (the in-plane perpendicular to the long axis, towards the patient's right) and a2
    apex -> base. Hence (verified with anterior, septal and apical markers on the phantom):

    * ``sa[k]  = t[::-1, ::-1, k]``: apex -> base; anterior up, septum left;
    * ``vla[i] = t[::-1, n1 - 1 - i, ::-1]``: septal -> lateral; anterior up, apex right;
    * ``hla[j] = t[j, ::-1, :].T``: inferior -> anterior; apex up, septum left.

    The tutorial's ``flip(t[:, j, :], (0, 1))`` (called HLA there) is the ASNC VLA and its ``flip(t[i], 0).T``
    (called VLA) is the ASNC HLA; its SA has the septum on the right.

    Args:
        volume: The reoriented volume.

    Returns:
        CardiacViews: The three stacks with their pixel sizes, slice spacings and orientation labels.
    """
    t = volume.array
    v0, v1, v2 = volume.grid.voxel_size_mm
    sa = np.ascontiguousarray(np.moveaxis(t[::-1, ::-1, :], 2, 0))
    vla = np.ascontiguousarray(np.moveaxis(t[::-1, ::-1, ::-1], 1, 0))
    hla = np.ascontiguousarray(np.transpose(t[:, ::-1, :], (0, 2, 1)))
    return CardiacViews(
        sa=sa,
        hla=hla,
        vla=vla,
        pixel_size_mm={"sa": (v0, v1), "vla": (v0, v2), "hla": (v2, v1)},
        slice_spacing_mm={"sa": v2, "vla": v1, "hla": v0},
        orientation={name: dict(labels) for name, labels in ASNC_ORIENTATION.items()},
    )
