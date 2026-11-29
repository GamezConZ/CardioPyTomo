"""Display geometry of volumes (Qt-free): radiological planes, pixel <-> voxel mapping and arrow angles.

Volumes are ``[x, y, z]`` with PyTomography's index axes (x patient left, y posterior, z superior). The planes use
the radiological convention validated on real Mediso data (CLAUDE.md §8):

* axial: rows y (anterior at the top), columns x (patient's right on the left of the screen);
* coronal: rows z (superior at the top), columns x (right on the left);
* sagittal: rows z (superior at the top), columns y (anterior on the left).

A plane image is the *natural slice* (``volume[:, :, k]`` etc., remaining axes in ascending order) transposed
and/or flipped. The apex arrow of the reorientation step is defined on the natural slice (rows = lower axis,
columns = higher axis, ``plot_arrow``'s clockwise-from-up angle, the verified ``rotate_object`` convention), so
:func:`arrow_angle_from_display` and :func:`display_direction_from_arrow_angle` convert between what the user
drags on screen and the angle given to ``rotate_object``, whatever the display orientation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from cardiopytomo.core.models import CropBox


@dataclass(frozen=True, slots=True)
class PlaneSpec:
    """How a 3D array is shown as a stack of 2D images ``[slice, row, col]``.

    Attributes:
        name: Plane name.
        slice_axis: Array axis indexed by the slice number.
        row_axis: Array axis along the image rows.
        row_flip: Rows run against ``row_axis`` (row 0 is its last index).
        col_axis: Array axis along the image columns.
        col_flip: Columns run against ``col_axis``.
        labels: Edge labels (top, bottom, left, right).
        slice_labels: Labels of the low and high ends of the slice axis.
    """

    name: str
    slice_axis: int
    row_axis: int
    row_flip: bool
    col_axis: int
    col_flip: bool
    labels: tuple[str, str, str, str] = ("", "", "", "")
    slice_labels: tuple[str, str] = ("", "")

    def __post_init__(self) -> None:
        if sorted((self.slice_axis, self.row_axis, self.col_axis)) != [0, 1, 2]:
            raise ValueError(f"Plane {self.name}: the three axes must be 0, 1 and 2")

    @property
    def natural_axes(self) -> tuple[int, int]:
        """The two in-plane axes in ascending order (rows and columns of the natural slice)."""
        a, b = sorted((self.row_axis, self.col_axis))
        return a, b


AXIAL = PlaneSpec("axial", 2, 1, False, 0, False, ("A", "P", "R", "L"), ("I", "S"))
CORONAL = PlaneSpec("coronal", 1, 2, True, 0, False, ("S", "I", "R", "L"), ("A", "P"))
SAGITTAL = PlaneSpec("sagittal", 0, 2, True, 1, False, ("S", "I", "A", "P"), ("R", "L"))
STACK = PlaneSpec("stack", 0, 1, False, 2, False)
"""A ``[slice, row, col]`` stack shown as is (cardiac views, single images)."""
PLANES: dict[str, PlaneSpec] = {spec.name: spec for spec in (AXIAL, CORONAL, SAGITTAL)}


def stack_spec(labels: tuple[str, str, str, str], slice_labels: tuple[str, str] = ("", "")) -> PlaneSpec:
    """A :data:`STACK` spec with edge labels (e.g. ASNC labels of a cardiac view)."""
    return replace(STACK, labels=labels, slice_labels=slice_labels)


def plane_shape(spec: PlaneSpec, volume_shape: tuple[int, ...]) -> tuple[int, int, int]:
    """(n_slices, rows, cols) of a plane."""
    return (volume_shape[spec.slice_axis], volume_shape[spec.row_axis], volume_shape[spec.col_axis])


def plane_image(volume: npt.NDArray, spec: PlaneSpec, index: int) -> npt.NDArray:
    """The 2D image ``[row, col]`` of slice ``index`` (a view of ``volume`` when possible)."""
    selector: list[int | slice] = [slice(None)] * 3
    selector[spec.slice_axis] = index
    image = volume[tuple(selector)]
    if spec.row_axis != spec.natural_axes[0]:
        image = image.T
    if spec.row_flip:
        image = image[::-1, :]
    if spec.col_flip:
        image = image[:, ::-1]
    return image


def plane_stack(volume: npt.NDArray, spec: PlaneSpec) -> npt.NDArray:
    """The whole plane as ``[slice, row, col]`` (a view of ``volume``)."""
    stack = np.transpose(volume, (spec.slice_axis, spec.row_axis, spec.col_axis))
    if spec.row_flip:
        stack = stack[:, ::-1, :]
    if spec.col_flip:
        stack = stack[:, :, ::-1]
    return stack


def _to_axis(index: float, size: int, flip: bool) -> float:
    return size - 1 - index if flip else index


def display_to_voxel(
    spec: PlaneSpec, volume_shape: tuple[int, ...], slice_index: float, row: float, col: float
) -> tuple[float, float, float]:
    """Voxel index (x, y, z) of a display position (slice, row, col); floats are kept (pixel centres at .0)."""
    voxel = [0.0, 0.0, 0.0]
    voxel[spec.slice_axis] = slice_index
    voxel[spec.row_axis] = _to_axis(row, volume_shape[spec.row_axis], spec.row_flip)
    voxel[spec.col_axis] = _to_axis(col, volume_shape[spec.col_axis], spec.col_flip)
    return (voxel[0], voxel[1], voxel[2])


def voxel_to_display(
    spec: PlaneSpec, volume_shape: tuple[int, ...], voxel: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Display position (slice, row, col) of a voxel index (x, y, z)."""
    return (
        voxel[spec.slice_axis],
        _to_axis(voxel[spec.row_axis], volume_shape[spec.row_axis], spec.row_flip),
        _to_axis(voxel[spec.col_axis], volume_shape[spec.col_axis], spec.col_flip),
    )


def pixel_size_mm(spec: PlaneSpec, voxel_size_mm: tuple[float, float, float]) -> tuple[float, float]:
    """(row, col) pixel size of the plane."""
    return (voxel_size_mm[spec.row_axis], voxel_size_mm[spec.col_axis])


def slice_spacing_mm(spec: PlaneSpec, voxel_size_mm: tuple[float, float, float]) -> float:
    """Distance between slices of the plane."""
    return voxel_size_mm[spec.slice_axis]


# ============================================================================ crop boxes
def _range_to_axis(lo: int, hi: int, size: int, flip: bool) -> tuple[int, int]:
    return (size - hi, size - lo) if flip else (lo, hi)


def crop_to_display(
    spec: PlaneSpec, volume_shape: tuple[int, ...], box: CropBox
) -> tuple[tuple[int, int], ...]:
    """Half-open (rows, cols) ranges of a crop box on the plane's images."""
    bounds = box.bounds()
    rows = _range_to_axis(*bounds[spec.row_axis], volume_shape[spec.row_axis], spec.row_flip)
    cols = _range_to_axis(*bounds[spec.col_axis], volume_shape[spec.col_axis], spec.col_flip)
    return rows, cols


def display_to_crop(
    spec: PlaneSpec, volume_shape: tuple[int, ...], box: CropBox, rows: tuple[int, int], cols: tuple[int, int]
) -> CropBox:
    """``box`` with the plane's two in-plane ranges replaced by the given display (rows, cols) ranges."""
    bounds = list(box.bounds())
    bounds[spec.row_axis] = _range_to_axis(*rows, volume_shape[spec.row_axis], spec.row_flip)
    bounds[spec.col_axis] = _range_to_axis(*cols, volume_shape[spec.col_axis], spec.col_flip)
    new = CropBox(*bounds)
    new.validate(tuple(volume_shape[:3]))  # type: ignore[arg-type]
    return new


# ============================================================================ apex arrow
def _natural_from_display(spec: PlaneSpec, drow: float, dcol: float) -> tuple[float, float]:
    delta = {
        spec.row_axis: -drow if spec.row_flip else drow,
        spec.col_axis: -dcol if spec.col_flip else dcol,
    }
    first, second = spec.natural_axes
    return delta[first], delta[second]


def _display_from_natural(spec: PlaneSpec, dr: float, dc: float) -> tuple[float, float]:
    first, second = spec.natural_axes
    delta = {first: dr, second: dc}
    drow = delta[spec.row_axis]
    dcol = delta[spec.col_axis]
    return (-drow if spec.row_flip else drow, -dcol if spec.col_flip else dcol)


def arrow_angle_from_display(spec: PlaneSpec, drow: float, dcol: float) -> float:
    """``rotate_object`` angle (clockwise from up on the natural slice) of a vector dragged on screen.

    Args:
        spec: The plane shown.
        drow: Vector along the screen rows (downwards positive).
        dcol: Vector along the screen columns (rightwards positive).

    Returns:
        float: Degrees in [0, 360).
    """
    dr, dc = _natural_from_display(spec, drow, dcol)
    return math.degrees(math.atan2(dc, -dr)) % 360.0


def display_direction_from_arrow_angle(spec: PlaneSpec, angle_deg: float) -> tuple[float, float]:
    """Unit screen vector (drow, dcol) of an arrow with ``rotate_object`` angle ``angle_deg``."""
    a = math.radians(angle_deg)
    return _display_from_natural(spec, -math.cos(a), math.sin(a))


def arrow_origin_display(spec: PlaneSpec, volume_shape: tuple[int, ...]) -> tuple[float, float]:
    """Screen (row, col) pixel of ``plot_arrow``'s origin, the natural slice's ``(N0 // 2, N1 // 2)``."""
    first, second = spec.natural_axes
    natural = {first: volume_shape[first] // 2, second: volume_shape[second] // 2}
    return (
        _to_axis(natural[spec.row_axis], volume_shape[spec.row_axis], spec.row_flip),
        _to_axis(natural[spec.col_axis], volume_shape[spec.col_axis], spec.col_flip),
    )


# ============================================================================ visual smoothing (display only)
def upsample_for_display(image: npt.ArrayLike, factor: int = 4, order: int = 3) -> npt.NDArray[np.float32]:
    """Bicubic upsampling of a 2D image for display only (screen and mosaic, never quantitative exports).

    The result covers exactly the same extent: pixel edges stay aligned (``grid_mode``), so a viewer that scales
    it by ``1 / factor`` keeps every overlay in place. Values are clipped to the input range (no spline overshoot).

    Args:
        image: 2D image.
        factor: Integer upsampling factor (1 returns a float32 copy).
        order: Spline order (3 = cubic).

    Returns:
        npt.NDArray[np.float32]: ``[rows * factor, cols * factor]``.
    """
    from scipy import ndimage

    data = np.asarray(image, dtype=np.float32)
    if factor <= 1:
        return data.copy()
    zoomed = ndimage.zoom(data, factor, order=order, mode="nearest", grid_mode=True)
    return np.clip(zoomed, float(data.min()), float(data.max())).astype(np.float32)


def default_window(array: npt.ArrayLike, percentile: float = 99.5) -> tuple[float, float]:
    """Default display window: from min(0, minimum) to the ``percentile`` of the positive values.

    A small, very hot extracardiac focus (gallbladder, bowel: several times the myocardium) would otherwise take
    the whole colour scale; the window/level and the reset button always allow the full range.
    """
    values = np.asarray(array, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    low = float(min(0.0, values.min()))
    positive = values[values > 0]
    high = float(np.percentile(positive, percentile)) if positive.size else float(values.max())
    return (low, high if high > low else low + 1.0)


# ============================================================================ review strip
@dataclass(frozen=True, slots=True)
class StripTile:
    """One slice of a strip: its index in the stack, its label and its place in the composite image (pixels)."""

    index: int
    label: str
    x0: int
    width: int
    height: int


def informative_indices(stack: npt.ArrayLike, count: int) -> list[int]:
    """``count`` evenly spaced slices over those whose maximum exceeds half the stack's maximum (the ventricle)."""
    data = np.asarray(stack)
    peaks = data.reshape(data.shape[0], -1).max(axis=1)
    useful = np.flatnonzero(peaks > 0.5 * peaks.max()) if peaks.max() > 0 else np.arange(data.shape[0])
    if useful.size == 0:
        useful = np.arange(data.shape[0])
    return sorted({int(i) for i in np.linspace(useful[0], useful[-1], max(count, 1)).round()})


def strip_range(indices: list[int]) -> tuple[int, int, int]:
    """(first, last, step) that reproduces evenly spaced ``indices`` (0-based, last inclusive)."""
    if len(indices) < 2:
        return (indices[0], indices[0], 1) if indices else (0, 0, 1)
    step = max(1, round((indices[-1] - indices[0]) / (len(indices) - 1)))
    return indices[0], indices[-1], step


def strip_indices(n_slices: int, first: int, last: int, step: int) -> list[int]:
    """Slices ``first, first + step, ... <= last`` clipped to ``[0, n_slices)`` (0-based, last inclusive)."""
    first, last = max(0, min(first, n_slices - 1)), max(0, min(last, n_slices - 1))
    if last < first:
        first, last = last, first
    return list(range(first, last + 1, max(1, int(step))))


def cardiac_strip(
    stack: npt.ArrayLike, indices: list[int], name: str, *, smooth_factor: int = 1
) -> tuple[npt.NDArray[np.float32], list[StripTile]]:
    """Slices of a stack side by side, without gaps, and the tiles to label them (``"6 EJEC"``, 1-based).

    Args:
        stack: ``[n, rows, cols]`` slices (e.g. ``CardiacViews.sa``).
        indices: Slices to show (0-based).
        name: Axis name for the labels (``"EJEC"``, ``"ELV"``, ``"ELH"``).
        smooth_factor: Display upsampling of each tile (1: none); tiles are smoothed separately, never across
            their borders. Tile geometry is always given in original pixels.

    Returns:
        tuple[npt.NDArray[np.float32], list[StripTile]]: Composite ``[rows * f, cols * len(indices) * f]`` and
        the tiles.
    """
    data = np.asarray(stack, dtype=np.float32)
    rows, cols = data.shape[1], data.shape[2]
    parts, tiles = [], []
    for position, index in enumerate(indices):
        tile = data[index]
        parts.append(upsample_for_display(tile, smooth_factor) if smooth_factor > 1 else tile)
        tiles.append(StripTile(index, f"{index + 1} {name}", position * cols, cols, rows))
    if not parts:
        return np.zeros((rows, 0), np.float32), []
    return np.ascontiguousarray(np.concatenate(parts, axis=1)), tiles


# ============================================================================ projections (step 1 QC)
def acquisition_order(
    angles_deg: npt.ArrayLike,
    start_angles_deg: tuple[float, ...],
    step_deg: float,
    views_per_detector: int,
    direction: str,
) -> npt.NDArray[np.int64]:
    """Indices of β-sorted views in acquisition order (each detector's views in turn).

    Falls back to the β order when the header's orbit does not match the views (e.g. a registered Siemens file).
    """
    from cardiopytomo.core.dicom_loader import nm_view_angles

    angles = np.asarray(angles_deg, dtype=np.float64)
    order = np.arange(angles.size)
    try:
        expected = np.concatenate(
            [nm_view_angles(start, step_deg, views_per_detector, direction) for start in start_angles_deg]
        )
    except ValueError:
        return order
    if expected.size != angles.size:
        return order
    distance = np.abs((expected[:, None] - angles[None, :] + 180.0) % 360.0 - 180.0)
    mapping = distance.argmin(axis=1)
    tolerance = max(abs(step_deg) / 2, 1e-3)
    if (
        len(set(mapping.tolist())) != angles.size
        or distance[np.arange(angles.size), mapping].max() > tolerance
    ):
        return order
    return mapping.astype(np.int64)


def projection_stack(projections: npt.ArrayLike, order: npt.ArrayLike | None = None) -> npt.NDArray:
    """Projections ``[θ, r, z]`` as images ``[view, row, col]``: head at the top (z reversed), r to the right."""
    data = np.asarray(projections)
    if order is not None:
        data = data[np.asarray(order)]
    return np.transpose(data, (0, 2, 1))[:, ::-1, :]


def sinogram_stack(projections: npt.ArrayLike, order: npt.ArrayLike | None = None) -> npt.NDArray:
    """Sinograms ``[projection row (head first), view, r]`` of projections ``[θ, r, z]``."""
    data = np.asarray(projections)
    if order is not None:
        data = data[np.asarray(order)]
    return np.transpose(data, (2, 0, 1))[::-1]
