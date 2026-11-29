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
