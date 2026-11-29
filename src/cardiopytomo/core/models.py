"""State dataclasses: study, reconstruction, crop, mask, reorientation and audit trail.

Conventions:

* Volumes are ``numpy.ndarray`` float32 with axes (x, y, z) and voxel sizes in mm. ``torch.Tensor`` objects only
  live inside the PyTomography wrappers.
* Projections are float32 ``[W, θ, r, z]`` (every energy window), views sorted by β as PyTomography does.
* Parameter classes are frozen and convert to plain dicts (:func:`to_dict`) and back (:func:`from_dict`), which is
  how the audit manifest stores them and how a JSON recipe is replayed.
"""

from __future__ import annotations

import dataclasses
import json
import types
from dataclasses import dataclass, field
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np
import numpy.typing as npt

from cardiopytomo import config

FloatArray = npt.NDArray[np.float32]
T = TypeVar("T")

LOADER_PYTOMOGRAPHY = "pytomography"
LOADER_FALLBACK = "fallback"
COLLIMATOR_PRESET = "preset"
COLLIMATOR_MANUAL = "manual"
COLLIMATOR_NONE = "none"


# ============================================================================ dict conversion
def to_dict(obj: Any) -> dict[str, Any]:
    """Converts a parameter dataclass (nested ones included) to a JSON-ready dict.

    Args:
        obj: A dataclass instance.

    Returns:
        dict[str, Any]: Its fields; tuples become lists when serialised to JSON.
    """
    return dataclasses.asdict(obj)


def _coerce(tp: Any, value: Any) -> Any:
    """Converts a JSON value back to the annotated type ``tp`` (dataclasses, tuples, optionals, scalars)."""
    if value is None:
        return None
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        options = [arg for arg in get_args(tp) if arg is not type(None)]
        return _coerce(options[0], value) if len(options) == 1 else value
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return from_dict(tp, value)
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], item) for item in value)
        return tuple(_coerce(arg, item) for arg, item in zip(args, value, strict=True))
    if tp in (float, int, str, bool):
        return tp(value)
    return value


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Rebuilds a parameter dataclass from :func:`to_dict` output (e.g. read from a JSON recipe).

    Args:
        cls: The dataclass type.
        data: Its fields; unknown keys are ignored and missing ones take their defaults.

    Returns:
        T: The instance.
    """
    hints = get_type_hints(cls)
    kwargs = {
        f.name: _coerce(hints[f.name], data[f.name])
        for f in dataclasses.fields(cls)  # type: ignore[arg-type]
        if f.init and f.name in data
    }
    return cls(**kwargs)


# ============================================================================ geometry
@dataclass(frozen=True, slots=True)
class ObjectGrid:
    """A 3D voxel grid placed in space: voxel (i, j, k) is at ``centre + ((i, j, k) - (shape - 1) / 2) * voxel``.

    Attributes:
        voxel_size_mm: Voxel size along x, y and z, in mm.
        shape: Number of voxels (Lx, Ly, Lz).
        centre_mm: Position of the grid's centre, in LPS mm.
        frame: ``"patient"`` (placed in the patient, from the file's geometry) or ``"scanner"`` (only relative to
            the scanner: no patient geometry was available, or the volume was reoriented).
    """

    voxel_size_mm: tuple[float, float, float]
    shape: tuple[int, int, int]
    centre_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    frame: str = "scanner"

    def affine(self) -> npt.NDArray[np.float64]:
        """The 4 x 4 matrix from voxel index (i, j, k) to LPS mm (axis-aligned)."""
        voxel = np.asarray(self.voxel_size_mm, dtype=np.float64)
        origin = np.asarray(self.centre_mm, dtype=np.float64) - (np.asarray(self.shape) - 1) / 2 * voxel
        matrix = np.diag([*voxel, 1.0])
        matrix[:3, 3] = origin
        return matrix

    def cropped(self, box: CropBox) -> ObjectGrid:
        """The grid of the sub-volume ``box`` (same voxel size, centre moved to the box's centre)."""
        box.validate(self.shape)
        centre = tuple(
            c + ((lo + hi - 1) / 2 - (n - 1) / 2) * d
            for c, (lo, hi), n, d in zip(
                self.centre_mm, box.bounds(), self.shape, self.voxel_size_mm, strict=True
            )
        )
        return ObjectGrid(self.voxel_size_mm, box.shape, centre, self.frame)  # type: ignore[arg-type]

    def to_object_meta(self, *, spect: bool = False, units: str = "counts") -> Any:
        """PyTomography object metadata for this grid.

        Args:
            spect: Build a :class:`SPECTObjectMeta` (needed to reconstruct; requires Lx == Ly) instead of a plain
                :class:`ObjectMeta` (enough for the writers, any shape).
            units: Units of the values.

        Returns:
            ObjectMeta | SPECTObjectMeta: The metadata.
        """
        from pytomography.metadata import ObjectMeta
        from pytomography.metadata.SPECT import SPECTObjectMeta

        if spect:
            return SPECTObjectMeta(
                self.voxel_size_mm, self.shape, self.centre_mm, frame=self.frame, units=units
            )
        return ObjectMeta(
            self.voxel_size_mm, self.shape, self.centre_mm, frame=self.frame, units=units, modality="NM"
        )

    @classmethod
    def from_object_meta(cls, meta: Any) -> ObjectGrid:
        """The grid of PyTomography object metadata."""
        return cls(
            tuple(float(d) for d in meta.dr),  # type: ignore[arg-type]
            tuple(int(n) for n in meta.shape),  # type: ignore[arg-type]
            tuple(float(c) for c in meta.centre),  # type: ignore[arg-type]
            str(meta.frame),
        )


@dataclass(frozen=True, slots=True, eq=False)
class ProjectionGeometry:
    """Where every projection was acquired, in PyTomography's convention (views sorted by β).

    Attributes:
        angles_deg: β of every view, in degrees (β = 0: detector anterior; β = 90: patient's right).
        radii_mm: Distance from the rotation axis to the detector face of every view, in mm.
        pixel_size_mm: (dr, dz), the projection pixel size in mm.
        shape: (n_views, Lr, Lz).
        radii_source: ``"header"`` or ``"filled"`` (replaced because the file had none or they were <= 0).
    """

    angles_deg: npt.NDArray[np.float64]
    radii_mm: npt.NDArray[np.float64]
    pixel_size_mm: tuple[float, float]
    shape: tuple[int, int, int]
    radii_source: str = "header"

    @property
    def n_views(self) -> int:
        """Number of views."""
        return int(self.shape[0])

    def to_proj_meta(self, radii_mm: npt.ArrayLike | None = None, **kwargs: Any) -> Any:
        """PyTomography projection metadata (one energy window).

        Args:
            radii_mm: Radii to use instead of :attr:`radii_mm` (e.g. a manual radius of rotation).
            **kwargs: Passed to :class:`SPECTProjMeta` (``energy_windows``, ``nuclide``, ``frame_duration``...).

        Returns:
            SPECTProjMeta: The metadata.
        """
        from pytomography.metadata.SPECT import SPECTProjMeta

        radii = self.radii_mm if radii_mm is None else np.asarray(radii_mm, dtype=np.float64)
        return SPECTProjMeta(
            (self.shape[1], self.shape[2]),
            self.pixel_size_mm,
            np.asarray(self.angles_deg, dtype=np.float64),
            np.asarray(radii, dtype=np.float64),
            **kwargs,
        )


@dataclass(frozen=True, slots=True)
class ProjectionOrientation:
    """How the fallback reader turns DICOM frames (rows, columns) into PyTomography's (r, z) without an IOP.

    Attributes:
        flip_r: Reverse the columns, so that r grows along (cos β, −sin β, 0).
        flip_z: Reverse the rows, so that z runs foot to head (True when row 0 is cranial).
    """

    flip_r: bool = config.DEFAULT_FLIP_R
    flip_z: bool = config.DEFAULT_FLIP_Z


# ============================================================================ acquisition
@dataclass(frozen=True, slots=True)
class EnergyWindowInfo:
    """An energy window: its name, (lower, upper) ranges in keV, and the photon energy it stands for."""

    name: str
    ranges_kev: tuple[tuple[float, float], ...]
    photon_energy_kev: float


@dataclass(frozen=True, slots=True)
class PatientPosition:
    """The patient's position as the DICOM header states it.

    Attributes:
        code: ``"FFS"``, ``"HFS"``, ``"FFP"``... or None when the file does not say.
        gantry_relationship: e.g. ``"feet-first"`` (0054,0414).
        orientation: e.g. ``"recumbent"`` (0054,0410).
        orientation_modifier: e.g. ``"supine"`` (0054,0412).
        source: Which tags gave the code.
    """

    code: str | None
    gantry_relationship: str | None = None
    orientation: str | None = None
    orientation_modifier: str | None = None
    source: str = ""


@dataclass(frozen=True, slots=True)
class AcquisitionInfo:
    """Technical facts of a SPECT acquisition. No patient identifiers: only an anonymised ID and the file hash."""

    manufacturer: str
    model: str
    modality: str
    image_type: tuple[str, ...]
    nuclide: str | None
    energy_windows: tuple[EnergyWindowInfo, ...]
    rows: int
    columns: int
    n_frames: int
    pixel_spacing_mm: tuple[float, float]
    zoom_factor: tuple[float, ...] | None
    n_detectors_header: int | None
    detector_ids: tuple[int, ...]
    views_per_detector: int
    start_angles_deg: tuple[float, ...]
    angular_step_deg: float
    scan_arc_deg: float | None
    rotation_direction: str
    detector_motion: str | None
    radial_positions_mm: tuple[float, ...]
    collimator_name: str | None
    collimator_type: str | None
    patient_position: PatientPosition
    frame_duration_s: float | None
    acquisition_start: str | None
    anonymized_id: str
    source_name: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class IntensityStats:
    """Intensity statistics computed from the real pixel array (never from LargestImagePixelValue)."""

    minimum: float
    maximum: float
    mean: float
    total: float
    p99: float
    header_largest_value: float | None = None

    @property
    def header_mismatch(self) -> bool:
        """True when the header's LargestImagePixelValue disagrees with the real maximum."""
        return self.header_largest_value is not None and not np.isclose(
            self.header_largest_value, self.maximum
        )

    @classmethod
    def from_array(cls, array: npt.ArrayLike, header_largest_value: float | None = None) -> IntensityStats:
        """Statistics of an array."""
        values = np.asarray(array, dtype=np.float64)
        return cls(
            minimum=float(values.min()),
            maximum=float(values.max()),
            mean=float(values.mean()),
            total=float(values.sum()),
            p99=float(np.percentile(values, 99)),
            header_largest_value=header_largest_value,
        )


@dataclass(slots=True)
class LoadReport:
    """How a file was read: the reader used, why, and every value completed or assumed (for the manifest)."""

    reader: str = LOADER_PYTOMOGRAPHY
    reasons: list[str] = field(default_factory=list)
    filled: dict[str, str] = field(default_factory=dict)
    assumed: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return dataclasses.asdict(self)


# ============================================================================ data
@dataclass(slots=True, eq=False)
class ProjectionStudy:
    """SPECT projections ready to reconstruct, with their geometry, acquisition facts and loading report.

    Attributes:
        projections: ``[W, θ, r, z]`` float32 counts, every energy window, views sorted by β.
        geometry: Angles, radii and pixel size.
        grid: The reconstruction grid (Lx = Ly = Lr, Lz).
        acquisition: Technical metadata.
        stats: Intensity statistics of the raw pixel data.
        report: Loading report.
        orientation: Row/column convention assumed by the fallback reader; None when the file's
            ImageOrientationPatient placed the data (PyTomography's reader) or for synthetic data.
    """

    projections: FloatArray
    geometry: ProjectionGeometry
    grid: ObjectGrid
    acquisition: AcquisitionInfo
    stats: IntensityStats
    report: LoadReport
    orientation: ProjectionOrientation | None = None

    @property
    def n_windows(self) -> int:
        """Number of energy windows."""
        return int(self.projections.shape[0])

    def window(self, index: int) -> FloatArray:
        """Projections ``[θ, r, z]`` of one energy window."""
        if not 0 <= index < self.n_windows:
            raise IndexError(f"Energy window {index} does not exist ({self.n_windows} windows)")
        return self.projections[index]

    def sinogram(self, window: int, z_index: int) -> FloatArray:
        """Sinogram ``[θ, r]`` of one projection row, for visual QC."""
        return self.window(window)[:, :, z_index]


@dataclass(slots=True, eq=False)
class VolumeData:
    """A 3D image ``[x, y, z]`` (float32) on its grid.

    Attributes:
        array: The values.
        grid: Voxel size, shape and placement.
        units: Units of the values.
        description: Human-readable description (series description on export).
        source: ``"reconstruction"``, ``"file"``, ``"phantom"``, ``"cropped"`` or ``"reoriented"``.
    """

    array: FloatArray
    grid: ObjectGrid
    units: str = "counts"
    description: str = ""
    source: str = "reconstruction"

    def __post_init__(self) -> None:
        self.array = np.ascontiguousarray(self.array, dtype=np.float32)
        if tuple(self.array.shape) != tuple(self.grid.shape):
            raise ValueError(f"Array shape {self.array.shape} does not match grid shape {self.grid.shape}")

    @property
    def stats(self) -> IntensityStats:
        """Intensity statistics."""
        return IntensityStats.from_array(self.array)


# ============================================================================ parameters
@dataclass(frozen=True, slots=True)
class ManualCollimator:
    """Explicit parallel-hole collimator for the manual PSF model (core/collimator.py).

    Attributes:
        hole_diameter_mm: Hole diameter D (across the flats for hexagonal holes).
        hole_length_mm: Hole length L.
        septal_thickness_mm: Septal thickness (recorded for traceability; the Gaussian model does not use it).
        material: Septal material for the NIST attenuation table (``"lead"`` or ``"tungsten"``).
        septal_mu_per_mm: Linear attenuation of the septa at the photon energy; None computes it from NIST.
        intrinsic_fwhm_140kev_mm: Detector intrinsic resolution (FWHM) at 140 keV, scaled as E^-1/2.
        label: Preset name, if it came from one.
    """

    hole_diameter_mm: float
    hole_length_mm: float
    septal_thickness_mm: float = 0.0
    material: str = "lead"
    septal_mu_per_mm: float | None = None
    intrinsic_fwhm_140kev_mm: float = 0.0
    label: str = ""

    @classmethod
    def from_preset(cls, name: str = config.DEFAULT_MANUAL_COLLIMATOR) -> ManualCollimator:
        """A collimator from :data:`config.MANUAL_COLLIMATOR_PRESETS`."""
        values = config.MANUAL_COLLIMATOR_PRESETS[name]
        return cls(
            hole_diameter_mm=float(values["hole_diameter_mm"]),
            hole_length_mm=float(values["hole_length_mm"]),
            septal_thickness_mm=float(values["septal_thickness_mm"]),
            material=str(values["material"]),
            intrinsic_fwhm_140kev_mm=float(values["intrinsic_fwhm_140kev_mm"]),
            label=name,
        )


@dataclass(frozen=True, slots=True)
class ReconstructionParams:
    """Everything that defines an OSEM reconstruction.

    Attributes:
        energy_window: Index of the photopeak window.
        collimator_mode: ``"preset"`` (``io.SPECT.collimator_psf``), ``"manual"`` (explicit model) or ``"none"``
            (no PSF modelling).
        collimator_code: Preset code for ``"preset"``.
        intrinsic_fwhm_140kev_mm: Intrinsic resolution added to the preset's geometric PSF (0: none, as in the
            tutorial).
        manual_collimator: The collimator for ``"manual"``.
        photon_energy_kev: Photon energy for the PSF and attenuation; None takes the window's.
        n_iters: OSEM iterations.
        n_subsets: OSEM subsets.
        postfilter_fwhm_mm: Gaussian post-filter FWHM in mm (0: none).
        ror_override_mm: Radius of rotation applied to every view instead of the study's radii (None: keep them).
        device: ``"cpu"`` or ``"cuda"``.
        attenuation_map_path: CT or μ-map for attenuation correction (None: no correction).
        scatter_lower_window: Index of the lower scatter window for DEW/TEW correction (None: no correction).
        scatter_upper_window: Index of the upper scatter window for TEW (None: DEW).
    """

    energy_window: int = config.DEFAULT_ENERGY_WINDOW
    collimator_mode: str = COLLIMATOR_PRESET
    collimator_code: str = config.DEFAULT_COLLIMATOR
    intrinsic_fwhm_140kev_mm: float = 0.0
    manual_collimator: ManualCollimator | None = None
    photon_energy_kev: float | None = None
    n_iters: int = config.DEFAULT_N_ITERS
    n_subsets: int = config.DEFAULT_N_SUBSETS
    postfilter_fwhm_mm: float = config.DEFAULT_POSTFILTER_FWHM_MM
    ror_override_mm: float | None = None
    device: str = "cpu"
    attenuation_map_path: str | None = None
    scatter_lower_window: int | None = None
    scatter_upper_window: int | None = None


@dataclass(frozen=True, slots=True)
class CropBox:
    """Half-open voxel bounds ``[lo, hi)`` along x, y and z (``recon[x0:x1, y0:y1, z0:z1]``)."""

    x: tuple[int, int]
    y: tuple[int, int]
    z: tuple[int, int]

    @classmethod
    def full(cls, shape: tuple[int, int, int]) -> CropBox:
        """The box covering the whole volume."""
        return cls((0, shape[0]), (0, shape[1]), (0, shape[2]))

    @classmethod
    def z_range(cls, shape: tuple[int, int, int], z0: int, z1: int) -> CropBox:
        """A crop along z only, as in the tutorial (``recon[:, :, z0:z1]``)."""
        return cls((0, shape[0]), (0, shape[1]), (z0, z1))

    def bounds(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """(x, y, z) bounds."""
        return (self.x, self.y, self.z)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the cropped volume."""
        return (self.x[1] - self.x[0], self.y[1] - self.y[0], self.z[1] - self.z[0])

    def slices(self) -> tuple[slice, slice, slice]:
        """Index slices."""
        return (slice(*self.x), slice(*self.y), slice(*self.z))

    def validate(self, shape: tuple[int, int, int]) -> None:
        """Raises ValueError unless ``0 <= lo < hi <= n`` along every axis of ``shape``."""
        for axis, (lo, hi), n in zip("xyz", self.bounds(), shape, strict=True):
            if not 0 <= lo < hi <= n:
                raise ValueError(f"Invalid crop along {axis}: [{lo}, {hi}) for size {n}")


@dataclass(frozen=True, slots=True)
class CropSuggestion:
    """An automatic crop around the heart and how it was found (``reorienter.suggest_crop``).

    Attributes:
        box: The suggested crop.
        candidate_voxels: Size of the heart candidate component.
        candidate_centre_vox: Its centre of mass (x, y, z) in voxels of the full volume.
        search_z: Half-open z range that was searched.
        threshold: Fraction of the search region's maximum used.
        margin: Voxels added around the candidate.
    """

    box: CropBox
    candidate_voxels: int
    candidate_centre_vox: tuple[float, float, float]
    search_z: tuple[int, int]
    threshold: float
    margin: int


@dataclass(frozen=True, slots=True)
class MaskParams:
    """Myocardial mask: ``lower * max < v < upper * max`` (``cardiac_spect.get_mask``).

    Attributes:
        lower: Lower threshold as a fraction of the (cropped) volume's maximum.
        upper: Upper threshold as a fraction of the maximum.
        largest_component: Keep only the largest 26-connected component (drops extracardiac fragments).
    """

    lower: float = config.DEFAULT_MASK_LOWER_THRESHOLD
    upper: float = config.DEFAULT_MASK_UPPER_THRESHOLD
    largest_component: bool = False


@dataclass(frozen=True, slots=True)
class AngleSearch:
    """Candidate angles ``linspace(minimum, maximum, steps)`` in degrees for ``get_angle``."""

    minimum: float
    maximum: float
    steps: int

    def values(self) -> npt.NDArray[np.float64]:
        """The candidate angles."""
        if self.steps < 2 or self.maximum <= self.minimum:
            raise ValueError(f"Invalid angle search {self}")
        return np.linspace(self.minimum, self.maximum, self.steps)


@dataclass(frozen=True, slots=True)
class ReorientationParams:
    """Everything that defines a cardiac reorientation.

    Final angles are ``override`` when given, else ``automatic + delta``.

    Attributes:
        method: ``"tutorial"`` or ``"principal_axis"`` (see core/reorienter.py).
        axial_slice: z index of the axial mask slice (tutorial method); None: the mask's centre of mass.
        sagittal_slice: x index of the sagittal mask slice (tutorial method); None: the mask's centre of mass.
        axial_search: Candidate axial angles (tutorial method).
        sagittal_search: Candidate sagittal angles (tutorial method).
        axial_delta_deg: Manual correction added to the automatic axial angle.
        sagittal_delta_deg: Manual correction added to the automatic sagittal angle.
        axial_override_deg: Manual axial angle replacing the automatic one.
        sagittal_override_deg: Manual sagittal angle replacing the automatic one.
        circular_mask_radius: Radius in voxels of ``cardiac_spect.masking`` (None: no circular mask).
    """

    method: str = config.DEFAULT_ANGLE_METHOD
    axial_slice: int | None = None
    sagittal_slice: int | None = None
    axial_search: AngleSearch = AngleSearch(*config.DEFAULT_AXIAL_ANGLE_SEARCH)
    sagittal_search: AngleSearch = AngleSearch(*config.DEFAULT_SAGITTAL_ANGLE_SEARCH)
    axial_delta_deg: float = 0.0
    sagittal_delta_deg: float = 0.0
    axial_override_deg: float | None = None
    sagittal_override_deg: float | None = None
    circular_mask_radius: int | None = None


# ============================================================================ results
@dataclass(slots=True, eq=False)
class ReconstructionResult:
    """An OSEM reconstruction and how it was made."""

    volume: VolumeData
    params: ReconstructionParams
    device: str
    elapsed_s: float
    photon_energy_kev: float
    radii_used_mm: tuple[float, float]
    psf: dict[str, Any]
    memory_estimate: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True, eq=False)
class AngleEstimate:
    """Automatic centring and angles, before manual adjustment.

    Attributes:
        method: How they were found.
        axial_deg: Angle for ``rotate_object`` about z (clockwise-from-up angle of the apex in the axial slice).
        sagittal_deg: Angle for ``rotate_object`` in the x–z plane after the axial rotation.
        shifts: (tx, ty, tz) in voxels, ``get_shift_values`` convention (centre minus centre of mass); the
            volume is moved with ``shift_object(volume, -tx, -ty, -tz)``.
        axial_slice: z index used for the axial slice.
        sagittal_slice: x index used for the sagittal slice.
        apex_direction: Unit vector (x, y, z) of the apex (principal-axis method).
        anisotropy: Ratio of the two largest eigenvalues of the mask (principal-axis method).
        reliable: False when the estimate should not be trusted without manual review.
        notes: Human-readable remarks.
    """

    method: str
    axial_deg: float
    sagittal_deg: float
    shifts: tuple[float, float, float]
    axial_slice: int | None = None
    sagittal_slice: int | None = None
    apex_direction: tuple[float, float, float] | None = None
    anisotropy: float | None = None
    reliable: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return dataclasses.asdict(self)


@dataclass(slots=True, eq=False)
class ReorientationResult:
    """A reoriented volume (axes after ``permute(2, 1, 0)``) and the exact transforms applied."""

    volume: VolumeData
    estimate: AngleEstimate
    params: ReorientationParams
    axial_deg: float
    sagittal_deg: float
    masked: VolumeData | None = None


@dataclass(slots=True, eq=False)
class CardiacViews:
    """Short-axis, vertical and horizontal long-axis slice stacks ``[n, rows, cols]`` (ASNC convention).

    Attributes:
        sa: Short-axis slices.
        hla: Horizontal long-axis slices.
        vla: Vertical long-axis slices.
        pixel_size_mm: In-plane (row, col) pixel size of each stack, keyed by ``"sa"``, ``"hla"``, ``"vla"``.
        slice_spacing_mm: Distance between slices of each stack.
        orientation: Slice order and image-edge labels of each stack (``reorienter.ASNC_ORIENTATION``).
    """

    sa: FloatArray
    hla: FloatArray
    vla: FloatArray
    pixel_size_mm: dict[str, tuple[float, float]]
    slice_spacing_mm: dict[str, float]
    orientation: dict[str, dict[str, str]] = field(default_factory=dict)

    def stacks(self) -> dict[str, FloatArray]:
        """The three stacks by name."""
        return {"sa": self.sa, "vla": self.vla, "hla": self.hla}


@dataclass(frozen=True, slots=True)
class ExportRecord:
    """One exported file and the checks run on it after writing."""

    kind: str
    path: str
    checks: tuple[tuple[str, str], ...] = ()


# ============================================================================ audit manifest
@dataclass(slots=True)
class PipelineManifest:
    """Reproducible record of a pipeline run, written as ``pipeline_manifest.json``.

    Sections hold :func:`to_dict` output of the parameter classes, so they can be replayed as a recipe
    (:meth:`recipe`).
    """

    schema_version: int = config.MANIFEST_SCHEMA_VERSION
    application: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = config.DISCLAIMER
    created_utc: str = ""
    environment: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    load: dict[str, Any] = field(default_factory=dict)
    reconstruction: dict[str, Any] | None = None
    crop: dict[str, Any] | None = None
    mask: dict[str, Any] | None = None
    reorientation: dict[str, Any] | None = None
    exports: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> str:
        """The manifest as indented JSON (UTF-8 text)."""
        return json.dumps(dataclasses.asdict(self), indent=2, ensure_ascii=False, default=_json_default)

    @classmethod
    def from_json(cls, text: str) -> PipelineManifest:
        """Reads a manifest written by :meth:`to_json`.

        Raises:
            ValueError: If the schema version is newer than this application understands.
        """
        data = json.loads(text)
        if int(data.get("schema_version", 0)) > config.MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Manifest schema {data['schema_version']} is newer than supported")
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})

    def recipe(self) -> Recipe:
        """The parameters of every step, to replay the pipeline on the same or another study."""
        return Recipe(
            reconstruction=_section(self.reconstruction, ReconstructionParams),
            crop=_section(self.crop, CropBox),
            mask=_section(self.mask, MaskParams),
            reorientation=_section(self.reorientation, ReorientationParams),
            projection_orientation=_section(self.load.get("orientation"), ProjectionOrientation),
            ror_mm=self.load.get("ror_mm"),
        )


@dataclass(frozen=True, slots=True)
class Recipe:
    """Parameters of every pipeline step, as read back from a manifest (None: step not run)."""

    reconstruction: ReconstructionParams | None = None
    crop: CropBox | None = None
    mask: MaskParams | None = None
    reorientation: ReorientationParams | None = None
    projection_orientation: ProjectionOrientation | None = None
    ror_mm: float | None = None


def _section(data: dict[str, Any] | None, cls: type[T]) -> T | None:
    """Rebuilds one manifest section; sections store their parameters under ``"params"``."""
    if not data:
        return None
    return from_dict(cls, data.get("params", data))


def _json_default(value: Any) -> Any:
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")
