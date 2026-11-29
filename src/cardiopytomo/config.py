"""Application-wide constants: identity, disclaimer, pipeline defaults, presets, LUTs and user paths.

Pure data and the standard library only (no Qt, no torch), so that every layer, ``core/`` included, can import
it cheaply. Pipeline defaults follow PyTomography's ``t_CardiacReorientation`` tutorial (Tc-99m rest study,
Siemens Symbia SY-LEHR collimator, OSEM 4 iterations x 8 subsets).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Final

from cardiopytomo import __version__

# ----------------------------------------------------------------------------- identity
APP_NAME: Final = "CardioPyTomo"
APP_ID: Final = "cardiopytomo"
APP_VERSION: Final = __version__
ORGANIZATION: Final = "GamezConZ"
REPOSITORY_URL: Final = "https://github.com/GamezConZ/CardioPyTomo"

DISCLAIMER: Final = "EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS"
"""Shown permanently in the title/status bar and written into every exported file's metadata."""
DISCLAIMER_ASCII: Final = "EXPERIMENTAL / RESEARCH USE ONLY - NOT FOR CLINICAL DIAGNOSIS"
"""ASCII form of :data:`DISCLAIMER` for byte-limited binary headers (NIfTI ``descrip``: 80 bytes)."""

SUPPORTED_PYTOMOGRAPHY: Final = ">=4.0,<4.1"
"""PyTomography versions whose API was verified (see CLAUDE.md §5 and tests/test_pytomography_api.py)."""

# ----------------------------------------------------------------------------- step 1: import
DEFAULT_ENERGY_WINDOW: Final = 0
"""Index of the photopeak energy window (``energy_window`` of ``io.SPECT.read_dicom``)."""

DEFAULT_ROR_MM: Final = 230.0
"""Radius of rotation used when the file's RadialPosition is missing or <= 0 (e.g. Mediso InterViewXP)."""

DEFAULT_FLIP_R: Final = False
"""Fallback reader without ImageOrientationPatient: do not reverse the columns (column index grows along +r)."""
DEFAULT_FLIP_Z: Final = True
"""Fallback reader without ImageOrientationPatient: row 0 is cranial, so rows are reversed to run foot to head.

Validated (2026-11-29) on a real Mediso Nucline / InterViewXP feet-first supine study (CLAUDE.md §8)."""

# ----------------------------------------------------------------------------- step 2: reconstruction
DEFAULT_COLLIMATOR: Final = "SY-LEHR"
DEFAULT_PHOTON_ENERGY_KEV: Final = 140.5  # Tc-99m
DEFAULT_N_ITERS: Final = 4
DEFAULT_N_SUBSETS: Final = 8
DEFAULT_POSTFILTER_FWHM_MM: Final = 0.0  # 0 disables the post-reconstruction Gaussian filter

COLLIMATOR_PRESETS: Final[tuple[str, ...]] = (
    # Hexagonal-hole, parallel LEHR/LEAP/ME collimators of PyTomography's table (io.SPECT.collimators()).
    "SY-LEHR",  # Siemens Symbia
    "SY-LEAP",
    "SY-ME",
    "SE-LEHR",  # Siemens E.cam
    "SE-LEAP",
    "SI-LEHR",  # Siemens Intevo
    "SI-LEAP",
    "GE-LEHR",  # GE Discovery NM/CT 670
    "G8-LEHR",  # GE Discovery NM/CT 870 DR
    "GI-LEHR",  # GE Infinia
    "GO-LEHR",  # GE Optima NM/CT 640
    "GM-LEHR",  # GE Millennium MPR
    "GV-LEHR",  # GE Millennium VG
    "GT-LEHR",  # GE Ventri
    "MA-LEHR",  # Mediso AnyScan
    "ME-LEHR",  # Mediso Nucline Spirit
)

COLLIMATOR_HINTS: Final[dict[tuple[str, str], str]] = {
    # (Manufacturer as normalised upper-case prefix, CollimatorGridName upper-case) -> preset code
    ("MEDISO", "LEHR"): "ME-LEHR",
    ("SIEMENS", "LEHR"): "SY-LEHR",
    ("SIEMENS", "LEAP"): "SY-LEAP",
}

MANUAL_COLLIMATOR_PRESETS: Final[dict[str, dict[str, float | str]]] = {
    # Explicit parallel-hole model (core/collimator.py). Indicative values: check the camera's data sheet.
    "Mediso LEHR (orientativo)": {
        "hole_diameter_mm": 1.5,
        "hole_length_mm": 35.0,
        "septal_thickness_mm": 0.16,
        "material": "lead",
        "intrinsic_fwhm_140kev_mm": 3.9,
    },
}
DEFAULT_MANUAL_COLLIMATOR: Final = "Mediso LEHR (orientativo)"

# ----------------------------------------------------------------------------- step 3: crop and mask
DEFAULT_MASK_LOWER_THRESHOLD: Final = 0.55  # fraction of the cropped volume's maximum
DEFAULT_MASK_UPPER_THRESHOLD: Final = 0.90

AUTO_CROP_Z_FRACTION: Final = 0.5
"""Automatic crop: central fraction of the slices searched for the heart (the acquisition centres it axially)."""
AUTO_CROP_THRESHOLD: Final = 0.5
"""Automatic crop: fraction of the search region's maximum that defines the heart candidate."""
AUTO_CROP_MARGIN: Final = 4
"""Automatic crop: voxels added around the candidate's bounding box."""

# ----------------------------------------------------------------------------- step 4: reorientation
DEFAULT_AXIAL_ANGLE_SEARCH: Final[tuple[float, float, int]] = (240.0, 270.0, 100)
"""(min, max, steps) in degrees for ``get_angle`` on the shifted axial slice."""
DEFAULT_SAGITTAL_ANGLE_SEARCH: Final[tuple[float, float, int]] = (335.0, 355.0, 100)
"""(min, max, steps) in degrees for ``get_angle`` on the shifted sagittal slice."""
DEFAULT_CIRCULAR_MASK_RADIUS: Final = 10  # voxels, ``cardiac_spect.masking``

ANGLE_METHODS: Final[tuple[str, ...]] = ("tutorial", "principal_axis")
DEFAULT_ANGLE_METHOD: Final = "principal_axis"
"""``tutorial``: PyTomography's ``get_angle`` on 2D mask slices within the ranges above (exact replication).
``principal_axis``: experimental 3D estimate of the apex direction (see core/reorienter.py)."""
PRINCIPAL_AXIS_MIN_ANISOTROPY: Final = 1.5
"""Below this ratio of the two largest mask eigenvalues the principal-axis estimate is flagged unreliable."""

# ----------------------------------------------------------------------------- viewers
ColorStop = tuple[float, tuple[int, int, int]]
"""Position in [0, 1] and RGB colour (0-255) of a LUT control point."""

LUTS: Final[dict[str, tuple[ColorStop, ...]]] = {
    "Grayscale": ((0.0, (0, 0, 0)), (1.0, (255, 255, 255))),
    "Inverted Grayscale": ((0.0, (255, 255, 255)), (1.0, (0, 0, 0))),
    "Hot": ((0.0, (0, 0, 0)), (0.375, (255, 0, 0)), (0.75, (255, 255, 0)), (1.0, (255, 255, 255))),
    "Viridis": (
        (0.0, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.5, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.0, (253, 231, 37)),
    ),
    "Spectrum": (
        (0.0, (0, 0, 0)),
        (0.15, (0, 0, 160)),
        (0.3, (0, 160, 255)),
        (0.45, (0, 200, 0)),
        (0.6, (255, 255, 0)),
        (0.8, (255, 0, 0)),
        (1.0, (255, 255, 255)),
    ),
    # Nuclear cardiology "Cool" (QGS style): black -> dark green/teal -> blue/violet -> magenta -> orange -> yellow
    "Cool": (
        (0.0, (0, 0, 0)),
        (0.14, (0, 70, 60)),
        (0.28, (0, 110, 140)),
        (0.42, (40, 60, 200)),
        (0.56, (120, 40, 200)),
        (0.70, (210, 40, 170)),
        (0.84, (255, 130, 20)),
        (1.0, (255, 235, 0)),
    ),
}
DEFAULT_LUT: Final = "Grayscale"
REVIEW_LUT: Final = "Cool"
"""Default LUT of step 5 (review strip) and of the exported mosaic."""
DISPLAY_SMOOTH_FACTOR: Final = 4
"""Visual smoothing: bicubic upsampling factor of displayed images (screen and mosaic only, never exports)."""

# ----------------------------------------------------------------------------- cardiac axes (step 5)
CARDIAC_AXIS_NAMES: Final[dict[str, str]] = {"sa": "EJEC", "vla": "ELV", "hla": "ELH"}
"""Spanish names: Eje Corto (SA), Eje Largo Vertical (VLA), Eje Largo Horizontal (HLA)."""
CARDIAC_AXIS_FILE_NAMES: Final[dict[str, str]] = {"sa": "EJEC_SA", "vla": "ELV_VLA", "hla": "ELH_HLA"}
STRIP_SLICES_PER_ROW: Final = 10
"""Default number of slices per row of the review strip and the mosaic (8 to 12 recommended)."""
THEMES: Final[tuple[str, ...]] = ("light", "dark")

# ----------------------------------------------------------------------------- export and audit
MANIFEST_FILENAME: Final = "pipeline_manifest.json"
MANIFEST_SCHEMA_VERSION: Final = 1


# ----------------------------------------------------------------------------- user paths
def user_data_dir() -> Path:
    """Per-user writable folder for settings, logs and recipes (it is not created here).

    Returns:
        Path: ``%LOCALAPPDATA%/CardioPyTomo`` on Windows, ``~/Library/Application Support/CardioPyTomo`` on
        macOS and ``$XDG_DATA_HOME/cardiopytomo`` (default ``~/.local/share/cardiopytomo``) elsewhere.
    """
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_ID


def user_log_dir() -> Path:
    """Folder for the application's log files (it is not created here).

    Returns:
        Path: ``user_data_dir() / "logs"``.
    """
    return user_data_dir() / "logs"
