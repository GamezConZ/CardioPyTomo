"""Self-test of the scientific engine (Qt-free): ``Help → Self-test`` in the UI and ``cardiopytomo --self-test``.

Runs the whole pipeline on the built-in synthetic phantom, without external files: environment report, compute
device, PyTomography's data tables, simulated Mediso-like projections, OSEM with the ME-LEHR PSF, principal-axis
reorientation against the phantom's known apex, and DICOM / NIfTI exports to a temporary folder verified on
re-read. It validates an installation (e.g. the packaged AppImage or Windows build) in a few seconds.

The data-table check opens PyTomography's tables the way the library does (``os.path`` joins with ``..`` from its
module folders), which only works when a packaged build keeps those folders on disk (CLAUDE.md, Phase 4).
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cardiopytomo import __version__, config
from cardiopytomo.core import runtime
from cardiopytomo.core.models import AngleEstimate, MaskParams, ReconstructionParams, VolumeData
from cardiopytomo.core.progress import OperationCancelled, ProgressCallback, check_cancelled, report, scaled

logger = logging.getLogger(__name__)

APEX_TOLERANCE_DEG = 10.0
LEAD_MU_140KEV_PER_MM = 2.834
"""Septal attenuation of lead at 140.5 keV from PyTomography's NIST table (CLAUDE.md §8)."""


@dataclass(slots=True, eq=False)
class SelfTestReport:
    """Result of :func:`run_self_test`.

    Attributes:
        checks: (name, passed, detail) of every step.
        device: Compute device used.
        elapsed_s: Total time.
        environment: Versions and platform.
        volume: The reconstructed phantom (for the UI's test viewer).
        mask: Its myocardial mask.
        estimate: The automatic reorientation estimate.
    """

    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    device: str = "cpu"
    elapsed_s: float = 0.0
    environment: dict[str, Any] = field(default_factory=dict)
    volume: VolumeData | None = None
    mask: npt.NDArray[np.float32] | None = None
    estimate: AngleEstimate | None = None

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return bool(self.checks) and all(ok for _, ok, _ in self.checks)

    def summary_lines(self) -> list[str]:
        """Human-readable summary."""
        packages = self.environment.get("packages", {})
        lines = [
            f"{config.APP_NAME} {__version__} self-test: {'PASSED' if self.passed else 'FAILED'} "
            f"({self.elapsed_s:.1f} s on {self.device})",
            f"Python {self.environment.get('python', '?')}, PyTomography {packages.get('pytomography')}, "
            f"torch {packages.get('torch')}",
        ]
        lines += [f"  [{'OK' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in self.checks]
        lines.append(config.DISCLAIMER)
        return lines


def check_data_tables() -> tuple[str, bool, str]:
    """Checks that PyTomography's data tables are reachable, as the library and this application open them.

    Returns:
        tuple[str, bool, str]: (name, passed, detail) for the self-test report.
    """
    from cardiopytomo.core.collimator import septal_mu_per_mm

    name = "data tables"
    try:
        runtime.import_pytomography()
        from pytomography import io as pytomography_io
        from pytomography.io.SPECT import collimator

        row = collimator("ME-LEHR")
        mu = septal_mu_per_mm("lead", 140.5)
        library_path = os.path.join(  # the library's own idiom (io/_hu.py, io/SPECT/_energy.py)
            os.path.dirname(os.path.abspath(pytomography_io.__file__)), "..", "data", "NIST_attenuation_data"
        )
        relative_ok = os.path.isfile(os.path.join(library_path, "lead.csv"))
    except Exception as error:
        return name, False, f"{type(error).__name__}: {error}"
    ok = row["hole_diameter"] == 1.5 and abs(mu - LEAD_MU_140KEV_PER_MM) < 0.01 and relative_ok
    return (
        name,
        ok,
        f"ME-LEHR D {row['hole_diameter']} mm; lead mu(140.5 keV) {mu:.3f}/mm; "
        f"library-relative paths {'ok' if relative_ok else 'MISSING'}",
    )


def run_self_test(
    device: str = "cpu",
    *,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> SelfTestReport:
    """Runs the self-test.

    Args:
        device: ``"cpu"`` or ``"cuda"``.
        progress: Progress callback.
        cancel_event: Cancellation flag.

    Returns:
        SelfTestReport: Every check; a failing step is recorded, not raised.

    Raises:
        OperationCancelled: If ``cancel_event`` is set.
    """
    from cardiopytomo.core.exporter import export_dicom, export_nifti
    from cardiopytomo.core.reconstructor import reconstruct_osem
    from cardiopytomo.core.reorienter import (
        apex_direction_from_angles,
        compute_mask,
        estimate_angles_principal_axis,
    )
    from cardiopytomo.core.synthetic_phantom import make_phantom_study

    started = time.perf_counter()
    result = SelfTestReport(device=device, environment=runtime.environment_report())

    def step(name: str, ok: bool, detail: str) -> None:
        result.checks.append((name, ok, detail))
        (logger.info if ok else logger.error)("Self-test %s: %s (%s)", name, "OK" if ok else "FAILED", detail)

    report(progress, 0.0, "Self-test: environment")
    try:
        used = runtime.use_device(device)
        step("device", True, str(used))
    except ValueError as error:
        step("device", False, str(error))
        result.elapsed_s = time.perf_counter() - started
        return result

    step(*check_data_tables())

    check_cancelled(cancel_event, "self-test")
    report(progress, 0.05, "Self-test: synthetic phantom")
    study, _, truth = make_phantom_study(seed=11)
    step("phantom", True, f"projections {tuple(study.projections.shape)}, {study.geometry.n_views} views")

    params = ReconstructionParams(collimator_code="ME-LEHR", n_iters=2, n_subsets=8, device=device)
    try:
        reconstruction = reconstruct_osem(
            study, params, progress=scaled(progress, 0.1, 0.8), cancel_event=cancel_event
        )
        volume = reconstruction.volume
        result.volume = volume
        finite = bool(np.all(np.isfinite(volume.array))) and float(volume.array.max()) > 0
        step("OSEM", finite, f"{volume.array.shape} in {reconstruction.elapsed_s:.2f} s")
    except OperationCancelled:
        raise
    except Exception as error:
        step("OSEM", False, f"{type(error).__name__}: {error}")
        result.elapsed_s = time.perf_counter() - started
        return result

    report(progress, 0.85, "Self-test: reorientation")
    mask = compute_mask(volume.array, MaskParams(0.5, 1.01, largest_component=True))
    estimate = estimate_angles_principal_axis(mask)
    result.mask, result.estimate = mask, estimate
    apex = np.asarray(apex_direction_from_angles(estimate.axial_deg, estimate.sagittal_deg))
    error_deg = math.degrees(math.acos(float(np.clip(apex @ np.asarray(truth.apex_direction), -1, 1))))
    step(
        "reorientation",
        error_deg < APEX_TOLERANCE_DEG,
        f"apex error {error_deg:.1f} deg (< {APEX_TOLERANCE_DEG})",
    )

    check_cancelled(cancel_event, "self-test exports")
    report(progress, 0.9, "Self-test: exports")
    with tempfile.TemporaryDirectory(prefix="cardiopytomo-selftest-") as folder:
        for name, writer in (
            (
                "DICOM export",
                lambda: export_dicom(volume, Path(folder) / "dicom", series_description="Self-test"),
            ),
            ("NIfTI export", lambda: export_nifti(volume, Path(folder) / "selftest.nii.gz")),
        ):
            try:
                record = writer()
                step(name, True, f"{len(record.checks)} checks on re-read")
            except Exception as error:
                step(name, False, f"{type(error).__name__}: {error}")
    runtime.release_device_memory()
    result.elapsed_s = time.perf_counter() - started
    report(progress, 1.0, "Self-test finished")
    return result
