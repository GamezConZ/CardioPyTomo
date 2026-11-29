"""PyTomography's public cardiac tutorial study (Siemens, anonymised), when present in local_data/.

Replicates ``t_CardiacReorientation`` with the wrappers and pins down its behaviour, including the finding that
``get_angle`` lands on both search-range boundaries on this data (core/reorienter.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cardiopytomo.core.dicom_loader import load_projections
from cardiopytomo.core.models import CropBox, MaskParams, ReconstructionParams, ReorientationParams
from cardiopytomo.core.reconstructor import reconstruct_osem
from cardiopytomo.core.reorienter import (
    cardiac_views,
    compute_mask,
    crop_volume,
    estimate_angles_tutorial,
    reorient,
)

pytestmark = [pytest.mark.realdata, pytest.mark.slow]


def test_tutorial_replication(tutorial_file: Path) -> None:
    from pytomography.algorithms import OSEM
    from pytomography.io.SPECT import collimator_psf, read_dicom
    from pytomography.likelihoods import PoissonLogLikelihood
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from pytomography.transforms.SPECT import SPECTPSFTransform

    study = load_projections(tutorial_file)
    assert study.report.reader == "pytomography" and study.geometry.radii_source == "header"
    assert study.projections.shape == (1, 32, 64, 64)
    assert study.acquisition.patient_position.code == "FFS" and study.acquisition.detector_ids == (1, 2)

    # OSEM 4x8 with SY-LEHR, exactly as the tutorial
    ours = reconstruct_osem(study, ReconstructionParams(collimator_code="SY-LEHR", n_iters=4, n_subsets=8))
    photopeak, object_meta, proj_meta = read_dicom(str(tutorial_file), energy_window=0)
    psf = SPECTPSFTransform(collimator_psf("SY-LEHR", proj_meta.energy_windows[0].photon_energy))
    reference = OSEM(PoissonLogLikelihood(SPECTSystemMatrix([psf], [], object_meta, proj_meta), photopeak))(
        n_iters=4, n_subsets=8
    )
    assert np.allclose(
        ours.volume.array, reference.cpu().numpy(), rtol=1e-4, atol=1e-4 * float(reference.max())
    )

    # crop z 30:45, mask 0.55-0.9, axial slice 7, sagittal slice 40, ranges 240-270 and 335-355
    cropped = crop_volume(ours.volume, CropBox.z_range(ours.volume.grid.shape, 30, 45))
    mask = compute_mask(cropped.array, MaskParams(0.55, 0.9))
    params = ReorientationParams(axial_slice=7, sagittal_slice=40)
    estimate = estimate_angles_tutorial(mask, params)
    assert estimate.axial_deg == pytest.approx(240.0, abs=1e-3)  # lower boundary of 240-270
    assert estimate.sagittal_deg == pytest.approx(355.0, abs=1e-3)  # upper boundary of 335-355
    assert not estimate.reliable and len(estimate.notes) == 2

    result = reorient(cropped, estimate, params)
    assert result.volume.array.shape == (15, 64, 64)
    from pytomography.utils.cardiac_spect import rotate_object, shift_object

    tx, ty, tz = estimate.shifts
    expected = torch.clamp(
        rotate_object(shift_object(torch.from_numpy(cropped.array), -tx, -ty, -tz), 240.0, 355.0), min=0
    ).permute(2, 1, 0)
    assert np.allclose(result.volume.array, expected.numpy(), rtol=1e-4, atol=1e-4 * float(expected.max()))
    views = cardiac_views(result.volume)
    assert views.sa.shape == (64, 15, 64)
