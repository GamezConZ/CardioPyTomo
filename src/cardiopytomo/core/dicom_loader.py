"""Loading of SPECT NM projections and reconstructed volumes, with technical metadata (Phase 1).

Wraps ``pytomography.io.SPECT.read_dicom`` / ``read_metadata`` (energy windows in
``proj_meta.energy_windows``) and ``pytomography.io.load_image`` (DICOM, NIfTI, NRRD); pydicom supplies the
remaining header fields.
"""
