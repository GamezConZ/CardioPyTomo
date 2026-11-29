"""OSEM reconstruction wrapper around PyTomography 4.0 (Phase 1).

``io.SPECT.collimator_psf`` -> ``SPECTPSFTransform`` -> ``SPECTSystemMatrix`` -> ``PoissonLogLikelihood`` ->
``OSEM``, with optional attenuation (``io.attenuation_map``), energy-window scatter
(``io.SPECT.energy_window_scatter``) and a post-reconstruction Gaussian filter (FWHM in mm).
"""
