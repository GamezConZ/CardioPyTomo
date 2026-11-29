"""State dataclasses: study, reconstruction, crop, mask, reorientation and audit trail (Phase 1).

Volumes are stored as ``numpy.ndarray`` float32 with axes (x, y, z) and voxel sizes in mm; ``torch.Tensor``
objects only live inside the PyTomography wrappers.
"""
