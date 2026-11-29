"""Runtime environment: safe PyTomography import, compute device selection and environment report.

``import pytomography`` runs ``warnings.simplefilter("ignore")`` when Python was started without ``-W`` options,
which silences every warning of the process (CLAUDE.md §5). :func:`import_pytomography` imports it inside
``warnings.catch_warnings()`` so the process' filters survive; ``core/__init__.py`` calls it before any other
``core`` module imports PyTomography.
"""

from __future__ import annotations

import gc
import logging
import platform
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

_REPORTED_PACKAGES = (
    "cardiopytomo",
    "pytomography",
    "torch",
    "numpy",
    "scipy",
    "pydicom",
    "SimpleITK",
    "nibabel",
    "tifffile",
    "matplotlib",
    "PySide6-Essentials",
    "pyqtgraph",
)


def import_pytomography() -> ModuleType:
    """Imports PyTomography without letting it silence the process' warnings.

    Returns:
        ModuleType: The ``pytomography`` package.
    """
    if "pytomography" in sys.modules:
        return sys.modules["pytomography"]
    with warnings.catch_warnings():
        import pytomography
    logger.info(
        "PyTomography %s imported (device=%s, dtype=%s)",
        pytomography.__version__,
        pytomography.device,
        pytomography.dtype,
    )
    return pytomography


def configure_warning_capture() -> None:
    """Routes Python warnings to the ``py.warnings`` logger so the log console shows them."""
    logging.captureWarnings(True)


def available_devices() -> list[str]:
    """Compute devices PyTorch can use here.

    Returns:
        list[str]: ``["cpu"]``, plus ``"cuda"`` when PyTorch sees an NVIDIA GPU.
    """
    import torch

    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def use_device(name: str) -> Any:
    """Selects PyTomography's (global) compute device.

    Only one PyTomography job may run at a time, since the device is global state.

    Args:
        name: ``"cpu"`` or ``"cuda"`` (``"cuda:N"`` also accepted).

    Returns:
        torch.device: The device now in use.

    Raises:
        ValueError: If ``name`` is not a device PyTorch can use here.
    """
    import torch

    pytomography = import_pytomography()
    try:
        device = torch.device(name)
    except RuntimeError as error:
        raise ValueError(f"Unsupported device {name!r}: use 'cpu' or 'cuda'") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch cannot use a GPU here (CPU-only build or no driver)")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {name!r}: use 'cpu' or 'cuda'")
    pytomography.set_device(device)
    if device.type == "cuda":
        logger.info("Compute device: %s (%s)", device, torch.cuda.get_device_name(device))
    else:
        logger.info("Compute device: cpu")
    return device


def release_device_memory() -> None:
    """Frees cached memory after a job: Python garbage, and PyTorch's CUDA cache when CUDA is available."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("CUDA cache released: %s", cuda_memory_report())


def cuda_memory_report() -> dict[str, float] | None:
    """GPU memory, in GB, or None without CUDA.

    Returns:
        dict[str, float] | None: ``free``, ``total``, ``allocated`` and ``reserved``.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    gb = 1024**3
    return {
        "free": free / gb,
        "total": total / gb,
        "allocated": torch.cuda.memory_allocated() / gb,
        "reserved": torch.cuda.memory_reserved() / gb,
    }


def environment_report() -> dict[str, Any]:
    """Versions and platform facts for the audit manifest (no package is imported to get them).

    Returns:
        dict[str, Any]: Python version, platform, package versions, and the CUDA build of PyTorch.
    """
    packages: dict[str, str | None] = {}
    for name in _REPORTED_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
    return report
