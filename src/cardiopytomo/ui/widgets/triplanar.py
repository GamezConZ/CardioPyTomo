"""Synchronised axial / coronal / sagittal viewers of one volume, with shared LUT and window/level."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QWidget

from cardiopytomo.core.models import CropBox, VolumeData
from cardiopytomo.ui.widgets.overlays import ViewerGroup
from cardiopytomo.ui.widgets.slice_viewer import SliceViewer

PLANES = ("axial", "coronal", "sagittal")
TITLES = ("Axial", "Coronal", "Sagital")


class TriplanarViewer(QWidget):
    """Three planes of a volume: shared crosshair (driving the other planes' slices), crop box, mask, LUT, levels."""

    crop_changed = Signal(object)
    """CropBox after a user edit in any plane."""
    crosshair_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewers = [SliceViewer(title) for title in TITLES]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for viewer in self.viewers:
            layout.addWidget(viewer)
        self.group = ViewerGroup(self.viewers, self)
        self.group.crop_changed.connect(self.crop_changed.emit)
        self.group.crosshair_changed.connect(self.crosshair_changed.emit)
        self._syncing = False
        for viewer in self.viewers:
            viewer.lut_combo.currentTextChanged.connect(self.set_lut)
            viewer.sigLevelsChanged.connect(
                lambda low, high, source=viewer: self._levels_from(source, low, high)
            )
        self.volume: VolumeData | None = None

    def set_volume(self, volume: VolumeData | None) -> None:
        """Shows a volume in the three planes (crosshair at its centre), or clears them."""
        self.volume = volume
        if volume is None:
            for viewer in self.viewers:
                viewer.clear()
            return
        for viewer, plane in zip(self.viewers, PLANES, strict=True):
            viewer.set_volume(volume.array, volume.grid.voxel_size_mm, plane)
        self.group.set_voxel(tuple(n // 2 for n in volume.array.shape))  # type: ignore[arg-type]

    def set_mask(self, mask: npt.ArrayLike | None, opacity: float | None = None) -> None:
        """Overlays a full-size mask (or removes it)."""
        for viewer in self.viewers:
            viewer.set_mask(mask, opacity=opacity)

    def set_mask_opacity(self, opacity: float) -> None:
        """Mask opacity in the three planes."""
        for viewer in self.viewers:
            viewer.set_mask_opacity(opacity)

    def set_crop_box(self, box: CropBox | None, *, editable: bool = True) -> None:
        """Shows a crop box in the three planes, without emitting."""
        for viewer in self.viewers:
            viewer.set_crop_box(box, editable=editable)

    @property
    def crop_box(self) -> CropBox | None:
        """The crop box shown."""
        return self.viewers[0].crop_box

    def set_default_levels(self, low: float, high: float) -> None:
        """The same default window (applied now, and restored by the reset) in the three planes."""
        self._syncing = True
        try:
            for viewer in self.viewers:
                viewer.set_default_levels(low, high)
        finally:
            self._syncing = False

    def set_display_smoothing(self, enabled: bool) -> None:
        """Visual smoothing in the three planes."""
        for viewer in self.viewers:
            viewer.set_display_smoothing(enabled)

    def set_lut(self, name: str) -> None:
        """The same LUT in the three planes."""
        for viewer in self.viewers:
            if viewer.lut != name:
                viewer.set_lut(name)

    def _levels_from(self, source: SliceViewer, low: float, high: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for viewer in self.viewers:
                if viewer is not source and not np.allclose(viewer.levels, (low, high)):
                    viewer.set_levels(low, high)
        finally:
            self._syncing = False
