"""Session state shared by the main window and the tabs (extended in Phase 3 with the pipeline data)."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from cardiopytomo.core.models import Recipe

logger = logging.getLogger(__name__)


class SessionState(QObject):
    """Compute device and loaded recipe, with change signals."""

    device_changed = Signal(str)
    recipe_changed = Signal(object)

    def __init__(self, device: str = "cpu", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._device = device
        self._recipe: Recipe | None = None

    @property
    def device(self) -> str:
        """Compute device for PyTomography jobs (``"cpu"`` or ``"cuda"``)."""
        return self._device

    @device.setter
    def device(self, value: str) -> None:
        if value != self._device:
            self._device = value
            logger.info("Compute device selected: %s", value)
            self.device_changed.emit(value)

    @property
    def recipe(self) -> Recipe | None:
        """Parameters imported from a ``pipeline_manifest.json`` (applied by the tabs in Phase 3)."""
        return self._recipe

    @recipe.setter
    def recipe(self, value: Recipe | None) -> None:
        self._recipe = value
        self.recipe_changed.emit(value)
