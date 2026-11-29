"""Step 2: OSEM reconstruction (content in Phase 3)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

TITLE = "2 · Reconstrucción"
DESCRIPTION = "Paso 2: reconstrucción OSEM (colimador, ROR, iteraciones, subconjuntos, filtro)."


class ReconstructTab(QWidget):
    """Placeholder of the workflow step until Phase 3."""

    title = TITLE

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        label = QLabel(f"{DESCRIPTION}\n\n(Se implementa en la Fase 3.)")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
