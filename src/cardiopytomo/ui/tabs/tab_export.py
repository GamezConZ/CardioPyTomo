"""Step 5: SA / VLA / HLA review and export (content in Phase 3)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

TITLE = "5 · Ejes y exportación"
DESCRIPTION = "Paso 5: revisión SA / VLA / HLA (ASNC) y exportación con manifiesto."


class ExportTab(QWidget):
    """Placeholder of the workflow step until Phase 3."""

    title = TITLE

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        label = QLabel(f"{DESCRIPTION}\n\n(Se implementa en la Fase 3.)")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
