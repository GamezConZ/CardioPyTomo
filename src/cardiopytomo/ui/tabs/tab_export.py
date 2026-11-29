"""Step 5: content in Phase 3, block B."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cardiopytomo.ui.state import SessionState
from cardiopytomo.workers.qt_workers import TaskRunner

TITLE = "5 · Ejes y exportación"
DESCRIPTION = "Paso 5: revisión EJEC / ELV / ELH (ASNC) y exportación con manifiesto."


class ExportTab(QWidget):
    """Placeholder until block 3B."""

    title = TITLE

    def __init__(self, state: SessionState, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.runner = state, runner
        label = QLabel(f"{DESCRIPTION}\n\n(Se implementa en el bloque 3B.)")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
