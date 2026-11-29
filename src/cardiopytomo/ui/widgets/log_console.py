"""Technical log console (glass-box): every ``logging`` record and Python warning, filterable by level."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from PySide6.QtCore import Slot
from PySide6.QtGui import QColor, QFontDatabase, QGuiApplication, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

LEVELS = (("DEBUG", 10), ("INFO", 20), ("WARNING", 30), ("ERROR", 40))
LEVEL_COLORS = {10: "#8c8c8c", 30: "#d97706", 40: "#dc2626", 50: "#dc2626"}
MAX_BLOCKS = 5000


class LogConsole(QWidget):
    """Read-only log view with a level filter, auto-scroll and copy / save / clear."""

    def __init__(self, parent: QWidget | None = None, max_records: int = 20000) -> None:
        super().__init__(parent)
        self._records: deque[tuple[int, str]] = deque(maxlen=max_records)
        self._min_level = 20
        self.level_combo = QComboBox()
        for name, value in LEVELS:
            self.level_combo.addItem(name, value)
        self.level_combo.setCurrentIndex(1)
        self.autoscroll = QCheckBox("Auto-scroll")
        self.autoscroll.setChecked(True)
        self.copy_button = QPushButton("Copiar")
        self.save_button = QPushButton("Guardar…")
        self.clear_button = QPushButton("Limpiar")
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(MAX_BLOCKS)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Nivel:"))
        bar.addWidget(self.level_combo)
        bar.addWidget(self.autoscroll)
        bar.addStretch(1)
        for button in (self.copy_button, self.save_button, self.clear_button):
            bar.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(bar)
        layout.addWidget(self.view, 1)

        self.level_combo.currentIndexChanged.connect(
            lambda _: self.set_min_level(self.level_combo.currentData())
        )
        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text()))
        self.save_button.clicked.connect(self._save_dialog)
        self.clear_button.clicked.connect(self.clear)

    @Slot(int, str, str)
    def append_record(self, levelno: int, name: str, text: str) -> None:
        """Adds a formatted record (connected to :class:`~cardiopytomo.ui.logging_bridge.LogEmitter`)."""
        self._records.append((levelno, text))
        if levelno >= self._min_level:
            self._write(levelno, text)

    def set_min_level(self, level: int) -> None:
        """Shows only records at or above ``level`` (re-renders the kept records)."""
        self._min_level = int(level)
        index = self.level_combo.findData(self._min_level)
        if index >= 0 and index != self.level_combo.currentIndex():
            self.level_combo.blockSignals(True)
            self.level_combo.setCurrentIndex(index)
            self.level_combo.blockSignals(False)
        self.view.clear()
        for levelno, text in self._records:
            if levelno >= self._min_level:
                self._write(levelno, text)

    def text(self) -> str:
        """Visible text."""
        return self.view.toPlainText()

    def clear(self) -> None:
        """Forgets every record."""
        self._records.clear()
        self.view.clear()

    def save_to(self, path: str | Path) -> None:
        """Writes the visible text to a file."""
        Path(path).write_text(self.text() + "\n", encoding="utf-8")

    def _save_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar consola", "cardiopytomo_console.log", "Log (*.log *.txt)"
        )
        if path:
            self.save_to(path)

    def _write(self, levelno: int, text: str) -> None:
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        fmt = QTextCharFormat()
        color = LEVEL_COLORS.get(levelno)
        if color:
            fmt.setForeground(QColor(color))
        if not self.view.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(text, fmt)
        if self.autoscroll.isChecked():
            bar = self.view.verticalScrollBar()
            bar.setValue(bar.maximum())
