"""Main window: five guided tabs, CPU/CUDA selector, JSON recipe import, collapsible technical console, tasks."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QToolBar,
    QWidget,
)

from cardiopytomo import __version__, config
from cardiopytomo.core import runtime
from cardiopytomo.core.diagnostics import SelfTestReport, run_self_test
from cardiopytomo.core.exporter import read_manifest
from cardiopytomo.core.models import Recipe
from cardiopytomo.core.pipeline import PipelineSession, replay_recipe
from cardiopytomo.core.privacy import register_sensitive_path
from cardiopytomo.ui.logging_bridge import LoggingSetup
from cardiopytomo.ui.self_test import SelfTestDialog, TestViewerWindow
from cardiopytomo.ui.state import STAGE_NAMES_ES, SessionState
from cardiopytomo.ui.tabs import TAB_CLASSES
from cardiopytomo.ui.theme import DISCLAIMER_STYLE, apply_theme
from cardiopytomo.ui.widgets.log_console import LogConsole
from cardiopytomo.workers.qt_workers import TaskRunner, TaskSignals

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """CardioPyTomo's main window."""

    def __init__(
        self,
        *,
        state: SessionState | None = None,
        runner: TaskRunner | None = None,
        logging_setup: LoggingSetup | None = None,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings or QSettings(config.ORGANIZATION, config.APP_NAME)
        self.state = state or SessionState(device=self._initial_device(), parent=self)
        self.runner = runner or TaskRunner(self)
        self.last_self_test: SelfTestReport | None = None
        self.self_test_dialog: SelfTestDialog | None = None
        self.test_viewer: TestViewerWindow | None = None
        self.setWindowTitle(f"{config.APP_NAME} {__version__} — {config.DISCLAIMER}")
        self.resize(1280, 860)

        self.tabs = QTabWidget()
        self.tab_widgets = [cls(self.state, self.runner, self) for cls in TAB_CLASSES]
        for widget in self.tab_widgets:
            self.tabs.addTab(widget, widget.title)
        self.setCentralWidget(self.tabs)

        self.console = LogConsole()
        self.console_dock = QDockWidget("Consola técnica", self)
        self.console_dock.setObjectName("console_dock")
        self.console_dock.setWidget(self.console)
        self.console_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)
        if logging_setup is not None:
            logging_setup.emitter.record_emitted.connect(self.console.append_record)

        self._build_status_bar()
        self._build_toolbar()
        self._build_menus()
        self.runner.task_started.connect(self._task_started)
        self.runner.busy_changed.connect(self._busy_changed)
        self.state.device_changed.connect(self._device_changed)
        for signal in (
            self.state.source_changed,
            self.state.reconstruction_changed,
            self.state.crop_changed,
            self.state.mask_changed,
            self.state.reorientation_changed,
        ):
            signal.connect(self.update_tab_gating)
        self.state.invalidated.connect(self._invalidated)
        self.state.recipe_changed.connect(lambda _: self._update_recipe_actions())
        self.update_tab_gating()
        self._restore_settings()
        logger.info("Main window ready (device %s)", self.state.device)

    # ------------------------------------------------------------------ construction
    def _initial_device(self) -> str:
        saved = str(self.settings.value("device", "cpu"))
        return saved if saved in runtime.available_devices() else "cpu"

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        self.task_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setMaximumWidth(260)
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.clicked.connect(self.runner.cancel)
        for widget in (self.task_label, self.progress_bar, self.cancel_button):
            bar.addWidget(widget)
            widget.setVisible(False)
        self.device_label = QLabel()
        self.disclaimer_label = QLabel(config.DISCLAIMER)
        self.disclaimer_label.setToolTip("Software de investigación: no es un producto sanitario.")
        bar.addPermanentWidget(self.device_label)
        bar.addPermanentWidget(self.disclaimer_label)
        self._device_changed(self.state.device)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Principal", self)
        toolbar.setObjectName("main_toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        toolbar.addWidget(QLabel(" Dispositivo: "))
        self.device_combo = QComboBox()
        devices = runtime.available_devices()
        self.device_combo.addItems(devices)
        self.device_combo.setCurrentText(self.state.device)
        cuda_note = "" if "cuda" in devices else " (CUDA no disponible: PyTorch CPU o sin GPU)"
        self.device_combo.setToolTip(f"Dispositivo de cálculo de PyTomography{cuda_note}")
        self.device_combo.currentTextChanged.connect(self._device_selected)
        toolbar.addWidget(self.device_combo)
        toolbar.addSeparator()
        self.run_recipe_button = QPushButton("Ejecutar receta")
        self.run_recipe_button.setToolTip(
            "Reconstrucción → recorte → máscara → reorientación con la receta importada"
        )
        self.run_recipe_button.clicked.connect(self.run_recipe)
        toolbar.addWidget(self.run_recipe_button)
        self.recipe_label = QLabel()
        toolbar.addWidget(self.recipe_label)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&Archivo")
        import_tab = self.tab_widgets[0]
        for text, slot in (
            ("Abrir proyecciones DICOM…", import_tab._projections_dialog),
            ("Abrir volumen reconstruido…", import_tab._volume_dialog),
            ("Fantoma sintético (demo)", import_tab.load_phantom),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        file_menu.addSeparator()
        self.load_recipe_action = QAction("Importar receta JSON…", self)
        self.load_recipe_action.triggered.connect(self._load_recipe_dialog)
        self.save_recipe_action = QAction("Guardar receta JSON…", self)
        self.save_recipe_action.triggered.connect(self._save_recipe_dialog)
        self.run_recipe_action = QAction("Ejecutar receta", self)
        self.run_recipe_action.triggered.connect(self.run_recipe)
        quit_action = QAction("Salir", self)
        quit_action.triggered.connect(self.close)
        for action in (self.load_recipe_action, self.run_recipe_action, self.save_recipe_action):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("&Ver")
        console_action = self.console_dock.toggleViewAction()
        console_action.setText("Consola técnica")
        view_menu.addAction(console_action)
        self.smoothing_action = QAction("Suavizado visual (interpolación)", self, checkable=True)
        self.smoothing_action.setToolTip("Solo pantalla y mosaico: nunca cambia DICOM, NIfTI ni TIFF")
        self.smoothing_action.toggled.connect(lambda on: setattr(self.state, "display_smoothing", on))
        self.state.smoothing_changed.connect(self.smoothing_action.setChecked)
        view_menu.addAction(self.smoothing_action)
        view_menu.addSeparator()
        self.theme_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        for name, label in (("light", "Tema claro"), ("dark", "Tema oscuro")):
            action = QAction(label, self, checkable=True)
            action.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            group.addAction(action)
            view_menu.addAction(action)
            self.theme_actions[name] = action

        help_menu = self.menuBar().addMenu("A&yuda")
        self.self_test_action = QAction("Autodiagnóstico", self)
        self.self_test_action.triggered.connect(self.run_self_test)
        about_action = QAction("Acerca de", self)
        about_action.triggered.connect(self._about)
        help_menu.addAction(self.self_test_action)
        help_menu.addAction(about_action)

    def _restore_settings(self) -> None:
        geometry = self.settings.value("geometry")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        self.set_theme(str(self.settings.value("theme", "light")))
        visible = self.settings.value("console_visible", True)
        self.console_dock.setVisible(visible not in (False, "false"))

    # ------------------------------------------------------------------ actions
    def set_theme(self, name: str) -> None:
        """Applies and remembers a theme (``"light"`` or ``"dark"``)."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            name = apply_theme(app, name)
        name = name if name in config.THEMES else "light"
        self.settings.setValue("theme", name)
        self.theme_actions[name].setChecked(True)
        self.disclaimer_label.setStyleSheet(DISCLAIMER_STYLE[name])

    def load_recipe(self, path: str | Path) -> Recipe:
        """Imports the parameters of a ``pipeline_manifest.json`` into the session (applied in Phase 3)."""
        register_sensitive_path(path, "recipe")
        logger.debug("Importing recipe from %s", path)
        recipe = read_manifest(path).recipe()
        steps = [
            name for name in ("reconstruction", "crop", "mask", "reorientation") if getattr(recipe, name)
        ]
        logger.info("Recipe imported: steps %s", ", ".join(steps) or "none")
        self.state.recipe = recipe
        self.statusBar().showMessage("Receta importada: " + (", ".join(steps) or "sin pasos"), 8000)
        return recipe

    def run_recipe(self) -> TaskSignals | None:
        """Replays the imported recipe on the loaded source in the background (reconstruction -> reorientation)."""
        recipe = self.state.recipe
        if recipe is None or not self.state.pipeline.has("source") or self.runner.is_busy:
            return None
        signals = self.runner.submit(
            "Ejecutar receta",
            replay_recipe,
            source=self.state.pipeline,
            recipe=recipe,
            device=self.state.device,
        )
        signals.finished.connect(self._recipe_done)
        return signals

    def _recipe_done(self, session: PipelineSession) -> None:
        self.state.replace_pipeline(session)
        result = session.reorientation
        self.statusBar().showMessage(
            f"Receta aplicada: A {result.axial_deg:.1f}°, S {result.sagittal_deg:.1f}°. "
            "Revisa o retoca cualquier paso.",
            12000,
        )
        self.tabs.setCurrentIndex(4)

    def save_recipe(self, path: str | Path) -> None:
        """Writes the JSON recipe of the steps done."""
        record = self.state.pipeline.write_recipe(path)
        self.statusBar().showMessage(f"Receta guardada ({record.checks[0][1]})", 8000)

    def _save_recipe_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar receta", "receta_cardiopytomo.json", "Receta JSON (*.json)"
        )
        if path:
            self.save_recipe(path)

    def run_self_test(self) -> TaskSignals | None:
        """Runs the engine self-test in the background on the selected device."""
        if self.runner.is_busy:
            self.statusBar().showMessage("Hay una tarea en curso", 5000)
            return None
        signals = self.runner.submit("Autodiagnóstico", run_self_test, device=self.state.device)
        signals.finished.connect(self._self_test_finished)
        return signals

    def open_test_viewer(self, report: SelfTestReport | None = None) -> TestViewerWindow | None:
        """Opens the interactive test viewer on a self-test reconstruction."""
        report = report or self.last_self_test
        if report is None or report.volume is None:
            return None
        self.test_viewer = TestViewerWindow(report)
        self.test_viewer.show()
        return self.test_viewer

    # ------------------------------------------------------------------ slots
    def update_tab_gating(self) -> None:
        """Enables each step when its inputs exist (going back is always possible)."""
        pipeline = self.state.pipeline
        enabled = [
            True,
            pipeline.study is not None,
            pipeline.transaxial is not None,
            pipeline.mask is not None,
            pipeline.reorientation is not None,
        ]
        for index, flag in enumerate(enabled):
            self.tabs.setTabEnabled(index, flag)
        if pipeline.source_volume is not None:
            self.tabs.setTabToolTip(1, "Volumen ya reconstruido: se salta el Paso 2")
        else:
            self.tabs.setTabToolTip(1, "")
        self._update_recipe_actions()

    def _update_recipe_actions(self) -> None:
        busy = self.runner.is_busy
        pipeline = self.state.pipeline
        can_run = self.state.recipe is not None and pipeline.has("source") and not busy
        self.run_recipe_action.setEnabled(can_run)
        self.run_recipe_button.setEnabled(can_run)
        self.save_recipe_action.setEnabled(pipeline.reorientation is not None and not busy)
        recipe = self.state.recipe
        if recipe is None:
            self.recipe_label.setText("")
        else:
            steps = [n for n in ("reconstruction", "crop", "mask", "reorientation") if getattr(recipe, n)]
            self.recipe_label.setText(f"  Receta cargada: {len(steps)} paso(s)")

    def _invalidated(self, stages: list[str]) -> None:
        names = ", ".join(STAGE_NAMES_ES.get(stage, stage) for stage in stages)
        self.statusBar().showMessage(f"Se descartó: {names} (cambió un paso anterior)", 10000)

    def _device_selected(self, name: str) -> None:
        self.state.device = name
        self.settings.setValue("device", name)

    def _device_changed(self, name: str) -> None:
        self.device_label.setText(f"Dispositivo: {name}")
        if hasattr(self, "device_combo") and self.device_combo.currentText() != name:
            self.device_combo.setCurrentText(name)

    def _task_started(self, name: str, signals: TaskSignals) -> None:
        self.task_label.setText(name)
        self.progress_bar.setValue(0)
        signals.progress.connect(self._task_progress)
        signals.failed.connect(lambda message, _tb: self.statusBar().showMessage(f"Error: {message}", 15000))
        signals.cancelled.connect(lambda: self.statusBar().showMessage(f"{name}: cancelado", 8000))

    def _task_progress(self, fraction: float, message: str) -> None:
        self.progress_bar.setValue(round(1000 * fraction))
        self.progress_bar.setFormat(f"{message} %p%")

    def _busy_changed(self, busy: bool) -> None:
        for widget in (self.task_label, self.progress_bar, self.cancel_button):
            widget.setVisible(busy)
        for action in (self.self_test_action, self.load_recipe_action):
            action.setEnabled(not busy)
        self.device_combo.setEnabled(not busy)
        self._update_recipe_actions()

    def _self_test_finished(self, report: SelfTestReport) -> None:
        self.last_self_test = report
        self.self_test_dialog = SelfTestDialog(report, self)
        self.self_test_dialog.open_viewer_requested.connect(self.open_test_viewer)
        self.self_test_dialog.show()
        self.statusBar().showMessage("Autodiagnóstico " + ("superado" if report.passed else "FALLIDO"), 10000)

    def _load_recipe_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Importar receta", "", "Manifiesto JSON (*.json)")
        if not path:
            return
        try:
            self.load_recipe(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.error("Recipe import failed: %s", error)
            QMessageBox.warning(self, "Receta no válida", str(error))

    def _about(self) -> None:
        QMessageBox.about(
            self,
            f"Acerca de {config.APP_NAME}",
            f"<b>{config.APP_NAME} {__version__}</b><br>Reconstrucción SPECT y reorientación cardíaca con "
            f"PyTomography.<br><br><b>{config.DISCLAIMER}</b><br><br>{config.REPOSITORY_URL}",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        """Saves the layout, cancels the running task and waits for it, and closes the test viewer."""
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("console_visible", not self.console_dock.isHidden())
        if self.runner.is_busy:
            self.statusBar().showMessage("Cerrando: esperando a que termine la tarea en curso…")
            self.statusBar().repaint()
        self.runner.shutdown()  # never leave a worker thread running while the application quits
        if self.test_viewer is not None:
            self.test_viewer.close()
        super().closeEvent(event)
