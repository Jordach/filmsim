"""Preferences: how this computer does the work.  Nothing here changes a picture, so nothing here is stored with one."""

from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import parallel, settings
from ..sim import gpu


class _Signals(QObject):
    found = Signal(bool, str)


class _LookForGpu(QRunnable):
    """The first look loads the driver and tries the card, which takes a second or two."""

    def __init__(self, signals: _Signals):
        super().__init__()
        self.signals = signals

    def run(self) -> None:
        self.signals.found.emit(*gpu.status())


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #888;")
    return lab


class PerformancePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        n = parallel.MAX_WORKERS
        self.threads = QSpinBox()
        self.threads.setRange(0, n)
        self.threads.setSpecialValueText(f"Automatic (all {n})")
        self.threads.setToolTip("1 switches threading off.")
        form.addRow("CPU threads", self.threads)
        form.addRow(_note("Fewer threads leave more of the computer for other programs while filmsim renders. "
                          "Reading a RAW file may still use more for a moment."))
        self.gpu = QCheckBox("Use the graphics card for Monte Carlo grain")
        form.addRow("GPU", self.gpu)
        self.gpu_status = _note("Looking for a card…")
        self.gpu_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("", self.gpu_status)
        form.addRow(_note("Analytic grain always uses the CPU. The picture looks the same with any of these settings."))

        self._forced = gpu.forced()
        if self._forced is not None:
            self.gpu.setEnabled(False)
            self.gpu.setToolTip("Decided by the environment variable FILMSIM_GPU.")
        self.signals = _Signals()
        self.signals.found.connect(self._found)
        QThreadPool.globalInstance().start(_LookForGpu(self.signals))

    def _found(self, ok: bool, text: str) -> None:
        if self._forced is not None:
            text += f"\nSwitched {'on' if self._forced else 'off'} by the environment variable FILMSIM_GPU."
        self.gpu_status.setText(text if ok else f"{text}\nMonte Carlo grain uses the CPU.")

    def show_values(self, p: settings.Performance) -> None:
        self.threads.setValue(min(p.threads, self.threads.maximum()))
        self.gpu.setChecked(p.gpu if self._forced is None else self._forced)

    def values(self, before: settings.Performance) -> settings.Performance:
        return settings.Performance(self.threads.value(), self.gpu.isChecked() if self._forced is None else before.gpu)


class PreferencesDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(460)
        self.before = settings.performance()
        self.performance = PerformancePage()
        self.performance.show_values(self.before)
        tabs = QTabWidget()
        tabs.addTab(self.performance, "Performance")
        B = QDialogButtonBox.StandardButton
        self.buttons = QDialogButtonBox(B.Ok | B.Cancel | B.RestoreDefaults)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(B.RestoreDefaults).clicked.connect(lambda: self.performance.show_values(settings.Performance()))
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(self.buttons)

    @property
    def changed(self) -> bool:
        return settings.performance() != self.before

    def accept(self) -> None:
        new = self.performance.values(self.before)
        if new != self.before:
            try:
                settings.save_performance(new)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Preferences", f"Could not save the preferences: {e}")
                return
            if not gpu.wanted():
                gpu.release()
        super().accept()
