"""Preferences: how this computer does the work, and how files are written.

Nothing here is part of a picture's look, so nothing here is stored with one.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import parallel, settings
from ..sim import gpu
from .widgets.form import CHOICE_LABELS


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


class ExportPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        self.format = QComboBox()
        for ext, name in (("jpg", "JPEG"), ("png", "PNG"), ("tif", "TIFF 16-bit")):
            self.format.addItem(name, ext)
        form.addRow("Format", self.format)
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("Beside the image")
        self.folder.setClearButtonEnabled(True)
        browse = QPushButton("Browse…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addRow("Folder", row)
        form.addRow(_note("What the export and batch windows start with. You can still choose something else each time."))
        self.grain = QComboBox()
        for g in settings.GRAIN_CHOICES:
            self.grain.addItem("As set for each image" if g == "image" else f"Always {CHOICE_LABELS[g]}", g)
        form.addRow("Grain", self.grain)
        form.addRow(_note("Always Monte Carlo lets you work with fast analytic previews and still export every grain. "
                          "That takes minutes per picture with a graphics card, and hours without."))
        self.quality = QSpinBox()
        self.quality.setRange(*settings.JPEG_QUALITY)
        form.addRow("JPEG quality", self.quality)
        form.addRow(_note("Grain needs a high quality. A grainy 40 megapixel picture takes about 15 MB at 90, 26 MB at 95 and 67 MB at 100. "
                          "Colour is always kept at full resolution."))
        self.compression = QSpinBox()
        self.compression.setRange(*settings.PNG_COMPRESSION)
        form.addRow("PNG compression", self.compression)
        form.addRow(_note("PNG never loses anything. 0 is the biggest and fastest; 9 makes files slightly smaller than 6, and takes over three times as long."))
        form.addRow(_note("The colour space of the files is set for each picture, on the Output tab."))

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def show_values(self, x: settings.Export) -> None:
        self.format.setCurrentIndex(self.format.findData(x.format))
        self.folder.setText(x.folder)
        self.quality.setValue(x.jpeg_quality)
        self.grain.setCurrentIndex(self.grain.findData(x.grain))
        self.compression.setValue(x.png_compression)

    def values(self) -> settings.Export:
        return settings.Export(self.format.currentData(), self.folder.text().strip(), self.quality.value(), self.compression.value(),
                               self.grain.currentData())


class PreferencesDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(460)
        self.before = settings.performance(), settings.export()
        self.performance, self.export = PerformancePage(), ExportPage()
        self._show(*self.before)
        tabs = QTabWidget()
        tabs.addTab(self.performance, "Performance")
        tabs.addTab(self.export, "Export")
        B = QDialogButtonBox.StandardButton
        self.buttons = QDialogButtonBox(B.Ok | B.Cancel | B.RestoreDefaults)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(B.RestoreDefaults).clicked.connect(lambda: self._show(settings.Performance(), settings.Export()))
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(self.buttons)

    def _show(self, performance: settings.Performance, export: settings.Export) -> None:
        self.performance.show_values(performance)
        self.export.show_values(export)

    @property
    def performance_changed(self) -> bool:
        return settings.performance() != self.before[0]

    @property
    def export_changed(self) -> bool:
        return settings.export() != self.before[1]

    def accept(self) -> None:
        new = self.performance.values(self.before[0]), self.export.values()
        if new[1].folder and not Path(new[1].folder).is_dir():
            QMessageBox.warning(self, "Preferences", f"There is no folder {new[1].folder}")
            return
        if new != self.before:
            try:
                settings.save_preferences(*new)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Preferences", f"Could not save the preferences: {e}")
                return
            if not gpu.wanted():
                gpu.release()
        super().accept()
