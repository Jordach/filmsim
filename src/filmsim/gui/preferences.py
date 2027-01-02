"""Preferences: the windows, what new images start with, how this computer does the work, and how files are written.

What new images start with is copied into their sidecars.  Nothing else here is stored with a picture.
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
from ..presets.library import Library
from ..presets.sidecar import DEFAULT_SESSION
from ..sim import gpu
from . import theme
from .panels.common import fill_combo
from .widgets.form import CHOICE_LABELS, PreciseSpinBox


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


class GeneralPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        self.theme = QComboBox()
        for name, text in theme.LABELS.items():
            self.theme.addItem(text, name)
        form.addRow("Theme", self.theme)
        self.log_sensitivity = QCheckBox("Logarithmic scale, as in datasheets")
        form.addRow("Sensitivity charts", self.log_sensitivity)
        form.addRow(_note("The charts on the Spectral pages start with this scale"))

    def show_values(self, d: settings.Display) -> None:
        self.theme.setCurrentIndex(self.theme.findData(d.theme))
        self.log_sensitivity.setChecked(d.log_sensitivity)

    def values(self) -> settings.Display:
        return settings.Display(self.theme.currentData(), self.log_sensitivity.isChecked())


class NewImagesPage(QWidget):
    def __init__(self, library: Library) -> None:
        super().__init__()
        form = QFormLayout(self)
        self.preset = QComboBox()
        self.preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset.setMinimumContentsLength(24)
        fill_combo(self.preset, library, [e for e in library.by_type("session") if e.path is not None])
        form.addRow("Session preset", self.preset)
        form.addRow(_note("The first image opened starts with this preset, later ones with the preset in use. "
                          "To change any other default, save your settings as a session preset and choose it here"))
        self.preview_scale = PreciseSpinBox()
        lo, hi = settings.PREVIEW_SCALE
        self.preview_scale.setDecimals(3)
        self.preview_scale.setRange(0.0, hi)
        self.preview_scale.setSingleStep(lo)
        self.preview_scale.setSpecialValueText("As in the preset")
        form.addRow("Preview scale", self.preview_scale)
        form.addRow(_note("Also used when a preset is applied. 1 = full resolution, smaller is faster"))
        self.artist, self.copyright = QLineEdit(), QLineEdit()
        for text, w in (("Artist", self.artist), ("Copyright", self.copyright)):
            w.setMaxLength(settings.METADATA_LENGTH)
            form.addRow(text, w)
        form.addRow(_note("Written into JPEG exports, unless the preset has its own. Blank = from the RAW"))
        form.addRow(_note("Images opened before keep their settings"))

    def show_values(self, n: settings.NewImages) -> None:
        i = self.preset.findData(n.preset)
        if i < 0:  # keep it: its folder may only be missing for now
            self.preset.addItem(f"{n.preset} (not found)", n.preset)
            i = self.preset.count() - 1
        self.preset.setCurrentIndex(i)
        self.preview_scale.setValue(n.preview_scale)
        self.artist.setText(n.artist)
        self.copyright.setText(n.copyright)

    def values(self) -> settings.NewImages:
        scale = self.preview_scale.value()
        return settings.NewImages(self.preset.currentData() or DEFAULT_SESSION, max(scale, settings.PREVIEW_SCALE[0]) if scale else 0.0,
                                  self.artist.text().strip(), self.copyright.text().strip())


class PerformancePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        n = parallel.MAX_WORKERS
        self.threads = QSpinBox()
        self.threads.setRange(0, n)
        self.threads.setSpecialValueText(f"Automatic (all {n})")
        self.threads.setToolTip("1 switches threading/multiple CPU cores off")
        form.addRow("CPU threads", self.threads)
        form.addRow(_note("More threads will typically decrease export times, fewer threads save battery"))
        self.gpu = QCheckBox("Use the graphics card")
        form.addRow("GPU", self.gpu)
        self.gpu_status = _note("Looking for a GPU")
        self.gpu_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("", self.gpu_status)
        form.addRow(_note("Analytic grain always uses the CPU, these settings don't change the picture settings"))

        self.own_demosaic = QCheckBox("Use filmsim's own X-Trans demosaic")
        self.own_demosaic.setToolTip("Applies to images opened from now on")
        form.addRow("Fujifilm RAWs", self.own_demosaic)
        form.addRow(_note("Opens X-Trans RAWs with all CPU threads, at the same quality as LibRaw. On by default on macOS, where LibRaw only uses one thread"))

        self._forced = gpu.forced()
        if self._forced is not None:
            self.gpu.setEnabled(False)
            self.gpu.setToolTip("Decided by the environment variable FILMSIM_GPU")
        self.signals = _Signals()
        self.signals.found.connect(self._found)
        QThreadPool.globalInstance().start(_LookForGpu(self.signals))

    def _found(self, ok: bool, text: str) -> None:
        if self._forced is not None:
            text += f"\nSwitched {'on' if self._forced else 'off'} by the environment variable FILMSIM_GPU"
        self.gpu_status.setText(text if ok else f"{text}\nEverything uses the CPU")

    def show_values(self, p: settings.Performance) -> None:
        self.threads.setValue(min(p.threads, self.threads.maximum()))
        self.gpu.setChecked(p.gpu if self._forced is None else self._forced)
        self.own_demosaic.setChecked(p.own_demosaic)

    def values(self, before: settings.Performance) -> settings.Performance:
        return settings.Performance(self.threads.value(), self.gpu.isChecked() if self._forced is None else before.gpu, self.own_demosaic.isChecked())


def size_box() -> QComboBox:
    """For the size of exported pictures, set to the preferences' choice."""
    box = QComboBox()
    for n in settings.SIZE_CHOICES:
        box.addItem("1x" if n == 1 else f"{n}x", n)
    box.setToolTip("2x, preferred with Monte Carlo for best grain rendering, will take longer")
    box.setCurrentIndex(box.findData(settings.export().size))
    return box


def grain_box() -> QComboBox:
    """For the grain of exported pictures, set to the preferences' choice."""
    box = QComboBox()
    for g in settings.GRAIN_CHOICES:
        box.addItem("As set for each image" if g == "image" else f"Always {CHOICE_LABELS[g]}", g)
    box.setCurrentIndex(box.findData(settings.export().grain))
    return box


class ExportPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        self.format = QComboBox()
        for ext, name in (("jpg", "JPEG"), ("png", "PNG"), ("tif", "TIFF 16-bit")):
            self.format.addItem(name, ext)
        form.addRow("Format", self.format)
        self.size = size_box()
        form.addRow("Size", self.size)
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
        form.addRow(_note("Defaults for the export and batch windows"))
        self.grain = grain_box()
        form.addRow("Grain", self.grain)
        form.addRow(_note("Monte Carlo takes minutes per picture with a graphics card, otherwise, will take hours"))
        self.quality = QSpinBox()
        self.quality.setRange(*settings.JPEG_QUALITY)
        form.addRow("JPEG quality", self.quality)
        form.addRow(_note("Higher quality takes more storage space, but preserves grain quality and colours"))
        self.compression = QSpinBox()
        self.compression.setRange(*settings.PNG_COMPRESSION)
        form.addRow("PNG compression", self.compression)
        form.addRow(_note("PNG is lossless, 0 = fastest, 9 = smallest"))
        form.addRow(_note("The colour space is set on the Output tab"))

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def show_values(self, x: settings.Export) -> None:
        self.format.setCurrentIndex(self.format.findData(x.format))
        self.folder.setText(x.folder)
        self.size.setCurrentIndex(self.size.findData(x.size))
        self.quality.setValue(x.jpeg_quality)
        self.grain.setCurrentIndex(self.grain.findData(x.grain))
        self.compression.setValue(x.png_compression)

    def values(self) -> settings.Export:
        return settings.Export(self.format.currentData(), self.folder.text().strip(), self.quality.value(), self.compression.value(),
                               self.grain.currentData(), self.size.currentData())


class PreferencesDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, library: Library | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(460)
        self.before = settings.performance(), settings.export(), settings.new_images(), settings.display()
        self.performance, self.export = PerformancePage(), ExportPage()
        self.new_images, self.general = NewImagesPage(Library() if library is None else library), GeneralPage()
        self._show(*self.before)
        tabs = QTabWidget()
        tabs.addTab(self.general, "General")
        tabs.addTab(self.new_images, "New images")
        tabs.addTab(self.performance, "Performance")
        tabs.addTab(self.export, "Export")
        B = QDialogButtonBox.StandardButton
        self.buttons = QDialogButtonBox(B.Ok | B.Cancel | B.RestoreDefaults)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(B.RestoreDefaults).clicked.connect(lambda: self._show(settings.Performance(), settings.Export(), settings.NewImages(), settings.Display()))
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(self.buttons)

    def _show(self, performance: settings.Performance, export: settings.Export, new_images: settings.NewImages, display: settings.Display) -> None:
        self.performance.show_values(performance)
        self.export.show_values(export)
        self.new_images.show_values(new_images)
        self.general.show_values(display)

    @property
    def performance_changed(self) -> bool:
        return settings.performance() != self.before[0]

    @property
    def export_changed(self) -> bool:
        return settings.export() != self.before[1]

    def accept(self) -> None:
        new = self.performance.values(self.before[0]), self.export.values(), self.new_images.values(), self.general.values()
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
