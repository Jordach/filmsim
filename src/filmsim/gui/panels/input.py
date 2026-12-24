"""Input inspector: image file, exposure, white balance, noise, highlights, spectral upsampling."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...presets import paths
from ...schema.models import Input, Lens, Session, Tone
from ...sim.white_balance import LIGHT_SOURCES, MAX_K, MIN_K, light_of
from ..document import Document
from ..widgets.form import FieldEditor, ModelForm
from .common import refresh_tree

WB_FIELDS = ("white_balance", "custom_wb", "wb_temperature_k", "wb_tint", "wb_red_ev", "wb_blue_ev", "daylight_filter")
IMAGE_FILTER = "Images (*.arw *.cr2 *.cr3 *.nef *.nrw *.raf *.orf *.rw2 *.pef *.dng *.srw *.tif *.tiff *.png *.jpg *.jpeg);;All files (*)"


class InputPanel(QWidget):
    def __init__(self, doc: Document, open_image: Callable[[str], object], open_folder: Callable[[], object]):
        super().__init__()
        self.doc = doc
        self.open_image_cb = open_image
        lay = QVBoxLayout(self)
        lay.addWidget(ModelForm(doc, "session", Session, (), include=("name", "notes"), labels={"name": "name", "notes": "notes"}))
        row = QHBoxLayout()
        b = QPushButton("Open image / RAW")
        b.clicked.connect(self.open_image)
        row.addWidget(b)
        b = QPushButton("Open folder")
        b.clicked.connect(lambda: open_folder())
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.path_field = FieldEditor(doc, "session", ("input", "path"), Input, "path", "file")
        lay.addWidget(self.path_field)
        self.image_info = QLabel()  # instead, when the image has a sidecar: it can't point elsewhere
        self.image_info.setWordWrap(True)
        self.image_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.image_info)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #888;")
        lay.addWidget(self.status)
        after_lens = ("tone", "spectral_upsampling")
        self.wb = WhiteBalanceEditor(doc)
        lay.addWidget(self.wb)
        lay.addWidget(ModelForm(doc, "session", Input, ("input",),
                                exclude=("path", "exposure_offset_ev", *WB_FIELDS, "camera_spectral_sensitivity", "camera_ssf_curves", "lens", *after_lens)))
        self.lens = LensEditor(doc)
        lay.addWidget(self.lens)
        lay.addWidget(ModelForm(doc, "session", Input, ("input",), include=after_lens))
        ss = QHBoxLayout()
        ss.addWidget(FieldEditor(doc, "session", ("input", "camera_spectral_sensitivity"), Input,
                                 "camera_spectral_sensitivity", "camera SSF file"), 1)
        pick = QPushButton("Browse…")
        pick.clicked.connect(self._pick_ssf)
        ss.addWidget(pick)
        lay.addLayout(ss)
        lay.addStretch(1)
        self._show_image()

    def open_image(self) -> None:
        image = self.doc.session_entry.image
        fn, _ = QFileDialog.getOpenFileName(self, "Open image", str(image.parent) if image else "", IMAGE_FILTER)
        if fn:
            self.open_image_cb(fn)

    def _show_image(self) -> None:
        e = self.doc.session_entry
        self.path_field.setVisible(e.image is None)
        self.image_info.setVisible(e.image is not None)
        if e.image is not None and e.path is not None:
            origin = e.data.get("based_on")
            self.image_info.setText(f"{e.image}\nAll settings are in {e.path.name}" + (f", started from {origin}" if origin else ""))

    def _pick_ssf(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Camera spectral sensitivity", "", "CSV (*.csv);;All files (*)")
        if fn:
            def set_file(d: dict) -> None:
                paths.set_(d, ("input", "camera_spectral_sensitivity"), fn)
                paths.set_(d, ("input", "camera_ssf_curves"), None)  # read again, even if it is the same file

            self.doc.edit(self.doc.session_entry, "Set camera SSF", set_file)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def refresh(self) -> None:
        refresh_tree(self)
        self._show_image()


class QuickBar(QWidget):
    """Exposure and contrast, in view whichever tab is open: what changes from image to image."""

    def __init__(self, doc: Document):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 6, 9, 2)
        lay.setSpacing(2)
        self.exposure = FieldEditor(doc, "session", ("input", "exposure_offset_ev"), Input, "exposure_offset_ev")
        self.contrast = FieldEditor(doc, "session", ("input", "tone", "contrast"), Tone, "contrast")
        lay.addWidget(self.exposure)
        lay.addWidget(self.contrast)

    def refresh(self) -> None:
        self.exposure.refresh()
        self.contrast.refresh()


class LensEditor(QGroupBox):
    """Lens correction, with the focal length recorded in the opened file on offer."""

    PATH = ("input", "lens", "focal_length_mm")

    def __init__(self, doc: Document):
        super().__init__("lens")
        self.doc = doc
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        self.form = ModelForm(doc, "session", Lens, ("input", "lens"))
        lay.addWidget(self.form)
        row = QHBoxLayout()
        self.info = QLabel()
        self.info.setStyleSheet("color: #888;")
        self.info.setWordWrap(True)
        row.addWidget(self.info, 1)
        self.use_btn = QPushButton()
        self.use_btn.setToolTip("Set the focal length to the one in metadata")
        self.use_btn.clicked.connect(self._use)
        row.addWidget(self.use_btn)
        lay.addLayout(row)
        self.focal: float | None = None
        self.set_file_lens(None, "")

    def set_file_lens(self, focal: float | None, name: str) -> None:
        self.focal = focal
        known = focal is not None
        self.info.setText(f"File: {name or 'unnamed lens'}, {focal:g} mm" if known else "No focal length in metadata")
        self.use_btn.setText(f"Use {focal:g} mm" if known else "")
        self.use_btn.setVisible(known)
        ed = self.form.editors["focal_length_mm"]
        if ed.suggested != focal:
            ed.suggested = focal
            ed.refresh()

    def _use(self) -> None:
        if self.focal is not None:
            self.doc.set_session_value(self.PATH, self.focal, "Focal length from file", merge=False)


class WhiteBalanceEditor(QGroupBox):
    """The filter in front of the film: mode, light-source presets, neutral picker and sliders."""

    pick_requested = Signal(bool)

    def __init__(self, doc: Document):
        super().__init__("white balance (filter in front of the film)")
        self.doc = doc
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(2)
        row = QHBoxLayout()
        self.pick_btn = QPushButton("Pick neutral…")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Click something in the picture that should be grey, pressing Escape or right clicking to cancel")
        self.pick_btn.toggled.connect(self.pick_requested)
        row.addWidget(self.pick_btn)
        self.sources = QComboBox()
        self.sources.setToolTip("Set the temperature and tint of a light source")
        self.sources.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sources.setMinimumContentsLength(12)
        self.sources.addItem("Light source…")
        for name, (k, tint) in LIGHT_SOURCES.items():
            self.sources.addItem(f"{name} ({k:g} K)", (float(k), float(tint)))
        self.sources.activated.connect(self._source)
        row.addWidget(self.sources, 1)
        lay.addLayout(row)
        self.mode = FieldEditor(doc, "session", ("input", "white_balance"), Input, "white_balance", "mode")
        lay.addWidget(self.mode)
        self.fields = {}
        for key, label in (("wb_temperature_k", "temperature"), ("wb_tint", "tint"), ("custom_wb", "multipliers R G B"),
                           ("wb_red_ev", "red ±"), ("wb_blue_ev", "blue ±"),
                           ("daylight_filter", "Daylight on tungsten film")):
            self.fields[key] = FieldEditor(doc, "session", ("input", key), Input, key, label)
            lay.addWidget(self.fields[key])
        # "custom" is an error without multipliers: start from the filter in use
        self.mode.editor.currentIndexChanged.disconnect()
        self.mode.editor.currentIndexChanged.connect(self._mode_chosen)
        self.info = QLabel()
        self.info.setStyleSheet("color: #888;")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        row = QHBoxLayout()
        self.to_temp = QPushButton("Edit as temperature")
        self.to_temp.setToolTip("Convert the filter to temperature and tint")
        self.to_temp.clicked.connect(self._as_temperature)
        row.addWidget(self.to_temp)
        row.addStretch(1)
        lay.addLayout(row)
        self.gains = (1.0, 1.0, 1.0)
        self.light: tuple[float, float] | None = None
        self.set_filter(None)
        self.refresh()

    def refresh(self) -> None:
        for ed in (self.mode, *self.fields.values()):
            ed.refresh()
        mode = self.mode.editor.currentData()
        self.fields["wb_temperature_k"].setVisible(mode == "temperature")
        self.fields["wb_tint"].setVisible(mode == "temperature")
        self.fields["custom_wb"].setVisible(mode == "custom")
        t = self.doc.target("session")
        light = (t.get(("input", "wb_temperature_k"), 6500.0), t.get(("input", "wb_tint"), 0.0)) if mode == "temperature" else None
        self.sources.setCurrentIndex(max(next((i for i in range(1, self.sources.count()) if self.sources.itemData(i) == light), 0), 0))
        self.to_temp.setVisible(mode != "temperature" and self.light is not None)

    def set_filter(self, img) -> None:
        """Show the filter the last render used (``LinearImage``)."""
        self.gains = img.wb_gains if img is not None else (1.0, 1.0, 1.0)
        self.light = None
        text = "No filter"
        if any(abs(g - 1) > 1e-6 for g in self.gains) and img.wb_from_xyz is not None:
            k, tint = light_of(self.gains, img.wb_from_xyz)
            self.light = (min(max(round(k / 10) * 10.0, MIN_K), MAX_K), min(max(round(tint, 1), -150.0), 150.0))
            r, _, b = self.gains
            text = f"Filter: red ×{r:.2f}, blue ×{b:.2f}, makes light of about {self.light[0]:.0f} K, tint {self.light[1]:+.0f}, neutral"
        self.info.setText(text)
        self.to_temp.setVisible(self.mode.editor.currentData() != "temperature" and self.light is not None)

    def _set(self, text: str, **values) -> None:
        def fn(d: dict) -> None:
            for k, v in values.items():
                paths.set_(d, ("input", k), v)

        self.doc.edit(self.doc.session_entry, text, fn)

    def _mode_chosen(self, i: int) -> None:
        mode = self.mode.editor.itemData(i)
        t = self.doc.target("session")
        if mode == "custom" and not t.get(("input", "custom_wb")):
            trim = [2.0 ** t.get(("input", k), 0.0) for k in ("wb_red_ev", "wb_blue_ev")]
            r, g, b = self.gains
            self._set("Custom white balance", white_balance=mode, custom_wb=[r / trim[0], g, b / trim[1]])
        else:
            self._set(f"White balance {mode}", white_balance=mode)

    def _source(self, i: int) -> None:
        light = self.sources.itemData(i)
        if light is not None:
            self._set(f"White balance for {self.sources.itemText(i)}", white_balance="temperature",
                      wb_temperature_k=light[0], wb_tint=light[1], wb_red_ev=0.0, wb_blue_ev=0.0)

    def _as_temperature(self) -> None:
        if self.light is not None:
            self._set("White balance as temperature", white_balance="temperature", wb_temperature_k=self.light[0],
                      wb_tint=self.light[1], wb_red_ev=0.0, wb_blue_ev=0.0)

    def set_picked(self, gains) -> None:
        """Use a picked filter.  The red and blue sliders go back to 0, or the spot would not be neutral."""
        self._set("Pick neutral", white_balance="custom", custom_wb=[float(f"{g:.5g}") for g in gains], wb_red_ev=0.0, wb_blue_ev=0.0)
