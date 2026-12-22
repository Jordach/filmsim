"""Input inspector: image file, exposure, white balance, noise, highlights, spectral upsampling."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...schema.models import Input, Lens, Session
from ..document import Document
from ..widgets.form import FieldEditor, ModelForm
from .common import refresh_tree

IMAGE_FILTER = "Images (*.arw *.cr2 *.cr3 *.nef *.nrw *.raf *.orf *.rw2 *.pef *.dng *.srw *.tif *.tiff *.png *.jpg *.jpeg);;All files (*)"


class InputPanel(QWidget):
    def __init__(self, doc: Document, open_image: Callable[[str], object]):
        super().__init__()
        self.doc = doc
        self.open_image_cb = open_image
        lay = QVBoxLayout(self)
        lay.addWidget(ModelForm(doc, "session", Session, (), include=("name", "notes"), labels={"name": "name", "notes": "notes"}))
        row = QHBoxLayout()
        b = QPushButton("Open RAW / TIFF / PNG…")
        b.clicked.connect(self.open_image)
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
        lay.addWidget(ModelForm(doc, "session", Input, ("input",), exclude=("path", "camera_spectral_sensitivity", "lens", *after_lens)))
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
            self.doc.set_session_value(("input", "camera_spectral_sensitivity"), fn, "Set camera SSF", merge=False)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def refresh(self) -> None:
        refresh_tree(self)
        self._show_image()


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
        self.use_btn.setToolTip("Set the focal length to the one recorded in the file.")
        self.use_btn.clicked.connect(self._use)
        row.addWidget(self.use_btn)
        lay.addLayout(row)
        self.focal: float | None = None
        self.set_file_lens(None, "")

    def set_file_lens(self, focal: float | None, name: str) -> None:
        self.focal = focal
        known = focal is not None
        self.info.setText(f"File: {name or 'unnamed lens'}, {focal:g} mm" if known else "The file records no focal length.")
        self.use_btn.setText(f"Use {focal:g} mm" if known else "")
        self.use_btn.setVisible(known)
        ed = self.form.editors["focal_length_mm"]
        if ed.suggested != focal:
            ed.suggested = focal
            ed.refresh()

    def _use(self) -> None:
        if self.focal is not None:
            self.doc.set_session_value(self.PATH, self.focal, "Focal length from file", merge=False)
