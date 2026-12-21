"""Input inspector: image file, exposure, white balance, noise, highlights, spectral upsampling."""

from __future__ import annotations

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ...schema.models import Input, Session
from ..document import Document
from ..widgets.form import FieldEditor, ModelForm
from .common import refresh_tree

IMAGE_FILTER = "Images (*.arw *.cr2 *.cr3 *.nef *.nrw *.raf *.orf *.rw2 *.pef *.dng *.srw *.tif *.tiff *.png *.jpg *.jpeg);;All files (*)"


class InputPanel(QWidget):
    def __init__(self, doc: Document, open_image=None):
        super().__init__()
        self.doc = doc
        self.open_image_cb = open_image
        lay = QVBoxLayout(self)
        lay.addWidget(ModelForm(doc, "session", Session, (), include=("name", "notes"), labels={"name": "session name", "notes": "session notes"}))
        row = QHBoxLayout()
        b = QPushButton("Open RAW / TIFF / PNG…")
        b.clicked.connect(self.open_image)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(FieldEditor(doc, "session", ("input", "path"), Input, "path", "file"))
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #888;")
        lay.addWidget(self.status)
        lay.addWidget(ModelForm(doc, "session", Input, ("input",), exclude=("path", "camera_spectral_sensitivity")))
        ss = QHBoxLayout()
        ss.addWidget(FieldEditor(doc, "session", ("input", "camera_spectral_sensitivity"), Input,
                                 "camera_spectral_sensitivity", "camera SSF file"), 1)
        pick = QPushButton("Browse…")
        pick.clicked.connect(self._pick_ssf)
        ss.addWidget(pick)
        lay.addLayout(ss)
        lay.addStretch(1)

    def open_image(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Open image", "", IMAGE_FILTER)
        if fn:
            self.doc.set_session_value(("input", "path"), fn, "Open image", merge=False)

    def _pick_ssf(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Camera spectral sensitivity", "", "CSV (*.csv);;All files (*)")
        if fn:
            self.doc.set_session_value(("input", "camera_spectral_sensitivity"), fn, "Set camera SSF", merge=False)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def refresh(self) -> None:
        refresh_tree(self)
