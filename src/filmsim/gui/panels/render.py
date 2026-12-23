"""Render inspector: preview scale, grain mode, seed."""

from __future__ import annotations

import random

from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from ...schema.models import Render
from ..document import Document
from ..widgets.form import ModelForm
from .common import refresh_tree


class RenderPanel(QWidget):
    def __init__(self, doc: Document):
        super().__init__()
        self.doc = doc
        lay = QVBoxLayout(self)
        lay.addWidget(ModelForm(doc, "session", Render, ("render",)))
        b = QPushButton("New seed")
        b.clicked.connect(lambda: doc.set_session_value(("render", "seed"), random.randint(0, 2**31 - 1), "New seed", merge=False))
        lay.addWidget(b)
        note = QLabel("Same seed → same grain pattern, so a change shows that parameter's effect "
                      "rather than reshuffled grain. Monte Carlo grains are fixed on the film, so they stay put "
                      "at any scale; analytic-preview noise is fixed per preview pixel. Monte Carlo renders every "
                      "grain (a few minutes for a full frame on an NVIDIA GPU, hours on the CPU) and needs preview scale ≥ 0.25 to resolve fine grain. Preview scale is relative to the full RAW; above 0.5 the RAW is decoded at full size (demosaiced, slower).")
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        lay.addWidget(note)
        lay.addStretch(1)

    def refresh(self) -> None:
        refresh_tree(self)
