"""Render inspector: preview scale, grain mode, seed, and export."""

from __future__ import annotations

import random

from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ... import settings
from ...schema.models import Render
from ..document import Document
from ..widgets.form import CHOICE_LABELS, ModelForm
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
                      "at any scale; analytic noise is fixed per preview pixel. Monte Carlo renders every "
                      "grain (a few minutes for a full frame on an NVIDIA GPU, hours on the CPU) and needs preview scale ≥ 0.25 to resolve fine grain. Preview scale is relative to the full RAW; above 0.5 the RAW is decoded at full size (demosaiced, slower).")
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        lay.addWidget(note)
        self.export_btn = QToolButton()  # shows the File menu's action, which the main window gives it
        self.export_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay.addWidget(self.export_btn)
        self.export_note = QLabel()
        self.export_note.setWordWrap(True)
        self.export_note.setStyleSheet("color: #888;")
        lay.addWidget(self.export_note)
        lay.addStretch(1)

    def export_grain(self) -> str:
        """The grain mode an export uses now ("" while the settings have errors)."""
        rs = self.doc.sres.resolved
        g = settings.export().grain
        return g if g != "image" else rs.session.render.grain if rs is not None else ""

    def refresh(self) -> None:
        refresh_tree(self)
        g = self.export_grain()
        why = "" if settings.export().grain == "image" else " for every image, as set in Edit › Preferences"
        self.export_note.setText(f"Exports with {CHOICE_LABELS[g]} grain{why}." if g else "")
