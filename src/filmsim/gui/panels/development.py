"""Development inspector: all fields plus per-layer overrides keyed by the stock's layers."""

from __future__ import annotations

from PySide6.QtWidgets import QGroupBox, QLabel, QVBoxLayout, QWidget

from ...schema.models import Development, LayerOverride
from ..document import Document
from ..widgets.form import ModelForm
from .common import RefCombo, refresh_tree


class DevelopmentPanel(QWidget):
    def __init__(self, doc: Document):
        super().__init__()
        self.doc = doc
        lay = QVBoxLayout(self)
        self.ref = RefCombo(doc, "session", ("film", "development"), "development", "Development")
        lay.addWidget(self.ref)
        self.note = QLabel()
        self.note.setStyleSheet("color: #888;")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.form = ModelForm(doc, "development", Development, (), exclude=("schema_version", "type", "id", "inherits", "layer_overrides"))
        lay.addWidget(self.form)
        self.ov_box = QGroupBox("Per-layer overrides (layers of the current stock)")
        self.ov_lay = QVBoxLayout(self.ov_box)
        lay.addWidget(self.ov_box)
        lay.addStretch(1)
        self._ov_key: tuple = ()

    def _rebuild_overrides(self) -> None:
        st = self.doc.sres.parts.get("stock")
        ids = tuple(lay.get("id") for lay in (st.data.get("layers") or []) if isinstance(lay, dict) and lay.get("role") == "emulsion") if st else ()
        t = self.doc.target("development")
        extra = tuple(sorted(k for k in ((t.get(("layer_overrides",)) or {}) if t else {}) if k not in ids))
        key = (ids, extra, t.mode if t else None)
        if key == self._ov_key:
            return
        self._ov_key = key
        while self.ov_lay.count():
            w = self.ov_lay.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if not ids:
            self.ov_lay.addWidget(QLabel("No valid stock selected."))
        for lid in ids + extra:
            box = QGroupBox(lid if lid in ids else f"{lid} (not in stock!)")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(6, 2, 6, 2)
            bl.addWidget(ModelForm(self.doc, "development", LayerOverride, ("layer_overrides", lid)))
            self.ov_lay.addWidget(box)

    def refresh(self) -> None:
        t = self.doc.target("development")
        self.form.setEnabled(t is not None)
        self.ov_box.setEnabled(t is not None)
        if t is not None:
            self.note.setText(
                f"Edits stay with this image or session, on top of '{t.preset_id}'." if t.mode == "override"
                else f"Edits change preset '{t.preset_id}'" + (" (built-in: save under a new id)." if t.builtin else ".")
            )
        self._rebuild_overrides()
        refresh_tree(self)
