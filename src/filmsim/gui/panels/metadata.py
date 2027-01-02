"""Metadata of JPEG exports, on the Output tab."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QGroupBox, QLineEdit, QVBoxLayout, QWidget

from ...io import metadata
from ...schema.models import SHARED_METADATA, Metadata
from ..document import Document
from ..widgets.form import FieldEditor
from .common import image_of, metadata_of

LABELS = {"focal_length_mm": "focal length", "exposure_time_s": "exposure time", "iso": "ISO", "date": "date taken"}


class MetadataField(FieldEditor):
    """A line of text.  While it is blank it shows what the RAW says, in grey."""

    BLANK_IS_NONE = True

    def _make_editor(self) -> QWidget:
        w = QLineEdit()
        w.editingFinished.connect(self._typed)
        return w

    def _set_editor(self, v: Any) -> None:
        if not self.editor.hasFocus():
            self.editor.setText(metadata.show(self.meta.key, v))

    def _typed(self) -> None:
        t = self.target
        now = t.get(self.path) if t is not None else None
        text = self.editor.text()
        if text.strip() == metadata.show(self.meta.key, now):  # also if it is shown rounded
            return
        try:
            self._commit(metadata.parse(self.meta.key, text), merge=False)
        except ValueError as e:
            self.editor.setText(metadata.show(self.meta.key, now))
            self.doc.message.emit(str(e))

    def set_in_file(self, v: Any) -> None:
        self.editor.setPlaceholderText(metadata.show(self.meta.key, v))


class MetadataBox(QGroupBox):
    """Artist and copyright can be set in a session preset.  The rest is about one picture, so it needs an image."""

    def __init__(self, doc: Document):
        super().__init__("Metadata")
        self.doc = doc
        self.setToolTip("Written into JPEG exports, grey values are from the RAW")
        lay = QVBoxLayout(self)
        lay.setSpacing(2)
        self.fields: dict[str, MetadataField] = {}
        for key in Metadata.model_fields:
            w = self.fields[key] = MetadataField(doc, "session", ("metadata", key), Metadata, key, LABELS.get(key))
            lay.addWidget(w)
            if isinstance(w.editor, QLineEdit) and (n := _max_length(key)):
                w.editor.setMaxLength(n)

    def refresh(self) -> None:
        image = image_of(self.doc)
        found = metadata_of(image)
        for k, w in self.fields.items():
            w.set_in_file(found.get(k))
            w.refresh()
            if image is None and k not in SHARED_METADATA:
                w.setEnabled(False)


def _max_length(key: str) -> int | None:
    return next((m.max_length for m in Metadata.model_fields[key].metadata if hasattr(m, "max_length")), None)
