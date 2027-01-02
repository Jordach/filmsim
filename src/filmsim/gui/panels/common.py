"""Shared panel helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollArea, QWidget

from ...io import metadata
from ...presets.groups import grouped
from ...presets.library import Library, PresetEntry
from ...presets.paths import IdPath
from ..document import Document

REFRESHABLE = ("FieldEditor", "FilmTimeField", "PointsEditor", "SpectralCurveEditor", "PopulationTable", "CouplerMatrix",
               "SpectralOverview", "RefCombo", "WhiteBalanceEditor", "LensEditor", "VariationRow")


ITEM_FLAGS = Qt.ItemDataRole.UserRole - 1  # where Qt's standard item model keeps an item's flags


def image_of(doc: Document) -> Path | None:
    """The image the session is for."""
    e = doc.session_entry
    if e.image is not None:
        return e.image
    path = (doc.sres.session.data.get("input") or {}).get("path")
    if not path:
        return None
    return e.path.parent / path if e.path is not None else Path(path)  # an absolute path stays as it is


def metadata_of(image: Path | None) -> dict[str, Any]:
    """What the image itself says, read again only when the file has changed."""
    try:
        return _metadata_of(image, image.stat().st_mtime_ns) if image is not None else {}
    except OSError:
        return {}


@lru_cache(maxsize=4)
def _metadata_of(image: Path, _changed: int) -> dict[str, Any]:
    return metadata.in_file(image)


def refresh_tree(root: QWidget) -> None:
    """Call refresh() on every refreshable descendant (and root)."""
    seen = set()
    for w in [root, *root.findChildren(QWidget)]:
        if type(w).__name__ in REFRESHABLE and id(w) not in seen:
            seen.add(id(w))
            w.refresh()


def scrolled(w: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(w)
    sa.setFrameShape(QScrollArea.Shape.NoFrame)
    return sa


def preset_label(e: PresetEntry) -> str:
    lock = "🔒 " if e.builtin else ""
    warn = " ⚠" if e.shadows is not None else ""
    return f"{lock}{e.id}{warn}"


def fill_combo(combo: QComboBox, lib: Library, entries: Iterable[PresetEntry]) -> None:
    """Presets under their headings, which can't be chosen."""
    for heading, members in grouped(lib, entries):
        combo.addItem(heading)
        i = combo.count() - 1  # set through roles: Python handles on the items would outlive clear()
        combo.setItemData(i, 0, ITEM_FLAGS)
        font = QFont(combo.font())
        font.setBold(True)
        combo.setItemData(i, font, Qt.ItemDataRole.FontRole)
        for e in members:
            combo.addItem(preset_label(e), e.id)


class RefCombo(QWidget):
    """Combo box choosing a preset id, written to ``path`` of an edit target."""

    def __init__(self, doc: Document, kind: str, path: IdPath, ptype: str, label: str,
                 accept: Callable[[PresetEntry], bool] | None = None):
        super().__init__()
        self.doc, self.kind, self.path, self.ptype, self.accept = doc, kind, path, ptype, accept
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(label)
        lab.setFixedWidth(150)
        lay.addWidget(lab)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(200)
        self.combo.currentIndexChanged.connect(self._changed)
        self.combo.activated.connect(self._activated)  # also sent when the same entry is picked again
        self._just_chosen: str | None = None
        lay.addWidget(self.combo, 1)
        doc.register(kind, path, self)
        self.refresh()

    def refresh(self) -> None:
        t = self.doc.target(self.kind)
        cur = t.get(self.path) if t is not None else None
        self.combo.blockSignals(True)
        self.combo.clear()
        lib = self.doc.library
        fill_combo(self.combo, lib, [e for e in lib.by_type(self.ptype) if self.accept is None or self.accept(e) or e.id == cur])
        i = self.combo.findData(cur) if cur is not None else -1
        if i < 0 and cur is not None:
            held = any(c.get("id") == cur for c in self.doc.sres.copies.values())
            self.combo.addItem(f"{cur} ({'only in this image' if held else 'missing'})", cur)
            i = self.combo.count() - 1
        self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)
        self.setEnabled(t is not None)

    def _changed(self, i: int) -> None:
        t = self.doc.target(self.kind)
        v = self.combo.itemData(i)
        if t is not None and v is not None and v != t.get(self.path):
            self._just_chosen = v
            text = f"Choose {self.ptype} {v}"
            if self.kind == "session":
                self.doc.use_preset(self.path, v, text)
            else:
                t.set(self.path, v, text=text, merge=False)

    def _activated(self, i: int) -> None:
        """The entry already in use was picked: reset it."""
        v = self.combo.itemData(i)
        chosen, self._just_chosen = self._just_chosen, None
        t = self.doc.target(self.kind)
        if t is None or v is None or v == chosen or v != t.get(self.path):
            return  # a new choice, handled by _changed
        if self.kind == "session":
            self.doc.use_preset(self.path, v)
        else:
            self.doc.renew_copy(self.path[-1], v)

    def flash(self) -> None:
        self.combo.setFocus()
