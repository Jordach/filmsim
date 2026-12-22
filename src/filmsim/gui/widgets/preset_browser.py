"""Preset browser: tabs per preset type, with file actions.

Built-ins carry a lock and are read-only; a user preset that shadows a
built-in id carries a warning.  New / Duplicate / Derive / Import write a
file to the user preset directory straight away (file operations are not on
the undo stack); edits to preset contents are.
"""

from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...presets import jsonio, paths, sidecar
from ...presets.library import PresetEntry, entry_from_data, load_file, new_entry, write_atomic
from ...presets.templates import derived_preset, new_preset
from ...schema.models import PRESET_ID_PATTERN, TYPE_DIRS
from ..document import Document

TABS = (("stock", "Stocks"), ("development", "Development"), ("output", "Output"), ("session", "Sessions"))


def ask_id(parent, title: str, default: str, lib) -> str | None:
    while True:
        text, ok = QInputDialog.getText(parent, title, "Preset id (kebab-case):", text=default)
        if not ok:
            return None
        text = text.strip()
        if not re.match(PRESET_ID_PATTERN, text):
            QMessageBox.warning(parent, title, "Use lowercase letters, digits and single hyphens, e.g. my-stock-400.")
            continue
        existing = lib.get(text)
        if existing is not None:
            what = "is a built-in preset, which can't be replaced" if existing.builtin else "already exists"
            QMessageBox.warning(parent, title, f"{text!r} {what}. Choose another id.")
            continue
        return text


class PresetBrowser(QWidget):
    activated = Signal(str, str)  # type, id

    def __init__(self, doc: Document):
        super().__init__()
        self.doc = doc
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        bar = QHBoxLayout()
        self.buttons = {}
        for name, tip, fn in (
            ("New", "New preset of this type", self.new),
            ("Duplicate", "Copy the selected preset", self.duplicate),
            ("Derive", "Derive from: create a child that inherits the selected preset", self.derive),
            ("Rename", "Rename (user presets only)", self.rename),
            ("Delete", "Delete (user presets only)", self.delete),
        ):
            b = QToolButton()
            b.setText(name)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
            self.buttons[name] = b
        bar.addStretch(1)
        lay.addLayout(bar)
        bar2 = QHBoxLayout()
        for name, tip, fn in (
            ("Import…", "Import a preset file into the user directory", self.import_),
            ("Export…", "Export the selected preset file", self.export),
            ("Reveal", "Reveal in folder", self.reveal),
        ):
            b = QToolButton()
            b.setText(name)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar2.addWidget(b)
            self.buttons[name] = b
        bar2.addStretch(1)
        lay.addLayout(bar2)
        self.tabs = QTabWidget()
        self.lists: dict[str, QListWidget] = {}
        for t, title in TABS:
            lw = QListWidget()
            lw.itemDoubleClicked.connect(lambda item, tt=t: self.activated.emit(tt, item.data(Qt.ItemDataRole.UserRole)))
            lw.currentItemChanged.connect(lambda *_: self._update_buttons())
            self.lists[t] = lw
            self.tabs.addTab(lw, title)
        self.tabs.currentChanged.connect(lambda *_: self._update_buttons())
        lay.addWidget(self.tabs)
        hint = "Double-click to use for the open image; again to reset your changes to it. 🔒 built-in (read-only) · ⚠ shadows a built-in · ● unsaved"
        self.setToolTip(hint)
        self.refresh()

    # ------------------------------------------------------------ state

    @property
    def lib(self):
        return self.doc.library

    def current_type(self) -> str:
        return TABS[self.tabs.currentIndex()][0]

    def current_entry(self) -> PresetEntry | None:
        item = self.lists[self.current_type()].currentItem()
        return self.lib.get(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def in_use(self) -> set[str]:
        s = self.doc.sres.session.data
        film = s.get("film") or {}
        entry = self.lib.get(self.doc.session_id)
        origin = (entry.data.get("based_on") if entry.image is not None else entry.inherits) if entry is not None else None
        used = {self.doc.session_id, origin, film.get("stock"), film.get("development"), s.get("output")}
        out = self.doc.sres.parts.get("output")
        if out is not None and isinstance(out.data.get("print"), dict):
            used |= {out.data["print"].get("paper_stock"), out.data["print"].get("paper_development")}
        return {u for u in used if isinstance(u, str)}

    def refresh(self) -> None:
        used = self.in_use()
        for t, lw in self.lists.items():
            cur = lw.currentItem().data(Qt.ItemDataRole.UserRole) if lw.currentItem() else None
            lw.blockSignals(True)
            lw.clear()
            for e in self.lib.by_type(t):
                text = ("🔒 " if e.builtin else "") + e.id + (" ⚠" if e.shadows else "") + (" ●" if e.dirty else "")
                if e.name and e.name != e.id:
                    text += f"  —  {e.name}"
                if e.inherits:
                    text += f"   ⟵ {e.inherits}"
                it = QListWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, e.id)
                tip = [str(e.path) if e.path else "(not saved yet)"]
                if e.shadows is not None:
                    tip.append(f"Shadows built-in {e.shadows.path}")
                it.setToolTip("\n".join(tip))
                if e.id in used:
                    f = QFont(it.font())
                    f.setBold(True)
                    it.setFont(f)
                lw.addItem(it)
                if e.id == cur:
                    lw.setCurrentItem(it)
            lw.blockSignals(False)
        self._update_buttons()

    def select(self, type_name: str, preset_id: str) -> None:
        idx = [t for t, _ in TABS].index(type_name)
        self.tabs.setCurrentIndex(idx)
        lw = self.lists[type_name]
        for i in range(lw.count()):
            if lw.item(i).data(Qt.ItemDataRole.UserRole) == preset_id:
                lw.setCurrentRow(i)

    def _update_buttons(self) -> None:
        e = self.current_entry()
        user = e is not None and not e.builtin
        for n in ("Duplicate", "Derive", "Export…", "Reveal"):
            self.buttons[n].setEnabled(e is not None)
        for n in ("Rename", "Delete"):
            self.buttons[n].setEnabled(user)

    # ------------------------------------------------------------ helpers

    def _create(self, data: dict, activate: bool = True) -> PresetEntry | None:
        entry = new_entry(data)
        try:
            self.lib.save(entry, self.lib.path_for(entry))
        except OSError as e:
            QMessageBox.critical(self, "Save preset", str(e))
            return None
        entry.root = self.lib.user_root
        self.lib.add(entry)
        self.doc.library_changed.emit()
        self.doc.notify()
        self.select(entry.type or "stock", entry.id)
        if activate:
            self.activated.emit(entry.type, entry.id)
        return entry

    # ------------------------------------------------------------ actions

    def new(self) -> None:
        t = self.current_type()
        pid = ask_id(self, f"New {t}", self.lib.unique_id(f"my-{t}"), self.lib)
        if pid:
            self._create(new_preset(t, pid, pid))

    def duplicate(self) -> PresetEntry | None:
        e = self.current_entry()
        if e is None:
            return None
        pid = ask_id(self, "Duplicate", self.lib.unique_id(f"{e.id}-copy"), self.lib)
        if not pid:
            return None
        data = copy.deepcopy(e.data)
        data["id"] = pid
        data["name"] = f"{e.name} (copy)"
        return self._create(data)

    def derive(self, pid: str | None = None) -> PresetEntry | None:
        e = self.current_entry()
        if e is None:
            return None
        pid = pid or ask_id(self, f"Derive from {e.id}", self.lib.unique_id(f"{e.id}-variant"), self.lib)
        if not pid:
            return None
        return self._create(derived_preset(e.type or "stock", pid, e.id, f"{e.name} (derived)"))

    def rename(self) -> None:
        e = self.current_entry()
        if e is None or e.builtin:
            return
        pid = ask_id(self, f"Rename {e.id}", e.id, self.lib)
        if not pid or pid == e.id:
            return
        old_id, old_path = e.id, e.path
        e.data["id"] = pid
        e.id = pid
        self.lib.entries.pop(old_id, None)
        self.lib.add(e)
        e.path = self.lib.path_for(e)
        self.lib.save(e, e.path)
        if old_path is not None and old_path != e.path and old_path.exists():
            old_path.unlink()
        refs = [x.id for x in self.lib.entries.values() if x.inherits == old_id and x.image is None]
        self._retarget_session(old_id, pid)
        if refs:
            QMessageBox.information(self, "Rename", f"These presets still inherit {old_id!r}: {', '.join(refs)}. Update them by hand.")
        self.doc.library_changed.emit()
        self.doc.notify()

    def _retarget_session(self, old: str, new: str) -> None:
        entry = self.doc.session_entry
        s = self.doc.sres.session.data  # the reference may be inherited
        # inherited overrides stop applying once this session names another preset: keep them
        moved = {p: self.doc.effective_overrides(p[-1]) for p in (("film", "stock"), ("film", "development"), ("output",))
                 if paths.get(s, p) == old}
        for p in list(moved):  # a copy that differs from the preset stays as it is
            c = self.doc.sres.copies.get(p[-1])
            if c is not None and not sidecar.same_look(c, sidecar.snapshot(self.lib, new)):
                del moved[p]

        def fn(d: dict) -> None:
            if d.get("inherits") == old:
                d["inherits"] = new
            for p, ov in moved.items():
                paths.set_(d, p, new)
                if ov:
                    paths.set_(d, ("overrides", p[-1]), ov)

        self.doc.edit(entry, f"Use {new}", fn)

    def delete(self) -> None:
        e = self.current_entry()
        if e is None or e.builtin:
            return
        if QMessageBox.question(self, "Delete preset", f"Delete {e.id!r} ({e.path})? This cannot be undone.") != QMessageBox.StandardButton.Yes:
            return
        if e.id in (self.doc.session_id, self.doc.session_entry.inherits):
            QMessageBox.warning(self, "Delete preset", "Cannot delete the session preset in use.")
            return
        if e.path is not None and e.path.exists():
            e.path.unlink()
        self.lib.remove(e.id)
        self.doc.library_changed.emit()
        self.doc.notify()

    def import_(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Import preset", "", "Preset (*.json *.jsonc)")
        if not fn:
            return
        e = load_file(Path(fn))
        if e.type is None:
            QMessageBox.warning(self, "Import", "\n".join(i.message for i in e.load_issues))
            return
        if self.lib.get(e.id) is not None:
            pid = ask_id(self, "Import: id exists", self.lib.unique_id(e.id), self.lib)
            if not pid:
                return
            e.data["id"] = pid
        self._create(copy.deepcopy(e.data), activate=False)

    def export(self) -> None:
        e = self.current_entry()
        if e is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Export preset", f"{e.id}.json", "Preset (*.json)")
        if not fn:
            return
        if self.lib.factory_root(Path(fn)) is not None:
            QMessageBox.warning(self, "Export preset", "The built-in preset folder is read-only. Choose another folder.")
            return
        try:
            write_atomic(Path(fn), jsonio.format_preset(e.data))
        except OSError as ex:
            QMessageBox.critical(self, "Export preset", str(ex))

    def reveal(self) -> None:
        e = self.current_entry()
        if e is None:
            return
        target = e.path if e.path is not None else (self.lib.user_root.path / TYPE_DIRS[e.type or "stock"] if self.lib.user_root else None)
        if target is None:
            return
        if sys.platform == "win32":
            if target.is_file():
                subprocess.Popen(["explorer", "/select,", str(target)])
            else:
                target.mkdir(parents=True, exist_ok=True)
                os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            folder = target.parent if target.is_file() else target
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])


__all__ = ["PresetBrowser", "ask_id", "entry_from_data"]
