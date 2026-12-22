"""The editing document: library + current session + undo stack.

All model changes go through :meth:`Document.edit`, which pushes a snapshot
command on the ``QUndoStack``.  Presets are small, so storing before/after
copies of the edited file's data is simple and makes every edit undoable,
structural ones included.

An :class:`EditTarget` says where an edit to the stock / development / output
panel lands: in the session's ``overrides`` (default) or in the referenced
preset file itself.
"""

from __future__ import annotations

import copy
import time
import weakref
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from ..presets import jsonio, paths, sidecar
from ..presets.library import Library, PresetEntry
from ..presets.paths import IdPath
from ..presets.resolve import Resolution, merge_chain
from ..presets.session import SessionResolution, merged_overrides, resolve_session

MERGE_WINDOW_S = 2.0
OVERRIDE_KINDS = ("stock", "development", "output")
KINDS = ("session", "stock", "development", "output", "paper_stock", "paper_development")


class SnapshotCommand(QUndoCommand):
    def __init__(self, doc: Document, entry: PresetEntry, before: dict, after: dict, text: str, merge_key: Any):
        super().__init__(text)
        self.doc = doc
        self.entry = entry
        self.before = before
        self.after = after
        self.merge_key = merge_key
        self.stamp = time.monotonic()
        self._first = True

    def id(self) -> int:  # noqa: A003 - Qt API
        return 1 if self.merge_key is not None else -1

    def mergeWith(self, other: QUndoCommand) -> bool:  # noqa: N802 - Qt API
        if (
            isinstance(other, SnapshotCommand)
            and other.entry is self.entry
            and other.merge_key == self.merge_key
            and other.stamp - self.stamp < MERGE_WINDOW_S
        ):
            self.after = other.after
            self.stamp = other.stamp
            return True
        return False

    def redo(self) -> None:
        self.entry.data = copy.deepcopy(self.after)
        self.doc.notify()

    def undo(self) -> None:
        self.entry.data = copy.deepcopy(self.before)
        self.doc.notify()


class Document(QObject):
    changed = Signal()  # data changed (re-resolved)
    library_changed = Signal()  # presets added / removed / renamed
    session_switched = Signal()
    mode_changed = Signal(str)
    message = Signal(str)  # for the status bar

    def __init__(self, library: Library, session_id: str):
        super().__init__()
        self.library = library
        self.session_id = session_id
        self.undo_stack = QUndoStack(self)
        self.edit_mode = "override"  # or "preset"
        self.registry: dict[tuple[str, IdPath], weakref.ref] = {}
        self.sres: SessionResolution = resolve_session(library, session_id)

    # ------------------------------------------------------------ state

    @property
    def session_entry(self) -> PresetEntry:
        e = self.library.get(self.session_id)
        assert e is not None
        return e

    def notify(self) -> None:
        self.sres = resolve_session(self.library, self.session_id)
        self.changed.emit()

    def set_session(self, session_id: str) -> None:
        self.session_id = session_id
        self.undo_stack.clear()
        self.sres = resolve_session(self.library, session_id)
        self.session_switched.emit()
        self.changed.emit()

    def set_edit_mode(self, mode: str) -> None:
        if mode != self.edit_mode:
            self.edit_mode = mode
            self.mode_changed.emit(mode)
            self.changed.emit()

    def dirty_entries(self) -> list[PresetEntry]:
        return [e for e in self.library.entries.values() if e.dirty]

    # ------------------------------------------------------------ editing

    def edit(self, entry: PresetEntry, text: str, fn: Callable[[dict], None], merge_key: Any = None) -> bool:
        before = copy.deepcopy(entry.data)
        after = copy.deepcopy(before)
        fn(after)
        if after == before:
            return False
        self.undo_stack.push(SnapshotCommand(self, entry, before, after, text, merge_key))
        return True

    def set_session_value(self, path: IdPath, value: Any, text: str | None = None, merge: bool = True) -> None:
        entry = self.session_entry
        self.edit(
            entry,
            text or f"Set {'.'.join(map(str, path))}",
            lambda d: paths.set_(d, path, value),
            merge_key=("session", path) if merge else None,
        )

    def use_preset(self, path: IdPath, preset_id: str, text: str | None = None) -> None:
        """Load a preset into the session.

        Session overrides on that part are dropped in the same undo step.
        Kept, they would hide the preset's values, or name layers it doesn't
        have.  Choosing the preset already in use resets it: its overrides go,
        and so do unsaved edits to the preset itself.
        """
        kind = path[-1]
        session = self.session_entry
        same = paths.get(self.sres.session.data, path) == preset_id  # maybe inherited
        dropped = bool((session.data.get("overrides") or {}).get(kind))

        def fn(d: dict) -> None:
            if dropped:
                d["overrides"][kind] = {}
            if not same:
                paths.set_(d, path, preset_id)

        if not same:
            self.edit(session, text or f"Use {preset_id}", fn)
            if dropped:
                self.message.emit(f"Loaded {preset_id}. Edits to the previous {kind} preset were dropped; Undo brings them back.")
            return
        entry = self.library.get(preset_id)
        if not dropped and (entry is None or not entry.dirty):
            return
        self.undo_stack.beginMacro(f"Reset {preset_id}")  # one undo step for both
        self.edit(session, f"Reset {preset_id}", fn)
        self.revert_preset(preset_id)
        self.undo_stack.endMacro()
        self.message.emit(f"Reset {preset_id}. Undo brings the edits back.")

    def apply_session(self, preset_id: str) -> None:
        """Apply a session preset to the open image, dropping the image's own edits.

        Applying the one already in use resets the image, and unsaved edits to
        the preset itself.
        """
        entry = self.session_entry
        assert entry.image is not None
        after = sidecar.rebase(entry.data, preset_id)
        same = entry.inherits == preset_id
        preset = self.library.get(preset_id)
        if entry.data == after and (preset is None or not preset.dirty):
            return

        def fn(d: dict) -> None:
            d.clear()
            d.update(after)

        text = f"{'Reset to' if same else 'Apply'} {preset_id}"
        self.undo_stack.beginMacro(text)
        self.edit(entry, text, fn)
        if same:
            self.revert_preset(preset_id)
        self.undo_stack.endMacro()
        self.message.emit(f"{'Reset' if same else 'Applied'} {preset_id}{' on' if same else ' to'} {entry.image.name}. "
                          "Undo brings the image's previous edits back.")

    def effective_overrides(self, kind: str) -> dict:
        """Overrides applied to ``kind``, including those inherited from a session preset."""
        return merged_overrides(self.sres.session, kind)

    def revert_preset(self, preset_id: str) -> bool:
        """Undo-able return of a preset to its saved state.  False if there was nothing to revert."""
        entry = self.library.get(preset_id)
        if entry is None or entry.saved_text is None or not entry.dirty:
            return False
        saved = jsonio.loads(entry.saved_text)

        def fn(d: dict) -> None:
            d.clear()
            d.update(saved)

        if not self.edit(entry, f"Reset {preset_id}", fn):
            return False
        self.message.emit(f"Reset {preset_id} to its saved values. Undo brings the edits back.")
        return True

    def target(self, kind: str) -> EditTarget | None:
        if kind == "session":
            return EditTarget(self, "session", "preset", self.session_id)
        res = self.sres.parts.get(kind)
        if res is None:
            return None
        mode = self.edit_mode if kind in OVERRIDE_KINDS else "preset"
        return EditTarget(self, kind, mode, res.id)

    # ------------------------------------------------------------ navigation

    def register(self, kind: str, path: IdPath, widget: Any) -> None:
        self.registry[(kind, path)] = weakref.ref(widget)

    def lookup(self, kind: str, path: IdPath) -> Any:
        """Registered widget for ``path`` or its nearest registered ancestor."""
        for n in range(len(path), -1, -1):
            ref = self.registry.get((kind, path[:n]))
            w = ref() if ref is not None else None
            if w is not None:
                try:
                    w.isVisible()
                except RuntimeError:  # deleted C++ object
                    continue
                return w
        return None


class EditTarget:
    """Where edits to one part of the session land, and how to read values."""

    def __init__(self, doc: Document, kind: str, mode: str, preset_id: str):
        self.doc = doc
        self.kind = kind
        self.mode = mode
        self.preset_id = preset_id

    # -- reading

    @property
    def resolution(self) -> Resolution | None:
        if self.kind == "session":
            return self.doc.sres.session
        return self.doc.sres.parts.get(self.kind)

    @property
    def data(self) -> dict:
        r = self.resolution
        return r.data if r is not None else {}

    def get(self, path: IdPath, default: Any = None) -> Any:
        return paths.get(self.data, path, default)

    @property
    def owner(self) -> PresetEntry:
        if self.mode == "override":
            return self.doc.session_entry
        e = self.doc.library.get(self.preset_id)
        assert e is not None
        return e

    @property
    def label(self) -> str:
        return f"session:{self.doc.session_id}" if self.mode == "override" else self.preset_id

    def local_of(self, owner_data: dict, create: bool = True) -> dict:
        if self.mode != "override":
            return owner_data
        if not create:
            ov = owner_data.get("overrides") or {}
            return ov.get(self.kind) or {}
        ov = owner_data.setdefault("overrides", {})
        if not isinstance(ov.get(self.kind), dict):
            ov[self.kind] = {}
        return ov[self.kind]

    @property
    def local(self) -> dict:
        return self.local_of(self.owner.data, create=False)

    @property
    def has_parent(self) -> bool:
        if self.mode == "override":
            return True
        return self.owner.inherits is not None

    def parent_data(self) -> dict | None:
        """Resolved data without this target's own local data."""
        if not self.has_parent:
            return None
        r = self.resolution
        if r is None:
            return None
        rest = [(lab, loc) for lab, loc in r.chain if lab != self.label]
        merged, _ = merge_chain(list(reversed(rest)))
        return merged

    def is_local(self, path: IdPath) -> bool:
        return paths.has(self.local, path)

    def is_inherited(self, path: IdPath) -> bool:
        return self.has_parent and not self.is_local(path)

    def provenance(self, path: IdPath) -> str:
        r = self.resolution
        return r.provenance(path) if r is not None else "?"

    @property
    def builtin(self) -> bool:
        return self.owner.builtin

    # -- writing

    def set(self, path: IdPath, value: Any, text: str | None = None, merge: bool = True) -> bool:
        return self.doc.edit(
            self.owner,
            text or f"Set {self.kind} {_fmt_path(path)}",
            lambda d: paths.set_(self.local_of(d), path, value),
            merge_key=(self.kind, self.mode, path) if merge else None,
        )

    def reset(self, path: IdPath) -> bool:
        return self.doc.edit(
            self.owner, f"Reset {_fmt_path(path)} to parent", lambda d: paths.delete(self.local_of(d), path)
        )

    def apply(self, text: str, fn: Callable[[dict, dict | None, dict], None]) -> bool:
        """Structural edit: ``fn(local, parent_data, resolved_data)``."""
        parent = self.parent_data()
        resolved = copy.deepcopy(self.data)
        return self.doc.edit(self.owner, text, lambda d: fn(self.local_of(d), parent, resolved))


def _fmt_path(path: IdPath) -> str:
    out = []
    for s in path:
        out.append(repr(s) if isinstance(s, paths.Ident) else str(s))
    return ".".join(out)
