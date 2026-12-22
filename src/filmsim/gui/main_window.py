"""Main window: preset browser (left), preview (centre), inspector (right),
validation (bottom)."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QScrollArea,
    QTabWidget,
    QToolBar,
    QWidget,
)

from ..presets import jsonio
from ..presets.issues import Issue
from ..presets.library import Library, PresetEntry, load_file, new_entry
from ..presets.paths import Ident
from ..presets.templates import new_preset
from .document import Document
from .panels.common import scrolled
from .panels.development import DevelopmentPanel
from .panels.input import InputPanel
from .panels.output import OutputPanel
from .panels.render import RenderPanel
from .panels.stock import StockPanel
from .render_controller import RenderController
from .widgets.preset_browser import PresetBrowser, ask_id
from .widgets.preview import PreviewPane
from .widgets.validation_panel import ValidationPanel

TAB_INPUT, TAB_STOCK, TAB_DEV, TAB_OUTPUT, TAB_RENDER = range(5)
KIND_TAB = {"stock": TAB_STOCK, "paper_stock": TAB_STOCK, "development": TAB_DEV, "output": TAB_OUTPUT,
            "paper_development": TAB_DEV}


def untitled_session(lib: Library) -> PresetEntry:
    sid = lib.unique_id("untitled-session")
    base = lib.get("session-example")
    if base is not None and base.type == "session":
        data = copy.deepcopy(base.data)
        data.update({"id": sid, "name": "Untitled session", "inherits": None})
        data.setdefault("input", {})["path"] = None
    else:
        data = new_preset("session", sid, "Untitled session")
    e = new_entry(data)
    e.saved_text = jsonio.format_preset(e.data)  # clean until edited
    lib.add(e)
    return e


class MainWindow(QMainWindow):
    def __init__(self, library: Library | None = None, session_id: str | None = None):
        super().__init__()
        self.library = library if library is not None else Library()
        if session_id is None or self.library.get(session_id) is None:
            session_id = untitled_session(self.library).id
        self.doc = Document(self.library, session_id)
        self.resize(1500, 950)

        # centre
        self.preview = PreviewPane()
        self.setCentralWidget(self.preview)

        # inspector
        self.inspector = QTabWidget()
        self.input_panel = InputPanel(self.doc)
        self.stock_panel = StockPanel(self.doc)
        self.dev_panel = DevelopmentPanel(self.doc)
        self.output_panel = OutputPanel(self.doc, show_paper=self.show_paper_stock)
        self.render_panel = RenderPanel(self.doc)
        self.panels = [self.input_panel, self.stock_panel, self.dev_panel, self.output_panel, self.render_panel]
        for p, title in zip(self.panels, ("Input", "Stock", "Development", "Output", "Render"), strict=True):
            self.inspector.addTab(p if p is self.stock_panel else scrolled(p), title)
        self.inspector.currentChanged.connect(lambda *_: self.refresh_current_panel())
        dock = QDockWidget("Inspector", self)
        dock.setObjectName("inspector")
        dock.setWidget(self.inspector)
        dock.setMinimumWidth(560)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        self.browser = PresetBrowser(self.doc)
        self.browser.activated.connect(self.use_preset)
        bdock = QDockWidget("Presets", self)
        bdock.setObjectName("presets")
        bdock.setWidget(self.browser)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, bdock)

        self.validation = ValidationPanel()
        self.validation.activated.connect(self.jump_to)
        vdock = QDockWidget("Validation", self)
        vdock.setObjectName("validation")
        vdock.setWidget(self.validation)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, vdock)

        self.resizeDocks([vdock], [160], Qt.Orientation.Vertical)
        self.resizeDocks([bdock, dock], [300, 600], Qt.Orientation.Horizontal)
        self._build_actions()
        self.status_label = QLabel()
        self.statusBar().addPermanentWidget(self.status_label)

        self.renderer = RenderController(self.doc)
        self.renderer.rendered.connect(self._rendered)
        self.renderer.blocked.connect(self._blocked)
        self.renderer.exported.connect(self._exported)
        self._export_progress: QProgressDialog | None = None
        self._last_export_dir = ""

        self.doc.changed.connect(self.on_changed)
        self.doc.message.connect(lambda m: self.statusBar().showMessage(m, 10000))
        self.doc.library_changed.connect(self.browser.refresh)
        self.doc.mode_changed.connect(lambda m: self.mode_combo.setCurrentIndex(0 if m == "override" else 1))
        self.on_changed()

    # ------------------------------------------------------------ actions

    def _build_actions(self) -> None:
        m = self.menuBar()
        f = m.addMenu("&File")
        self.act_new = f.addAction("New session", self.new_session)
        self.act_open = f.addAction("Open session…", self.open_session)
        f.addAction("Open image…", self.input_panel.open_image, QKeySequence("Ctrl+I"))
        self.act_export = f.addAction("Export full size…", self.export_image, QKeySequence("Ctrl+E"))
        self.act_export.setToolTip("Render the current settings at full RAW resolution and save as JPEG or PNG.")
        f.addSeparator()
        self.act_save = f.addAction("Save", self.save, QKeySequence.StandardKey.Save)
        f.addAction("Save session as…", self.save_session_as, QKeySequence("Ctrl+Shift+S"))
        f.addSeparator()
        f.addAction("Quit", self.close, QKeySequence.StandardKey.Quit)
        e = m.addMenu("&Edit")
        self.act_undo = self.doc.undo_stack.createUndoAction(self, "Undo")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo = self.doc.undo_stack.createRedoAction(self, "Redo")
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        e.addAction(self.act_undo)
        e.addAction(self.act_redo)
        p = m.addMenu("&Presets")
        p.addAction("Save overrides as new preset…", self.save_overrides_as_preset)
        p.addAction("Reload presets from disk", self.reload_presets)
        p.addAction("Open my presets folder", self.open_user_presets)

        tb = QToolBar("Main")
        tb.setObjectName("main-toolbar")
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addAction(self.act_save)
        tb.addSeparator()
        tb.addWidget(QLabel(" Edits to stock / development / output go to: "))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Session overrides", "The preset file"])
        self.mode_combo.setToolTip("Session overrides (default) leave the presets untouched; "
                                   "'Save overrides as new preset…' turns them into a child preset.")
        self.mode_combo.currentIndexChanged.connect(lambda i: self.doc.set_edit_mode("override" if i == 0 else "preset"))
        tb.addWidget(self.mode_combo)
        sov = QAction("Save overrides as preset…", self)
        sov.triggered.connect(self.save_overrides_as_preset)
        tb.addAction(sov)
        self.addToolBar(tb)

    # ------------------------------------------------------------ refresh

    def refresh_current_panel(self) -> None:
        self.panels[self.inspector.currentIndex()].refresh()

    def on_changed(self) -> None:
        self.refresh_current_panel()
        self.validation.set_issues(self.doc.sres.issues)
        self.browser.refresh()
        dirty = self.doc.dirty_entries()
        names = ", ".join(e.id for e in dirty)
        self.setWindowTitle(f"filmsim — {self.doc.session_id}{' *' if dirty else ''}  [Phase 2: B&W simulation]")
        self.status_label.setText(f"Unsaved: {names}" if dirty else "All saved")
        self.renderer.schedule()

    # ------------------------------------------------------------ export

    def _default_export_path(self) -> str:
        s = self.doc.session_entry.data or {}
        src = (s.get("input") or {}).get("path")
        stock = (s.get("film") or {}).get("stock") or "render"
        if src:
            p = Path(src)
            if not p.is_absolute() and self.doc.session_entry.path is not None:
                p = self.doc.session_entry.path.parent / p
            folder = self._last_export_dir or str(p.parent)
            return str(Path(folder) / f"{p.stem}_{stock}.jpg")
        return str(Path(self._last_export_dir or Path.home()) / f"test-chart_{stock}.jpg")

    def export_image(self, path: str | None = None) -> None:
        """Ask for a file, then render at full size in the background and save it."""
        if path is None:
            path, flt = QFileDialog.getSaveFileName(
                self, "Export full size", self._default_export_path(),
                "JPEG (*.jpg *.jpeg);;PNG (*.png);;TIFF 16-bit (*.tif *.tiff)")
            if not path:
                return
            if not Path(path).suffix:
                path += ".png" if flt.startswith("PNG") else ".tif" if flt.startswith("TIFF") else ".jpg"
        err = self.renderer.export(path)
        if err:
            QMessageBox.warning(self, "Export", err)
            return
        self._last_export_dir = str(Path(path).parent)
        grain = self.doc.sres.resolved.session.render.grain if self.doc.sres.resolved else ""
        slow = " Monte Carlo grain at full size can take several minutes." if grain == "monte_carlo" else ""
        dlg = QProgressDialog(f"Rendering {Path(path).name} at full size…{slow}", "Cancel", 0, 0, self)
        dlg.setWindowTitle("Export")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)
        dlg.canceled.connect(self.renderer.cancel_export)
        self._export_progress = dlg
        self.act_export.setEnabled(False)
        self.statusBar().showMessage(f"Exporting {Path(path).name}…")

    def _exported(self, path: str, msg: str) -> None:
        if self._export_progress is not None:
            self._export_progress.canceled.disconnect()
            self._export_progress.close()
            self._export_progress = None
        self.act_export.setEnabled(True)
        self.statusBar().showMessage(msg, 8000)
        if not path and not msg.endswith("cancelled."):
            QMessageBox.warning(self, "Export", msg)

    def _rendered(self, out, msg: str) -> None:
        if out is None:
            self.preview.canvas.set_message(msg)
            return
        self.preview.set_result(out)
        self.input_panel.set_status(msg)
        img = self.renderer.current_image()
        self.stock_panel.set_image_hw(img.full_hw if img is not None else None)
        self.input_panel.lens.set_file_lens(*((img.focal_length_mm, img.lens_name) if img is not None else (None, "")))

    def _blocked(self, msg: str) -> None:
        self.preview.canvas.set_message(msg)

    # ------------------------------------------------------------ presets / sessions

    def use_preset(self, type_name: str, preset_id: str) -> None:
        if type_name == "session":
            if preset_id == self.doc.session_id:
                if self.doc.session_entry.dirty and self._confirm_reset():
                    self.doc.revert_preset(preset_id)
                return
            if self.doc.session_entry.dirty and not self._confirm_discard():
                return
            self.doc.set_session(preset_id)
            return
        path = {"stock": ("film", "stock"), "development": ("film", "development"), "output": ("output",)}[type_name]
        self.doc.use_preset(path, preset_id)
        if type_name == "stock":
            self.stock_panel.show_film()
        self.inspector.setCurrentIndex({"stock": TAB_STOCK, "development": TAB_DEV, "output": TAB_OUTPUT}[type_name])

    def show_paper_stock(self) -> None:
        self.inspector.setCurrentIndex(TAB_STOCK)
        self.stock_panel.show_paper()

    def _confirm_discard(self) -> bool:
        r = QMessageBox.question(self, "Unsaved session", "The current session has unsaved changes. Switch anyway?")
        return r == QMessageBox.StandardButton.Yes

    def _confirm_reset(self) -> bool:
        r = QMessageBox.question(self, "Reset session", "Reset the current session to its last saved state? "
                                 "This includes the opened image and the chosen presets. Undo brings it back.")
        return r == QMessageBox.StandardButton.Yes

    def new_session(self) -> None:
        e = untitled_session(self.library)
        self.doc.library_changed.emit()
        self.doc.set_session(e.id)

    def open_session(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Open session", "", "Session (*.json *.jsonc)")
        if not fn:
            return
        from pathlib import Path

        e = load_file(Path(fn))
        if e.type != "session":
            QMessageBox.warning(self, "Open session", "Not a session preset.")
            return
        existing = self.library.get(e.id)
        if existing is None or existing.path is None or existing.path.resolve() != Path(fn).resolve():
            if existing is not None:
                QMessageBox.warning(self, "Open session", f"A preset with id {e.id!r} is already loaded.")
                return
            self.library.add(e)
            self.doc.library_changed.emit()
        self.doc.set_session(e.id)

    def open_user_presets(self) -> None:
        root = self.library.user_root
        if root is not None:
            root.path.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(root.path)))

    def reload_presets(self) -> None:
        if self.doc.dirty_entries():
            QMessageBox.warning(self, "Reload", "Save or undo your changes first.")
            return
        sid = self.doc.session_id
        keep = self.library.get(sid)
        self.library.reload()
        if self.library.get(sid) is None and keep is not None:
            self.library.add(keep)
        self.doc.undo_stack.clear()
        self.doc.library_changed.emit()
        self.doc.notify()

    # ------------------------------------------------------------ saving

    def entry_errors(self, e: PresetEntry) -> list[Issue]:
        return [i for i in self.library.resolve(e.id).issues if i.is_error]

    def save(self) -> bool:
        dirty = self.doc.dirty_entries()
        # presets first, then the session (it may be retargeted to new ids)
        dirty.sort(key=lambda e: e.type == "session")
        for e in dirty:
            if not self._save_entry(e):
                return False
        self.on_changed()
        self.statusBar().showMessage("Saved.", 3000)
        return True

    def _write_new(self, new: PresetEntry) -> bool:
        """Write a new preset into the user's own preset folder."""
        try:
            self.library.save(new, self.library.path_for(new))
        except OSError as ex:
            QMessageBox.critical(self, "Save", str(ex))
            return False
        new.root = self.library.user_root
        return True

    def _save_entry(self, e: PresetEntry) -> bool:
        errs = self.entry_errors(e)
        if errs:
            QMessageBox.warning(self, "Cannot save", f"{e.id!r} has {len(errs)} error(s); fix them first.\n\n"
                                + "\n".join(i.format() for i in errs[:8]))
            self.jump_to(self._issue_for_entry(e, errs[0]))
            return False
        if e.builtin:
            pid = ask_id(self, f"Save built-in {e.id!r} as…", self.library.unique_id(f"{e.id}-edit"), self.library)
            if not pid:
                return False
            data = copy.deepcopy(e.data)
            data["id"] = pid
            new = new_entry(data)
            if not self._write_new(new):
                return False
            if e.saved_text is not None:
                e.data = jsonio.loads(e.saved_text)  # the built-in stays as shipped
            self.library.add(new)
            if new.type == "session":
                self.doc.set_session(new.id)
            else:
                self.browser._retarget_session(e.id, new.id)
            self.doc.library_changed.emit()
            return True
        try:
            self.library.save(e)
        except OSError as ex:
            QMessageBox.critical(self, "Save", str(ex))
            return False
        return True

    def _issue_for_entry(self, e: PresetEntry, issue: Issue) -> Issue:
        if e.type == "session":
            issue.target = "session"
        elif issue.target is None:
            for kind, res in self.doc.sres.parts.items():
                if res is not None and res.id == e.id:
                    issue.target = kind
                    break
        return issue

    def save_session_as(self) -> None:
        e = self.doc.session_entry
        pid = ask_id(self, "Save session as", self.library.unique_id(e.id if e.id != "untitled-session" else "my-session"), self.library)
        if not pid:
            return
        data = copy.deepcopy(e.data)
        data["id"] = pid
        new = new_entry(data)
        if [i for i in self.library.resolve(e.id).issues if i.is_error]:
            QMessageBox.warning(self, "Save session", "Fix the session's errors first.")
            return
        if not self._write_new(new):
            return
        self.library.add(new)
        self.doc.library_changed.emit()
        self.doc.set_session(pid)

    def save_overrides_as_preset(self) -> None:
        s = self.doc.session_entry.data
        ov = s.get("overrides") or {}
        kinds = [k for k in ("stock", "development", "output") if ov.get(k)]
        if not kinds:
            QMessageBox.information(self, "Save overrides", "The session has no overrides.")
            return
        for kind in kinds:
            res = self.doc.sres.parts.get(kind)
            if res is None:
                continue
            parent = res.id
            pid = ask_id(self, f"Save {kind} overrides as a child of {parent!r}", self.library.unique_id(f"{parent}-custom"), self.library)
            if not pid:
                continue
            data = {"schema_version": 1, "type": kind, "id": pid, "name": f"{parent} (custom)", "notes": "",
                    "inherits": parent, **copy.deepcopy(ov[kind])}
            new = new_entry(data)
            self.library.add(new)
            errs = self.entry_errors(new)
            if errs:
                self.library.remove(pid)
                QMessageBox.warning(self, "Save overrides", "The overrides have errors:\n" + "\n".join(i.format() for i in errs[:8]))
                continue
            if not self._write_new(new):
                self.library.remove(pid)
                continue
            path = {"stock": ("film", "stock"), "development": ("film", "development"), "output": ("output",)}[kind]

            def fn(d, path=path, pid=pid, kind=kind):
                from ..presets import paths

                paths.set_(d, path, pid)
                d.setdefault("overrides", {})[kind] = {}

            self.doc.edit(self.doc.session_entry, f"Overrides → preset {pid}", fn)
        self.doc.library_changed.emit()
        self.doc.notify()

    # ------------------------------------------------------------ navigation

    def jump_to(self, issue: Issue) -> None:
        if issue is None:
            return
        kind = issue.target or "session"
        path = tuple(issue.idpath)
        if kind == "session":
            if path[:1] == ("overrides",) and len(path) >= 2:
                kind, path = path[1], path[2:]
            elif path[:2] == ("film", "stock"):
                self.inspector.setCurrentIndex(TAB_STOCK)
            elif path[:2] == ("film", "development"):
                self.inspector.setCurrentIndex(TAB_DEV)
            elif path[:1] == ("output",):
                self.inspector.setCurrentIndex(TAB_OUTPUT)
            elif path[:1] == ("render",):
                self.inspector.setCurrentIndex(TAB_RENDER)
            else:
                self.inspector.setCurrentIndex(TAB_INPUT)
        if kind in KIND_TAB:
            self.inspector.setCurrentIndex(KIND_TAB[kind])
        if kind in ("stock", "paper_stock"):
            sp = self.stock_panel
            (sp.film_rb if kind == "stock" else sp.paper_rb).setChecked(True)
            if len(path) >= 2 and path[0] == "layers" and isinstance(path[1], Ident):
                sp.tabs.setCurrentIndex(0)
                sp.refresh()
                sp.select_layer(str(path[1].key))
            elif path[:1] == ("couplers",):
                sp.tabs.setCurrentIndex(2)
            elif path[:1] == ("layer_order",) or path[:1] == ("layers",):
                sp.tabs.setCurrentIndex(0)
            else:
                sp.tabs.setCurrentIndex(3)
        self.refresh_current_panel()
        w = self.doc.lookup("session" if issue.target in (None, "session") and kind == "session" else kind, path)
        if w is None and issue.target in (None, "session"):
            w = self.doc.lookup("session", tuple(issue.idpath))
        if w is not None:
            QTimer.singleShot(0, lambda: self._reveal(w))
        self.last_jump = (kind, path, w)

    def _reveal(self, w: QWidget) -> None:
        try:
            p = w.parent()
            while p is not None:
                if isinstance(p, QScrollArea):
                    p.ensureWidgetVisible(w)
                p = p.parent()
            if hasattr(w, "flash"):
                w.flash()
            else:
                w.setFocus()
        except RuntimeError:
            pass

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self.doc.dirty_entries() and not getattr(self, "_skip_close_check", False):
            r = QMessageBox.question(self, "Unsaved changes", "Save changes before closing?",
                                     QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
            if r == QMessageBox.StandardButton.Cancel or (r == QMessageBox.StandardButton.Save and not self.save()):
                ev.ignore()
                return
        if self.renderer.token is not None:
            self.renderer.token.cancel()
        self.renderer.wait(3000)
        ev.accept()
