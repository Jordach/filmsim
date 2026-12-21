"""Output inspector: scan or print."""

from __future__ import annotations

import copy

from PySide6.QtWidgets import (
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ...presets.templates import DEFAULT_PRINT, DEFAULT_SCAN
from ...schema.models import MaskManual, Output, Print, Scan
from ..document import Document
from ..widgets.form import ModelForm, no_preview_label
from .common import RefCombo, refresh_tree
from .stock import ModeSwitch


class OutputPanel(QWidget):
    def __init__(self, doc: Document, show_paper=None):
        super().__init__()
        self.doc = doc
        self.show_paper = show_paper
        lay = QVBoxLayout(self)
        self.ref = RefCombo(doc, "session", ("output",), "output", "Output")
        lay.addWidget(self.ref)
        self.note = QLabel()
        self.note.setStyleSheet("color: #888;")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        lay.addWidget(ModelForm(doc, "output", Output, (), include=("name", "notes")))
        row = QHBoxLayout()
        self.scan_rb = QRadioButton("Scan")
        self.print_rb = QRadioButton("Print")
        g = QButtonGroup(self)
        g.addButton(self.scan_rb)
        g.addButton(self.print_rb)
        self.scan_rb.toggled.connect(lambda on: on and self._set_mode("scan"))
        self.print_rb.toggled.connect(lambda on: on and self._set_mode("print"))
        row.addWidget(QLabel("mode"))
        row.addWidget(self.scan_rb)
        row.addWidget(self.print_rb)
        row.addStretch(1)
        lay.addLayout(row)
        doc.register("output", ("mode",), self.scan_rb)

        self.scan_box = QGroupBox("Scan")
        sl = QVBoxLayout(self.scan_box)
        sl.addWidget(ModelForm(doc, "output", Scan, ("scan",), exclude=("mask_removal",)))
        self.mask_switch = ModeSwitch(doc, "output", ("scan", "mask_removal"), "mask removal", {
            "auto": lambda: {"mode": "auto"},
            "manual": lambda: {"mode": "manual", "base_rgb": [0.8, 0.5, 0.3]},
        })
        sl.addWidget(self.mask_switch)
        mr = QHBoxLayout()
        mr.addStretch(1)
        mr.addWidget(no_preview_label())
        sl.addLayout(mr)
        self.mask_manual = ModelForm(doc, "output", MaskManual, ("scan", "mask_removal"), exclude=("mode",))
        sl.addWidget(self.mask_manual)
        lay.addWidget(self.scan_box)
        doc.register("output", ("scan",), self.scan_box)

        self.print_box = QGroupBox("Print")
        pl = QVBoxLayout(self.print_box)
        pl.addWidget(no_preview_label())
        pl.addWidget(RefCombo(doc, "output", ("print", "paper_stock"), "stock", "paper stock",
                              accept=lambda e: self._is_paper(e.id)))
        pl.addWidget(RefCombo(doc, "output", ("print", "paper_development"), "development", "paper development"))
        edit = QPushButton("Edit paper stock in the stack editor")
        edit.clicked.connect(lambda: self.show_paper and self.show_paper())
        pl.addWidget(edit)
        pl.addWidget(ModelForm(doc, "output", Print, ("print",), exclude=("paper_stock", "paper_development")))
        lay.addWidget(self.print_box)
        doc.register("output", ("print",), self.print_box)
        lay.addStretch(1)

    def _is_paper(self, pid: str) -> bool:
        for e in self.doc.library.chain(pid)[0]:
            if "kind" in e.data:
                return e.data["kind"] == "paper"
        return False

    def _set_mode(self, mode: str) -> None:
        t = self.doc.target("output")
        if t is None or t.get(("mode",)) == mode:
            return
        cur_scan, cur_print = t.get(("scan",)), t.get(("print",))

        def fn(local, parent, resolved):
            local["mode"] = mode
            if mode == "print":
                local["print"] = copy.deepcopy(cur_print) if isinstance(cur_print, dict) else copy.deepcopy(DEFAULT_PRINT)
                local["scan"] = None
            else:
                local["scan"] = copy.deepcopy(cur_scan) if isinstance(cur_scan, dict) else copy.deepcopy(DEFAULT_SCAN)
                local["print"] = None

        t.apply(f"Output mode → {mode}", fn)

    def refresh(self) -> None:
        t = self.doc.target("output")
        for w in (self.scan_box, self.print_box, self.scan_rb, self.print_rb):
            w.setEnabled(t is not None)
        if t is None:
            self.note.setText("No valid output preset.")
            refresh_tree(self.ref)
            return
        self.note.setText(
            f"Edits are written as session overrides on '{t.preset_id}'." if t.mode == "override"
            else f"Edits change preset '{t.preset_id}'" + (" (built-in: save under a new id)." if t.builtin else ".")
        )
        mode = t.get(("mode",))
        for rb, m in ((self.scan_rb, "scan"), (self.print_rb, "print")):
            rb.blockSignals(True)
            rb.setChecked(mode == m)
            rb.blockSignals(False)
        self.scan_box.setVisible(isinstance(t.get(("scan",)), dict))
        self.print_box.setVisible(isinstance(t.get(("print",)), dict))
        self.mask_switch.refresh()
        self.mask_manual.setVisible(self.mask_switch.mode() == "manual")
        refresh_tree(self)
