"""List of errors and warnings; clicking one jumps to its field."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...presets.issues import Issue


class ValidationPanel(QWidget):
    activated = Signal(object)  # Issue

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.summary = QLabel()
        lay.addWidget(self.summary)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(["", "part", "preset", "field", "message"])
        self.tree.setRootIsDecorated(False)
        self.tree.header().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tree.itemActivated.connect(self._act)
        self.tree.itemClicked.connect(self._act)
        lay.addWidget(self.tree)
        self.issues: list[Issue] = []

    def set_issues(self, issues: list[Issue]) -> None:
        self.issues = sorted(issues, key=lambda i: (not i.is_error, i.target or "", i.path))
        self.tree.clear()
        n_err = sum(i.is_error for i in issues)
        n_warn = len(issues) - n_err
        self.summary.setText(
            "No problems." if not issues else f"{n_err} error(s) — saving and rendering blocked · {n_warn} warning(s)" if n_err
            else f"{n_warn} warning(s) — not blocking"
        )
        self.summary.setStyleSheet("color: #c0392b; font-weight: bold;" if n_err else "")
        for i in self.issues:
            it = QTreeWidgetItem(["✖" if i.is_error else "⚠", i.target or "", i.preset_id or "", i.path, i.message])
            it.setForeground(0, QColor("#c0392b") if i.is_error else QColor("#b07a00"))
            it.setData(0, Qt.ItemDataRole.UserRole, i)
            it.setToolTip(4, i.message)
            self.tree.addTopLevelItem(it)
        for c in range(4):
            self.tree.resizeColumnToContents(c)

    def _act(self, item: QTreeWidgetItem, _col: int = 0) -> None:
        self.activated.emit(item.data(0, Qt.ItemDataRole.UserRole))
