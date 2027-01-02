"""Light or dark windows.  Qt draws both; the picture and what surrounds it stay the same."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QIcon, QPainter
from PySide6.QtWidgets import QAbstractButton, QDockWidget

from .. import settings

LABELS = {"system": "Follow system", "light": "Light", "dark": "Dark"}
SCHEMES = {"system": Qt.ColorScheme.Unknown, "light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}

ERROR = "#d9483b"  # both can be read on light and on dark
WARNING = "#b07a00"


def tint_buttons(dock: QDockWidget) -> None:
    """Qt's icons for floating and closing a panel are dark in both themes: draw them in the colour of the text."""
    for name in ("qt_dockwidget_floatbutton", "qt_dockwidget_closebutton"):
        b = dock.findChild(QAbstractButton, name)
        if b is None or b.icon().isNull():
            continue
        pic = b.icon().pixmap(b.iconSize(), b.devicePixelRatioF())
        p = QPainter(pic)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        p.fillRect(pic.rect(), dock.palette().windowText())
        p.end()
        b.setIcon(QIcon(pic))


def apply(theme: str | None = None) -> None:
    """``theme``: one of ``settings.THEMES``, or None for the saved one."""
    QGuiApplication.styleHints().setColorScheme(SCHEMES[theme or settings.display().theme])
