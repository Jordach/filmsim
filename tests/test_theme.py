"""Light and dark windows."""

import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPalette

from filmsim import settings
from filmsim.gui import theme
from filmsim.gui.main_window import MainWindow


@pytest.fixture
def asked(monkeypatch):
    """The schemes asked of Qt, which can't draw them all without a screen."""
    out = []

    class Hints:
        def setColorScheme(self, s):  # noqa: N802
            out.append(s)

    monkeypatch.setattr(theme.QGuiApplication, "styleHints", staticmethod(lambda: Hints()))
    return out


@pytest.fixture
def window(qtbot):
    def make():
        w = MainWindow()
        w._skip_close_check = True
        qtbot.addWidget(w)
        return w

    return make


def test_the_theme_is_applied_and_remembered(asked, window):
    w = window()
    assert w.theme_acts.checkedAction().data() == "system"
    next(a for a in w.theme_acts.actions() if a.data() == "dark").trigger()
    assert asked == [Qt.ColorScheme.Dark] and settings.theme() == "dark"
    assert window().theme_acts.checkedAction().data() == "dark"
    theme.apply()  # as at the next start
    assert asked[-1] == Qt.ColorScheme.Dark


def test_nonsense_means_the_systems_theme():
    p = settings.user_data_dir() / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    for v in ("purple", 3, ["dark"]):
        p.write_text(json.dumps({"theme": v}), encoding="utf-8")
        assert settings.theme() == "system"


def test_a_file_that_cannot_be_saved_is_reported(asked, window):
    w = window()
    p = settings.user_data_dir() / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{oops", encoding="utf-8")
    w.set_theme("dark")
    assert asked == [Qt.ColorScheme.Dark] and "Could not save" in w.statusBar().currentMessage()


def test_the_preset_list_follows_new_colours(window, qtbot):
    w = window()
    w.show()
    calls = []
    real = w.browser.refresh
    w.browser.refresh = lambda: (calls.append(1), real())
    old = QGuiApplication.palette()
    new = QPalette(old)
    new.setColor(QPalette.ColorRole.Window, Qt.GlobalColor.black)
    try:
        QGuiApplication.setPalette(new)
        qtbot.waitUntil(lambda: bool(calls), timeout=3000)
        qtbot.wait(100)
        assert len(calls) < 5  # refreshing doesn't set it off again
    finally:
        QGuiApplication.setPalette(old)


def test_panel_buttons_take_the_colour_of_the_text(qtbot):
    from PySide6.QtWidgets import QAbstractButton, QDockWidget

    d = QDockWidget("x")
    qtbot.addWidget(d)
    pal = d.palette()
    pal.setColor(QPalette.ColorRole.WindowText, Qt.GlobalColor.green)
    d.setPalette(pal)
    theme.tint_buttons(d)
    b = d.findChild(QAbstractButton, "qt_dockwidget_closebutton")
    img = b.icon().pixmap(b.iconSize()).toImage()
    seen = [c for x in range(img.width()) for y in range(img.height()) if (c := img.pixelColor(x, y)).alpha() > 200]
    assert seen and all(c.green() > 200 and c.red() < 60 for c in seen)
