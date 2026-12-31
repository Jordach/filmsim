"""Zoom with the mouse wheel and trackpad."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QNativeGestureEvent, QPointingDevice, QWheelEvent
from PySide6.QtWidgets import QApplication

from filmsim.gui.widgets.preview import PreviewCanvas

POS = QPointF(300, 100)


@pytest.fixture
def canvas(qtbot):
    c = PreviewCanvas()
    qtbot.addWidget(c)
    c.resize(400, 300)
    img = np.zeros((300, 400, 3), np.float32)
    c.set_result(img, None, None)
    return c


def wheel(c, dy, dx=0):
    ev = QWheelEvent(POS, POS, QPoint(), QPoint(dx, dy), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(c, ev)


def spot(c):
    r = c.image_rect()
    return (POS.x() - r.left()) / r.width(), (POS.y() - r.top()) / r.height()


def test_wheel_zooms_by_the_scroll_amount(canvas):
    before = spot(canvas)
    wheel(canvas, 120)
    notch = canvas.scale()
    assert 1.05 < notch < 1.1
    assert spot(canvas) == pytest.approx(before)
    wheel(canvas, -120)
    assert canvas.scale() == pytest.approx(1)
    for _ in range(30):  # a trackpad: many small amounts
        wheel(canvas, 4)
    assert canvas.scale() == pytest.approx(notch)


def test_sideways_scroll_does_not_zoom(canvas):
    wheel(canvas, 0, 120)
    assert canvas.fit and canvas.scale() == 1


def test_pinch_zooms(canvas):
    before = spot(canvas)
    ev = QNativeGestureEvent(Qt.NativeGestureType.ZoomNativeGesture, QPointingDevice.primaryPointingDevice(), 2, POS, POS, POS, 0.02, QPointF())
    assert ev.type() == QEvent.Type.NativeGesture
    QApplication.sendEvent(canvas, ev)
    assert canvas.scale() == pytest.approx(1.02)
    assert spot(canvas) == pytest.approx(before)
