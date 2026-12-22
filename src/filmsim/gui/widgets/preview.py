"""Preview: image, before/after split, zoom (incl. 100%), clipped overlay, renderer badge."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

BADGE = "PLACEHOLDER RENDER"


def to_qimage(rgb: np.ndarray) -> QImage:
    a = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def mask_qimage(mask: np.ndarray) -> QImage:
    h, w = mask.shape
    a = np.zeros((h, w, 4), np.uint8)
    a[mask] = (255, 0, 200, 170)
    return QImage(np.ascontiguousarray(a).data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


class PreviewCanvas(QWidget):
    zoom_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.after: QImage | None = None
        self.before: QImage | None = None
        self.clip: QImage | None = None
        self.message = "No image yet."
        self.note = ""
        self.placeholder = True
        self.fit = True
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self.split = False
        self.split_pos = 0.5
        self.show_clipped = False
        self._drag: QPointF | None = None
        self._drag_split = False
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)

    def set_result(self, after: np.ndarray, before: np.ndarray | None, clipped: np.ndarray | None,
                   placeholder: bool = True, note: str = "") -> None:
        self.after = to_qimage(after)
        self.before = to_qimage(before) if before is not None else None
        self.clip = mask_qimage(clipped) if clipped is not None and clipped.any() else None
        self.placeholder = placeholder
        self.note = note
        self.message = ""
        self.update()

    def set_message(self, text: str) -> None:
        self.message = text
        self.update()

    def scale(self) -> float:
        if self.after is None:
            return 1.0
        if self.fit:
            return min(self.width() / self.after.width(), self.height() / self.after.height())
        return self.zoom

    def set_zoom(self, z: float | None) -> None:
        if z is None:
            self.fit = True
            self.pan = QPointF(0, 0)
        else:
            self.fit = False
            self.zoom = max(0.05, min(16.0, z))
        self.zoom_changed.emit(self.scale())
        self.update()

    def image_rect(self) -> QRectF:
        if self.after is None:
            return QRectF()
        s = self.scale()
        w, h = self.after.width() * s, self.after.height() * s
        return QRectF((self.width() - w) / 2 + self.pan.x(), (self.height() - h) / 2 + self.pan.y(), w, h)

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self.after is not None:
            r = self.image_rect()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale() < 1.0)
            if self.split and self.before is not None:
                sx = r.left() + r.width() * self.split_pos
                p.save()
                p.setClipRect(QRectF(r.left(), r.top(), sx - r.left(), r.height()))
                p.drawImage(r, self.before)
                p.restore()
                p.save()
                p.setClipRect(QRectF(sx, r.top(), r.right() - sx, r.height()))
                p.drawImage(r, self.after)
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255, 220), 2))
                p.drawLine(QPointF(sx, r.top()), QPointF(sx, r.bottom()))
                p.drawText(QRectF(r.left() + 6, r.bottom() - 22, 120, 20), Qt.AlignmentFlag.AlignLeft, "before")
                p.drawText(QRectF(r.right() - 126, r.bottom() - 22, 120, 20), Qt.AlignmentFlag.AlignRight, "after")
            else:
                p.drawImage(r, self.after)
            if self.show_clipped and self.clip is not None:
                p.drawImage(r, self.clip)
        if self.message:
            p.setPen(QColor(220, 220, 220))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
        # badge: red and always shown over placeholder output; neutral over simulation output
        if self.after is not None or self.placeholder:
            f = QFont(self.font())
            f.setBold(self.placeholder)
            f.setPointSizeF(f.pointSizeF() + (1 if self.placeholder else 0))
            p.setFont(f)
            text = (BADGE + (f" · {self.note}" if self.note else "")) if self.placeholder else self.note
            if text:
                br = p.fontMetrics().boundingRect(text)
                box = QRectF(10, 10, min(br.width() + 20, self.width() - 20), br.height() + 10)
                p.fillRect(box, QColor(200, 30, 30, 220) if self.placeholder else QColor(20, 20, 20, 170))
                p.setPen(QColor("white"))
                p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine, text)
        p.end()

    # ------------------------------------------------------------ mouse

    def _near_split(self, x: float) -> bool:
        r = self.image_rect()
        return self.split and abs(x - (r.left() + r.width() * self.split_pos)) < 8

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        self._drag = ev.position()
        self._drag_split = self._near_split(ev.position().x())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        self.setCursor(Qt.CursorShape.SplitHCursor if self._near_split(ev.position().x()) else Qt.CursorShape.ArrowCursor)
        if self._drag is None:
            return
        if self._drag_split:
            r = self.image_rect()
            if r.width() > 0:
                self.split_pos = min(1.0, max(0.0, (ev.position().x() - r.left()) / r.width()))
        elif not self.fit:
            self.pan += ev.position() - self._drag
            self._drag = ev.position()
        self.update()

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        self._drag = None
        self._drag_split = False

    def wheelEvent(self, ev) -> None:  # noqa: N802
        if self.after is None:
            return
        f = 1.25 if ev.angleDelta().y() > 0 else 1 / 1.25
        old = self.scale()
        r = self.image_rect()
        pos = ev.position()
        rel = QPointF((pos.x() - r.left()) / old, (pos.y() - r.top()) / old)
        self.fit = False
        self.zoom = max(0.05, min(16.0, old * f))
        nr = self.image_rect()
        self.pan += QPointF(pos.x() - (nr.left() + rel.x() * self.zoom), pos.y() - (nr.top() + rel.y() * self.zoom))
        self.zoom_changed.emit(self.zoom)
        self.update()


class PreviewPane(QWidget):
    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        self.canvas = PreviewCanvas()

        def tb(text, tip, checkable=False):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            bar.addWidget(b)
            return b

        tb("Fit", "Fit to window").clicked.connect(lambda: self.canvas.set_zoom(None))
        tb("100%", "One preview pixel per screen pixel").clicked.connect(lambda: self.canvas.set_zoom(1.0))
        tb("200%", "Zoom 2×").clicked.connect(lambda: self.canvas.set_zoom(2.0))
        self.split_btn = tb("Before/after", "Split view: drag the divider. Before = the image with only the exposure offset.", True)
        self.split_btn.toggled.connect(self._split)
        self.clip_btn = tb("Clipped", "Overlay clipped sensor pixels (magenta)", True)
        self.clip_btn.toggled.connect(self._clip)
        self.zoom_label = QLabel("fit")
        bar.addWidget(self.zoom_label)
        bar.addStretch(1)
        self.info = QLabel()
        self.info.setStyleSheet("color: #888;")
        bar.addWidget(self.info)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        self.canvas.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))

    def _split(self, on: bool) -> None:
        self.canvas.split = on
        self.canvas.update()

    def _clip(self, on: bool) -> None:
        self.canvas.show_clipped = on
        self.canvas.update()
