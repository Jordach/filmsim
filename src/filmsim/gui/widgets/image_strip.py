"""Strip of thumbnails: the images of a folder, one click to open.

The thumbnails are the camera's own previews from the RAW files, read in the
background.  They don't show the film.
"""

from __future__ import annotations

import os
from pathlib import Path

import rawpy
from PySide6.QtCore import QBuffer, QByteArray, QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage, QImageReader, QPixmap, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QStackedLayout,
    QWidget,
)

from ...batch import find_images
from ...io.raw import RAW_EXTS
from ...presets import sidecar
from ...render.interface import CancelToken

THUMB = QSize(150, 100)
THREADS = 2  # the preview needs the rest
PATH = Qt.ItemDataRole.UserRole
TURNS = {3: 180, 5: 270, 6: 90}  # LibRaw's flip → degrees clockwise


def _read(reader: QImageReader) -> QImage | None:
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():  # JPEGs decode much faster at a smaller size
        longest = max(THUMB.width(), THUMB.height())
        reader.setScaledSize(size.scaled(longest, longest, Qt.AspectRatioMode.KeepAspectRatio))
    img = reader.read()
    return None if img.isNull() else img


def thumbnail(path: Path) -> QImage | None:
    """A small picture of the file, or None if it has none that can be read."""
    if path.suffix.lower() not in RAW_EXTS:
        return _read(QImageReader(str(path)))
    try:
        with rawpy.imread(str(path)) as raw:
            t = raw.extract_thumb()
            turn = TURNS.get(raw.sizes.flip, 0)
    except (rawpy.LibRawError, OSError):
        return None
    if t.format == rawpy.ThumbFormat.JPEG:  # LibRaw makes sure that it says which way is up
        data = QByteArray(t.data)
        buf = QBuffer(data)
        buf.open(QBuffer.OpenModeFlag.ReadOnly)
        return _read(QImageReader(buf))
    h, w = t.data.shape[:2]
    return QImage(t.data.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy().transformed(QTransform().rotate(turn))


class _Signals(QObject):
    done = Signal(object, object, object)  # token, path, QImage


class _ThumbJob(QRunnable):
    def __init__(self, path: Path, token: CancelToken, signals: _Signals):
        super().__init__()
        self.path, self.token, self.signals = path, token, signals

    def run(self) -> None:
        if self.token.cancelled:
            return
        img = thumbnail(self.path)
        if img is not None and not self.token.cancelled:
            self.signals.done.emit(self.token, self.path, img)


def _key(p: Path) -> str:
    return os.path.normcase(os.path.abspath(p))


class ImageStrip(QWidget):
    open_requested = Signal(object)  # Path
    batch_requested = Signal(list)  # Paths

    def __init__(self) -> None:
        super().__init__()
        self.stack = QStackedLayout(self)
        self.hint = QLabel("Open an image or a folder, or drop one on the window")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setStyleSheet("color: #888;")
        self.stack.addWidget(self.hint)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setFlow(QListWidget.Flow.LeftToRight)
        self.list.setWrapping(False)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setIconSize(THUMB)
        self.list.setStyleSheet("QListWidget::item:selected { background: palette(highlight); color: palette(highlighted-text); }")
        text = self.list.fontMetrics().height()
        self.list.setGridSize(QSize(THUMB.width() + 12, THUMB.height() + text + 14))
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setMinimumHeight(THUMB.height() + text + 36)
        self.list.setToolTip("Click to open, Ctrl or Shift to select several. Bold = has its own settings (.rdv)")
        self.list.itemClicked.connect(self._clicked)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.stack.addWidget(self.list)
        blank = QPixmap(THUMB)
        blank.fill(Qt.GlobalColor.darkGray)
        self._blank = QIcon(blank)
        self._current: Path | None = None
        self._items: dict[str, QListWidgetItem] = {}
        self._token = CancelToken()
        self._signals = _Signals()
        self._signals.done.connect(self._thumb)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(THREADS)

    # ------------------------------------------------------------ images

    def images(self) -> list[Path]:
        return [self.list.item(i).data(PATH) for i in range(self.list.count())]

    def set_images(self, images: list[Path], current: Path | None = None) -> None:
        """``current``: the open image.  It may be missing here."""
        self._current = current
        self._token.cancel()
        self.pool.clear()
        self._token = CancelToken()
        self.list.clear()
        self._items = {}
        for p in images:
            it = QListWidgetItem(self._blank, p.name)
            it.setData(PATH, p)
            it.setToolTip(str(p))
            self.list.addItem(it)
            self._items[_key(p)] = it
            self.pool.start(_ThumbJob(p, self._token, self._signals))
        self.stack.setCurrentIndex(1 if images else 0)
        self.refresh_marks()
        if current is not None and _key(current) in self._items:
            self.show_current(current)

    def show_current(self, image: Path | None) -> None:
        """Mark the open image.  One that isn't in the strip brings the RAW files of its folder."""
        self._current = image
        if image is None:
            self.list.clearSelection()
            self.list.setCurrentItem(None)
            return
        it = self._items.get(_key(image))
        if it is None:
            try:
                found = find_images([image.parent])
            except OSError:
                found = []
            if _key(image) not in {_key(p) for p in found}:  # not a RAW file
                found = sorted([*found, image], key=lambda p: p.name.lower())
            self.set_images(found, image)  # calls this again
            return
        self.list.setCurrentItem(it)
        self.list.scrollToItem(it)
        self._mark(it)

    def refresh_marks(self) -> None:
        for it in self._items.values():
            self._mark(it)

    def _mark(self, it: QListWidgetItem) -> None:
        f = it.font()
        f.setBold(sidecar.sidecar_path(it.data(PATH)).exists())
        it.setFont(f)

    def neighbour(self, step: int) -> Path | None:
        """The image ``step`` places from the open one, or None at the end."""
        images = self.images()
        keys = [_key(p) for p in images]
        if self._current is None or _key(self._current) not in keys:
            return images[0] if images else None
        i = keys.index(_key(self._current)) + step
        return images[i] if 0 <= i < len(images) else None

    def _thumb(self, token: CancelToken, path: Path, img: QImage) -> None:
        if token is self._token and (it := self._items.get(_key(path))) is not None:
            it.setIcon(QIcon(QPixmap.fromImage(img)))

    def stop(self) -> None:
        self._token.cancel()
        self.pool.clear()
        self.pool.waitForDone(5000)

    # ------------------------------------------------------------ mouse

    def _clicked(self, it: QListWidgetItem) -> None:
        if len(self.list.selectedItems()) == 1 and it.isSelected():  # else: selecting several
            self.open_requested.emit(it.data(PATH))

    def _menu(self, pos) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        chosen = [i.data(PATH) for i in self.list.selectedItems()] if it.isSelected() else [it.data(PATH)]
        m = QMenu(self)
        m.addAction("Open", lambda: self.open_requested.emit(it.data(PATH)))
        m.addAction(f"Add {len(chosen)} images to the batch" if len(chosen) > 1 else "Add to the batch", lambda: self.batch_requested.emit(chosen))
        m.addAction("Add all to the batch", lambda: self.batch_requested.emit(self.images()))
        m.exec(self.list.viewport().mapToGlobal(pos))
        m.deleteLater()
