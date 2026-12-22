"""Debounced, cancellable background rendering (§5.4).

Edits restart a ~150 ms timer; when it fires, the previous job is cancelled
and a new one is queued on the thread pool.  Results from stale jobs are
dropped.  Built now because the real renderer will be slow.
"""

from __future__ import annotations

import copy
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from ..io.export import save_image
from ..io.raw import ImageLoadError, PickError, Source, chart_source, needs_full_size, open_source
from ..render.interface import Cancelled, CancelToken, LinearImage
from ..render.physical import select_renderer
from ..sim.lens import source_point
from ..sim.white_balance import WhiteBalance
from .document import Document

DEBOUNCE_MS = 150


class _Signals(QObject):
    done = Signal(int, object, str)  # generation, DisplayImage | None, message
    picked = Signal(object, object, str)  # image path, gains | None, message


class ImageCache:
    """Decoded files, and the image the last render used.

    Decodes don't depend on the settings, so changing the white balance or the
    highlights only repeats the cheap part.  Used from the render thread only,
    apart from ``image``.
    """

    MAX_SOURCES = 2

    def __init__(self) -> None:
        self.sources: dict[tuple, tuple[Source, str]] = {}  # (path, half size) → source, message
        self.key: tuple | None = None
        self.image: LinearImage | None = None

    def source(self, path: str | None, half: bool) -> tuple[Source, str]:
        k = (path, half)
        if k not in self.sources:
            while len(self.sources) >= self.MAX_SOURCES:
                self.sources.pop(next(iter(self.sources)))
            if path is None:
                self.sources[k] = chart_source(), "No image: showing the built-in test chart."
            else:
                self.sources[k] = open_source(path, half), ""
        return self.sources[k]

    def get(self, key: tuple) -> tuple[LinearImage, str]:
        path, wb, highlights, half = key
        try:
            src, msg = self.source(path, half)
            if key != self.key or self.image is None:
                self.image = None  # frees it before the next one is made
                self.image = src.develop(wb, highlights)
                self.key = key
        except ImageLoadError as e:
            msg = f"{e}. Showing the test chart."
            self.sources[(path, half)] = chart_source(), msg
            self.image, self.key = self.sources[(path, half)][0].develop(wb, highlights), key
        if not msg:
            fh, fw = self.image.full_hw
            msg = f"{Path(path).name}: {fw}×{fh}, decoded at {'half' if half else 'full'} size"
        return self.image, msg


class RenderJob(QRunnable):
    def __init__(self, gen, rs, image_key, cache, roots, token, signals):
        super().__init__()
        self.gen, self.rs, self.image_key, self.cache = gen, rs, image_key, cache
        self.roots, self.token, self.signals = roots, token, signals

    def run(self) -> None:
        try:
            self.token.check()
            img, msg = self.cache.get(self.image_key)
            self.token.check()
            renderer, why = select_renderer(self.rs, self.roots)
            out = renderer.render(self.rs, img, None, self.rs.session.render.preview_scale, self.token)
            if why:
                out.note = "; ".join(x for x in (f"{why}, so this is not a simulation", out.note) if x)
            self.signals.done.emit(self.gen, out, msg)
        except Cancelled:
            return
        except Exception as e:  # noqa: BLE001 - report renderer bugs in the UI
            traceback.print_exc()
            self.signals.done.emit(self.gen, None, f"render failed: {e}")


class PickJob(QRunnable):
    """Measure the filter that makes one spot neutral."""

    def __init__(self, image_key, lens, x, y, cache, signals):
        super().__init__()
        self.image_key, self.lens, self.x, self.y = image_key, lens, x, y
        self.cache, self.signals = cache, signals

    def run(self) -> None:
        path, _wb, _highlights, half = self.image_key
        try:
            src, _ = self.cache.source(path, half)
            h, w = src.clipped.shape
            gains = src.neutral_at(*source_point(self.x, self.y, h, w, self.lens, src.lens_profile))
            self.signals.picked.emit(path, gains, "")
        except (PickError, ImageLoadError) as e:
            self.signals.picked.emit(path, None, str(e))
        except Exception as e:  # noqa: BLE001 - report in the UI
            traceback.print_exc()
            self.signals.picked.emit(path, None, f"Pick failed: {e}")


class _ExportSignals(QObject):
    done = Signal(str, str)  # path ("" on failure or cancel), message


class ExportJob(QRunnable):
    """Render the current settings at full size (every sensor pixel) and save."""

    def __init__(self, rs, image_key, roots, out_path, token, signals):
        super().__init__()
        self.rs, self.image_key, self.roots = rs, image_key, roots
        self.out_path, self.token, self.signals = out_path, token, signals

    def run(self) -> None:
        try:
            path, wb, highlights, _half = self.image_key
            src = open_source(path, half_size=False) if path else chart_source()
            img = src.develop(wb, highlights, with_reference=False)
            self.token.check()
            renderer, why = select_renderer(self.rs, self.roots)
            out = renderer.render(self.rs, img, None, 1.0, self.token)
            self.token.check()
            p = save_image(self.out_path, out.data, colourspace=self.rs.output.colourspace)
            h, w = out.data.shape[:2]
            note = f" Placeholder render ({why}): not a simulation." if why else ""
            self.signals.done.emit(str(p), f"Exported {p.name} ({w}×{h}).{note}")
        except Cancelled:
            self.signals.done.emit("", "Export cancelled.")
        except Exception as e:  # noqa: BLE001 - report in the UI
            traceback.print_exc()
            self.signals.done.emit("", f"Export failed: {e}")


class RenderController(QObject):
    rendered = Signal(object, str)  # DisplayImage, message
    blocked = Signal(str)
    exported = Signal(str, str)  # path ("" on failure or cancel), message
    picked = Signal(object, str)  # gains | None, message

    def __init__(self, doc: Document):
        super().__init__()
        self.doc = doc
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(DEBOUNCE_MS)
        self.timer.timeout.connect(self._start)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.gen = 0
        self.token: CancelToken | None = None
        self.cache = ImageCache()
        self.signals = _Signals()
        self.signals.done.connect(self._done)
        self.signals.picked.connect(self._picked)
        self.renders = 0  # completed renders (tests)
        self.last_key: tuple | None = None
        self.export_pool = QThreadPool(self)  # separate, so previews keep working
        self.export_pool.setMaxThreadCount(1)
        self.export_token: CancelToken | None = None
        self.export_signals = _ExportSignals()
        self.export_signals.done.connect(self._export_done)

    def schedule(self) -> None:
        self.timer.start()

    def _image_key(self, rs) -> tuple:
        inp = rs.session.input
        path = inp.path
        if path:
            p = Path(path)
            if not p.is_absolute():
                sp = self.doc.session_entry.path
                p = (sp.parent / p) if sp is not None else p
            path = str(p)
        half = not needs_full_size(rs.session.render.preview_scale)
        return (path, WhiteBalance.of(inp), inp.highlights.reconstruction, half)

    def pick_neutral(self, x: float, y: float) -> None:
        """Measure the spot at (x, y), fractions of the picture shown; ``picked`` has the result."""
        rs = self.doc.sres.resolved
        if rs is not None:
            self.pool.start(PickJob(self._image_key(rs), copy.deepcopy(rs.session.input.lens), x, y, self.cache, self.signals))

    def _picked(self, path, gains, msg: str) -> None:
        rs = self.doc.sres.resolved
        if rs is not None and self._image_key(rs)[0] == path:  # else another image was opened meanwhile
            self.picked.emit(gains, msg)

    def _start(self) -> None:
        if self.token is not None:
            self.token.cancel()
        sres = self.doc.sres
        errs = [i for i in sres.issues if i.is_error]
        rs = sres.resolved
        if errs or rs is None:
            self.blocked.emit(f"Rendering blocked: {len(errs)} error(s). See the validation panel.")
            return
        self.gen += 1
        self.token = CancelToken()
        self.last_key = self._image_key(rs)
        job = RenderJob(self.gen, copy.deepcopy(rs), self.last_key, self.cache,
                        self.doc.library.curve_roots, self.token, self.signals)
        self.pool.start(job)

    def export(self, out_path: str) -> str | None:
        """Start a full-size export of the current settings; an error message if blocked."""
        if self.export_token is not None:
            return "An export is already running."
        sres = self.doc.sres
        errs = [i for i in sres.issues if i.is_error]
        if errs or sres.resolved is None:
            return f"Export blocked: {len(errs)} error(s). See the validation panel."
        rs = copy.deepcopy(sres.resolved)
        self.export_token = CancelToken()
        self.export_pool.start(ExportJob(rs, self._image_key(rs), self.doc.library.curve_roots,
                                         out_path, self.export_token, self.export_signals))
        return None

    def cancel_export(self) -> None:
        if self.export_token is not None:
            self.export_token.cancel()

    def _export_done(self, path: str, msg: str) -> None:
        self.export_token = None
        self.exported.emit(path, msg)

    def _done(self, gen: int, out, msg: str) -> None:
        if gen != self.gen:
            return  # stale
        self.renders += 1
        self.rendered.emit(out, msg)

    def wait(self, ms: int = 5000) -> bool:
        return self.pool.waitForDone(ms)

    def current_image(self) -> LinearImage | None:
        """The image the latest render used (None before the first render)."""
        return self.cache.image if self.last_key is not None and self.cache.key == self.last_key else None
