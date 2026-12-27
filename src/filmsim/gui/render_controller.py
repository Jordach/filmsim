"""Debounced, cancellable background rendering (§5.4).

Edits restart a ~150 ms timer; when it fires, the previous job is cancelled
and a new one is queued on the thread pool.  Results from stale jobs are
dropped.  Built now because the real renderer will be slow.
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from .. import parallel, settings
from ..batch import render_file
from ..io.raw import ImageLoadError, PickError, Source, chart_source, needs_full_size, open_source
from ..render.interface import Cancelled, CancelToken, LinearImage
from ..render.physical import select_renderer
from ..sim import fit, pipeline
from ..sim.lens import source_point
from ..sim.white_balance import WhiteBalance
from .document import Document
from .widgets.histogram import count_levels
from .widgets.preview import to_qimage

LOG = logging.getLogger(__name__)

DEBOUNCE_MS = 150
CHART_INSTEAD = ", showing the test chart"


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

    def clear(self) -> None:
        self.sources.clear()
        self.key = self.image = None

    def source(self, path: str | None, half: bool) -> tuple[Source, str]:
        k = (path, half)
        if k not in self.sources:
            while len(self.sources) >= self.MAX_SOURCES:
                self.sources.pop(next(iter(self.sources)))
            if path is None:
                self.sources[k] = chart_source(), "No image: showing the built-in test chart"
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
            msg = f"{e}{CHART_INSTEAD}"
            self.sources[(path, half)] = chart_source(), msg
            self.image, self.key = self.sources[(path, half)][0].develop(wb, highlights), key
        if not msg:
            fh, fw = self.image.full_hw
            msg = f"{Path(path).name}: {fw}×{fh}, decoded at {'half' if half else 'full'} size"
        return self.image, msg


class RenderJob(QRunnable):
    def __init__(self, gen, rs, image_key, cache, roots, token, signals, fresh=False):
        super().__init__()
        self.fresh = fresh  # read the file and build the film model again
        self.gen, self.rs, self.image_key, self.cache = gen, rs, image_key, cache
        self.roots, self.token, self.signals = roots, token, signals

    def run(self) -> None:
        try:
            parallel.limit_here()
            self.token.check()
            if self.fresh:
                self.cache.clear()
                pipeline.clear_cache()
                fit.clear_cache()
            img, msg = self.cache.get(self.image_key)
            self.token.check()
            renderer, why = select_renderer(self.rs, self.roots)
            out = renderer.render(self.rs, img, None, self.rs.session.render.preview_scale, self.token)
            if why:
                out.note = "; ".join(x for x in (f"{why}, so this is not a simulation", out.note) if x)
            self.token.check()
            out.screen = tuple(None if a is None else to_qimage(a) for a in (out.data, out.before))  # here, so that the window doesn't wait
            out.levels = count_levels(out.screen[0])
            self.signals.done.emit(self.gen, out, msg)
        except Cancelled:
            return
        except Exception as e:  # noqa: BLE001 - report renderer bugs in the UI
            LOG.exception("background job failed")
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
            LOG.exception("background job failed")
            self.signals.picked.emit(path, None, f"Pick failed: {e}")


STEPS = {"open": "Opening the image", "light": "Exposing the film", "grain": "Developing the grain", "scan": "Scanning", "print": "Printing", "save": "Saving"}


def time_left(elapsed_s: float, share: float) -> str:
    """"" while it is too early to tell."""
    if elapsed_s < 3 or share < 0.01:
        return ""
    return about_left(elapsed_s * (1 - share) / share)


def about_left(s: float) -> str:
    if s < 60:
        return f", about {max(5, 5 * round(s / 5))} s left"
    return f", about {round(s / 60)} min left" if s < 5400 else f", about {round(s / 3600)} hours left"


class _ExportSignals(QObject):
    progress = Signal(str, float)  # step (one of STEPS), share done
    done = Signal(str, str)  # path ("" on failure or cancel), message


class ExportJob(QRunnable):
    """Render the current settings and save.  ``scale`` 1: every sensor pixel."""

    def __init__(self, rs, image_key, roots, out_path, scale, token, signals):
        super().__init__()
        self.rs, self.image_key, self.roots = rs, image_key, roots
        self.out_path, self.scale, self.token, self.signals = out_path, scale, token, signals
        self.grain = settings.export().grain

    def run(self) -> None:
        try:
            (h, w), why = render_file(self.rs, self.image_key[0], self.out_path, self.roots, self.scale, cancel=self.token, grain=self.grain)
            note = f" Placeholder render ({why}): not a simulation" if why else ""
            self.signals.done.emit(str(self.out_path), f"Exported {Path(self.out_path).name} ({w}×{h}).{note}")
        except Cancelled:
            self.signals.done.emit("", "Export cancelled.")
        except Exception as e:  # noqa: BLE001 - report in the UI
            LOG.exception("background job failed")
            self.signals.done.emit("", f"Export failed: {e}")


class RenderController(QObject):
    rendered = Signal(object, str)  # DisplayImage, message
    blocked = Signal(str)
    exported = Signal(str, str)  # path ("" on failure or cancel), message
    export_progress = Signal(float, str)  # share done, what it is doing
    picked = Signal(object, str)  # gains | None, message
    state = Signal(str, str)  # "busy", "done", "blocked" or "failed"; text for the status bar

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
        self._fresh = False
        self._stopped = False
        self._began = 0.0
        self.last_key: tuple | None = None
        self.export_pool = QThreadPool(self)  # separate, so previews keep working
        self.export_pool.setMaxThreadCount(1)
        self.export_token: CancelToken | None = None
        self.export_signals = _ExportSignals()
        self.export_signals.done.connect(self._export_done)
        self.export_signals.progress.connect(self._export_progress)
        self._export_began = 0.0

    def schedule(self) -> None:
        if self._stopped:
            return
        self.state.emit("busy", "Preview: updating…")
        self.timer.start()

    def refresh(self) -> None:
        """Render again now, from the file on disk and without anything cached."""
        self._fresh = True
        self.schedule()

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
        self.gen += 1  # nothing that is still running may be shown as the current settings
        sres = self.doc.sres
        errs = [i for i in sres.issues if i.is_error]
        rs = sres.resolved
        if errs or rs is None:
            self.blocked.emit(f"Rendering blocked: {len(errs)} error(s), click the notice in the status bar")
            self.state.emit("blocked", "Preview: out of date, the settings have errors")
            return
        self.token = CancelToken()
        self.last_key = self._image_key(rs)
        rs = copy.deepcopy(rs)
        rs.session.render.grain = "analytic_preview"  # Monte Carlo is for exports: a preview must not take minutes
        job = RenderJob(self.gen, rs, self.last_key, self.cache,
                        self.doc.library.curve_roots, self.token, self.signals, self._fresh)
        self._fresh = False
        self._began = time.monotonic()
        self.pool.start(job)

    def export(self, out_path: str, scale: float = 1.0) -> str | None:
        """Start an export of the current settings; an error message if blocked."""
        if self.export_token is not None:
            return "An export is already running"
        sres = self.doc.sres
        errs = [i for i in sres.issues if i.is_error]
        if errs or sres.resolved is None:
            return f"Export blocked: {len(errs)} error(s), click the notice in the status bar"
        rs = copy.deepcopy(sres.resolved)
        self.export_token = CancelToken(self.export_signals.progress.emit)
        self._export_began = time.monotonic()
        self.export_pool.start(ExportJob(rs, self._image_key(rs), self.doc.library.curve_roots,
                                         out_path, scale, self.export_token, self.export_signals))
        return None

    def cancel_export(self) -> None:
        if self.export_token is not None:
            self.export_token.cancel()

    def _export_progress(self, step: str, share: float) -> None:
        self.export_progress.emit(share, STEPS[step] + time_left(time.monotonic() - self._export_began, share))

    def _export_done(self, path: str, msg: str) -> None:
        self.export_token = None
        self.exported.emit(path, msg)

    def _done(self, gen: int, out, msg: str) -> None:
        if gen != self.gen:
            return  # stale
        self.renders += 1
        if self.timer.isActive():
            pass  # changed again meanwhile: still updating
        elif out is None:
            self.state.emit("failed", "Preview: failed")
        else:
            self.state.emit("done", f"Preview: up to date ({time.monotonic() - self._began:.1f} s)")
        self.rendered.emit(out, msg)

    def stop(self, ms: int = 3000) -> None:
        """The window closes: end what runs, and start nothing more.  The program can't quit before its threads do."""
        self._stopped = True
        self.timer.stop()
        for t in (self.token, self.export_token):
            if t is not None:
                t.cancel()
        self.pool.waitForDone(ms)
        self.export_pool.waitForDone(ms)

    def wait(self, ms: int = 5000) -> bool:
        return self.pool.waitForDone(ms)

    def current_image(self) -> LinearImage | None:
        """The image the latest render used (None before the first render)."""
        return self.cache.image if self.last_key is not None and self.cache.key == self.last_key else None
