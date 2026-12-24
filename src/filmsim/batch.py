"""Work on many images (headless).  Every image keeps its own sidecar.

* ``apply_preset`` gives each image its own ``.rdv``, a complete copy of a
  session preset's settings, to be adjusted per image afterwards.
* ``export`` renders each image with the settings in its own sidecar.

An image that fails doesn't stop the others: it is listed in the report.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import parallel
from .io.export import EXPORT_FORMATS, ExportError, save_image
from .io.raw import RASTER_EXTS, RAW_EXTS, chart_source, needs_full_size, open_source
from .presets import sidecar
from .presets.library import Library, load_file
from .presets.session import ResolvedSession, resolve_session
from .render.interface import Cancelled, CancelToken
from .sim.white_balance import WhiteBalance

DONE, SKIPPED, FAILED = "done", "skipped", "failed"

MAKE = 271  # EXIF: who made the camera


@dataclass
class Item:
    image: Path
    status: str
    message: str = ""


@dataclass
class Report:
    items: list[Item] = field(default_factory=list)
    cancelled: bool = False

    def of(self, status: str) -> list[Item]:
        return [i for i in self.items if i.status == status]

    def summary(self) -> str:
        parts = [f"{len(self.of(s))} {s}" for s in (DONE, SKIPPED, FAILED) if self.of(s) or s == DONE]
        return ", ".join(parts) + (" (cancelled)" if self.cancelled else "")


Progress = Callable[[int, int, Item], None]  # images finished, in total, the latest


def find_images(paths: Iterable[str | Path]) -> list[Path]:
    """Images named directly, and the RAW files in folders (not subfolders), without duplicates.

    A folder's TIFF, PNG and JPEG files are left out: they are often exports.
    """
    out: dict[str, Path] = {}
    for p in map(Path, paths):
        p = Path(os.path.abspath(p))
        if p.is_dir():
            found = sorted((f for f in p.iterdir() if f.suffix.lower() in RAW_EXTS and f.is_file()), key=lambda f: f.name.lower())
        else:
            found = [sidecar.image_of(p) if sidecar.is_sidecar(p) else p]
        for f in found:
            out.setdefault(os.path.normcase(f), f)
    return list(out.values())


def _run(images: list[Path], one: Callable[[Path], Item], progress: Progress | None, cancel: CancelToken | None) -> Report:
    rep = Report()
    for image in images:
        try:
            if cancel is not None:
                cancel.check()
            item = one(image)
        except Cancelled:
            rep.cancelled = True
            break
        except Exception as e:  # noqa: BLE001 - one bad image must not stop the rest
            item = Item(image, FAILED, str(e) or type(e).__name__)
        rep.items.append(item)
        if progress is not None:
            progress(len(rep.items), len(images), item)
    return rep


# ---------------------------------------------------------------- apply


def preset_problem(lib: Library, preset_id: str) -> str:
    """Why a preset can't be applied to images, or ''."""
    e = lib.get(preset_id)
    if e is None or e.type != "session":
        return f"{preset_id!r} is not a session preset"
    errs = [i for i in resolve_session(lib, preset_id).issues if i.is_error]
    return f"{preset_id!r} has errors: {errs[0].message}" if errs else ""


def sort_by_state(lib: Library, images: list[Path]) -> dict[str, list[Path]]:
    """The images that can have settings, by ``sidecar.state_in``."""
    out: dict[str, list[Path]] = {k: [] for k in (sidecar.UNOPENED, sidecar.OPENED, sidecar.ADJUSTED, sidecar.UNREADABLE)}
    looks: dict[str, str | None] = {}
    for p in images:
        if p.is_file() and p.suffix.lower() in RAW_EXTS | RASTER_EXTS:
            out[sidecar.state_in(lib, p, looks)].append(p)
    return out


def apply_preset(lib: Library, images: list[Path], preset_id: str, overwrite: bool = False,
                 progress: Progress | None = None, cancel: CancelToken | None = None) -> Report:
    """Write each image a sidecar from a session preset.  Adjusted images keep theirs, unless ``overwrite``."""
    if why := preset_problem(lib, preset_id):
        raise ValueError(why)
    looks: dict[str, str | None] = {}

    def one(image: Path) -> Item:
        side = sidecar.sidecar_path(image)
        if not image.is_file():
            return Item(image, FAILED, "file not found")
        if image.suffix.lower() not in RAW_EXTS | RASTER_EXTS:
            return Item(image, FAILED, f"unsupported file type {image.suffix!r}")
        if not overwrite and sidecar.state_in(lib, image, looks) == sidecar.ADJUSTED:
            return Item(image, SKIPPED, "adjusted, keeps its settings")
        if side.exists():
            old = load_file(side)
            if old.type is None:  # never overwrite edits we can't read
                return Item(image, FAILED, f"cannot read {side.name}: {old.load_issues[0].message}")
            data = sidecar.rebase(old.data, preset_id, lib)
        else:
            data = sidecar.from_preset(sidecar.blank(image, preset_id), lib)
        lib.save(sidecar.new_sidecar(image, data))
        return Item(image, DONE)

    return _run(images, one, progress, cancel)


def copy_settings(lib: Library, source: dict, images: list[Path]) -> Report:
    """Give each image the settings of the sidecar data ``source``, apart from those of the Input tab.

    An image without a sidecar gets the Input settings of the preset that ``source`` started from.
    """
    origin = source.get("based_on") or ""
    if preset_problem(lib, origin):
        origin = sidecar.DEFAULT_SESSION
    fresh: list[dict] = []  # made when the first image needs it, the same for all

    def one(image: Path) -> Item:
        side = sidecar.sidecar_path(image)
        if not image.is_file():
            return Item(image, FAILED, "file not found")
        if side.exists():
            old = load_file(side)
            if old.type is None:  # never overwrite edits we can't read
                return Item(image, FAILED, f"cannot read {side.name}: {old.load_issues[0].message}")
            data = old.data
            if data.get("inherits"):  # hand-written: its Input settings may come from the preset
                data = sidecar.freeze(data, lib)
        else:
            if not fresh:
                fresh.append(sidecar.freeze(sidecar.blank(image, origin), lib))
            data = sidecar.bind({**copy.deepcopy(fresh[0]), "name": image.name}, image)
        lib.save(sidecar.new_sidecar(image, sidecar.with_look_of(data, source)))
        return Item(image, DONE)

    return _run(images, one, None, None)


# ---------------------------------------------------------------- export


def image_session(image: Path, lib: Library) -> ResolvedSession | None:
    """The settings in an image's sidecar, or None if it has none.  ValueError if they are unusable."""
    side = sidecar.sidecar_path(image)
    if not side.exists():
        return None
    e = load_file(side)
    if e.type is None:
        raise ValueError(f"cannot read {side.name}: {e.load_issues[0].message}")
    if e.inherits or not e.data.get("presets"):  # hand-written: complete it, as opening the image does
        e.data = sidecar.freeze(e.data, lib)
    sres = resolve_session(lib.view([e]), e.id)
    errs = [i for i in sres.issues if i.is_error]
    if errs or sres.resolved is None:
        raise ValueError(f"{side.name} has errors: {errs[0].message if errs else 'incomplete settings'}")
    return sres.resolved


def render_file(rs: ResolvedSession, image: str | Path | None, out: str | Path, roots, scale: float = 1.0,
                cancel: CancelToken | None = None, grain: str = "image") -> tuple[tuple[int, int], str]:
    """Render ``image`` (None: the test chart) and save it.  ``grain``: "image" (as in ``rs``) or a grain mode.

    Returns the size (height, width), and why the result is only a placeholder, if it is.
    """
    from .render.physical import select_renderer
    from .sim import gpu

    cancel = cancel or CancelToken()
    parallel.limit_here()
    if grain != "image":
        rs = replace(rs, session=rs.session.model_copy(update={"render": rs.session.render.model_copy(update={"grain": grain})}))
    monte_carlo = rs.session.render.grain == "monte_carlo"
    film_s = 2.0 * min(len(rs.stock.layers), 3)  # seconds at 40 MP, for the progress bar: only their proportions matter
    grain_s = film_s if not monte_carlo else 5000.0 if not gpu.available() else 70.0 if gpu.fast() else 150.0
    output = {"print": 5.0} if rs.output.mode == "print" else {"scan": 0.3}
    cancel.plan(open=2.5, light=1.5, grain=grain_s, **output, save=2.5 if Path(out).suffix.lower() == ".png" else 0.4)
    cancel.begin("open")
    src = open_source(image, half_size=not needs_full_size(scale)) if image else chart_source()
    img = src.develop(WhiteBalance.of(rs.session.input), rs.session.input.highlights.reconstruction, with_reference=False)
    del src
    cancel.check()
    renderer, why = select_renderer(rs, roots)
    res = renderer.render(rs, img, None, scale, cancel, with_before=False)
    cancel.check()
    cancel.begin("save")
    out = Path(out)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")  # a failure leaves no half-written picture
    try:
        save_image(tmp, res.data, colourspace=rs.output.colourspace)
        os.replace(tmp, out)
    except OSError as e:
        raise ExportError(f"cannot write {out.name}: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return res.data.shape[:2], why


def same_file(a: Path, b: Path) -> bool:
    """Also through another spelling of the path.  Either may be missing."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def from_camera(picture: Path) -> bool:
    """Was it taken by a camera (which says so in it), and not made here?  A RAW's JPEG has the name of its export."""
    from PIL import Image

    try:
        with Image.open(picture) as im:
            return bool(im.getexif().get(MAKE))
    except (OSError, ValueError, SyntaxError):
        return False


def export(lib: Library, images: list[Path], folder: str | Path, ext: str = ".jpg", scale: float = 1.0, overwrite: bool = False,
           progress: Progress | None = None, cancel: CancelToken | None = None, grain: str = "image") -> Report:
    """Render every image with its own settings into ``folder``, named after the image.  ``grain``: see ``render_file``."""
    folder = Path(folder)
    if ext.lower() not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export format {ext!r}")
    folder.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()

    def one(image: Path) -> Item:
        if not image.is_file():
            return Item(image, FAILED, "file not found")
        rs = image_session(image, lib)
        if rs is None:
            return Item(image, SKIPPED, "no settings yet: apply a preset first")
        out = folder / f"{image.stem}{ext}"
        if os.path.normcase(out) in written:  # e.g. a.RAF and a.TIF, or two folders
            n = 2
            while os.path.normcase(c := out.with_stem(f"{out.stem}_{n}")) in written:
                n += 1
            out = c
        written.add(os.path.normcase(out))
        if same_file(out, image):
            return Item(image, FAILED, "the export would replace the image itself")
        if out.exists() and from_camera(out):  # even if asked to replace: that is meant for exports
            return Item(image, SKIPPED, f"{out.name} is a picture from the camera, choose another folder")
        if out.exists() and not overwrite:
            return Item(image, SKIPPED, f"{out.name} already exists")
        _, why = render_file(rs, image, out, lib.curve_roots, scale, cancel, grain)
        return Item(image, DONE, out.name + (f" (placeholder render, not a simulation: {why})" if why else ""))

    return _run(images, one, progress, cancel)
