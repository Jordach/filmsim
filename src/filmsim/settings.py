"""App-level settings: spectral grid, data overrides, preset search paths, use of the processor and graphics card,
export, what new images start with, theme.

They belong to the computer and are kept in ``config.json`` in the user's data folder.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import platformdirs

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class SpectralGrid:
    start_nm: float = 380.0
    end_nm: float = 780.0
    step_nm: float = 5.0

    @property
    def count(self) -> int:
        return int(round((self.end_nm - self.start_nm) / self.step_nm)) + 1

    @property
    def wavelengths(self) -> np.ndarray:
        import numpy as np  # not above: the log needs this module, and has to start before numpy can fail

        return self.start_nm + self.step_nm * np.arange(self.count, dtype=np.float64)


def user_data_dir() -> Path:
    env = os.environ.get("FILMSIM_USER_DIR")
    if env:
        return Path(env)
    return Path(platformdirs.user_data_dir("filmsim", appauthor=False))


def _config_path() -> Path:
    return user_data_dir() / "config.json"


def _config() -> dict:
    path = _config_path()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}
    return {}


@dataclass(frozen=True)
class Performance:
    threads: int = 0  # processor threads to use; 0: all
    gpu: bool = True  # use the graphics card, if it can be
    own_demosaic: bool = sys.platform == "darwin"  # X-Trans RAWs with io/xtrans.py, not LibRaw, which has one thread on macOS


@dataclass(frozen=True)
class Export:
    format: str = "jpg"  # what the export windows start with: one of EXPORT_CHOICES
    folder: str = ""  # likewise; empty: beside the image
    jpeg_quality: int = 95
    png_compression: int = 6
    grain: str = "image"  # exports from the windows: as set for each image, or one of the grain modes for all
    size: int = 1  # what the export windows start with: pixels per sensor pixel along each edge, one of SIZE_CHOICES


@dataclass(frozen=True)
class NewImages:
    """What images without a sidecar start with.  It is copied into the sidecar, so a change never reaches an older image."""

    preset: str = "session-example"  # session preset, if none is in use yet
    preview_scale: float = 0.0  # also when a preset is applied; 0: as in the preset
    artist: str = ""  # for presets that don't name one
    copyright: str = ""  # likewise


THEMES = ("system", "light", "dark")


@dataclass(frozen=True)
class Display:
    """Kept at the top level of the file, where the theme has always been."""

    theme: str = "system"  # of the windows: one of THEMES
    log_sensitivity: bool = False  # the charts of sensitivity start with a logarithmic scale


Part = Performance | Export | NewImages | Display

EXPORT_CHOICES = ("jpg", "png", "tif")
GRAIN_CHOICES = ("image", "analytic_preview", "monte_carlo")
SIZE_CHOICES = (1, 2)
JPEG_QUALITY = (1, 100)
PNG_COMPRESSION = (0, 9)
PREVIEW_SCALE = (0.05, 1.0)
METADATA_LENGTH = 500  # of artist and copyright, as in the schema


def _whole(v, span: tuple[int, int], default: int) -> int:
    return v if type(v) is int and span[0] <= v <= span[1] else default


def _text(v, longest: int) -> str:
    return v.strip() if isinstance(v, str) and len(v) <= longest else ""


@cache
def _preferences(_path: Path) -> tuple[Performance, Export, NewImages, Display]:
    """What doesn't make sense in the file counts as its default."""
    data = _config()
    p, x, n = (v if isinstance(v, dict) else {} for v in (data.get("performance"), data.get("export"), data.get("new_images")))
    d = Export()
    scale = n.get("preview_scale")
    return (
        Performance(_whole(p.get("threads"), (0, 1 << 16), 0), *(p[k] if isinstance(p.get(k), bool) else getattr(Performance, k) for k in ("gpu", "own_demosaic"))),
        Export(x["format"] if x.get("format") in EXPORT_CHOICES else d.format, x["folder"] if isinstance(x.get("folder"), str) else d.folder,
               _whole(x.get("jpeg_quality"), JPEG_QUALITY, d.jpeg_quality), _whole(x.get("png_compression"), PNG_COMPRESSION, d.png_compression),
               x["grain"] if x.get("grain") in GRAIN_CHOICES else d.grain,
               _whole(x.get("size"), (SIZE_CHOICES[0], SIZE_CHOICES[-1]), d.size)),
        NewImages(_text(n.get("preset"), 1000) or NewImages.preset,
                  float(scale) if type(scale) in (int, float) and PREVIEW_SCALE[0] <= scale <= PREVIEW_SCALE[1] else 0.0,
                  _text(n.get("artist"), METADATA_LENGTH), _text(n.get("copyright"), METADATA_LENGTH)),
        Display(data["theme"] if data.get("theme") in THEMES else Display.theme, data.get("log_sensitivity") is True),
    )


def performance() -> Performance:
    """Read once: a change to the file by hand counts after a restart."""
    return _preferences(_config_path())[0]


def export() -> Export:
    """As ``performance``."""
    return _preferences(_config_path())[1]


def new_images() -> NewImages:
    """As ``performance``."""
    return _preferences(_config_path())[2]


def display() -> Display:
    """As ``performance``."""
    return _preferences(_config_path())[3]


def save_preferences(*parts: Part) -> None:
    """ValueError if the file can't be understood: it isn't overwritten then."""
    names = {Performance: "performance", Export: "export", NewImages: "new_images"}
    data: dict = {}
    for p in parts:
        data.update(asdict(p) if isinstance(p, Display) else {names[type(p)]: asdict(p)})
    _save(data)
    _preferences.cache_clear()


def window() -> dict:
    """Size and layout of the main window, as last saved."""
    w = _config().get("window")
    return w if isinstance(w, dict) else {}


def save_window(state: dict) -> None:
    """As ``save_preferences``."""
    _save({"window": state})


def last_folder() -> str:
    """Where an image or folder was last opened; empty if there is none, or it is gone."""
    d = _config().get("last_folder")
    try:
        return d if isinstance(d, str) and d and Path(d).is_dir() else ""
    except OSError:
        return ""


def remember_folder(folder: str | Path) -> None:
    """Nothing depends on it, so a file that can't be written is no error."""
    if str(folder) != _config().get("last_folder"):
        try:
            _save({"last_folder": str(folder)})
        except (OSError, ValueError):
            pass


def lensfun_folder() -> str:
    """Lens database chosen by the user, empty: look in the usual places."""
    d = _config().get("lensfun_folder")
    return d if isinstance(d, str) else ""


def remember_lensfun_folder(folder: str) -> None:
    """As ``remember_folder``."""
    try:
        _save({"lensfun_folder": folder})
    except (OSError, ValueError):
        pass


def _save(parts: dict) -> None:
    """Keeps whatever else is in the file."""
    path = _config_path()
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} doesn't hold settings")
    data.update(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@cache
def spectral_grid() -> SpectralGrid:
    g = _config().get("spectral_grid") or {}
    return SpectralGrid(
        start_nm=float(g.get("start_nm", 380)),
        end_nm=float(g.get("end_nm", 780)),
        step_nm=float(g.get("step_nm", 5)),
    )
