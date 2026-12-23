"""App-level settings: spectral grid, data overrides, preset search paths, use of the processor and graphics card.

They belong to the computer and are kept in ``config.json`` in the user's data folder.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
import platformdirs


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
    gpu: bool = True  # Monte Carlo grain on the graphics card, if it can


@cache
def _performance(_path: Path) -> Performance:
    p = _config().get("performance")
    p = p if isinstance(p, dict) else {}
    threads, gpu = p.get("threads"), p.get("gpu")
    return Performance(threads if type(threads) is int and threads > 0 else 0, gpu if isinstance(gpu, bool) else True)


def performance() -> Performance:
    """Read once: a change to the file by hand counts after a restart."""
    return _performance(_config_path())


def save_performance(p: Performance) -> None:
    """Keeps whatever else is in the file.  ValueError if the file can't be understood: it isn't overwritten then."""
    path = _config_path()
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} doesn't hold settings")
    data["performance"] = asdict(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    _performance.cache_clear()


@cache
def spectral_grid() -> SpectralGrid:
    g = _config().get("spectral_grid") or {}
    return SpectralGrid(
        start_nm=float(g.get("start_nm", 380)),
        end_nm=float(g.get("end_nm", 780)),
        step_nm=float(g.get("step_nm", 5)),
    )
