"""App-level settings: spectral grid, data overrides, preset search paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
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


def _config() -> dict:
    path = user_data_dir() / "config.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


@cache
def spectral_grid() -> SpectralGrid:
    g = _config().get("spectral_grid") or {}
    return SpectralGrid(
        start_nm=float(g.get("start_nm", 380)),
        end_nm=float(g.get("end_nm", 780)),
        step_nm=float(g.get("step_nm", 5)),
    )
