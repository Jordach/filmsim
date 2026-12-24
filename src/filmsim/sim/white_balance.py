"""The white-balance filter in front of the film, as gains per channel.

Channels are the camera's for a RAW, linear sRGB for other images.  Gains are
relative to daylight: (1, 1, 1) is no filter, so a grey in daylight stays
neutral and other light keeps its colour.

A colour temperature gives the filter that makes a grey lit by that light
neutral.  Lights are blackbodies, moved off the blackbody curve by the tint:
``Duv = tint / 3000`` in the CIE 1960 (u, v) diagram, the usual scale of RAW
converters.  A positive tint means greener light, so a more magenta filter.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from .colour import blackbody, cmf

NEUTRAL_K = 6500.0  # the light that needs no filter
MIN_K, MAX_K = 1800.0, 25000.0
TINT_PER_DUV = 3000.0
GAIN_LIMIT = 64.0

# name → (temperature K, tint).  Typical values, not measurements of particular lamps.
LIGHT_SOURCES: dict[str, tuple[float, float]] = {
    "Candle": (1900, 0),
    "Household tungsten": (2850, 0),
    "Studio tungsten": (3200, 0),
    "Fluorescent, cool white": (4200, 20),
    "Direct sun": (5200, 0),
    "Flash": (5500, 0),
    "Overcast": (6500, 0),
    "Shade": (7500, 0),
    "Blue sky": (10000, 0),
}

DAYLIGHT_FILTER_EV = (0.9, -1.5)  # red and blue, for a tungsten film that doesn't say; right for Vision3 200T and 500T


@dataclass(frozen=True)
class WhiteBalance:
    mode: str = "none"  # none | as_shot | temperature | custom
    custom: tuple[float, float, float] | None = None
    temperature_k: float = NEUTRAL_K
    tint: float = 0.0
    red_ev: float = 0.0  # on top of any mode
    blue_ev: float = 0.0

    @classmethod
    def of(cls, inp) -> WhiteBalance:
        """From session input settings, without the values its mode doesn't use."""
        mode = inp.white_balance
        light = (inp.wb_temperature_k, inp.wb_tint) if mode == "temperature" else (NEUTRAL_K, 0.0)
        custom = tuple(inp.custom_wb) if mode == "custom" and inp.custom_wb else None
        return cls(mode, custom, *light, inp.wb_red_ev, inp.wb_blue_ev)

    @property
    def trim(self) -> np.ndarray:
        return np.array([2.0**self.red_ev, 1.0, 2.0**self.blue_ev])

    @property
    def is_none(self) -> bool:
        """True if no image is changed by it (as shot depends on the image)."""
        unity = self.mode == "none" or (self.mode == "custom" and not self.custom)
        unity = unity or (self.mode == "temperature" and self.temperature_k == NEUTRAL_K and self.tint == 0)
        return unity and self.red_ev == 0 and self.blue_ev == 0


@cache
def _planck_xyz(kelvin: float) -> tuple[float, float, float]:
    xyz = cmf() @ blackbody(kelvin)
    return tuple(xyz / xyz[1])


def _uv(xyz) -> np.ndarray:
    x, y, z = xyz
    return np.array([4 * x, 6 * y]) / (x + 15 * y + 3 * z)


def _normal(kelvin: float) -> np.ndarray:
    """Unit normal of the blackbody curve in (u, v), towards green."""
    t = _uv(_planck_xyz(kelvin * 0.995)) - _uv(_planck_xyz(kelvin * 1.005))
    n = np.array([-t[1], t[0]]) / np.hypot(*t)
    return n if n[1] > 0 else -n


def light_xyz(kelvin: float, tint: float = 0.0) -> np.ndarray:
    """Colour of a light with Y = 1."""
    if tint == 0:
        return np.array(_planck_xyz(float(kelvin)))
    u, v = _uv(_planck_xyz(float(kelvin))) + _normal(kelvin) * tint / TINT_PER_DUV
    return np.array([1.5 * u / v, 1.0, (4 - u - 10 * v) / (2 * v)])


def light_gains(kelvin: float, tint: float, from_xyz: np.ndarray) -> np.ndarray:
    """Filter that makes a grey in this light neutral.  ``from_xyz``: XYZ → image channels."""
    k = (from_xyz @ light_xyz(NEUTRAL_K)) / np.maximum(from_xyz @ light_xyz(kelvin, tint), 1e-6)
    return np.clip(k / k[1], 1 / GAIN_LIMIT, GAIN_LIMIT)


def light_of(gains, from_xyz: np.ndarray) -> tuple[float, float]:
    """Temperature and tint of the light a filter suits (inverse of ``light_gains``)."""
    xyz = np.linalg.solve(from_xyz, (from_xyz @ light_xyz(NEUTRAL_K)) / np.asarray(gains, float))
    if xyz.min() < 0 or xyz[1] <= 0:  # no real light: the nearest one will do
        xyz = np.maximum(xyz, 1e-6)
    uv = _uv(xyz)

    def dist(mired: float) -> float:
        return float(np.hypot(*(uv - _uv(_planck_xyz(1e6 / mired)))))

    grid = np.linspace(1e6 / MAX_K, 1e6 / MIN_K, 65)
    i = int(np.argmin([dist(float(m)) for m in grid]))
    lo, hi = float(grid[max(i - 1, 0)]), float(grid[min(i + 1, len(grid) - 1)])
    for _ in range(30):  # one minimum between the neighbours
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, b) if dist(a) < dist(b) else (a, hi)
    kelvin = 2e6 / (lo + hi)
    duv = float((uv - _uv(_planck_xyz(kelvin))) @ _normal(kelvin))
    return kelvin, duv * TINT_PER_DUV


def daylight_filter(lin: np.ndarray, inp, stock) -> tuple[np.ndarray, str]:
    """(light behind the orange filter for daylight on tungsten film, note).

    ``lin`` is the finished linear sRGB scene.  Like a filter on the lens it
    tints everything, blown highlights too, which the film then shows as white.
    """
    if not inp.daylight_filter:
        return lin, ""
    if stock.balance == "daylight":
        return lin, "Daylight on tungsten film does nothing here, this film is balanced for daylight"
    red, blue = stock.daylight_filter_ev or DAYLIGHT_FILTER_EV
    return lin * np.array([2.0**red, 1.0, 2.0**blue], np.float32), ""


def neutral_gains(rgb) -> tuple[float, float, float]:
    """Filter that makes this unfiltered colour neutral."""
    r, g, b = (max(float(v), 1e-9) for v in rgb)
    return tuple(float(np.clip(g / v, 1 / GAIN_LIMIT, GAIN_LIMIT)) for v in (r, g, b))
