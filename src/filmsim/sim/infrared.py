"""Infrared light, which no ordinary camera records, and the filters used with infrared film.

An ordinary colour picture says nothing certain about light beyond 700 nm, so for films with
``sensitivity.infrared`` it is **estimated** from the colour.  Every other film keeps the flat tail of
``upsample.py``, where there is next to nothing to record.

The rule was tuned on 245 measured spectra (USGS Spectral Library 7, Kokaly et al. 2017, medians and fits made for
this app).  Between 750 and 900 nm it is off by 0.6 stops (RMS), against 1.1 for a flat tail:

* **anything**: the slope between blue and red goes on into the infrared, r(λ) = R · (λ/610)^−q.  Grey stays
  grey, brown gets brighter, a clear blue sky, whose light falls as λ⁻⁴, goes dark;
* **leaves**, found as greener than that slope and not bluish: up at 715 nm to ``foliage`` times the green
  reflectance, at most about 0.8;
* **strong bluish greens**, paint and plastic: the same step, but only to 1.8 times green.

It can't know what a dye does: black polyester really reflects 70% of the infrared and stays black here, blue cloth
is taken for sky.  What a pixel *is* gets decided on the average of its neighbours, because the ratios of dark, noisy
pixels jump; the picture's detail comes from each pixel's own red and green and isn't softened.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from numba import njit

from .. import parallel
from ..settings import SpectralGrid, spectral_grid
from . import colour

STEP_NM = 5.0
END_NM = 950.0
FOLIAGE = 5.5
JOIN = (680.0, 700.0)  # the estimate takes over from the picture's own spectrum here
SLOPE = (-1.3, 4.1)  # limits of q; a blue sky is about 4
NOISE = 0.002  # added to every channel (a metered grey is 0.18), so that what is as dark as noise counts as grey
Q = np.linspace(*SLOPE, 109)
# share of a leaf's step up from red to infrared, median of 89 green plants
EDGE = np.array([(680, 0), (685, 0.007), (690, 0.03), (695, 0.075), (700, 0.14), (705, 0.22), (710, 0.30), (715, 0.38), (720, 0.48),
                 (725, 0.57), (730, 0.65), (735, 0.73), (740, 0.79), (745, 0.845), (750, 0.88), (755, 0.90), (760, 0.92), (770, 0.94),
                 (780, 0.96), (800, 0.98), (820, 1.0), (840, 1.02), (860, 1.04), (880, 1.06), (900, 1.065)]).T
# energy of sun and sky at the ground against 560 nm (ASTM G173, global), scaled to meet CIE daylight at 780 nm
SUN = np.array([(780, 0.79), (800, 0.73), (820, 0.58), (840, 0.69), (860, 0.67), (880, 0.64), (900, 0.50), (950, 0.25)]).T

# Filters on the lens: nm and transmittance.  12, 89B, 87 and 87C from Kodak's AS-77 and F-13; 25 is Kodak's usual table from memory, rounded.
FILTERS = {
    "12": ((495, 0.001), (497, 0.004), (500, 0.016), (502, 0.04), (505, 0.068), (510, 0.24), (513, 0.32), (517, 0.48), (523, 0.60), (531, 0.74),
           (540, 0.78), (900, 0.78)),
    "25": ((580, 0.0), (590, 0.13), (600, 0.50), (610, 0.75), (620, 0.83), (630, 0.855), (650, 0.875), (700, 0.895), (900, 0.90)),
    "89B": ((680, 0.0), (690, 0.02), (700, 0.112), (710, 0.324), (720, 0.576), (730, 0.691), (740, 0.776), (750, 0.831), (760, 0.85), (780, 0.87),
            (800, 0.881), (850, 0.892), (900, 0.90)),
    "87": ((730, 0.0), (740, 0.008), (750, 0.035), (760, 0.123), (770, 0.221), (780, 0.332), (790, 0.449), (800, 0.569), (810, 0.632), (820, 0.68),
           (830, 0.733), (840, 0.763), (850, 0.785), (870, 0.804), (900, 0.819)),
    "87C": ((780, 0.0), (790, 0.0055), (800, 0.03), (810, 0.083), (820, 0.162), (830, 0.257), (840, 0.38), (850, 0.484), (860, 0.575), (870, 0.653),
            (880, 0.725), (890, 0.785), (900, 0.806)),
}


def transmittance(name: str, wavelengths: np.ndarray) -> np.ndarray:
    """Of a filter on the lens."""
    if name == "none":
        return np.ones(len(wavelengths))
    x, t = np.array(FILTERS[name]).T
    return np.interp(wavelengths, x, t, left=0.0)


@cache
def _beyond(end: float) -> np.ndarray:
    return np.arange(end + STEP_NM, END_NM + 1e-9, STEP_NM)


def beyond(grid: SpectralGrid | None = None) -> np.ndarray:
    """The wavelengths after the end of the app's spectral grid."""
    return _beyond((grid or spectral_grid()).end_nm)


def photons(grid: SpectralGrid | None = None) -> np.ndarray:
    """Photons per µm² at ``beyond`` for 1 lux·s of the scene illuminant."""
    g = grid or spectral_grid()
    end = g.end_nm
    per_energy = colour.illuminant_photons(g)[-1] / (colour.illuminant(g)[-1] * end * g.step_nm)
    nm = beyond(g)
    energy = np.interp(nm, *SUN) / np.interp(end, *SUN) * colour.illuminant(g)[-1]
    return per_energy * energy * nm * STEP_NM


def sensitivity(curve, grid: SpectralGrid | None = None) -> np.ndarray | None:
    """A layer's ``sensitivity.infrared`` at ``beyond``."""
    if curve is None or not curve.values:
        return None
    x = curve.start_nm + curve.step_nm * np.arange(len(curve.values))
    return np.interp(beyond(grid), x, curve.values, left=0.0, right=0.0)


def joined(wavelengths: np.ndarray) -> np.ndarray:
    """Share of the estimate at each wavelength of the grid; the rest is the picture's own spectrum."""
    return np.clip((wavelengths - JOIN[0]) / (JOIN[1] - JOIN[0]), 0.0, 1.0)


def tables(sens: np.ndarray, ir: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """What ``estimate`` needs to know about one sensitivity: Σ photons · s by slope, then for a leaf's low and high end."""
    g = grid or spectral_grid()
    nm = np.r_[g.wavelengths, beyond(g)]
    w = np.r_[colour.illuminant_photons(g) * sens * joined(g.wavelengths), photons(g) * ir]
    edge = np.interp(nm, *EDGE)
    return np.r_[(w[None] * (nm[None] / 610.0) ** -Q[:, None]).sum(axis=1), float((w * (1.0 - edge)).sum()), float((w * edge).sum())]


def grey(sens: np.ndarray, ir: np.ndarray, grid: SpectralGrid | None = None) -> float:
    """Photons a grey gives this sensitivity, visible and infrared, per lux·s."""
    g = grid or spectral_grid()
    return float((colour.illuminant_photons(g) * sens).sum() + (photons(g) * ir).sum())


@njit(nogil=True, cache=True)
def _smoothstep(t, a, b):
    u = min(max((t - a) / (b - a), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


@njit(nogil=True, cache=True)
def _cap(n):
    return n / (1.0 + (n / 0.8) ** 4) ** 0.25


@njit(nogil=True, cache=True)
def _estimate(rgb, near, table, foliage, level, q0, dq, nq, out):
    for i in range(rgb.shape[0]):
        for j in range(rgb.shape[1]):
            top = max(near[i, j, 0], near[i, j, 1], near[i, j, 2])
            if top <= 0.0:
                for k in range(table.shape[0]):
                    out[k, i, j] = 0.0
                continue
            r, g, b = max(near[i, j, 0], 0.01 * top), max(near[i, j, 1], 0.01 * top), max(near[i, j, 2], 0.01 * top)
            n = math.log(b / r) / 0.27142
            x = math.log(g) - 0.6185 * math.log(r) - 0.3815 * math.log(b)
            q = min(max(n if n > 0 else 0.45 * n, q0), q0 + dq * (nq - 1))
            paint = _smoothstep(x, 0.6, 1.1) * _smoothstep(n, -2.5, -0.5)
            leaf = _smoothstep(x, 0.05, 0.25) * (1.0 - _smoothstep(n, -1.5, 1.0)) * (1.0 - paint)
            own = max(rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2], 0.0)
            red, green = max(rgb[i, j, 0], 0.01 * own), max(rgb[i, j, 1], 0.01 * own)
            far = red * (820.0 / 610.0) ** -q
            high_leaf = max(_cap(foliage * green * level) / level, far)
            high_paint = max(_cap(1.8 * green * level) / level, far)
            at = (q - q0) / dq
            m = min(int(at), nq - 2)
            f = at - m
            low = 0.65 * red * (leaf + paint)
            high = leaf * high_leaf + paint * high_paint
            for k in range(table.shape[0]):
                t = table[k]
                out[k, i, j] = (1.0 - leaf - paint) * red * ((1.0 - f) * t[m] + f * t[m + 1]) + low * t[nq] + high * t[nq + 1]


def _average(x: np.ndarray, r: int) -> np.ndarray:
    """Mean over (2r + 1)² pixels, fewer at the borders."""
    if r < 1:
        return x
    for axis in (0, 1):
        n = x.shape[axis]
        c = np.cumsum(x, axis=axis, dtype=np.float64)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        hi, lo = np.minimum(np.arange(n) + r + 1, n), np.maximum(np.arange(n) - r, 0)
        shape = [-1 if a == axis else 1 for a in range(x.ndim)]
        x = ((np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)) / (hi - lo).reshape(shape)).astype(np.float32)
    return x


def estimate(lin: np.ndarray, table: np.ndarray, level: float = 1.0, foliage: float = FOLIAGE, radius: int = 4) -> np.ndarray:
    """K×H×W: Σ photons · sensitivity · estimated reflectance, for the K rows of ``tables``.

    ``level``: exposure on the film ÷ that of a metered picture, where a leaf's limit of 0.8 belongs.
    """
    lin = np.asarray(lin, np.float32)
    near = np.maximum(_average(lin, radius), 0.0) + np.float32(NOISE / level)
    out = np.empty((len(table), *lin.shape[:2]), np.float32)
    parallel.strips(lambda s: _estimate(lin[s], near[s], table, float(foliage), float(level), Q[0], Q[1] - Q[0], len(Q), out[:, s]),
                    lin.shape[0], lin.size)
    return out
