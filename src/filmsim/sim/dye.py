"""Dye images: clouds, masking couplers and the scanner's spectral channels (Phase 3).

A colour layer's silver is bleached out after development.  What stays is the
dye that formed around each developed grain.

* **Amount.**  A developed grain of silver area ``c·s`` leaves the dye amount
  ``c·s / ln 10`` (density × µm², at the peak of the dye's spectral density).
  Amounts add, so a layer's mean amount is ``q = Λ / ln 10``, and ``c`` is set
  so that full development gives ``max_density``.  Dye doesn't hide dye, so
  there is none of the opaque-grain overlap that silver has.
* **Clouds.**  The dye fills a hard-edged disc of area ``π R² + c·s``, with R
  the layer's ``cloud_radius_um``.  This is where the dye is on the film, not a
  filter over pixels.  Monte Carlo draws every cloud.  The analytic preview
  uses the exact variance of the pixel-averaged amount (shot noise of discs
  through a square pixel) and, as for silver, never correlates pixels: cloud
  shapes larger than a pixel only show in Monte Carlo.
* **Masking coupler.**  Unreacted coupler is coloured, and it is used up as dye
  forms: its density is ``density · (1 − q / max_density)``.
* **Channels.**  Density adds up per wavelength.  Each scanner channel then
  averages *transmittance* over its band.

Approximation: the pixel-averaged amount goes through the exponential, rather
than the transmittance being averaged inside the pixel.  Many faint clouds
overlap at any point, so the difference is small unless clouds are tiny.

TODO(physics): the scanner bands are plausible narrow LED-like bands, not a
measured scanner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from numba import njit, prange

from ..settings import SpectralGrid, spectral_grid
from .grain import LN10, _disc_overlap

SCANNER_BANDS = ((660.0, 30.0), (545.0, 30.0), (450.0, 30.0))  # R, G, B: (peak, FWHM) nm
BAND_REACH = 1.5  # × FWHM kept on each side of the peak


@cache
def _bands_cached(start: float, end: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    wl = SpectralGrid(start, end, step).wavelengths
    sel, wts = [], []
    k = max(int((np.abs(wl - p) <= BAND_REACH * f).sum()) for p, f in SCANNER_BANDS)
    for p, f in SCANNER_BANDS:
        i = np.sort(np.argsort(np.abs(wl - p), kind="stable")[:k])
        w = np.exp(-4.0 * math.log(2.0) * ((wl[i] - p) / f) ** 2)
        sel.append(i)
        wts.append(w / w.sum())
    return np.array(sel), np.array(wts)


def scanner_bands(grid: SpectralGrid | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(grid indices, weights), both 3×K; weights sum to 1 per channel."""
    g = grid or spectral_grid()
    return _bands_cached(g.start_nm, g.end_nm, g.step_nm)


@dataclass
class DyeSpectra:
    """Spectral densities of one dye layer on the app grid."""

    dye: np.ndarray  # per unit amount
    mask: np.ndarray  # of the unreacted coupler, at full strength (0 without one)
    max_density: float


def channel_transmittance(amounts: list[np.ndarray], spectra: list[DyeSpectra], fixed: np.ndarray) -> np.ndarray:
    """Scanner RGB transmittance (…×3) for per-layer dye amounts.

    ``fixed`` is the density of everything that doesn't change with exposure
    (base, retained filters), on the grid.
    """
    idx, wts = scanner_bands()
    shape = np.shape(amounts[0])
    q = np.stack([np.asarray(a, np.float32).reshape(-1) for a in amounts])
    eps = np.stack([s.dye[idx] for s in spectra])
    mu = np.stack([s.mask[idx] for s in spectra])
    inv_max = np.array([1.0 / max(s.max_density, 1e-6) for s in spectra])
    out = np.empty((q.shape[1], 3), np.float32)
    _channels(q, eps * LN10, mu * LN10, inv_max, fixed[idx] * LN10, wts, out)
    return out.reshape(*shape, 3)


@njit(cache=True, parallel=True)
def _channels(q, eps, mu, inv_max, fixed, wts, out):
    nl, n = q.shape
    nk = wts.shape[1]
    for i in prange(n):
        for c in range(3):
            s = 0.0
            for k in range(nk):
                d = fixed[c, k]
                for m in range(nl):
                    a = q[m, i]
                    d += a * eps[m, c, k] + max(0.0, 1.0 - a * inv_max[m]) * mu[m, c, k]
                s += wts[c, k] * math.exp(-d)
            out[i, c] = s


def cloud_aperture(radius_um: float, side_um: float) -> float:
    """Var of a square pixel's mean amount ÷ its large-pixel (Selwyn) value.

    Shot noise of discs: 1 for clouds far smaller than the pixel, and
    ``side² / (π R²)`` when the pixel is far smaller than a cloud.
    """
    return _cloud_aperture(round(float(radius_um), 4), round(float(side_um), 6))


@cache
def _cloud_aperture(radius: float, side: float) -> float:
    if radius <= 0.0:
        return 1.0
    reach = min(side, 2.0 * radius)
    n = 256
    u = (np.arange(n) + 0.5) * reach / n
    xx, yy = np.meshgrid(u, u, indexing="ij")
    cov = _disc_overlap(np.hypot(xx, yy) / radius) / (math.pi * radius * radius)
    tri = (1.0 - xx / side) * (1.0 - yy / side)
    return float((cov * tri).sum() * 4.0 * (reach / n) ** 2)
