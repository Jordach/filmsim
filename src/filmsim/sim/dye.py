"""Dye images: clouds, masking couplers and the scanner's spectral channels (Phase 3).

A colour layer's silver is bleached out after development.  What stays is the
dye that formed around each developed grain.

* **Amount.**  A developed grain of silver area ``c·s`` leaves the dye amount
  ``c·s / ln 10`` (density × µm², at the peak of the dye's spectral density).
  Amounts add, so a layer's mean amount is ``q = Λ / ln 10``, and ``c`` is set
  so that full development gives ``max_density``.  Dye doesn't hide dye, so
  there is none of the opaque-grain overlap that silver has.
* **Clouds.**  The dye fills a hard-edged disc of area ``π R² + c·s``, with R
  the layer's ``cloud_radius_um``.  Monte Carlo draws every cloud.  The
  analytic preview gets the same result statistically (``cloud_kernels``): each
  pixel's dye is spread over the disc, and the grain noise has the exact
  variance and pixel-to-pixel covariance of overlapping discs.  Both kernels
  come from the disc's geometry; no softening is added for its own sake.
* **Masking coupler.**  Unreacted coupler is coloured, and it is used up as dye
  forms: its density is ``density · (1 − q / max_density)``.
* **Channels.**  Density adds up per wavelength.  Each scanner channel then
  averages *transmittance* over its band.

**Light between the clouds.**  A pixel's transmittance is the mean over its area, and
clouds leave thinner and denser spots inside it.  For randomly placed clouds
that each add the density δ where they lie, the mean transmittance of a
layer with mean amount q is ``10^−(q·(1 − e^(−δ′))/δ′)`` with δ′ = δ·ln 10 at that
wavelength.  Used with ``optics.light_path``; without it the pixel's mean amount
goes through the exponential (δ = 0), as before.  Clumps are left out.

TODO(physics): the scanner bands are plausible narrow LED-like bands, not a
measured scanner.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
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


def channel_transmittance(amounts: list[np.ndarray], spectra: list[DyeSpectra], fixed: np.ndarray,
                          in_cloud: list[np.ndarray] | None = None) -> np.ndarray:
    """Scanner RGB transmittance (…×3) for per-layer dye amounts.

    ``fixed`` is the density of everything that doesn't change with exposure
    (base, retained filters), on the grid.  ``in_cloud``: per layer, the amount
    that one cloud adds where it lies (None: dye spread evenly in the pixel).
    """
    idx, wts = scanner_bands()
    shape = np.shape(amounts[0])
    q = np.stack([np.asarray(a, np.float32).reshape(-1) for a in amounts])
    eps = np.stack([s.dye[idx] for s in spectra])
    mu = np.stack([s.mask[idx] for s in spectra])
    inv_max = np.array([1.0 / max(s.max_density, 1e-6) for s in spectra])
    out = np.empty((q.shape[1], 3), np.float32)
    dq = np.zeros_like(q) if in_cloud is None else np.stack(
        [np.broadcast_to(np.asarray(a, np.float32), shape).reshape(-1) for a in in_cloud])
    _channels(q, dq, eps * LN10, mu * LN10, inv_max, fixed[idx] * LN10, wts, out)
    return out.reshape(*shape, 3)


@njit(cache=True, parallel=True)
def _channels(q, dq, eps, mu, inv_max, fixed, wts, out):
    nl, n = q.shape
    nk = wts.shape[1]
    for i in prange(n):
        for c in range(3):
            s = 0.0
            for k in range(nk):
                d = fixed[c, k]
                for m in range(nl):
                    a = q[m, i]
                    x = min(dq[m, i] * eps[m, c, k], 3.0)
                    # (1 − e^−x) / x
                    g = 1.0 if x <= 0.0 else (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)) if x < 0.1 else (1.0 - math.exp(-x)) / x)
                    d += a * eps[m, c, k] * g + max(0.0, 1.0 - a * inv_max[m]) * mu[m, c, k]
                s += wts[c, k] * math.exp(-d)
            out[i, c] = s


def cloud_aperture(radius_um: float, side_um: float) -> float:
    """Var of a square pixel's mean amount ÷ its large-pixel (Selwyn) value.

    Shot noise of discs: 1 for clouds far smaller than the pixel, and
    ``side² / (π R²)`` when the pixel is far smaller than a cloud.
    """
    return _cloud_aperture(round(float(radius_um), 4), round(float(side_um), 6))


MIN_CLOUD_PX = 1.0 / 32.0  # clouds smaller than this (radius ÷ pixel) stay in their pixel
FFT_THREADS = min(8, os.cpu_count() or 1)
MAX_DIRECT_REACH = 8  # px; wider kernels are applied by FFT


def cloud_kernels(radius_um: float, px_um: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(spread, noise) kernels of a dye cloud on the pixel grid, or None if it fits in a pixel.

    * ``spread`` (sums to 1): the share of a pixel's dye that lands in each
      neighbour, for grains uniform over the source pixel.
    * ``noise`` (squares sum to 1): turns independent pixel noise into noise
      with the covariance of disc shot noise averaged over square pixels.
    """
    return _cloud_kernels(round(radius_um / px_um, 3))


@cache
def _cloud_kernels(ratio: float) -> tuple[np.ndarray, np.ndarray] | None:
    if ratio < MIN_CLOUD_PX:
        return None
    s = 2 * max(1, min(16, math.ceil(6.0 / ratio)))  # sub-samples per pixel side (even)
    reach = math.ceil(2.0 * ratio) + 1  # px: two clouds in pixels further apart never overlap
    n = 2 * (2 * reach + 2)  # periodic working grid, px
    m = n * s
    x = (np.arange(m) + m // 2) % m - m // 2  # sub-sample coordinate, 0 at index 0
    # disc coverage of each sub-sample, area-averaged at its rim
    fine = (np.arange(8) + 0.5) / 8 - 0.5
    disc = np.zeros((m, m))
    r2 = (ratio * s) ** 2
    for a in fine:
        for b in fine:
            disc += (x[:, None] + a) ** 2 + (x[None, :] + b) ** 2 <= r2
    d = np.fft.fft2(disc / disc.sum()).real  # symmetric, so real
    k = np.fft.fftfreq(m) * m
    box = np.where(k == 0, 1.0, np.sin(np.pi * k / n) / np.where(k == 0, 1.0, s * np.sin(np.pi * k / m)))  # pixel average

    def fold(a: np.ndarray) -> np.ndarray:  # sampling at pixel centres
        return a.reshape(s, n, s, n).sum(axis=(0, 2))

    box2 = np.outer(box, box) ** 2
    power = fold(d * d * box2)
    base = (np.fft.fftfreq(n) * n).astype(int) % m
    root = np.sqrt(np.maximum(power, 0.0)) * np.where(d[np.ix_(base, base)] < 0, -1.0, 1.0)
    # the signed root keeps the kernel close to the disc itself, so it is compact
    i = np.arange(-reach, reach + 1) % n
    spread = np.maximum(np.fft.ifft2(fold(d * box2)).real[np.ix_(i, i)], 0.0)
    noise = np.fft.ifft2(root).real[np.ix_(i, i)]
    return spread / spread.sum(), noise / math.sqrt(float((noise**2).sum()))


def convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve an image already padded by the kernel's reach; returns the unpadded size."""
    r = kernel.shape[0] // 2
    h, w = img.shape[0] - 2 * r, img.shape[1] - 2 * r
    if r <= MAX_DIRECT_REACH:
        out = np.empty((h, w), np.float32)
        _convolve(np.ascontiguousarray(img, dtype=np.float32), kernel.astype(np.float32), out)
        return out
    # by FFT, in tiles that overlap by the kernel's reach: the same result as in one piece
    size = 512
    while size < 8 * r:
        size *= 2
    step = size - 2 * r
    spec = np.fft.rfft2(kernel, s=(size, size))
    out = np.empty((h, w), np.float32)

    def one(at: tuple[int, int]) -> None:
        y, x = at
        part = img[y : y + size, x : x + size]
        res = np.fft.irfft2(np.fft.rfft2(part, s=(size, size)) * spec, s=(size, size))
        nh, nw = min(step, h - y), min(step, w - x)
        out[y : y + nh, x : x + nw] = res[2 * r : 2 * r + nh, 2 * r : 2 * r + nw]

    with ThreadPoolExecutor(FFT_THREADS) as pool:
        list(pool.map(one, [(y, x) for y in range(0, h, step) for x in range(0, w, step)]))
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _convolve(img, kern, out):
    n = kern.shape[0]
    h, w = out.shape
    for y in prange(h):
        row = np.zeros(w, np.float32)
        for a in range(n):
            for b in range(n):
                k = kern[a, b]
                for x in range(w):
                    row[x] += k * img[y + a, x + b]
        out[y] = row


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
