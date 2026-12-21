"""Camera RGB → spectrum (§3.4).

``smooth`` (also used for the legacy value ``placeholder``): the spectrum is
``illuminant(λ) · r(λ)`` with ``r = B @ rgb``.  ``B`` (N×3) is the smoothest
reflectance basis, in the sense of minimum second-difference energy, whose
projection through the CIE observer and the sRGB matrix reproduces ``rgb``
exactly.  Grey maps to a flat reflectance, so RGB (1, 1, 1) is exactly the
illuminant.

Tails.  Below ``TAIL_BLUE_NM`` and above ``TAIL_RED_NM`` the observer is
nearly blind, so the colour data says almost nothing about the spectrum
there, and the sensor's IR-cut filter has usually removed that light anyway.
Left to the smoothness rule alone, the basis would keep ramping (pure red
would peak at 780 nm).  So:

1. The basis is **flat beyond the tail edges**: r(λ) = r(edge).  This is built
   into the solve, so the colour round trip stays exact.
2. Per pixel, each tail reflectance is **clamped to [0, max(rgb)]**: never
   negative and never brighter than the pixel's brightest channel.  This only
   changes saturated colours, and only in the near-blind tails.  The
   colorimetric error that remains is tiny (see tests).

Inside the tails the method is linear, so exposure per population is
``rgb · w`` plus one clamped scalar per tail (see ``exposure.py``).  The cost
is that saturated colours still get small negative lobes inside the visible
range, and exposure is clamped at zero per pixel.

TODO(physics): ``smits``, ``jakob_hanika`` and ``camera_ssf`` are not
implemented yet and fall back to ``smooth``, with a note in the render.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from ..settings import SpectralGrid, spectral_grid
from . import colour

IMPLEMENTED = {"smooth", "placeholder"}
TAIL_BLUE_NM = 400.0
TAIL_RED_NM = 700.0


@dataclass(frozen=True)
class Tails:
    blue: np.ndarray  # bool mask (N,): λ < TAIL_BLUE_NM
    red: np.ndarray  # bool mask (N,): λ > TAIL_RED_NM
    b_blue: np.ndarray  # (3,): tail reflectance = clip(rgb · b_blue, 0, max rgb)
    b_red: np.ndarray  # (3,)


def _edges(grid: SpectralGrid) -> tuple[int, int]:
    wl = grid.wavelengths
    lo = int(np.searchsorted(wl, TAIL_BLUE_NM - 1e-9))
    hi = int(np.searchsorted(wl, TAIL_RED_NM + 1e-9)) - 1
    lo = min(max(lo, 0), grid.count - 1)
    hi = min(max(hi, lo), grid.count - 1)
    return lo, hi


@cache
def _basis_cached(start: float, end: float, step: float) -> np.ndarray:
    grid = SpectralGrid(start, end, step)
    n = grid.count
    lo, hi = _edges(grid)
    e = colour.illuminant(grid)
    xyz_bar = colour.cmf(grid)
    white = xyz_bar @ e * step
    m = colour.rgb_to_xyz_matrix(white)
    a = np.linalg.solve(m, xyz_bar * e[None, :] * step)  # 3×N: reflectance → rgb
    # reduced parameters live on [lo, hi]; tails copy the edge values
    k = hi - lo + 1
    t = np.zeros((n, k))
    for i in range(n):
        t[i, min(max(i, lo), hi) - lo] = 1.0
    ar = a @ t
    d2 = np.diff(np.eye(k), 2, axis=0) if k > 2 else np.zeros((0, k))
    d1 = np.diff(np.eye(k), 1, axis=0) if k > 1 else np.zeros((0, k))
    q = d2.T @ d2 + 1e-3 * d1.T @ d1 + 1e-9 * np.eye(k)
    qi_at = np.linalg.solve(q, ar.T)  # k×3
    return t @ (qi_at @ np.linalg.inv(ar @ qi_at))  # N×3


def basis(grid: SpectralGrid | None = None) -> np.ndarray:
    """Linear reflectance basis B (N×3), flat in the tails (before clamping)."""
    g = grid or spectral_grid()
    return _basis_cached(g.start_nm, g.end_nm, g.step_nm)


def tails(grid: SpectralGrid | None = None) -> Tails:
    g = grid or spectral_grid()
    b = basis(g)
    lo, hi = _edges(g)
    wl = g.wavelengths
    return Tails(wl < TAIL_BLUE_NM - 1e-9, wl > TAIL_RED_NM + 1e-9, b[lo].copy(), b[hi].copy())


def clamp_tail(rgb: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tail reflectance per pixel: rgb · b clamped to [0, max channel]."""
    rgb = np.asarray(rgb)
    top = np.maximum(rgb.max(axis=-1), 0.0)
    return np.clip(rgb @ b, 0.0, top)


def reflectance(rgb: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """Reflectance r(λ) for linear sRGB values (…×3 → …×N), tails clamped."""
    g = grid or spectral_grid()
    tl = tails(g)
    rgb = np.asarray(rgb, np.float64)
    r = rgb @ basis(g).T
    r[..., tl.blue] = clamp_tail(rgb, tl.b_blue)[..., None]
    r[..., tl.red] = clamp_tail(rgb, tl.b_red)[..., None]
    return r


def spectrum(rgb: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """Relative spectral radiance for linear sRGB values (…×3 → …×N)."""
    g = grid or spectral_grid()
    return reflectance(rgb, g) * colour.illuminant(g)


def method_note(method: str) -> str:
    if method in IMPLEMENTED:
        return ""
    return f"spectral upsampling '{method}' not implemented yet, using 'smooth'"
