"""Colorimetry on the app's spectral grid.

* CIE 1931 2° colour matching functions from the analytic multi-lobe fit of
  Wyman, Sloan & Shirley, "Simple Analytic Approximations to the CIE XYZ Color
  Matching Functions", JCGT 2(2), 2013.  Analytic, so no tabulated CIE data is
  bundled (MIT licence, see docs/decisions.md).
* The scene illuminant is a 6504 K blackbody standing in for CIE D65.
  TODO(physics): use real D65 (CIE S0/S1/S2 daylight basis) once a
  licence-compatible table is chosen.  Blackbody 6504 K lacks D65's UV/blue
  structure, which slightly changes how much light the native-blue response
  sees.
* sRGB primaries, with the white point taken from that illuminant so that
  RGB (1, 1, 1) maps exactly to the illuminant's spectrum.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..settings import SpectralGrid, spectral_grid

H_PLANCK = 6.62607015e-34  # J·s
C_LIGHT = 2.99792458e8  # m/s
K_BOLTZMANN = 1.380649e-23  # J/K
KM = 683.0  # lm/W, maximum luminous efficacy

SRGB_PRIMARIES = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
ILLUMINANT_CCT = 6504.0


def _lobe(wl: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    s = np.where(wl < mu, s1, s2)
    return np.exp(-0.5 * ((wl - mu) / s) ** 2)


def cmf(grid: SpectralGrid | None = None) -> np.ndarray:
    """CIE 1931 x̄ ȳ z̄ on the grid, shape (3, N)."""
    wl = (grid or spectral_grid()).wavelengths
    x = 1.056 * _lobe(wl, 599.8, 37.9, 31.0) + 0.362 * _lobe(wl, 442.0, 16.0, 26.7) - 0.065 * _lobe(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(wl, 568.8, 46.9, 40.5) + 0.286 * _lobe(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wl, 437.0, 11.8, 36.0) + 0.681 * _lobe(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


def blackbody(cct: float, grid: SpectralGrid | None = None) -> np.ndarray:
    """Relative spectral radiance of a blackbody, normalised to 1 at 560 nm."""
    wl = (grid or spectral_grid()).wavelengths * 1e-9

    def planck(lam):
        return lam**-5 / np.expm1(H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * cct))

    return planck(wl) / planck(560e-9)


def illuminant(grid: SpectralGrid | None = None) -> np.ndarray:
    return blackbody(ILLUMINANT_CCT, grid)


def rgb_to_xyz_matrix(white_xyz: np.ndarray, primaries=SRGB_PRIMARIES) -> np.ndarray:
    """RGB → XYZ for the given primaries and white (RGB (1,1,1) → white)."""
    cols = []
    for x, y in primaries:
        cols.append([x / y, 1.0, (1 - x - y) / y])
    p = np.array(cols).T
    s = np.linalg.solve(p, white_xyz)
    return p * s[None, :]


@cache
def _photon_weights_cached(start: float, end: float, step: float) -> tuple[np.ndarray, float]:
    grid = SpectralGrid(start, end, step)
    e = illuminant(grid)
    ybar = cmf(grid)[1]
    lux = KM * float(np.sum(e * ybar) * step)  # lux·s for the unscaled illuminant (W/m²/nm units)
    wl = grid.wavelengths * 1e-9
    photons = e / lux * wl / (H_PLANCK * C_LIGHT) * 1e-12 * step  # photons/µm²/(lux·s) per grid bin
    return photons, float(photons.sum())


def photons(energy: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """Photons per µm² in each grid bin for 1 lux·s of light with this (relative) spectrum of energy."""
    g = grid or spectral_grid()
    lux = KM * float(np.sum(energy * cmf(g)[1]) * g.step_nm)
    return energy / lux * g.wavelengths * 1e-9 / (H_PLANCK * C_LIGHT) * 1e-12 * g.step_nm


def illuminant_photons(grid: SpectralGrid | None = None) -> np.ndarray:
    """Photons per µm² in each grid bin for 1 lux·s of the scene illuminant."""
    g = grid or spectral_grid()
    return _photon_weights_cached(g.start_nm, g.end_nm, g.step_nm)[0]
