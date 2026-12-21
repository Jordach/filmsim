"""Camera RGB → spectrum (§3.4).

``smooth`` (also used for the legacy value ``placeholder``): the spectrum is
``illuminant(λ) · r(λ)`` with ``r = B @ rgb``.  ``B`` (N×3) is the smoothest
reflectance basis, in the sense of minimum second-difference energy, whose
projection through the CIE observer and the sRGB matrix reproduces ``rgb``
exactly.  Grey maps to a flat reflectance, so RGB (1, 1, 1) is exactly the
illuminant.

The method is linear, so integrating the spectrum against any layer
sensitivity collapses to a 3-vector per layer (see ``exposure.py``).  That
makes it exact and cheap.  The cost is that saturated colours get small
negative lobes.  Exposure is clamped at zero per pixel.

TODO(physics): ``smits``, ``jakob_hanika`` and ``camera_ssf`` are not
implemented yet and fall back to ``smooth``, with a note in the render.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..settings import SpectralGrid, spectral_grid
from . import colour

IMPLEMENTED = {"smooth", "placeholder"}


@cache
def _basis_cached(start: float, end: float, step: float) -> np.ndarray:
    grid = SpectralGrid(start, end, step)
    n = grid.count
    e = colour.illuminant(grid)
    xyz_bar = colour.cmf(grid)
    white = xyz_bar @ e * step
    m = colour.rgb_to_xyz_matrix(white)
    a = np.linalg.solve(m, xyz_bar * e[None, :] * step)  # 3×N: reflectance → rgb
    d2 = np.diff(np.eye(n), 2, axis=0)
    d1 = np.diff(np.eye(n), 1, axis=0)
    q = d2.T @ d2 + 1e-3 * d1.T @ d1 + 1e-9 * np.eye(n)
    qi_at = np.linalg.solve(q, a.T)  # N×3
    return qi_at @ np.linalg.inv(a @ qi_at)  # N×3


def basis(grid: SpectralGrid | None = None) -> np.ndarray:
    """Reflectance basis B (N×3): r(λ) = B @ rgb."""
    g = grid or spectral_grid()
    return _basis_cached(g.start_nm, g.end_nm, g.step_nm)


def spectrum(rgb: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """Relative spectral radiance for linear sRGB values (…×3 → …×N)."""
    g = grid or spectral_grid()
    return (np.asarray(rgb) @ basis(g).T) * colour.illuminant(g)


def method_note(method: str) -> str:
    if method in IMPLEMENTED:
        return ""
    return f"spectral upsampling '{method}' not implemented yet, using 'smooth'"
