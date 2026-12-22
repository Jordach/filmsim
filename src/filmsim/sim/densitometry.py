"""Status A density: what a densitometer reads on a slide or print (red, green, blue)."""

from __future__ import annotations

from functools import cache

import numpy as np

from ..settings import SpectralGrid, spectral_grid

# ISO 5-3: log10 of the relative spectral products (peak 5), every 10 nm.  From ANSI/NAPM IT2.18-1996, table 3
STATUS_A = {
    "R": (600, (2.568, 4.638, 5.000, 4.871, 4.604, 4.286, 3.900, 3.551, 3.165, 2.776, 2.383, 1.970, 1.551, 1.141, 0.741, 0.341)),
    "G": (500, (1.650, 3.822, 4.782, 5.000, 4.906, 4.644, 4.221, 3.609, 2.766, 1.579)),
    "B": (420, (3.602, 4.819, 5.000, 4.912, 4.620, 4.040, 2.989, 1.566, 0.165)),
}


@cache
def _weights(start_nm: float, end_nm: float, step_nm: float) -> np.ndarray:
    wl = SpectralGrid(start_nm, end_nm, step_nm).wavelengths
    out = np.zeros((3, len(wl)))
    for i, (start, logs) in enumerate(STATUS_A.values()):
        x = start + 10.0 * np.arange(len(logs))
        out[i] = np.where((x[0] <= wl) & (wl <= x[-1]), 10.0 ** np.interp(wl, x, logs), 0.0)
    return out / out.sum(axis=1, keepdims=True)


def status_a(spectral_density: np.ndarray, grid: SpectralGrid | None = None) -> np.ndarray:
    """…×wavelengths → …×3 (R, G, B)."""
    g = grid or spectral_grid()
    return -np.log10(10.0**-spectral_density @ _weights(g.start_nm, g.end_nm, g.step_nm).T)
