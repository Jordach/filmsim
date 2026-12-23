"""Passthrough: no film and no developer.

*Scanned*, the picture comes out as it went in: input settings, then the scan's
levels, and nothing else.

*Printed*, the paper needs a negative, because paper turns light into dark.  So
it gets a perfect one, as a lab makes a digital negative from a file:

* density rises by ``GRADIENT`` for every factor of 10 in light, the gradient
  papers are made for (colour negatives have about 0.55 to 0.65), and in a straight line:
  no toe or shoulder, no grain, no blur;
* it is clear film from ``DARKEST`` down, which puts mid-grey 0.75 above clear film (colour
  negatives: about 0.6 to 0.8).  Paper is black there already.  A deeper floor would let a flood of
  blue light through wherever a colour has no blue, and papers' green layers see some of it: leaves print red;
* its three dyes each stop one third of the spectrum completely and the others not
  at all, split where the enlarger's filters are, so there is no mask and no crosstalk;
* paper with fewer than three dyes gets a neutral negative of the picture's luminance.

What the print shows is then the paper's own doing: its tone curve, its dyes, its
white.  ``GRADIENT`` is a choice, not a measurement: a higher one gives a harder print.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from ..schema.models import Stock
from ..settings import spectral_grid
from .dye import DyeSpectra

GRADIENT = 0.6
MID_GREY = 0.18
DARKEST = 0.01  # of white; darker parts are clear film
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass
class PerfectNegative:
    """Stands in for a developed colour film (``pipeline.FilmModel``) in the enlarger."""

    stock: Stock
    layers: list = field(init=False)  # red, green and blue exposure
    fixed_density: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        from .printing import EDGE_NM, FILTER_EDGES

        wl = spectral_grid().wavelengths
        lo, hi = (1.0 / (1.0 + np.exp(-(wl - e) / EDGE_NM)) for e in FILTER_EDGES)
        none = np.zeros(len(wl))
        self.layers = [SimpleNamespace(is_dye=True, dye=n, max_density=10.0, spectra=DyeSpectra(s, none, 10.0))
                       for n, s in (("cyan", hi), ("magenta", lo * (1.0 - hi)), ("yellow", 1.0 - lo))]
        self.fixed_density = none

    def densities(self, log_h: np.ndarray) -> list[np.ndarray]:
        """Per layer, for a neutral wedge in log10 lux·s."""
        light = MID_GREY * 10.0 ** (np.asarray(log_h, float) - math.log10(8.0 / self.stock.box_iso))
        return self.amounts(np.repeat(light[..., None], 3, axis=-1), True)

    def amounts(self, lin: np.ndarray, colour: bool) -> list[np.ndarray]:
        """Per layer: density where the picture (linear sRGB, …×3) has this light."""
        lin = np.asarray(lin)
        if not colour:
            lin = np.repeat((lin @ LUMA.astype(lin.dtype))[..., None], 3, axis=-1)
        d = GRADIENT * np.log10(np.maximum(lin, DARKEST) / DARKEST)
        return [d[..., c].astype(np.float32) for c in range(3)]
