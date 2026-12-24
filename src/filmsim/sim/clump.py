"""Grain clumping: a Matérn cluster process, with exact large-area statistics.

A fraction ``f`` of a layer's grains sits in clumps: hard-edged discs of radius
R around Poisson centres (``λp`` per µm²).  Each clump holds Poisson(μ) grains
spread uniformly over its disc, all populations in proportion to their
densities.  The other ``1 − f`` are spread at random, as before.

Given the clump centres, the grains form an inhomogeneous Poisson process.  At
a point covered by ``k`` clump discs every population's density is scaled by

    s_k = (1 − f) + f·k/m,        m = λp·π·R²   (mean clumps covering a point)

and k is Poisson(m).  So, with Λ the unclumped coverage (it already includes
development and inhibition):

* mean transmittance  E[T] = E_k[exp(−s_k Λ)]
                            = exp(−(1 − f)Λ − m(1 − e^{−fΛ/m}))   ("Λ_eff")
* grain-level variance of a pixel of area A: E_k[v(s_k Λ)] (local Poisson)
* clump-level covariance at distance r:
      C(r) = E[T]²·(exp(β·L(r)) − 1),   β = λp(1 − e^{−fΛ/m})²
  where L(r) is the overlap area of two clump discs.  Integrated over the
  pixel aperture this gives the clump term of the pixel variance.

Exact for grains much smaller than clumps (the usual case: ~1 µm grains,
5–20 µm clumps).  With f = 0 every formula reduces to the unclumped one.
Clumping always lowers density for the same grains (clumped grains overlap
each other more), so ``max_density`` is kept by solving for the covering
factor through Λ_eff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from ..fast import interp
from .grain import _disc_overlap

LAM_MAX = 60.0  # coverage beyond which transmittance is 0 for any purpose


@dataclass
class ClumpModel:
    f: float  # clumped fraction of the grains
    m: float  # mean number of clump discs covering a point (of radius ``radius_eff``)
    radius: float  # µm: clumped grain centres are uniform within this disc (Monte Carlo)
    lp: float  # clump centres per µm²
    radius_eff: float = 0.0  # µm: disc with the same participation area as a clump's coverage
    _k: np.ndarray = field(init=False, repr=False)
    _pk: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.radius_eff <= 0.0:
            self.radius_eff = self.radius
        kmax = int(math.ceil(self.m + 8.0 * math.sqrt(self.m) + 12))
        k = np.arange(kmax + 1, dtype=np.float64)
        logp = k * math.log(max(self.m, 1e-300)) - self.m - np.array([math.lgamma(v + 1) for v in k])
        pk = np.exp(logp)
        self._k, self._pk = k, pk / pk.sum()

    @classmethod
    def from_schema(cls, clumping, total_per_um2: float, grain_radius_um: float = 0.0) -> ClumpModel | None:
        """``grain_radius_um``: area-weighted developed grain radius.

        Grains centred uniformly in a disc of radius R spread its coverage a
        little beyond R.  The disc with the same participation area
        (∫q)²/∫q² has R_eff² = R²·(1 + (128/45π²)·2·r/R) ≈ R²(1 + 0.576 r/R).
        """
        if clumping is None or clumping.fraction <= 0 or total_per_um2 <= 0:
            return None
        lp = clumping.fraction * total_per_um2 / clumping.grains_per_clump
        r = float(clumping.radius_um)
        r_eff = r * math.sqrt(1.0 + 0.576 * max(grain_radius_um, 0.0) / r)
        m = lp * math.pi * r_eff**2
        return cls(float(clumping.fraction), float(m), r, float(lp), r_eff)

    # ------------------------------------------------------------ mean

    def scale(self, k: np.ndarray | float) -> np.ndarray | float:
        """Density factor at a point covered by k clump discs."""
        return (1.0 - self.f) + self.f * np.asarray(k, np.float64) / self.m

    def lam_eff(self, lam: np.ndarray | float) -> np.ndarray:
        """−ln E[T]: the large-area coverage after clumping."""
        lam = np.asarray(lam, np.float64)
        return (1.0 - self.f) * lam + self.m * -np.expm1(-self.f * lam / self.m)

    def lam_for_eff(self, target: float) -> float:
        """Unclumped Λ giving Λ_eff = target (inf if unreachable)."""
        if self.f >= 1.0 and target >= self.m * (1 - 1e-9):
            return math.inf
        lo, hi = 0.0, max(target, 1e-9)
        while float(self.lam_eff(hi)) < target:
            hi *= 2.0
            if hi > 1e6:
                return math.inf
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if float(self.lam_eff(mid)) < target else (lo, mid)
        return 0.5 * (lo + hi)

    # ------------------------------------------------------------ variance

    def mixture(self, lam: np.ndarray, g) -> np.ndarray:
        """E_k[g(s_k Λ)] for a vectorised g, evaluated through a Λ table."""
        grid = np.linspace(0.0, LAM_MAX, 2401)
        s = self.scale(self._k)  # (K,)
        x = np.minimum(grid[:, None] * s[None, :], LAM_MAX)
        tab = (g(x.ravel()).reshape(x.shape) * self._pk[None, :]).sum(axis=1)
        return interp(np.minimum(np.asarray(lam, np.float64), LAM_MAX), grid, tab)

    def beta(self, lam: np.ndarray) -> np.ndarray:
        a = -np.expm1(-self.f * np.asarray(lam, np.float64) / self.m)
        return self.lp * a * a

    def aperture_g(self, side_um: float):
        """G(β) = (1/A²)∫∫ (exp(β·L) − 1) over a square aperture of side ``side_um``."""
        betas, gs = _g_table(round(float(self.radius_eff), 6), round(float(side_um), 6), float(self.lp))
        return lambda b: interp(np.asarray(b, np.float64), betas, gs)


@cache
def _g_table(radius: float, side: float, lp: float) -> tuple[np.ndarray, np.ndarray]:
    reach = min(side, 2.0 * radius)
    n = 160
    u = (np.arange(n) + 0.5) * reach / n  # quadrant midpoints
    xx, yy = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(xx, yy)
    lens = math.pi * radius * radius * _disc_overlap(r / radius)  # overlap area of two clump discs
    wgt = (side - xx) * (side - yy) * (reach / n) ** 2 * 4.0 / side**4
    betas = np.linspace(0.0, lp, 129)
    gs = np.array([float((np.expm1(b * lens) * wgt).sum()) for b in betas])
    return betas, gs


def explicit_needed(radius_um: float, px_um: float) -> bool:
    """Clumps large enough, relative to the pixel, to be placed one by one.

    Smaller clumps average out within a pixel: the pixel statistics are then
    exact and neighbouring pixels almost uncorrelated.  Placing them gives the
    same grain, and takes longer the smaller they are against the pixel.
    """
    return radius_um * 3.0 >= px_um
