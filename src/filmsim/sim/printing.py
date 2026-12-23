"""Printing: enlarger light → negative → paper → the print in the viewing light (§3.9).

Paper is another stack of layers, developed by the same engine as film
(``pipeline``).  Only its light is different: each of its grain populations gets

    φ = E · Σ_λ lamp(λ) · filters(λ) · T_negative(λ) · S(λ)

per pixel, with the negative's whole spectrum, mask and all.  Nothing is inverted
or balanced afterwards: that the print is a positive, with its contrast and its
colours, follows from the two materials.

* **Reflection.**  A paper stock's densities are reflection densities, as
  datasheets give them.  So its dyes and silver add up as in a film that is looked through.
* **Filters** are ideal dichroic ones: yellow stops light below 500 nm, magenta
  500–590 nm, cyan above 590 nm, with a density of CC/100.  Yellow and magenta
  filters make a print from a negative *less* yellow and magenta.
* **Contrast filters** for variable-contrast paper are the same yellow or magenta,
  in the strengths that give ``multigrade-iv-rc-style`` the contrast of Ilford's filters
  (``tools/make_paper_stocks.py``).
* **Exposure and balance.**  The exposure is always set for the negative: a metered mid-grey
  prints at the brightness of mid-grey, for any filters, push or development.
  ``balance: auto`` also finds the filters that make that grey neutral on normally developed film, as a
  lab does for each film and paper.  So a cast from the scene's light or an unusual development shows.
  At most two filters are used: three together would only be grey.
* **Condenser or diffuser.**  Silver scatters light, and a condenser enlarger loses the
  scattered part, so a silver negative acts denser: density × CALLIER_Q with no
  ``diffusion``, × 1 with full diffusion.  Dyes don't scatter (Callier effect).
* **Viewing.**  The eye is adapted to the paper's white in the viewing light (Bradford).
  ``flare`` is light from the room reflected by the surface, as a share of the white.

The paper's own grain is far below a print's pixels, so it always uses the analytic
preview, also under a Monte Carlo negative.

TODO(physics): CALLIER_Q is a plausible single value (it depends on grain and
density); lamps are blackbodies; the enlarger's lens is perfect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from ..schema.models import Enlarger, Viewing
from ..settings import spectral_grid
from . import colour
from .grain import LN10
from .passthrough import PerfectNegative
from .pipeline import FilmModel, covering, develop_layers, mean_density
from .positive import BRADFORD, LUMA

LAMPS = {"A": 2856.0, "tungsten_3200K": 3200.0, "halogen": 3000.0, "D50": 5000.0, "D55": 5500.0, "D65": 6504.0}  # K
CALLIER_Q = 1.2
FILTER_EDGES = (500.0, 590.0)  # nm: yellow | magenta | cyan
EDGE_NM = 4.0
MID_GREY = 0.18
# contrast filter → (magenta, yellow) density; fitted by tools/make_paper_stocks.py
CONTRAST_FILTERS: dict[str, tuple[float, float]] = {
    "none": (0.0, 0.0), "00": (0.0, 1.188), "0": (0.0, 0.711), "1": (0.0, 0.442), "2": (0.0, 0.0), "3": (0.388, 0.0), "4": (0.728, 0.0),
    "5": (3.0, 0.0),
}
PAPER_STREAM = 50  # random streams of the paper's layers, away from the film's

Negative = FilmModel | PerfectNegative


def densities(film: Negative, log_h: np.ndarray) -> list[np.ndarray]:
    """Per layer, for a neutral wedge."""
    return film.densities(log_h) if isinstance(film, PerfectNegative) else mean_density(film, log_h)[1]


def filter_transmittance(cc: np.ndarray) -> np.ndarray:
    """Cyan, magenta and yellow filters of these CC values (100 = density 1), on the grid."""
    wl = spectral_grid().wavelengths
    lo, hi = (1.0 / (1.0 + np.exp(-(wl - e) / EDGE_NM)) for e in FILTER_EDGES)
    return 10.0 ** (-(cc[0] * hi + cc[1] * lo * (1.0 - hi) + cc[2] * (1.0 - lo)) / 100.0)


def lamp_photons(name: str) -> np.ndarray:
    """Photons/µm² per grid bin for 1 lux·s of an enlarger lamp."""
    return colour.photons(colour.blackbody(LAMPS[name]))


@dataclass
class _Stack:
    """The spectra of a developed material, ready for the kernel."""

    eps: np.ndarray
    mu: np.ndarray
    inv_max: np.ndarray
    fixed: np.ndarray

    @classmethod
    def of(cls, fm: Negative) -> _Stack:
        dyes = [m for m in fm.layers if m.is_dye]
        n = spectral_grid().count
        return cls(np.array([m.spectra.dye for m in dyes]).reshape(-1, n), np.array([m.spectra.mask for m in dyes]).reshape(-1, n),
                   np.array([1.0 / max(m.max_density, 1e-6) for m in dyes]), fm.fixed_density)

    def light(self, amounts: list[np.ndarray], weights: np.ndarray, in_cloud: list[np.ndarray] | None = None) -> np.ndarray:
        """Σ_λ weights(c, λ) · T(λ) for dye amounts: …×C.  Without dyes, one value per weight."""
        k = np.flatnonzero(np.abs(weights).max(axis=0) > 1e-7 * np.abs(weights).max())
        if not amounts:
            return (weights[:, k] * 10.0 ** -self.fixed[k]).sum(axis=1).astype(np.float32)
        shape = np.shape(amounts[0])
        q = np.stack([np.asarray(a, np.float32).reshape(-1) for a in amounts])
        dq = np.zeros_like(q) if in_cloud is None else np.stack([np.broadcast_to(a, shape).reshape(-1).astype(np.float32) for a in in_cloud])
        out = np.empty((q.shape[1], len(weights)), np.float32)
        _light(q, dq, (self.eps[:, k] * LN10).astype(np.float32), (self.mu[:, k] * LN10).astype(np.float32), self.inv_max.astype(np.float32),
               (self.fixed[k] * LN10).astype(np.float32), weights[:, k].astype(np.float32), out)
        return out.reshape(*shape, len(weights))


@njit(cache=True, parallel=True, fastmath=True)
def _light(q, dq, eps, mu, inv_max, fixed, w, out):
    nl, n = q.shape
    nk = fixed.shape[0]
    nc = w.shape[0]
    for i in prange(n):
        d = fixed.copy()
        for m in range(nl):
            a = q[m, i]
            left = max(np.float32(0.0), np.float32(1.0) - a * inv_max[m])
            if dq[m, i] > 0:  # light passes between the clouds (see dye.py)
                for k in range(nk):
                    x = min(max(dq[m, i] * eps[m, k], np.float32(0.0)), np.float32(3.0))
                    g = np.float32(1.0) - x * (np.float32(0.5) - x * np.float32(1 / 6)) if x < 0.05 else (np.float32(1.0) - math.exp(-x)) / x
                    d[k] += a * eps[m, k] * g + left * mu[m, k]
            else:
                for k in range(nk):
                    d[k] += a * eps[m, k] + left * mu[m, k]
        for k in range(nk):
            d[k] = math.exp(-d[k])
        for c in range(nc):
            s = np.float32(0.0)
            for k in range(nk):
                s += w[c, k] * d[k]
            out[i, c] = s


@dataclass
class Printer:
    """One film, one paper and an enlarger, with its exposure and filters set."""

    paper: FilmModel
    enlarger: Enlarger
    viewing: Viewing
    cc: np.ndarray = field(default_factory=lambda: np.zeros(3))  # C, M, Y in the light path
    log_e: float = 0.0  # log10 lux·s at the paper, without negative and filters
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._stack = _Stack.of(self.paper)
        self._lamp = lamp_photons(self.enlarger.illuminant)
        # populations that see the same light share one image
        self._sens: list[np.ndarray] = []
        self._which: list[list[int]] = []
        for m in self.paper.layers:
            row = []
            for p in m.pops:
                i = next((i for i, s in enumerate(self._sens) if np.array_equal(s, p.sens)), None)
                if i is None:
                    i = len(self._sens)
                    self._sens.append(p.sens)
                row.append(i)
            self._which.append(row)
        seen = colour.cmf() * colour.blackbody(LAMPS[self.viewing.illuminant])
        self._eye = np.eye(3) @ seen
        # adapt to the paper's own white: unexposed paper becomes white of the app's sRGB
        white = (colour.cmf() * colour.illuminant()).sum(axis=1)
        silver, amounts = self._respond([[np.zeros(1)] * len(m.pops) for m in self.paper.layers])
        clear = np.reshape(self._stack.light(amounts, seen) * silver, -1)
        adapt = np.linalg.inv(BRADFORD) @ np.diag((BRADFORD @ white) / (BRADFORD @ clear)) @ BRADFORD
        self._eye = np.linalg.inv(colour.rgb_to_xyz_matrix(white)) @ adapt @ seen

    # -- the light -------------------------------------------------------------

    def _weights(self, cc: np.ndarray | None = None) -> np.ndarray:
        light = self._lamp * filter_transmittance(self.cc if cc is None else cc)
        return light * np.array(self._sens)

    def at_paper(self, film: Negative, silver: np.ndarray | float, amounts: list[np.ndarray], px_um: float | None,
                 cc: np.ndarray | None = None, log_e: float | None = None) -> list[list[np.ndarray]]:
        """Per paper layer and population: photons/µm² through the negative."""
        inside = None
        if film.stock.optics.light_path and amounts and not isinstance(film, PerfectNegative):  # which has no dye clouds
            inside = [m.amount_in_cloud(a, px_um) for m, a in zip([m for m in film.layers if m.is_dye], amounts, strict=True)]
        got = _Stack.of(film).light(amounts, self._weights(cc) * 10.0 ** (self.log_e if log_e is None else log_e), inside)
        q = 1.0 + (CALLIER_Q - 1.0) * (1.0 - self.enlarger.diffusion)
        s = np.asarray(silver) ** q
        planes = [(got[..., i] * s).astype(np.float32) for i in range(len(self._sens))]
        return [[planes[i] for i in row] for row in self._which]

    def _respond(self, phis) -> tuple[np.ndarray, list[np.ndarray]]:
        """(silver reflectance, dye amounts) of large even areas."""
        covers = covering(self.paper, phis, 1.0, uniform=True)
        silver, amounts = 1.0, []
        for m, ph, cv in zip(self.paper.layers, phis, covers, strict=True):
            lam = m.lam_eff(m.coverage(ph, cv)[0])
            if m.is_dye:
                amounts.append(np.asarray(lam / LN10, np.float32))
            else:
                silver = silver * np.exp(-lam)
        return silver, amounts

    def _seen(self, silver, amounts) -> np.ndarray:
        rgb = self._stack.light(amounts, self._eye)
        rgb = rgb * np.asarray(silver, np.float32)[..., None]
        f = self.viewing.flare
        return (rgb + f) / (1.0 + f)

    # -- large even areas --------------------------------------------------------

    def wedge(self, film: Negative, log_h: np.ndarray, cc=None, log_e=None) -> np.ndarray:
        """N×3 linear sRGB of the print of a neutral step wedge."""
        return self.of_layers(film, densities(film, np.atleast_1d(log_h)), cc, log_e)

    def of_layers(self, film: Negative, per: list[np.ndarray], cc=None, log_e=None) -> np.ndarray:
        dyes = [d for m, d in zip(film.layers, per, strict=True) if m.is_dye]
        silver = 10.0 ** -sum((d for m, d in zip(film.layers, per, strict=True) if not m.is_dye), np.zeros(np.shape(per[0])))
        return self._seen(*self._respond(self.at_paper(film, silver, dyes, None, cc, log_e)))

    # -- setting it up -------------------------------------------------------------

    def _expose_for(self, per: list[np.ndarray], film: Negative, cc: np.ndarray) -> float:
        """log10 exposure at which this grey prints at mid-grey's luminance."""
        lo, hi = -6.0, 8.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lum = float(self.of_layers(film, per, cc, mid)[0] @ LUMA)
            darker = lum < MID_GREY
            lo, hi = (lo, mid) if darker != self.paper.development.reversal else (mid, hi)
        return 0.5 * (lo + hi)

    def _neutral_pack(self, per: list[np.ndarray], film: Negative) -> np.ndarray | None:
        for pair in ((1, 2), (0, 2), (0, 1)):  # which two filters are in
            def miss(x, pair=pair):
                c = np.zeros(3)
                c[list(pair)] = x[1:] * 100
                return np.log10(np.maximum(self.of_layers(film, per, c, x[0])[0], 1e-6) / MID_GREY)

            # rough search, then Newton
            best = np.inf
            for a in (0.0, 0.4, 0.8, 1.2, 1.8):
                for b in (0.0, 0.4, 0.8, 1.2, 1.8):
                    cc = np.zeros(3)
                    cc[list(pair)] = 100 * a, 100 * b
                    start = np.array([self._expose_for(per, film, cc), a, b])
                    err = float(np.abs(miss(start)).max())
                    if err < best:
                        best, x = err, start
            for _ in range(40):
                r = miss(x)
                if np.abs(r).max() < 2e-4:
                    break
                jac = np.stack([(miss(x + 0.01 * e) - miss(x - 0.01 * e)) / 0.02 for e in np.eye(3)], axis=1)
                try:
                    step = np.linalg.solve(jac, r)
                except np.linalg.LinAlgError:
                    break
                x = x - step * min(1.0, 0.3 / max(np.abs(step).max(), 1e-9))
            if np.abs(miss(x)).max() < 5e-3 and (x[1:] > -0.005).all():
                cc = np.zeros(3)
                cc[list(pair)] = np.maximum(x[1:], 0.0) * 100
                return cc
        return None

    def set_up(self, film: Negative, normal: Negative, push_stops: float = 0.0) -> None:
        """``normal``: the same film in normal development, which the filters are found for."""
        e = self.enlarger
        cc = np.array([e.filtration_cc.c, e.filtration_cc.m, e.filtration_cc.y], float)
        mid = math.log10(8.0 / film.stock.box_iso)
        dyes = {m.dye for m in self.paper.layers if m.is_dye}
        if len(dyes) >= 3 and e.balance == "auto":  # a paper of one colour can't print a neutral grey
            pack = self._neutral_pack(densities(normal, np.array([mid])), normal)
            if pack is None:
                self.notes.append("no filters make a grey neutral with this film and paper")
            else:
                cc = cc + pack
        if e.contrast_filter != "none":
            if self.paper.is_colour:
                self.notes.append("contrast filters are for B&W paper")
            else:
                m, y = CONTRAST_FILTERS[e.contrast_filter]
                cc = cc + 100.0 * np.array([0.0, m, y])
        self.cc = cc - min(cc.min(), 0.0)  # taking out one filter is adding the other two
        per = densities(film, np.array([mid - push_stops * math.log10(2.0)]))
        self.log_e = self._expose_for(per, film, self.cc) + e.exposure_stops * math.log10(2.0)

    def describe(self) -> str:
        parts = [self.paper.stock.name or self.paper.stock.id]
        if not self.paper.is_colour and self.enlarger.contrast_filter != "none":
            parts.append(f"filter {self.enlarger.contrast_filter}")
        elif self.cc.any():
            parts.append("filters " + " ".join(f"{v:.0f}{c}" for v, c in zip(self.cc, "CMY", strict=True) if v >= 0.5))
        return "print on " + ", ".join(parts)

    # -- a picture --------------------------------------------------------------------

    def print(self, film: Negative, silver: np.ndarray, amounts: list[np.ndarray], px_um: float, paper_px_um: float,
              origin_px: tuple[int, int], seed: int, check=None, spread=None) -> np.ndarray:
        """The print, linear sRGB (H×W×3), of a developed negative."""
        phis = self.at_paper(film, silver, amounts, px_um)
        if spread is not None:
            phis = spread(phis)
        if check is not None:
            check()
        t, q, _ = develop_layers(self.paper, phis, paper_px_um, origin_px, seed, "analytic_preview", check, stream=PAPER_STREAM)
        if check is not None:
            check()
        return self._seen(t, q)


def reflection_density(rgb: np.ndarray) -> np.ndarray:
    """Visual density above paper white."""
    return -np.log10(np.maximum(rgb @ LUMA, 1e-6))
