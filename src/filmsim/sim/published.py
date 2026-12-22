"""Development that follows published curves (``Development.match_published``).

A stock may carry a maker's characteristic curves for a developer at several
times (``Stock.published_development``).  With the switch on, the film's
large-area tone curve at the chosen time is that data:

1. The time is ``normal_minutes · time_scale``.  Between two published times
   the density is interpolated in log time, at equal exposure.
2. The three things development does in the model (threshold, silver per
   grain, fog; see ``develop.py``) are fitted to that curve, starting from the
   general model.  So speed, contrast and grain change together.
3. What the three can't follow becomes a factor on the silver per grain, as a
   function of the share of grains developed.  The curve is then met exactly.

The published curve already contains the developer's solvent action and
exhaustion, so those no longer change the tone curve; exhaustion still makes
its edge effects.  ``contrast_scale`` and ``fog_scale`` work on top of it.
Outside the published times the nearest curve is taken, and the general model
supplies the rest of the change.

A curve's first point counts as unexposed film (base + fog), so the film stays
at that density in less light.  Beyond its last point the factor of step 3
keeps its last value, and the grains decide.

Any developer may be used with any film.  Without curves for the combination
the film's first set stands in, and the notes say so: the result is then an
experiment, not data.

Only single-layer B&W negatives for now.
TODO(physics): datasheets seldom give granularity per time, so the grain at
other times is the model's, not checked against anything.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from ..schema.models import Development, PublishedDevelopment, Stock
from .develop import LayerDevelopment, SelfInhibition, layer_development
from .grain import LN10, PopulationModel

FACTOR_RANGE = (0.2, 5.0)
DARK = np.arange(3.0, 0.0, -0.1)  # log H below the first point where the film is still at base + fog


def _norm(name: str) -> str:
    return " ".join(name.split()).casefold()


def find(stock: Stock, dev: Development) -> tuple[PublishedDevelopment | None, str]:
    """(data, "") for this film and developer, (the film's first data, a note that it stands in), or (None, why)."""
    film = stock.name or stock.id
    if not stock.published_development:
        return None, f"{film} has no published development curves."
    emulsions = [lay for lay in stock.layers if lay.role == "emulsion"]
    if stock.process_type != "bw_negative" or len(emulsions) != 1 or emulsions[0].dye.forms != "silver":
        return None, "Published curves work only for B&W negatives with one emulsion layer."
    if dev.reversal:
        return None, "The published curves are for a negative, not for reversal processing."
    has = ", ".join(p.developer for p in stock.published_development)
    usable = [p for p in stock.published_development if p.curves]
    if not usable:
        return None, f"The data for {has} has no curves."
    name = dev.developer.name.strip()
    for p in usable:
        if _norm(p.developer) == _norm(name):
            return p, ""
    why = f"No published curves for {film} in {name}" if name else "This development doesn't name its developer"
    return usable[0], f"{why}, so the film's {usable[0].developer} curves stand in. It has curves for {has}."


def _times(pub: PublishedDevelopment) -> list[float]:
    return sorted(c.minutes for c in pub.curves)


def minutes(stock: Stock, dev: Development, pub: PublishedDevelopment) -> float:
    lid = next(lay.id for lay in stock.layers if lay.role == "emulsion")
    lo = dev.layer_overrides.get(lid)
    return pub.normal_minutes * dev.time_scale * (lo.time_scale if lo is not None and lo.time_scale is not None else 1.0)


def describe(stock: Stock, dev: Development, pub: PublishedDevelopment) -> str:
    """E.g. "D-76 for 7.75 min (published: 6–12 min)"."""
    t, ts = minutes(stock, dev, pub), _times(pub)
    span = f"{ts[0]:g}–{ts[-1]:g}" if len(ts) > 1 else f"{ts[0]:g}"
    out = "" if ts[0] - 1e-9 <= t <= ts[-1] + 1e-9 else "; outside that, the general model takes over"
    return f"{pub.developer} for {t:.3g} min (published: {span} min{out})"


def curve_at(pub: PublishedDevelopment, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(log H, D above base) at ``t`` minutes, held at the nearest published time outside them."""
    curves = sorted(pub.curves, key=lambda c: c.minutes)
    lt = np.log([c.minutes for c in curves])
    j = int(np.clip(np.searchsorted(lt, math.log(t)) - 1, 0, max(len(curves) - 2, 0)))
    pair = [np.asarray(c.points, float) for c in curves[j : j + 2]]
    f = float(np.clip((math.log(t) - lt[j]) / (lt[j + 1] - lt[j]), 0.0, 1.0)) if len(pair) == 2 else 0.0
    if f in (0.0, 1.0):  # a published time: its own points, all of them
        a = pair[int(f)]
        return a[:, 0], a[:, 1]
    # The two may cover different exposures.  Below its first point a curve is base + fog; past its
    # last one it runs on parallel to the other.  The end moves from the one's to the other's.
    a, b = pair
    end = a[-1, 0] + f * (b[-1, 0] - a[-1, 0])
    x = np.unique(np.concatenate([a[:, 0], b[:, 0], [end]]))
    x = x[x <= end]
    da, db = (np.interp(x, c[:, 0], c[:, 1]) for c in pair)
    da = da + np.where(x > a[-1, 0], db - np.interp(a[-1, 0], b[:, 0], b[:, 1]), 0.0)
    db = db + np.where(x > b[-1, 0], da - np.interp(b[-1, 0], a[:, 0], a[:, 1]), 0.0)
    return x, da + f * (db - da)


@dataclass(frozen=True)
class Match:
    development: LayerDevelopment
    fraction: np.ndarray  # share of the grains developed …
    factor: np.ndarray  # … → factor on the silver per grain


@dataclass(frozen=True)
class _Film:
    """What the large-area density of one silver layer depends on, besides development."""

    pops: list[PopulationModel]  # at standard development
    covering: float
    inhibition: SelfInhibition
    clump: object | None
    opacity: float

    def fraction(self, log_h: np.ndarray, ld: LayerDevelopment) -> np.ndarray:
        lam = np.zeros(len(log_h))
        for p in self.pops:
            q = copy.copy(p)
            q.k, q.fog = p.k * ld.threshold_scale, min(1.0, p.fog * ld.fog_scale)
            lam += q.moments(10.0**log_h * p.neutral_weight)[0]
        return lam / self.capacity

    @property
    def capacity(self) -> float:
        return sum(p.per_um2 * p.mean_silver for p in self.pops)

    def coverage(self, fraction: np.ndarray, ld: LayerDevelopment) -> np.ndarray:
        return self.covering * ld.covering_scale * np.exp(-self.inhibition(fraction)) * fraction * self.capacity

    def density(self, log_h: np.ndarray, ld: LayerDevelopment) -> np.ndarray:
        lam = self.opacity * self.coverage(self.fraction(log_h, ld), ld)
        return (lam if self.clump is None else self.clump.lam_eff(lam)) / LN10

    def coverage_for(self, density: np.ndarray) -> np.ndarray:
        lam = np.maximum(density, 0.0) * LN10
        if self.clump is not None:
            lam = np.array([self.clump.lam_for_eff(float(v)) for v in lam])
        return lam / self.opacity


def _scaled(ld: LayerDevelopment, f) -> LayerDevelopment:
    return LayerDevelopment(ld.threshold_scale * f[0], ld.covering_scale * f[1], ld.fog_scale * f[2], ld.reversal)


def _fit(film: _Film, x: np.ndarray, want: np.ndarray, start: LayerDevelopment) -> LayerDevelopment:
    """Threshold, silver and fog that come closest to the curve (Levenberg–Marquardt on their logs)."""
    prior = 2e-3  # × ln(change): settles what the curve leaves undecided
    step = 0.02

    def residual(p: np.ndarray) -> np.ndarray:
        return np.concatenate([film.density(x, _scaled(start, np.exp(p))) - want, prior * math.sqrt(len(x)) * p])

    p, damp = np.zeros(3), 1e-3
    r = residual(p)
    for _ in range(25):
        jac = np.stack([(residual(p + e) - r) / step for e in step * np.eye(3)], axis=1)
        a, g = jac.T @ jac, jac.T @ r
        while damp < 1e6:
            q = np.clip(p - np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), g), -2.5, 2.5)
            rq = residual(q)
            if rq @ rq < r @ r:
                break
            damp *= 8.0
        else:
            break
        gain, p, r, damp = r @ r - rq @ rq, q, rq, max(damp / 8.0, 1e-9)
        if gain < 1e-4 * (rq @ rq) + 1e-12:
            break
    return _scaled(start, np.exp(p))


def match(
    stock: Stock, dev: Development, pub: PublishedDevelopment, pops: list[PopulationModel], covering: float,
    inhibition: SelfInhibition, clump, opacity: float,
) -> Match | None:
    """``pops`` and ``covering`` at standard development; ``inhibition`` as for ``build_layers``."""
    film = _Film(pops, covering, inhibition, clump, opacity)
    if not pops or covering <= 0 or film.capacity <= 0:
        return None
    lid = next(lay.id for lay in stock.layers if lay.role == "emulsion")
    t, ts = minutes(stock, dev, pub), _times(pub)
    held = min(max(t, ts[0]), ts[-1])
    plain = dev.model_copy(update={"time_scale": held / pub.normal_minutes, "contrast_scale": 1.0, "fog_scale": 1.0,
                                   "layer_overrides": {}})
    general = layer_development(plain, lid)
    x, want = curve_at(pub, held)
    x = np.concatenate([x[0] - DARK, x])
    want = np.concatenate([np.full(len(DARK), want[0]), want])
    ld = _fit(film, x, want, general)
    frac = film.fraction(x, ld)
    factor = film.coverage_for(want) / np.maximum(film.coverage(frac, ld), 1e-12)
    ok = np.isfinite(factor)
    ok[1:] &= np.diff(np.maximum.accumulate(frac)) > 1e-9  # np.interp needs increasing fractions
    if not ok.any():
        return None
    # the user's own contrast and fog, and any time beyond the published ones
    now = layer_development(dev, lid)
    extra = [now.threshold_scale / general.threshold_scale, now.covering_scale / general.covering_scale,
             now.fog_scale / general.fog_scale]
    return Match(_scaled(ld, extra), frac[ok], np.clip(factor[ok], *FACTOR_RANGE))
