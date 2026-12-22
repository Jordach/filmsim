"""Calibration harness (Phase 2): simulate a step wedge and measure the film.

* Characteristic curve: large-area diffuse density vs log10 H (lux·s of the
  scene illuminant), for this stock and development.
* Speed: ISO-style ``0.8 / H_m``, where ``H_m`` is the exposure that gives
  0.1 above base + fog.  This simplifies ISO 6, which also has a contrast
  condition.
* Average gradient from H_m to H_m + 1.3 log H.
* Diffuse RMS granularity σ_D through a 48 µm circular aperture, at a net
  density of 1.0 above base + fog: analytic (Boolean-model covariance) and,
  optionally, measured on a Monte Carlo render of a uniform patch.  Datasheets
  quote σ_D × 1000.

The numbers are compared with target figures when presets get calibrated.
They also test the model: analytic and Monte Carlo must agree.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..schema.models import Development, Stock
from .emulsion import neutral_phi, speed_iso
from .grain import LN10
from .pipeline import REF_LOG_H, covering, mean_density, prepare, transmittance

APERTURE_UM = 48.0
SPEED_DELTA = 0.1
GRADIENT_RANGE = 1.3
GRANULARITY_NET_D = 1.0


@dataclass
class Calibration:
    log_h: np.ndarray
    density: np.ndarray
    d_min: float
    d_max: float
    iso: float
    log_h_speed: float
    avg_gradient: float
    log_h_granularity: float
    rms_granularity: float  # σ_D, analytic
    rms_granularity_mc: float | None = None
    mc_mean_density: float | None = None
    notes: list[str] = field(default_factory=list)
    clumps: list[dict] = field(default_factory=list)  # per clumped layer, see clump_report

    def table(self, step: float = 0.2) -> list[tuple[float, float]]:
        xs = np.arange(math.ceil(self.log_h[0] / step) * step, self.log_h[-1] + 1e-9, step)
        return [(float(x), float(np.interp(x, self.log_h, self.density))) for x in xs]


def _crossing(log_h: np.ndarray, d: np.ndarray, level: float) -> float:
    """First log H where the (monotone-ish) curve reaches ``level``."""
    rising = d[-1] >= d[0]
    above = d >= level if rising else d <= level
    idx = np.argmax(above)
    if not above.any():
        return float("nan")
    if idx == 0:
        return float(log_h[0])
    x0, x1, y0, y1 = log_h[idx - 1], log_h[idx], d[idx - 1], d[idx]
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x1)


def analytic_granularity(fm, log_h: float, aperture_um: float = APERTURE_UM) -> float:
    """σ_D through a circular aperture at a uniform exposure log_h."""
    h = np.array([10.0**log_h])
    phis = [neutral_phi(m, h) for m in fm.layers]
    covers = covering(fm, phis, 1.0, uniform=True)
    area = math.pi * (aperture_um / 2.0) ** 2
    var_d = 0.0
    for m, ph, cv in zip(fm.layers, phis, covers, strict=True):
        lam, lam2 = m.coverage(ph, cv)
        v = m.variance(lam, lam2, area)
        et = m.mean_t(lam)
        var_d += float((v / (et * et))[0]) / LN10**2
    return math.sqrt(var_d)


def clump_report(fm, log_h: float, aperture_um: float = APERTURE_UM) -> list[dict]:
    """Per clumped layer: clump size and overlap, and the clumps' share of σ_D² at the aperture."""
    h = np.array([10.0**log_h])
    phis = [neutral_phi(m, h) for m in fm.layers]
    covers = covering(fm, phis, 1.0, uniform=True)
    area = math.pi * (aperture_um / 2.0) ** 2
    out = []
    for m, ph, cv in zip(fm.layers, phis, covers, strict=True):
        if m.clump is None:
            continue
        lam, lam2 = m.coverage(ph, cv)
        g, c = m.variance_parts(lam, lam2, area)
        tot = float(g[0] + c[0])
        out.append({
            "layer": m.id, "diameter_um": 2.0 * m.clump.radius, "clumps_per_point": m.clump.m,
            "fraction": m.clump.f, "share_of_variance": float(c[0]) / tot if tot > 0 else 0.0,
        })
    return out


def mc_granularity(fm, log_h: float, seed: int = 1, n_ap: int = 40, sub: int = 8,
                   aperture_um: float = APERTURE_UM) -> tuple[float, float]:
    """(σ_D, mean D) measured on a Monte Carlo render of a uniform patch.

    The patch is rendered at ``sub`` × ``sub`` pixels per aperture, so the
    grains are resolved, and then summed into square apertures with the area
    of the 48 µm circle.
    """
    ap = math.sqrt(math.pi) * aperture_um / 2.0
    px = ap / sub
    n = n_ap * sub
    h = 10.0**log_h
    phis = [[np.full((n, n), h * p.neutral_weight, np.float32) for p in m.pops] for m in fm.layers]
    t, _ = transmittance(fm, phis, px, (0, 0), seed, "monte_carlo")
    t_ap = t.reshape(n_ap, sub, n_ap, sub).mean(axis=(1, 3))
    d = -np.log10(np.maximum(t_ap, 1e-7))
    return float(d.std()), float(-np.log10(t.mean()))


def calibrate(stock: Stock, dev: Development, roots: Sequence[Path] = (), monte_carlo: bool = False, seed: int = 1) -> Calibration:
    fm = prepare(stock, dev, roots)
    log_h = REF_LOG_H
    d, _ = mean_density(fm, log_h)
    rising = d[-1] >= d[0]
    d_min = float(d[0]) if rising else float(d[-1])
    d_max = float(d.max())
    notes = list(fm.notes)
    if rising:
        lh_m = _crossing(log_h, d, d_min + SPEED_DELTA)
        lh_g = _crossing(log_h, d, d_min + GRANULARITY_NET_D)
    else:  # reversal: speed/gradient taken on the falling curve
        lh_m = _crossing(log_h, d, d.max() - SPEED_DELTA)
        lh_g = _crossing(log_h, d, d_min + GRANULARITY_NET_D)
        notes.append("positive (reversal) curve: speed from 0.1 below D-max")
    iso = speed_iso(10.0**lh_m) if math.isfinite(lh_m) else float("nan")
    if math.isfinite(lh_m):
        d0, d1 = np.interp([lh_m, lh_m + GRADIENT_RANGE], log_h, d)
        grad = float((d1 - d0) / GRADIENT_RANGE)
    else:
        grad = float("nan")
    gran = analytic_granularity(fm, lh_g) if math.isfinite(lh_g) else float("nan")
    cal = Calibration(log_h, d, d_min, d_max, iso, lh_m, grad, lh_g, gran, notes=notes)
    if math.isfinite(lh_g):
        cal.clumps = clump_report(fm, lh_g)
    if monte_carlo and math.isfinite(lh_g):
        cal.rms_granularity_mc, cal.mc_mean_density = mc_granularity(fm, lh_g, seed)
    return cal
