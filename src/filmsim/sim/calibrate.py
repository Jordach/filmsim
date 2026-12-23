"""Calibration harness: simulate a step wedge and measure the film.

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

Colour film is read per scanner channel (R, G, B).  Its speed follows ISO 5800:
``√2 / H_m`` with ``H_m = √(H_green · H_slowest)`` at 0.15 above each channel's
D-min.  The headline curve, gradient and granularity are the green channel's
(closest to visual density); ``channels`` has all three.

Colour reversal follows ISO 2240: ``10 / √(H_T · H_S)``, where the density is 0.20 and
2.00 above D-min, on the green channel.  A channel's gradient is taken between those points.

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
from .pipeline import REF_LOG_H, covering, layers_density, mean_density, prepare, transmittance

APERTURE_UM = 48.0
SPEED_DELTA = 0.1
COLOUR_SPEED_DELTA = 0.15
REVERSAL_SPEED_DELTAS = (0.20, 2.00)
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
    channels: dict[str, Calibration] = field(default_factory=dict)  # colour film: R, G, B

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


def channel_granularity(fm, log_h: float, aperture_um: float = APERTURE_UM) -> np.ndarray:
    """Colour film: σ_D of each scanner channel at a uniform exposure log_h.

    Every layer's noise, weighted by how strongly it moves the channel
    (its own dye, the dye's unwanted absorption, and its masking coupler).
    """
    h = np.array([10.0**log_h])
    phis = [neutral_phi(m, h) for m in fm.layers]
    covers = covering(fm, phis, 1.0, uniform=True)
    area = math.pi * (aperture_um / 2.0) ** 2
    per, var = [], []
    for m, ph, cv in zip(fm.layers, phis, covers, strict=True):
        lam, lam2 = m.coverage(ph, cv)
        per.append(np.broadcast_to(m.lam_eff(lam) / LN10, (1,)))
        if m.is_dye:
            var.append(float(np.sum([v.sum() for v in m.amount_variance(lam, lam2, area)])))
        else:
            var.append(float((m.variance(lam, lam2, area) / m.mean_t(lam) ** 2).sum()) / LN10**2)
    total = np.zeros(3)
    step = 0.02
    for i, v in enumerate(var):
        hi, lo = list(per), list(per)
        hi[i], lo[i] = per[i] + step, np.maximum(per[i] - step, 0.0)
        slope = (layers_density(fm, hi) - layers_density(fm, lo))[0] / float((hi[i] - lo[i]).sum())
        total += slope**2 * v
    return np.sqrt(total)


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
                   aperture_um: float = APERTURE_UM):
    """(σ_D, mean D), arrays per channel for colour film, measured on a Monte Carlo render of a uniform patch.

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
    t_ap = t.reshape(n_ap, sub, n_ap, sub, *t.shape[2:]).mean(axis=(1, 3), dtype=np.float64)
    d = -np.log10(np.maximum(t_ap, 1e-7))
    sd, mean = d.std(axis=(0, 1)), -np.log10(t_ap.mean(axis=(0, 1)))
    return (sd, mean) if t.ndim == 3 else (float(sd), float(mean))


def _calibrate_colour(fm, monte_carlo: bool, seed: int) -> Calibration:
    log_h = REF_LOG_H
    dens, _ = mean_density(fm, log_h)
    out: dict[str, Calibration] = {}
    for c, name in enumerate("RGB"):
        d = dens[:, c]
        falling = d[-1] < d[0]
        d_min = float(d[-1] if falling else d[0])
        lh_m = _crossing(log_h, d, d_min + COLOUR_SPEED_DELTA)
        lh_g = _crossing(log_h, d, d_min + GRANULARITY_NET_D)
        grad = float("nan")
        if falling:
            low, high = (_crossing(log_h, d, d_min + v) for v in REVERSAL_SPEED_DELTAS)
            if d[0] < d_min + REVERSAL_SPEED_DELTAS[1]:  # an instant print never gets that dark, so the standard gives no speed
                high = float("nan")
            lh_m = 0.5 * (low + high)
            if math.isfinite(lh_m):
                grad = (REVERSAL_SPEED_DELTAS[1] - REVERSAL_SPEED_DELTAS[0]) / (high - low)
        elif math.isfinite(lh_m):
            d0, d1 = np.interp([lh_m, lh_m + GRADIENT_RANGE], log_h, d)
            grad = float((d1 - d0) / GRADIENT_RANGE)
        gran = float(channel_granularity(fm, lh_g)[c]) if math.isfinite(lh_g) else float("nan")
        cal = Calibration(log_h, d, d_min, float(d.max()), float("nan"), lh_m, grad, lh_g, gran)
        if monte_carlo and math.isfinite(lh_g):
            sd, mean = mc_granularity(fm, lh_g, seed)
            cal.rms_granularity_mc, cal.mc_mean_density = float(sd[c]), float(mean[c])
        out[name] = cal
    g = out["G"]
    h_g = g.log_h_speed
    h_slow = max(c.log_h_speed for c in out.values())
    lh_m = 0.5 * (h_g + h_slow)
    iso = math.sqrt(2.0) / 10.0**lh_m if math.isfinite(lh_m) else float("nan")
    if fm.development.reversal:
        lh_m = h_g
        iso = 10.0 / 10.0**lh_m if math.isfinite(lh_m) else float("nan")
    cal = Calibration(log_h, g.density, g.d_min, g.d_max, iso, lh_m, g.avg_gradient, g.log_h_granularity,
                      g.rms_granularity, g.rms_granularity_mc, g.mc_mean_density, list(fm.notes), channels=out)
    return cal


def calibrate(stock: Stock, dev: Development, roots: Sequence[Path] = (), monte_carlo: bool = False, seed: int = 1) -> Calibration:
    fm = prepare(stock, dev, roots)
    if fm.is_colour:
        return _calibrate_colour(fm, monte_carlo, seed)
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
