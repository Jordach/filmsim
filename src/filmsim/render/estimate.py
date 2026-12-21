"""Rough analytic characteristic-curve estimate from grain populations.

Phase 1 stretch goal (§5.4), shown in the response editor and labelled as an
estimate.  Poisson hit-threshold model per population:

* diameters ~ log-normal(mean_diameter_um, log_sigma), integrated by quantiles
* hits on a grain ~ Poisson(QE · area · photons/µm²(H))
* a grain develops when hits ≥ hits_to_develop
* density ∝ Σ per_um2 · area · P(develop), scaled so saturation = max_density

TODO(physics, Phase 2): replace with the calibrated model; spectral weighting
is ignored here (H is treated as 555 nm-equivalent).
"""

from __future__ import annotations

import math

import numpy as np

PHOTONS_PER_UM2_PER_LUX_S = 4.09e3  # at 555 nm


def _poisson_sf(k: int, lam: np.ndarray) -> np.ndarray:
    """P(X >= k) for X ~ Poisson(lam)."""
    if k <= 0:
        return np.ones_like(lam)
    term = np.exp(-lam)
    cdf = term.copy()
    for i in range(1, k):
        term = term * lam / i
        cdf = cdf + term
    return np.clip(1.0 - cdf, 0.0, 1.0)


def estimate_curve(layer: dict, fog_scale: float = 1.0, log_h: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if log_h is None:
        log_h = np.linspace(-4.5, 1.0, 111)
    h = 10.0 ** log_h
    grain = layer.get("grain") or {}
    pops = grain.get("populations") or []
    dmax = float((layer.get("dye") or {}).get("max_density", 2.4))
    fog = float(grain.get("fog_probability", 0.0)) * fog_scale
    q = (np.arange(16) + 0.5) / 16
    # inverse normal CDF via erfinv-free rational approximation
    z = np.sqrt(2) * np.array([_erfinv(2 * x - 1) for x in q])
    total = np.zeros_like(h)
    cap = 0.0
    for p in pops:
        try:
            mean = float(p["mean_diameter_um"])
            s = float(p.get("log_sigma", 0.3))
            n = float(p["per_um2"])
            qe = float(p.get("quantum_efficiency", 0.4))
            k = int(p.get("hits_to_develop", 4))
        except (KeyError, TypeError, ValueError):
            continue
        mu = math.log(max(mean, 1e-6)) - 0.5 * s * s
        d = np.exp(mu + s * z)
        area = math.pi * d**2 / 4
        lam = qe * area[None, :] * PHOTONS_PER_UM2_PER_LUX_S * h[:, None]
        pdev = _poisson_sf(k, lam)
        pdev = fog + (1 - fog) * pdev
        total += n * (area[None, :] * pdev).mean(axis=1)
        cap += n * float(area.mean())
    if cap <= 0:
        return log_h, np.zeros_like(log_h)
    return log_h, dmax * total / cap


def _erfinv(y: float) -> float:
    a = 0.147
    ln = math.log(1 - y * y)
    t = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(math.sqrt(t * t - ln / a) - t), y)
