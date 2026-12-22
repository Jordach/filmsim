"""Make the film stock presets that follow a maker's datasheet.

    python tools/make_film_stocks.py [--fit]

Reads ``tools/film_data/<film>.json`` (traced by ``trace_datasheet.py``) and writes
``presets/stocks/``.  ``--fit`` fits the grain populations again (under a
minute); otherwise the stored result in ``film_data/<film>.fit.json`` is used.

What is measured and what is not: tone curve, fog, spectral sensitivity, MTF
and granularity come from the datasheet.  Grain sizes, their silver and the
clumps do not: they are parameters of the model, chosen so that it reproduces
the curve and the granularity.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from filmsim.presets import jsonio
from filmsim.presets.library import write_atomic
from filmsim.schema.models import Development, Stock
from filmsim.sim import pipeline
from filmsim.sim.calibrate import calibrate
from filmsim.sim.emulsion import LayerModel
from filmsim.sim.fit import nelder_mead
from filmsim.sim.pipeline import mean_density, prepare

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "film_data"
GRID = np.arange(380, 781, 5)


def curve(points) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(points, float)
    return a[:, 0], a[:, 1]


def at_time(family: dict, minutes: float) -> tuple[np.ndarray, np.ndarray]:
    """Characteristic curve at a time between the published ones (linear in log time)."""
    times = sorted(family, key=float)
    x = curve(family[times[0]])[0]
    d = np.stack([np.interp(x, *curve(family[t])) for t in times])
    lt = np.log([float(t) for t in times])
    return x, np.array([np.interp(math.log(minutes), lt, d[:, i]) for i in range(len(x))])


def base_and_fog(family: dict, minutes: float) -> tuple[float, float]:
    """(base density, fog density) from how the unexposed density grows, as time^1.5 (``sim/develop.py``)."""
    t = np.array([float(k) for k in family])
    d = np.array([v[0][1] for v in family.values()])
    slope, base = np.polyfit((t / minutes) ** 1.5, d, 1)
    return float(base), float(slope)


def photon_sensitivity(points) -> list[float]:
    """Published log sensitivity (per unit of energy) → relative sensitivity per photon on the app's grid.

    A photon of wavelength λ carries energy ∝ 1/λ, hence the division by λ.
    """
    x, y = curve(points)
    slope = (y[-1] - y[-3]) / (x[-1] - x[-3])
    log_s = np.where(x[-1] >= GRID, np.interp(GRID, x, y), y[-1] + slope * (GRID - x[-1]))
    s = 10.0**log_s / GRID
    s /= s.max()
    return [float(f"{v:.4g}") if v > 1e-5 else 0.0 for v in s]


def published(data: dict, chart: str, base: float) -> dict:
    """The sheet's curves for one developer, as density above the base."""
    n = data["normal"]
    return {"developer": n["developer"], "conditions": f"{n['tank']} tank, {n['temperature_c']} °C", "source": data["source"],
            "normal_minutes": n["minutes"],
            "curves": [{"minutes": float(t), "points": [[x, round(max(d - base, 0.0), 4)] for x, d in pts]}
                       for t, pts in sorted(data["charts"][chart]["curves"].items(), key=lambda kv: float(kv[0]))]}


def tri_x(data: dict, fit: dict) -> dict:
    ch = data["charts"]
    pops = [{"id": i, "mean_diameter_um": d, "log_sigma": s, "per_um2": n, "quantum_efficiency": q, "hits_to_develop": 4, "aspect_ratio": a}
            for i, (d, a), s, n, q in zip(("fast", "medium", "slow"), GEOMETRY, fit["log_sigma"], fit["per_um2"],
                                          fit["quantum_efficiency"], strict=True)]
    # above 100% are the developer's edge effects, which the development model makes itself
    mtf = [[f, min(round(r / 100, 3), 1.0)] for f, r in ch["mtf_d76"]["curves"]["mtf"]]
    return {
        "schema_version": 1, "type": "stock", "id": "tri-x-400-style", "name": "Tri-X 400 style (35 mm, D-76)",
        "notes": NOTES, "inherits": None, "kind": "film", "process_type": "bw_negative", "box_iso": 400,
        "base": {"material": "triacetate", "thickness_um": 125, "base_density": fit["base_density"],
                 "antihalation": {"type": "dyed_base", "strength": 0.7},
                 "halation": {"mode": "derived", "back_reflectance": 0.04}},
        "layers": [{
            "id": "emulsion", "role": "emulsion", "label": "Panchromatic emulsion", "thickness_um": 10.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": {
                "model": "sampled", "start_nm": 380, "step_nm": 5,
                "values": photon_sensitivity(ch["log_sensitivity"]["curves"]["0.3 above fog"])}},
            "grain": {"shape": "tabular", "fog_probability": fit["fog_probability"], "populations": pops,
                      "clumping": {"radius_um": 4.0, "grains_per_clump": 450, "fraction": 0.1}},
            "response": {"mode": "emergent"},
            "dye": {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0},
                    "max_density": fit["max_density"], "cloud_radius_um": 0.0, "masking_coupler": None},
            "mtf": {"mode": "sampled", "points": mtf},
        }],
        "couplers": {"dir": []},
        "published_development": [published(data, "d76_large_tank", fit["base_density"])],
    }


# mean diameter (µm) and diameter ÷ thickness of the model's grains, as in generic-bw-pan-400
GEOMETRY = ((1.14, 18.5), (0.4, 2.16), (0.37, 1.0))
NOTES = (
    "An approximation of 35 mm Tri-X 400, made from Kodak's datasheet F-4017 (2016); not made or endorsed by Kodak. "
    "From the datasheet: the D-76 curve (large tank, 20 °C, 7¾ min, between the published 6 and 8 min curves), base and fog, "
    "spectral sensitivity (380 nm and up), MTF, and granularity 17 (which Kodak measured in HC-110). With d76-standard, filmsim "
    "calibrate gives about ISO 390, the curve within 0.01 D up to 7 stops over mid-grey, and granularity 17. "
    "Assumed: everything beyond the chart (so also the maximum density), grain sizes and clumps, layer and base thickness, "
    "antihalation. The grains are parameters of the model, not Tri-X's own crystals. The preset carries Kodak's D-76 curves for 6, "
    "8, 10 and 12 min; with 'match published curves' on, the development time follows them. How the grain changes with time is "
    "the model's.")
START = {"log_sigma": [0.6, 0.6, 0.6], "per_um2": [21.6, 65.5, 59.6], "quantum_efficiency": [0.0178, 0.00752, 0.000423],
         "max_density": 2.8, "fog_probability": 0.01, "base_density": 0.25}


def development() -> Development:
    """D-76 by the general model: the grains are fitted without the help of the published curves."""
    dev = json.loads((ROOT / "presets/development/d76-standard.json").read_text(encoding="utf-8"))
    return Development.model_validate(dev | {"match_published": False})


def _forget() -> None:
    pipeline._PREP_CACHE.clear()


def fit_tri_x(data: dict) -> dict:
    family, minutes = data["charts"]["d76_large_tank"]["curves"], data["normal"]["minutes"]
    x, want = at_time(family, minutes)
    base, fog = base_and_fog(family, minutes)
    dev, rms = development(), data["granularity"]["rms_x1000"]

    def unpack(p) -> dict:
        s, n, q = np.exp(p[:3]), np.exp(p[3:6]), np.exp(p[6:9])
        return {"log_sigma": np.clip(s, 0.15, 1.0).tolist(), "per_um2": np.clip(n, 0.1, 500).tolist(),
                "quantum_efficiency": np.clip(q, 1e-7, 1).tolist(), "max_density": float(np.clip(math.exp(p[9]), 2.0, 4.5)),
                "fog_probability": float(np.clip(math.exp(p[10]), 0, 0.2)), "base_density": round(base, 3)}

    exact = 1.0  # exact granularity ÷ the quick one used while fitting

    def loss(p) -> float:
        f = unpack(p)
        stock = Stock.model_validate(tri_x(data, f))
        d = mean_density(prepare(stock, dev), x)[0]
        cal = calibrate(stock, dev)
        away = sum((math.log(a / b)) ** 2 for k in ("log_sigma",) for a, b in zip(f[k], START[k], strict=True))
        return float(np.mean((d - want) ** 2) + (2e-3 * (cal.rms_granularity * exact * 1000 - rms)) ** 2
                     + 1e-5 * away + 1e-5 * math.log(f["max_density"] / 2.8) ** 2)

    p = np.log([*START["log_sigma"], *START["per_um2"], *START["quantum_efficiency"], START["max_density"], fog / 2.8])
    table = LayerModel._build_kappa  # exact, but most of the time of an evaluation
    for step in (0.3, 0.15, 0.08):
        LayerModel._build_kappa = lambda self: None
        try:
            p = nelder_mead(loss, p, step=step, iters=500, tol=1e-9)
            stock = Stock.model_validate(tri_x(data, unpack(p)))
            quick = calibrate(stock, dev).rms_granularity
        finally:
            LayerModel._build_kappa = table
        _forget()
        true = calibrate(stock, dev).rms_granularity
        _forget()
        exact = true / quick
        print(f"loss {loss(p):.3g}, granularity {true * 1000:.1f}")
        _forget()
    return {k: [float(f"{v:.4g}") for v in val] if isinstance(val, list) else float(f"{val:.4g}") for k, val in unpack(p).items()}


def main() -> None:
    name = "tri-x-400"
    data = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    fit_path = DATA / f"{name}.fit.json"
    if "--fit" in sys.argv:
        fit_path.write_text(json.dumps(fit_tri_x(data), indent=1) + "\n", encoding="utf-8", newline="\n")
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    preset = tri_x(data, fit)
    write_atomic(ROOT / "presets/stocks" / f"{preset['id']}.json", jsonio.format_preset(preset))


if __name__ == "__main__":
    main()
