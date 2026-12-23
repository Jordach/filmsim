"""Make the film stock presets that follow a maker's datasheet.

    python tools/make_film_stocks.py [--fit [film …]]

Reads ``tools/film_data/<film>.json`` (traced by ``trace_datasheet.py``) and writes
``presets/stocks/``.  ``--fit`` fits the grain populations again (one to two
minutes a film; all films if none is named); otherwise the stored result in ``film_data/<film>.fit.json`` is used.

What is measured and what is not: tone curve, fog, spectral sensitivity, MTF
and granularity come from the datasheet.  Grain sizes, their silver and the
clumps do not: they are parameters of the model, chosen so that it reproduces
the curve and the granularity.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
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


ACETATE_D = 0.12  # assumed where the sheet can't tell base and fog apart


def base_and_fog(family: dict, minutes: float) -> tuple[float, float]:
    """(base density, fog density) from how the unexposed density grows, as time^1.5 (``sim/develop.py``)."""
    t = np.array([float(k) for k in family])
    d = np.array([v[0][1] for v in family.values()])
    if len(t) == 1:  # one time only: the usual base, the rest is fog
        return ACETATE_D, float(d[0]) - ACETATE_D
    slope, base = np.polyfit((t / minutes) ** 1.5, d, 1)
    return float(base), float(slope)


def speed_point(x: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """(log H at 0.1 above the first density, average gradient over the next 1.3 log H)."""
    d = np.maximum.accumulate(d)
    lh = float(np.interp(d[0] + 0.1, d, x))
    return lh, float((np.interp(lh + 1.3, x, d) - d[0] - 0.1) / 1.3)


SPECTROGRAM_DECADES = 2.0  # assumed height of Foma's spectrogram charts, whose scale has no numbers
LAMP_K = 2850.0


def foma(data: dict) -> dict:
    """Foma's relative charts → the absolute ones that Kodak prints.

    Speed, contrast and fog per time come from the leaflet's time charts.  A
    developer without tone curves of its own, and Fomapan 100, whose tone
    curves are another film's, get them rebuilt: the drawn shape, with its
    density above fog scaled to the measured contrast.
    """
    ch = data["charts"]
    drawn = ch["tone_microphen"]["curves"]
    first = data["developments"][0]

    def at(chart: str, what: str, t: float) -> float:
        return float(np.interp(t, *curve(ch[chart]["curves"][what])))

    charts, ratio = {}, 1.0
    own = data["film"] != "Fomapan 100 Classic, 35 mm"
    if own:
        x, d = at_time(drawn, first["minutes"])
        lh, g = speed_point(x, d)
        shift = math.log10(0.8 / at("time_microphen", "speed", first["minutes"])) - lh
        ratio = g / at("time_microphen", "gradient", first["minutes"])  # Foma's gradient is measured over another range
        fog = "fog" in ch["time_microphen"]["curves"]
        charts["tone_microphen"] = {"curves": {
            t: [[a + shift, b - pts[0][1] + at("time_microphen", "fog", float(t)) if fog else b] for a, b in pts]
            for t, pts in drawn.items()}}
    x, d = curve(drawn[min(drawn, key=float)])
    net = np.maximum.accumulate(d) - d[0]
    for tone, chart in (("tone_microphen", "time_microphen"), ("tone_d76", "time_d76")):
        if chart not in ch or tone in charts:
            continue
        charts[tone] = {"curves": {}}
        for t in (5, 7, 9, 11):
            want, k = ratio * at(chart, "gradient", t), 1.0
            for _ in range(30):
                k *= want / speed_point(x, k * net)[1]
            shift = math.log10(0.8 / at(chart, "speed", t)) - speed_point(x, k * net)[0]
            charts[tone]["curves"][str(t)] = [[float(a + shift), float(b)] for a, b in zip(x, at(chart, "fog", t) + k * net, strict=True)]
    nm, height = curve(ch["spectrogram"]["curves"]["35 mm"])
    log_s = SPECTROGRAM_DECADES * height - lamp(nm, LAMP_K)
    charts["log_sensitivity"] = {"curves": {"0.3 above fog": [[float(a), float(b)] for a, b in zip(nm, log_s, strict=True)]}}
    charts["mtf"] = ch["mtf"]
    if "time_microphen" in ch and "fog" in ch["time_microphen"]["curves"]:
        charts["fog"] = {str(int(t)): [[0.0, v]] for t, v in ch["time_microphen"]["curves"]["fog"]}
    names = {"Microphen": "tone_microphen", "D-76": "tone_d76"}
    return data | {"charts": charts, "developments": [v | {"chart": names[v["developer"]]} for v in data["developments"]]}


def lamp(nm: np.ndarray, kelvin: float) -> np.ndarray:
    """log10 energy per nm of a blackbody (Planck), at most 0."""
    e = nm**-5.0 / np.expm1(1.4388e7 / (nm * kelvin))
    return np.log10(e / e.max())


def unlit(chart: dict, kelvin: float) -> dict:
    """A spectrogram with log10 scale → log sensitivity: the light it was made with is divided out."""
    ((_, points),) = chart["curves"].items()
    nm, height = curve(points)
    return {"curves": {"0.3 above fog": [[float(a), float(b)] for a, b in zip(nm, height - lamp(nm, kelvin), strict=True)]}}


# (ISO speed at the first developer's normal time, RMS granularity × 1000), neither of which these sheets give for that chart
ILFORD = {
    "hp5-plus": (400, 17.0),  # as Kodak gives for Tri-X 400, a cubic film of the same speed
    "pan-f-plus": (50, 8.0),  # as Kodak gives for T-Max 100
    "delta-3200": (1000, 18.0),  # a guess: often quoted for T-MAX P3200, not confirmed. The sheet's ISO speed is for ID-11
}


def ilford(name: str, data: dict) -> dict:
    """Ilford's relative charts → absolute ones; one shift for all developers puts the first at the film's ISO speed."""
    ch, first, (iso, rms) = data["charts"], data["developments"][0], ILFORD[name]
    shift = math.log10(0.8 / iso) - speed_point(*at_time(ch[first["chart"]]["curves"], first["minutes"]))[0]
    charts = {"log_sensitivity": unlit(ch["spectrogram"], LAMP_K)}
    for v in data["developments"]:
        charts[v["chart"]] = {"curves": {t: [[a + shift, b] for a, b in zip(curve(pts)[0].tolist(), np.maximum.accumulate(curve(pts)[1]).tolist(), strict=True)]
                                         for t, pts in ch[v["chart"]]["curves"].items()}}
    return data | {"charts": charts, "granularity": {"rms_x1000": rms}}


def load(name: str) -> dict:
    data = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    if name in ILFORD:
        return ilford(name, data)
    if name == "acros-100-ii":
        return data | {"charts": data["charts"] | {"log_sensitivity": unlit(data["charts"]["spectrogram"], 5400.0)}}
    return foma(data) if name.startswith("fomapan") else data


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


def published(data: dict, base: float) -> list[dict]:
    """The sheet's curves per developer, as density above the base."""
    return [{"developer": v["developer"], "conditions": v["conditions"], "source": data["source"], "normal_minutes": v["minutes"],
             "curves": [{"minutes": float(t), "points": [[round(x, 3), round(max(d - base, 0.0), 4)] for x, d in pts]}
                        for t, pts in sorted(data["charts"][v["chart"]]["curves"].items(), key=lambda kv: float(kv[0]))]}
            for v in data["developments"]]


@dataclass(frozen=True)
class Film:
    """What the datasheet doesn't say: names, and the model's starting point."""

    id: str
    name: str
    box_iso: float
    notes: str
    # mean diameter (µm) and diameter ÷ thickness of the model's grains; the default is generic-bw-pan-400's
    geometry: tuple = ((1.14, 18.5), (0.4, 2.16), (0.37, 1.0))
    grains_per_clump: float = 450
    start: dict = field(default_factory=lambda: {
        "log_sigma": [0.6, 0.6, 0.6], "per_um2": [21.6, 65.5, 59.6], "quantum_efficiency": [0.0178, 0.00752, 0.000423],
        "max_density": 2.8})


# for a sheet without a spectral sensitivity chart: the generic panchromatic stock's peaks and widths
WINDOW = {"native_blue": 1.0, "sensitised": {"model": "bands", "bands": [
    {"peak_nm": 540, "fwhm_nm": 60, "gain": 0.8}, {"peak_nm": 630, "fwhm_nm": 50, "gain": 0.7}]}}


def stock(film: Film, data: dict, fit: dict) -> dict:
    ch = data["charts"]
    pops = [{"id": i, "mean_diameter_um": d, "log_sigma": s, "per_um2": n, "quantum_efficiency": q, "hits_to_develop": 4, "aspect_ratio": a}
            for i, (d, a), s, n, q in zip(("fast", "medium", "slow"), film.geometry, fit["log_sigma"], fit["per_um2"],
                                          fit["quantum_efficiency"], strict=True)]
    # above 100% are the developer's edge effects, which the development model makes itself
    mtf = {"mode": "sampled", "points": [[f, min(round(r / 100, 3), 1.0)] for f, r in ch["mtf"]["curves"]["mtf"]]} if "mtf" in ch else {"mode": "derived"}
    return {
        "schema_version": 1, "type": "stock", "id": film.id, "name": film.name,
        "notes": film.notes, "inherits": None, "kind": "film", "process_type": "bw_negative", "box_iso": film.box_iso,
        "base": {"material": "triacetate", "thickness_um": 125, "base_density": fit["base_density"],
                 "antihalation": {"type": "dyed_base", "strength": 0.7},
                 "halation": {"mode": "derived", "back_reflectance": 0.04}},
        "layers": [{
            "id": "emulsion", "role": "emulsion", "label": "Panchromatic emulsion", "thickness_um": 10.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": {
                "model": "sampled", "start_nm": 380, "step_nm": 5,
                "values": photon_sensitivity(ch["log_sensitivity"]["curves"]["0.3 above fog"])}} if "log_sensitivity" in ch else WINDOW,
            "grain": {"shape": "tabular", "fog_probability": fit["fog_probability"], "populations": pops,
                      "clumping": {"radius_um": 4.0, "grains_per_clump": film.grains_per_clump, "fraction": 0.1}},
            "response": {"mode": "emergent"},
            "dye": {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0},
                    "max_density": fit["max_density"], "cloud_radius_um": 0.0, "masking_coupler": None},
            "mtf": mtf,
        }],
        "couplers": {"dir": []},
        "published_development": published(data, fit["base_density"]),
    }


ASSUMED = ("Assumed: everything beyond the charts (so also the maximum density), grain sizes and clumps, layer and base "
           "thickness, antihalation. The grains are parameters of the model, not the film's own crystals. ")
MATCHED = ("With 'match published curves' on, the development time follows Kodak's curves ({}). How the grain changes with "
           "time and developer is the model's.")
FOMA = ("An approximation of 35 mm {0}, made from Foma's leaflet of 7/02; not made or endorsed by Foma. From the leaflet: {1}, "
        "MTF, and granularity {2} (measured in Microphen). The leaflet's exposures are relative, so the speed comes from its speed-time "
        "chart, which is why it is not the box speed. The colour response is less certain: the chart has no numbers on its vertical "
        "axis, whose height is assumed to be 2 decades, and the {3} is divided out. "
        "The grains are fitted to Microphen at {4}. " + ASSUMED + MATCHED.replace("Kodak's", "Foma's").replace("{}", "{5}"))
FILMS = {
    "tri-x-400": Film("tri-x-400-style", "Tri-X 400 style (35 mm)", 400,
        "An approximation of 35 mm Tri-X 400, made from Kodak's datasheet F-4017 (2016); not made or endorsed by Kodak. "
        "From the datasheet: the tone curves, base and fog, spectral sensitivity (380 nm and up), MTF, and granularity 17 (which Kodak "
        "measured in HC-110). The grains are fitted to D-76 at 7¾ min. " + ASSUMED
        + MATCHED.format("D-76 for 6 to 12 min, T-MAX developer for 6 to 11 min")),
    "hp5-plus": Film("hp5-plus-style", "HP5 Plus style (35 mm)", 400,
        "An approximation of 35 mm Ilford HP5 Plus, made from Harman technology's sheet of November 2018; not made or endorsed by Harman technology. "
        "From the sheet: one tone curve (ILFOTEC HC 1+31, 6½ min, 20 °C) and the spectral sensitivity (a spectrogram, with its 2850 K lamp divided out; its scale is "
        "taken as log10). The exposures on the sheet are relative, so the film is placed at its box speed of ISO 400. The sheet has no granularity and "
        "no MTF: granularity 17 is assumed, as Kodak gives for Tri-X, and the sharpness is the model's own estimate. How the first density "
        "divides into base and fog is assumed too. " + ASSUMED + "With 'match published curves' on, ILFOTEC HC at 6½ min follows Ilford's curve; other "
        "times and developers are the model's.",
        geometry=((0.95, 5.0), (0.45, 2.0), (0.37, 1.0))),
    "pan-f-plus": Film("pan-f-plus-style", "Pan F Plus style", 50,
        "An approximation of Ilford Pan F Plus, made from Harman technology's sheet of December 2018; not made or endorsed by Harman technology. "
        "From the sheet: one tone curve (ILFOTEC HC 1+31, 4 min, 20 °C) and the spectral sensitivity (a spectrogram, with its 2850 K lamp divided out; "
        "its scale is taken as log10). The exposures on the sheet are relative, so the film is placed at its box speed of ISO 50. The sheet has no "
        "granularity and no MTF: granularity 8 is assumed, as Kodak gives for T-Max 100, and the sharpness is the model's own estimate. How the first "
        "density divides into base and fog is assumed too. " + ASSUMED + "With 'match published curves' on, ILFOTEC HC at 4 min follows Ilford's "
        "curve; other times and developers are the model's.",
        geometry=((0.55, 4.0), (0.32, 2.0), (0.25, 1.0)),
        start={"log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.02, 0.006, 0.0008],
               "max_density": 3.0}),
    "delta-3200": Film("delta-3200-style", "Delta 3200 style (35 mm)", 3200,
        "An approximation of 35 mm Ilford Delta 3200 Professional, made from Harman technology's sheet of June 2025; not made or endorsed by Harman technology. "
        "From the sheet: the tone curves and the spectral sensitivity (a spectrogram, with its 2856 K lamp divided out; its scale is taken as log10). "
        "The exposures on the sheet are relative. Its ISO speed is 1000 (in ID-11), which is assumed for the normal time here too; the film is metered "
        "at 3200, as on the box, so shadows get little light. The sheet has no granularity and no MTF: granularity 18 is assumed (a figure often "
        "quoted for T-MAX P3200), and the sharpness is the model's own estimate. The grains are fitted to ILFOTEC DD-X at 9½ min. " + ASSUMED
        + MATCHED.replace("Kodak's", "Ilford's").format("ILFOTEC DD-X and Microphen for 7 to 16 min"),
        geometry=((1.5, 12.0), (0.6, 3.0), (0.45, 1.0)),
        start={"log_sigma": [0.6, 0.6, 0.6], "per_um2": [15.0, 35.0, 40.0], "quantum_efficiency": [0.03, 0.01, 0.0006],
               "max_density": 2.8}),
    "acros-100-ii": Film("acros-100-ii-style", "Neopan Acros 100 II style", 100,
        "An approximation of Neopan 100 Acros II, made from Fujifilm's datasheet AF3-0258E (February 2020); not made or endorsed by Fujifilm. "
        "From the datasheet: the tone curves, base and fog, spectral sensitivity (a spectrogram, with its 5400 K light divided out) and granularity 7 "
        "(measured in Microfine). The sheet has no MTF chart, so the sharpness is the model's own estimate. The grains are fitted to D-76 at 7¼ min. "
        + ASSUMED + MATCHED.replace("Kodak's", "Fujifilm's").format("D-76 for 4 to 10 min, Microfine for 5 to 20 min"),
        geometry=((0.7, 14.0), (0.32, 3.0), (0.25, 1.0)),
        start={"log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.012, 0.004, 0.0005],
               "max_density": 3.2}),
    "tmax-400": Film("tmax-400-style", "T-Max 400 style", 400,
        "An approximation of T-Max 400, made from Kodak's datasheet F-4043 (2016); not made or endorsed by Kodak. "
        "From the datasheet: the tone curves, base and fog, spectral sensitivity, MTF and granularity 10. The grains are fitted to D-76 at 7½ min. "
        + ASSUMED + MATCHED.format("D-76 for 6 to 11 min, T-MAX developer at 24 °C for 5 to 9 min"),
        start={"log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 150.0, 150.0], "quantum_efficiency": [0.06, 0.015, 0.001],
               "max_density": 3.2}),
    "tmax-100": Film("tmax-100-style", "T-Max 100 style", 100,
        "An approximation of T-Max 100, made from Kodak's datasheet F-4016 (2016); not made or endorsed by Kodak. "
        "From the datasheet: the tone curves, base and fog, spectral sensitivity, MTF and granularity 8. The grains are fitted to D-76 at 6½ min. "
        "The D-76 times are unreadable in the file and were deduced from the sheet's contrast index chart as 6, 7½ and 10 min. "
        + ASSUMED + MATCHED.format("D-76 for 6 to 10 min, T-MAX developer at 20 °C for 6 to 12 min"),
        geometry=((0.7, 14.0), (0.32, 3.0), (0.25, 1.0)),
        start={"log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.012, 0.004, 0.0005],
               "max_density": 3.2}),
    "tri-x-pan-1999": Film("tri-x-pan-1999-style", "Tri-X Pan 1999 style (35 mm)", 400,
        "An approximation of 35 mm Tri-X Pan, the version before today's Tri-X 400, made from Kodak's datasheet F-9 (June 1999); not made or endorsed by Kodak. "
        "From the datasheet: the tone curves, base and fog, spectral sensitivity, MTF and granularity 17. The grains are fitted to D-76 at 9 min. "
        + ASSUMED + MATCHED.format("D-76 for 7 to 11 min, T-MAX developer at 24 °C for 5 to 11 min")),
    "plus-x-2002": Film("plus-x-2002-style", "Plus-X Pan 2002 style (35 mm)", 125,
        "An approximation of 35 mm Plus-X Pan, made from Kodak's datasheet F-8 (December 2002); not made or endorsed by Kodak. "
        "From the datasheet: the tone curves, base and fog, MTF and granularity 10. The grains are fitted to HC-110 (dilution B) at 5½ min. "
        "The sheet has no spectral sensitivity chart, so the colour response is assumed: the standard panchromatic peaks and widths of "
        "generic-bw-pan-400. " + ASSUMED + MATCHED.format("HC-110 for 5 to 16 min, T-MAX developer at 24 °C for 5 to 11 min"),
        start={"log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 120.0, 120.0], "quantum_efficiency": [0.012, 0.004, 0.0004],
               "max_density": 3.0}),
    "fomapan-100": Film("fomapan-100-style", "Fomapan 100 style (35 mm)", 100,
        "The leaflet's tone curves are the same drawing as Fomapan 400's and don't fit this film's own contrast chart. So only their "
        "shape is used, scaled to the contrast, speed and fog that the leaflet gives per time. " + FOMA.format(
            "Fomapan 100", "speed, contrast and fog per time", "13.5", "2850 K lamp it was measured with", "6 min",
            "Microphen and D-76 for 5 to 11 min, both rebuilt"),
        start={"log_sigma": [0.6, 0.6, 0.6], "per_um2": [30.0, 90.0, 90.0], "quantum_efficiency": [0.007, 0.0025, 0.0003],
               "max_density": 2.8}),
    "fomapan-200": Film("fomapan-200-style", "Fomapan 200 style (35 mm)", 200,
        FOMA.format("Fomapan 200", "the tone curves", "14", "2850 K lamp it was measured with", "5½ min", "Microphen for 4 to 8 min"),
        start={"log_sigma": [0.6, 0.6, 0.6], "per_um2": [30.0, 90.0, 90.0], "quantum_efficiency": [0.012, 0.004, 0.0003],
               "max_density": 3.2}),
    "fomapan-400": Film("fomapan-400-style", "Fomapan 400 style (35 mm)", 400,
        FOMA.format("Fomapan 400", "the tone curves", "17.5", "lamp (not named; 2850 K as for the other Fomapans)", "8½ min",
                    "Microphen for 7 to 11 min, D-76 for 5 to 11 min") + " The D-76 curves are rebuilt: the shape of the Microphen "
        "curves, scaled to the leaflet's contrast, speed and fog for D-76."),
}


def development() -> Development:
    """D-76 by the general model: the grains are fitted without the help of the published curves."""
    dev = json.loads((ROOT / "presets/development/d76-standard.json").read_text(encoding="utf-8"))
    return Development.model_validate(dev | {"match_published": False})


def _forget() -> None:
    pipeline._PREP_CACHE.clear()


def fit_film(film: Film, data: dict) -> dict:
    first, start = data["developments"][0], film.start
    family, minutes = data["charts"][first["chart"]]["curves"], first["minutes"]
    x, want = at_time(family, minutes)
    # less light than the first point changes nothing: that is the unexposed film
    dark = x[0] - np.arange(3.0, 0.0, -0.3)
    x, want = np.concatenate([dark, x]), np.concatenate([np.full(len(dark), want[0]), want])
    base, fog = base_and_fog(data["charts"].get("fog", family), minutes)
    if fog < 0.01:  # no growth with time to tell them apart
        base, fog = base + fog - 0.01, 0.01
    dev, rms = development(), data["granularity"]["rms_x1000"]

    def unpack(p) -> dict:
        s, n, q = np.exp(p[:3]), np.exp(p[3:6]), np.exp(p[6:9])
        return {"log_sigma": np.clip(s, 0.15, 0.9).tolist(), "per_um2": np.clip(n, 0.1, 500).tolist(),
                "quantum_efficiency": np.clip(q, 1e-7, 1).tolist(), "max_density": float(np.clip(math.exp(p[9]), start["max_density"] - 0.2, start["max_density"] + 0.6)),
                "fog_probability": float(np.clip(math.exp(p[10]), 0, 0.2)), "base_density": round(base, 3)}

    exact = 1.0  # exact granularity ÷ the quick one used while fitting

    def loss(p) -> float:
        f = unpack(p)
        made = Stock.model_validate(stock(film, data, f))
        d = mean_density(prepare(made, dev), x)[0]
        cal = calibrate(made, dev)
        away = sum((math.log(a / b)) ** 2 for k in ("log_sigma",) for a, b in zip(f[k], start[k], strict=True))
        return float(np.mean((d - want) ** 2) + (2e-3 * (cal.rms_granularity * exact * 1000 - rms)) ** 2
                     + 1e-5 * away + 1e-5 * math.log(f["max_density"] / start["max_density"]) ** 2)

    p = np.log([*start["log_sigma"], *start["per_um2"], *start["quantum_efficiency"], start["max_density"], fog / start["max_density"]])
    table = LayerModel._build_kappa  # exact, but most of the time of an evaluation
    for step in (0.3, 0.15, 0.08):
        LayerModel._build_kappa = lambda self: None
        try:
            p = nelder_mead(loss, p, step=step, iters=500, tol=1e-9)
            made = Stock.model_validate(stock(film, data, unpack(p)))
            quick = calibrate(made, dev).rms_granularity
        finally:
            LayerModel._build_kappa = table
        _forget()
        true = calibrate(made, dev).rms_granularity
        _forget()
        exact = true / quick
        print(f"{film.id}: loss {loss(p):.3g}, granularity {true * 1000:.1f}")
        _forget()
    return {k: [float(f"{v:.4g}") for v in val] if isinstance(val, list) else float(f"{val:.4g}") for k, val in unpack(p).items()}


def main() -> None:
    refit = sys.argv[2:] or list(FILMS) if "--fit" in sys.argv else []
    for name, film in FILMS.items():
        data = load(name)
        fit_path = DATA / f"{name}.fit.json"
        if name in refit:
            fit_path.write_text(json.dumps(fit_film(film, data), indent=1) + "\n", encoding="utf-8", newline="\n")
        elif refit and len(refit) < len(FILMS):
            continue  # so that films can be fitted at the same time
        fit = json.loads(fit_path.read_text(encoding="utf-8"))
        write_atomic(ROOT / "presets/stocks" / f"{film.id}.json", jsonio.format_preset(stock(film, data, fit)))


if __name__ == "__main__":
    main()
