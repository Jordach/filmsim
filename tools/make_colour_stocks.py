"""Make the colour negative stock presets that follow a maker's datasheet (Kodak, Fujifilm).

    python tools/make_colour_stocks.py [--fit [film …]]

Reads ``tools/film_data/<film>.json`` (traced by ``trace_datasheet.py``) and writes
``presets/stocks/``.  ``--fit`` fits the films again; otherwise the stored result in
``film_data/<film>.fit.json`` is used.

From the sheet:

* **Tone** (Status M, daylight): turned into the amount of each dye, which the grains are fitted to.
* **Dyes**: the spectrum of a mid-grey patch above D-min is exactly the sum of the three dyes.  The Vision3 sheet has each dye's own.
* **Masks**: the D-min spectrum above the clear base.
* **Sensitivities**: as measured, so behind the layers above; the light path is divided out again.
* **MTF**: each layer's curve is split into a blur and the couplers' edge effect, which gives the couplers their
  strength.  This takes the curves to start from 100% at coarse detail.
* **Granularity**: Kodak gives only its ratio between films, from the print grain index.  Fujifilm gives an RMS
  value, taken as a visual reading through all layers.  The Vision3 sheet has a value for each layer.
* **Fourth layer** (Pro 400H): the sensitivity of its cyan-sensitive layer, and that its image is a light magenta.

Not on any sheet, so assumed: how the neutral spectrum divides into three dyes, that each mask cancels all of its
dye's unwanted absorption, which layer inhibits which, that the couplers run out at a mid-grey, the yellow filter,
absorptances, layer thicknesses, the granularity of Portra 400, and how dense the fourth layer gets and how much it inhibits.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from filmsim.presets import jsonio
from filmsim.presets.library import write_atomic
from filmsim.schema.models import Development, Stock
from filmsim.settings import spectral_grid
from filmsim.sim import colour
from filmsim.sim.calibrate import calibrate
from filmsim.sim.emulsion import neutral_phi
from filmsim.sim.fit import nelder_mead
from filmsim.sim.grain import LN10
from filmsim.sim.pipeline import clear_cache, covering, mean_density, prepare

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "film_data"
GRID = np.arange(380, 781, 5)
RGB = "RGB"
LAYERS = {"R": "red", "G": "green", "B": "blue", "C": "cyan"}  # C: a fourth layer, if the film has one

# ISO 5-3 Status M: log10 of the relative spectral products (peak 5), every 10 nm
STATUS_M = {
    "B": (410, (2.103, 4.111, 4.632, 4.871, 5.000, 4.955, 4.743, 4.343, 3.743, 2.990, 1.852)),
    "G": (470, (1.152, 2.207, 3.156, 3.804, 4.272, 4.626, 4.872, 5.000, 4.995, 4.818, 4.458, 3.915, 3.172, 2.239, 1.070)),
    "R": (610, (2.109, 4.479, 5.000, 4.899, 4.578, 4.252, 3.875, 3.491, 3.099, 2.687)),
}


def load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def curve(points) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(points, float)
    return a[:, 0], a[:, 1]


def on_grid(points) -> np.ndarray:
    return np.interp(GRID, *curve(points))


def order(data: dict) -> str:
    """The film's emulsion layers, top to bottom."""
    return "BGCR" if "C" in data["charts"]["log_sensitivity"]["curves"] else "BGR"


def mtf_curve(data: dict, c: str) -> tuple[np.ndarray, np.ndarray]:
    """(cycles/mm, %) of a layer; some sheets have one curve for the whole film."""
    curves = data["charts"]["mtf"]["curves"]
    return curve(curves[c] if c in curves else curves["all"])


@cache
def status_m_weights() -> np.ndarray:
    out = np.zeros((3, len(GRID)))
    for i, c in enumerate(RGB):
        start, logs = STATUS_M[c]
        x = start + 10.0 * np.arange(len(logs))
        out[i] = np.where((x[0] <= GRID) & (x[-1] >= GRID), 10.0 ** np.interp(GRID, x, logs), 0.0)
    return out / out.sum(axis=1, keepdims=True)


def status_m(spectral_density: np.ndarray) -> np.ndarray:
    """…×wavelengths → …×3 (R, G, B)."""
    return -np.log10(10.0**-spectral_density @ status_m_weights().T)


def tone(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """(log H, N×3 Status M density), monotone, with the unexposed film continued to the left."""
    ch = data["charts"]["tone"]["curves"]
    x = curve(ch["G"])[0]
    d = np.stack([np.maximum.accumulate(np.interp(x, *curve(ch[c]))) for c in RGB], axis=1)
    dark = x[0] - np.arange(1.5, 0.0, -0.3)
    return np.concatenate([dark, x]), np.concatenate([np.repeat(d[:1], len(dark), axis=0), d])


def smoothstep(centre: float, width: float) -> np.ndarray:
    """0 below ``centre``, 1 above, on the grid."""
    return 1.0 / (1.0 + np.exp(-(GRID - centre) / width))


def spectra(data: dict) -> dict:
    """Base density, mask spectra, and the spectrum of each dye per unit of amount (net of its mask's loss)."""
    d_min, mid = (on_grid(data["charts"]["dyes"]["curves"][k]) for k in ("d_min", "midscale"))
    base = float(d_min[(GRID >= 600) & (GRID <= 700)].min())
    mask = np.where(GRID < 640, np.maximum(d_min - base, 0.0), 0.0)
    own = data["charts"]["dyes"]["curves"]
    if "Y" in own:  # measured one by one, D-min subtracted, so without what the masks lose
        s = np.array([on_grid(own[k]) for k in "YMC"])
        s[:, GRID < 400] *= np.linspace(0.3, 1.0, int((GRID < 400).sum()))  # beyond the chart
        k = (GRID >= 405) & (GRID <= 695)
        q, *_ = np.linalg.lstsq(s[:, k].T, (mid)[k], rcond=None)
        return {"base": base, "mask": {"G": mask * (1 - smoothstep(500, 6)), "R": mask * smoothstep(500, 6)},
                "dye": dict(zip("BGR", s, strict=True)), "midscale": dict(zip("BGR", q.tolist(), strict=True)),
                "fit": float(np.sqrt(np.mean((q @ s - mid)[k] ** 2)))}
    off = float(np.mean(tone(data)[1][0] - status_m(d_min)))
    if abs(off) > 0.1:  # the two charts disagree on D-min; the tone chart is the one measured in Status M
        base = max(base + off, 0.03)
    red_side = smoothstep(500, 6)
    net = np.maximum(mid - d_min, 0.0)
    seen = (GRID >= 405) & (GRID <= 695)

    def gauss(p, w):
        return np.exp(-4 * math.log(2) * ((GRID - p) / w) ** 2)

    def shapes(p):
        return [gauss(p[0], p[1]), gauss(p[2], p[3]), gauss(p[4], p[5])]

    def loss(p):
        s = np.array(shapes(p))
        q, *_ = np.linalg.lstsq(s[:, seen].T, net[seen], rcond=None)
        far = sum(((a - b) / 30) ** 2 for a, b in zip(p, START, strict=True))
        return float(np.mean((q @ s - net)[seen] ** 2) + 1e-5 * far + 10 * np.minimum(q, 0).sum() ** 2)

    START = (450.0, 90.0, 545.0, 80.0, 690.0, 130.0)
    p = nelder_mead(loss, np.array(START), step=5.0, iters=1500, tol=1e-12)
    s = np.array(shapes(p))
    q, *_ = np.linalg.lstsq(s[:, seen].T, net[seen], rcond=None)
    fit = float(np.sqrt(np.mean((q @ s - net)[seen] ** 2)))
    s = s * np.where(seen, net / np.maximum(q @ s, 1e-6), 1.0)  # the dyes together give exactly the sheet's spectrum
    peak = s.max(axis=1)
    return {"base": base, "mask": {"G": mask * (1 - red_side), "R": mask * red_side},
            "dye": dict(zip("BGR", s / peak[:, None], strict=True)), "midscale": dict(zip("BGR", (q * peak).tolist(), strict=True)),
            "bands": p, "fit": fit}


def dye_amounts(data: dict, sp: dict) -> tuple[np.ndarray, np.ndarray]:
    """(log H, N×3 amounts of the red, green and blue layers' dyes) that give the sheet's curves."""
    x, want = tone(data)
    want = want - want[0]
    clear = sp["base"] + sp["mask"]["G"] + sp["mask"]["R"]
    zero = status_m(clear)
    dyes = np.array([sp["dye"][c] for c in RGB])
    q = np.zeros_like(want)
    for _ in range(30):
        step = 1e-3
        f = status_m(clear + q @ dyes) - zero
        jac = np.stack([(status_m(clear + (q + step * np.eye(3)[i]) @ dyes) - zero - f) / step for i in range(3)], axis=2)
        q = q + np.linalg.solve(jac, (want - f)[..., None])[..., 0]
    return x, np.maximum(q, 0.0)


# ---------------------------------------------------------------- the stock

ABSORPTANCE = {"B": 0.4, "G": 0.5, "R": 0.4, "C": 0.15}
THICKNESS = {"B": 4.0, "G": 5.0, "R": 5.0, "C": 1.5}
CLOUD_UM = {"B": 3.0, "G": 3.5, "R": 4.0, "C": 3.5}  # for Portra 400; finer-grained films have smaller ones
GRAINS = {"B": ((1.2, 10.0), (0.6, 4.0), (0.35, 1.5)), "G": ((1.1, 12.0), (0.55, 4.0), (0.33, 1.5)),
          "R": ((1.15, 12.0), (0.55, 4.0), (0.33, 1.5))}  # (mean diameter µm, diameter ÷ thickness), as in the generic stock
TURNS = 9
SPREAD_UM = 30.0  # the sheets' MTFs are up by 5 to 9% at 5 cycles/mm already and peak at 10–15, which takes a reach of about this size
# who inhibits whom: shares of the total each layer receives (assumed)
SHARES = {"R": {"G": 0.7, "R": 0.3}, "G": {"R": 0.35, "B": 0.25, "G": 0.4}, "B": {"G": 0.6, "B": 0.4}}
CYAN_SHARE = 0.35  # of what the red layer receives, taken over from the green layer when there is a cyan-sensitive one (assumed)
CYAN_D_MAX = 0.15  # the cyan-sensitive layer's magenta against the green-sensitive one's (assumed; the sheet says "light")
PORTRA_400_RMS = 9.0  # × 1000, 48 µm aperture, net density 1: assumed, as for the generic stock
YELLOW_FILTER_D = 0.4  # the most that leaves every film's green layer more sensitive to green than to the blue that gets through


def shares(data: dict) -> dict[str, dict[str, float]]:
    if "C" not in order(data):
        return SHARES
    return SHARES | {"R": {"C": CYAN_SHARE, "G": SHARES["R"]["G"] - CYAN_SHARE, "R": SHARES["R"]["R"]}}


def yellow_filter() -> np.ndarray:
    return 10.0 ** (-YELLOW_FILTER_D * (1.0 - smoothstep(495, 6)))


def sampled(values: np.ndarray, digits: int = 4) -> dict:
    return {"model": "sampled", "start_nm": 380, "step_nm": 5,
            "values": [float(f"{v:.{digits}g}") if v > 1e-5 else 0.0 for v in values]}


def photon_sensitivities(data: dict) -> dict[str, np.ndarray]:
    """Each layer's own sensitivity per photon: the measured one with the light path above divided out.

    The layers keep the sheet's relative heights: behind the layers above, the film's highest peak is 1.
    """
    above, out, seen = np.ones(len(GRID)), {}, {}
    for c in order(data):
        if c == "G":
            above = above * yellow_filter()
        x, y = curve(data["charts"]["log_sensitivity"]["curves"][c])
        lo, hi = max((y[2] - y[0]) / (x[2] - x[0]), 0.02), min((y[-1] - y[-3]) / (x[-1] - x[-3]), -0.02)
        logs = np.where(x[0] > GRID, y[0] + lo * (GRID - x[0]), np.where(x[-1] < GRID, y[-1] + hi * (GRID - x[-1]), np.interp(GRID, x, y)))
        s = 10.0**logs / GRID / above
        shape = s / s.max()
        out[c] = np.where(shape < 1e-4, 0.0, s)
        seen[c] = (s * above).max()
        above = above * (1.0 - ABSORPTANCE[c] * shape)
    return {c: s / max(seen.values()) for c, s in out.items()}


def disc_mtf(radius_um: float, f_mm: np.ndarray) -> np.ndarray:
    """MTF of a hard-edged disc."""
    t = np.linspace(-1, 1, 2001)
    w = np.sqrt(1 - t * t)
    return np.array([(w * np.cos(2 * math.pi * f / 1000 * radius_um * t)).sum() / w.sum() for f in np.atleast_1d(f_mm)])


@dataclass(frozen=True)
class Film:
    id: str
    name: str
    box_iso: float
    sheet: str
    mtf_from: str | None = None  # the film whose edge effect stands in when the sheet has no MTF chart
    maker: str = "Kodak"
    year: int = 2016
    base_um: float = 125
    process: str = "c41-standard"
    balance: str = "daylight"


FILMS = {
    "portra-400": Film("portra-400-style", "Portra 400 style", 400, "E-4050"),
    "portra-160": Film("portra-160-style", "Portra 160 style", 160, "E-4051"),
    "ektar-100": Film("ektar-100-style", "Ektar 100 style", 100, "E-4046"),
    "gold-200": Film("gold-200-style", "Gold 200 style", 200, "E-7022", mtf_from="portra-400"),
    "superia-xtra-400": Film("superia-xtra-400-style", "Superia X-TRA 400 style", 400, "AF3-0217E", maker="Fujifilm", year=2006, base_um=122),
    "pro-400h": Film("pro-400h-style", "Pro 400H style", 400, "AF3-176E", maker="Fujifilm", year=2005, base_um=122),
    "vision3-500t": Film("vision3-500t-style", "Vision3 500T style", 500, "H-1-5219", year=2022, process="ecn2-standard", balance="tungsten"),
    "vision3-250d": Film("vision3-250d-style", "Vision3 250D style", 250, "H-1-5207", process="ecn2-standard"),
}

PGI = {"portra-400": {4.4: 37, 8.8: 59, 17.8: 89}, "portra-160": {4.4: 28, 8.8: 50, 17.8: 79},
       "ektar-100": {8.8: 38, 17.8: 66}, "gold-200": {4.4: 44}}


def granularity_ratio(name: str) -> float:
    """Granularity against Portra 400's, from Kodak's print grain index for 35 mm.

    Enlarging a negative twice as much doubles its grain in the print, so a film whose print matches
    Portra 400's at another magnification has the granularity of that ratio.  Fujifilm gives an RMS value
    instead; the fit finds the ratio that leads to it.
    """
    each = load(name).get("granularity", {}).get("rms_x1000")
    if isinstance(each, dict):
        return each["G"] / PORTRA_400_RMS
    if name not in PGI:
        path = DATA / f"{name}.fit.json"
        return json.loads(path.read_text(encoding="utf-8")).get("granularity_ratio", 0.8) if path.exists() else 0.8
    m, i = np.array(sorted(PGI["portra-400"].items()), float).T
    slope = np.polyfit(np.log(m), i, 1)
    inverse = []
    for mag, index in PGI[name].items():
        if i[0] <= index <= i[-1]:
            same = math.exp(np.interp(index, i, np.log(m)))
        else:
            same = math.exp((index - slope[1]) / slope[0])
        inverse.append(math.log(same / mag))
    return math.exp(float(np.mean(inverse)))


def layer_rms(name: str) -> dict[str, float]:
    """The σ_D that each scanner channel should have at a net density of 1."""
    each = load(name).get("granularity", {}).get("rms_x1000")
    return {c: (each[c] if isinstance(each, dict) else PORTRA_400_RMS * granularity_ratio(name)) / 1000 for c in RGB}


def vision_notes(film: Film, data: dict) -> str:
    return (
        f"An approximation of {data['film']}, a motion picture film, made from Kodak's datasheet {film.sheet} ({film.year}); not made or endorsed by Kodak. "
        "Develop with ecn2-standard. It is balanced for 3200 K lamps: a picture in daylight turns blue, as it does without the orange 85 filter. Red +0.75 and "
        "blue −0.95 under Input do about what that filter does (found for a Fujifilm RAW; it depends a little on the camera). For a picture taken by lamplight, white balance 'none' keeps the lamp's colour, which the film then "
        "makes neutral. From the datasheet: characteristic curves, each dye's spectrum and "
        "the D-min spectrum, spectral sensitivities, MTF, and the granularity of each layer. The DIR couplers' strength comes from the edge effect in the MTF "
        "curves; that they run out at a mid-grey, and which layer inhibits which, is assumed, so colour separation is an estimate. The remjet "
        "backing is modelled as a very strong antihalation layer. Also assumed: the yellow filter, how much light each layer absorbs, layer and base "
        "thickness, grain sizes, and everything beyond the charts. The grains are parameters of the model, not the film's own crystals.")


def notes(name: str) -> str:
    film, data = FILMS[name], load(name)
    if film.balance == "tungsten":
        return vision_notes(film, data)
    kodak = film.maker == "Kodak"
    gap = ("The sheet has no MTF chart, so sharpness is the model's own estimate. "
           if film.mtf_from else "")
    if not kodak:
        gap = "The sheet has one MTF curve, used for every layer. "
    if "C" in order(data):
        gap += ("The fourth, cyan-sensitive layer has the sheet's sensitivity and forms a light magenta; how dense that gets, its grains, "
                "and how strongly it holds back the red-sensitive layer are assumed. ")
    if not kodak:
        x, want = tone(data)
        at = [float(np.interp(want[0, i] + 0.15, want[:, i], x)) for i in range(3)]
        gap += f"The sheet's tone curves read about ISO {round(math.sqrt(2) / 10 ** ((at[1] + max(at)) / 2), -1):.0f} by the ISO 5800 rule; they are followed as printed. "
    measured = "characteristic curves, dye and D-min spectra, spectral sensitivities" + ("" if film.mtf_from else ", MTF")
    return (
        f"An approximation of {data['film']}, made from {film.maker}'s datasheet {film.sheet} ({film.year}); not made or endorsed by {film.maker}. "
        f"From the datasheet: {measured}. "
        + ("Granularity follows the print grain index relative to Portra 400, whose own value (9) is assumed. " if kodak else
           f"Granularity is the sheet's RMS value ({data['granularity']['rms_x1000']}), taken as a visual reading through all layers. ")
        + "The DIR couplers' strength comes from "
        + ("Portra 400's sheet; " if film.mtf_from else "the edge effect in the MTF curves; " if kodak else "the edge effect in the MTF curve; ")
        + "that they run out at a mid-grey, and which layer inhibits which, is assumed, so colour separation is an estimate. " + gap +
        "Also assumed: how the neutral dye spectrum divides into three dyes, masks that exactly cancel their dye's unwanted "
        "absorption, the yellow filter, how much light each layer absorbs, layer and base thickness, antihalation, "
        "grain sizes, and everything beyond the charts. The grains are parameters of the model, not the film's own crystals.")


def stock(name: str, data: dict, fit: dict) -> dict:
    film, sp, sens = FILMS[name], spectra(data), photon_sensitivities(data)
    finer = math.sqrt(fit.get("granularity_ratio") or granularity_ratio(name))
    labels = {"B": ("Blue-sensitive, forms yellow dye", "yellow"), "G": ("Green-sensitive, forms magenta dye", "magenta"),
              "R": ("Red-sensitive, forms cyan dye", "cyan"), "C": ("Cyan-sensitive, forms light magenta dye", "magenta")}
    layers = []
    for c in order(data):
        f = fit["layers"][c]
        radius = round(CLOUD_UM[c] * finer, 2)
        like = "G" if c == "C" else c  # the fourth layer's dye and grains
        mask, dye = sp["mask"].get(c), sp["dye"][like]
        coupler = None
        if mask is not None:  # as dye forms the mask goes; the dye's own unwanted absorption takes its place
            peak = float(mask.max())
            coupler = {"spectral_density": sampled(mask / peak), "density": round(peak, 4)}
            dye = dye + mask / f["max_density"]
        mtf = {"mode": "derived"}
        if "mtf" in data["charts"]:
            x, y = mtf_curve(data, c)
            # the couplers and the dye clouds make their own part of it
            light = y / 100 / disc_mtf(radius, x) / np.array(fit["edge"][like])
            mtf = {"mode": "sampled", "points": [[a, round(min(b, 1.0), 3)] for a, b in zip(x.tolist(), light.tolist(), strict=True)]}
        layers.append({
            "id": LAYERS[c], "role": "emulsion", "label": labels[c][0], "thickness_um": THICKNESS[c], "absorptance": ABSORPTANCE[c],
            "sensitivity": {"native_blue": 0.0, "sensitised": sampled(sens[c])},
            "grain": {"shape": "tabular", "fog_probability": 0.0, "populations": [
                {"id": i, "mean_diameter_um": round(d * finer, 3), "log_sigma": s, "per_um2": n, "quantum_efficiency": q,
                 "hits_to_develop": 4, "aspect_ratio": a}
                for i, (d, a), s, n, q in zip(("fast", "medium", "slow"), GRAINS[like], f["log_sigma"], f["per_um2"],
                                              f["quantum_efficiency"], strict=True)]},
            "response": {"mode": "emergent"},
            "dye": {"forms": labels[c][1], "spectral_density": sampled(dye), "max_density": f["max_density"],
                    "cloud_radius_um": radius, "masking_coupler": coupler},
            "mtf": mtf,
        })
        if c == "B":
            layers.append({"id": "yellow_filter", "role": "filter", "label": "Yellow filter", "thickness_um": 1.0,
                           "transmittance": sampled(yellow_filter()), "removed_in_processing": True})
    return {
        "schema_version": 1, "type": "stock", "id": film.id, "name": film.name, "notes": notes(name), "inherits": None,
        "kind": "film", "process_type": "colour_negative", "box_iso": film.box_iso,
        **({} if film.balance == "daylight" else {"balance": film.balance}),
        "base": {"material": "triacetate", "thickness_um": film.base_um, "base_density": round(sp["base"], 3),
                 "antihalation": {"type": "remjet", "strength": 0.99} if film.process == "ecn2-standard" else {"type": "dyed_base", "strength": 0.9}, "halation": {"mode": "derived", "back_reflectance": 0.04}},
        "layers": layers,
        "couplers": {"dir": [
            {"from": LAYERS[src], "to": LAYERS[to], "strength": round(fit["inhibition"][to] * share, 4), "spread_um": SPREAD_UM}
            | {"runs_out_at": round(fit["runs_out_at"][src], 4)}
            for to in "BGR" for src, share in shares(data)[to].items()]},
        "optics": {"light_path": True},
        "scan_profile": {"mode": "dyes"},
    }


# ---------------------------------------------------------------- the fit


def development(name: str = "") -> Development:
    process = FILMS[name].process if name else "c41-standard"
    return Development.model_validate(json.loads((ROOT / f"presets/development/{process}.json").read_text(encoding="utf-8")))


START = {"log_sigma": [0.5, 0.5, 0.5], "per_um2": [8.4, 25.0, 75.0], "quantum_efficiency": [0.08, 0.03, 0.007]}
AREA = math.pi * 24.0**2


def edge_gain(fm, log_h: float, f_mm: np.ndarray) -> np.ndarray:
    """N×3 (R, G, B layers): contrast of small neutral ripples at ``f_mm`` against very wide ones, from inhibition alone."""
    d = 0.02
    h = np.array([log_h - d, log_h + d])
    _, per = mean_density(fm, h)
    ids = [m.id for m in fm.layers]
    frac = [np.asarray(m.developed_fraction([10.0**h * p.neutral_weight for p in m.pops]), float) for m in fm.layers]
    out = np.zeros((len(f_mm), 3))
    for k, c in enumerate(RGB):
        i = ids.index(LAYERS[c])
        slope = math.log(per[i][1] / per[i][0]) / (2 * d)
        lost = np.zeros(len(f_mm))
        for s in fm.inhibition:
            if s.target == LAYERS[c]:
                f = frac[ids.index(s.source)]
                r = s.released(f)
                lost += s.strength * (r[1] - r[0]) / (2 * d) * (1 - np.exp(-2 * (math.pi * f_mm / 1000 * s.spread_um) ** 2))
        out[:, k] = 1 + lost / slope
    return out


def edge_effect(data: dict) -> dict[str, float]:
    """How much each layer's fine detail gains over coarse detail, from its MTF curve.

    The curve is the edge effect × a blur that falls off as 1 / (1 + (f/f₀)^p), with 100% at coarse detail.
    """
    out = {}
    for c in RGB:
        f, y = mtf_curve(data, c)
        rise = 1 - np.exp(-2 * (math.pi * f / 1000 * SPREAD_UM) ** 2)

        def loss(q, f=f, y=np.log(y / 100), rise=rise):
            return float(np.mean((np.log1p(math.exp(q[0]) * rise) - np.log1p((f / math.exp(q[1])) ** (1 + math.exp(q[2]))) - y) ** 2))

        tries = [nelder_mead(loss, np.array([math.log(e), math.log(k), 0.3]), step=0.3, iters=900, tol=1e-12) for e in (0.1, 0.4) for k in (40, 80)]
        out[c] = math.exp(min(tries, key=loss)[0])
    return out


def fit_film(name: str, data: dict, target: dict[str, float]) -> dict:
    sp, dev = spectra(data), development(name)
    x, want = dye_amounts(data, sp)
    ratio, who = granularity_ratio(name), shares(data)
    top = want.max(axis=0)
    cycles = mtf_curve(data, "G")[0] if "mtf" in data["charts"] else np.zeros(0)
    fit = {"inhibition": dict.fromkeys(RGB, 0.6), "runs_out_at": dict.fromkeys(order(data), 0.3), "edge": {c: [1.0] * len(cycles) for c in RGB},
           "layers": {c: {k: list(v) for k, v in START.items()} for c in RGB}}

    def set_d_max() -> None:
        """Room above the chart's last point, after what the other layers' couplers hold back."""
        for i, c in enumerate(RGB):
            others = fit["inhibition"][c] * sum(s for k, s in who[c].items() if k != c)
            fit["layers"][c]["max_density"] = round((float(top[i]) + 0.4) * math.exp(others), 2)
        fourth_layer()

    def fourth_layer() -> None:
        """The green-sensitive layer's grains, with less dye."""
        if "C" in order(data):
            g = fit["layers"]["G"]
            fit["layers"]["C"] = {k: list(g[k]) for k in START} | {"max_density": round(CYAN_D_MAX * g["max_density"], 3)}

    set_d_max()
    for c in RGB:
        speed = FILMS[name].box_iso / 400 / float(photon_sensitivities(data)[c].max())
        fit["layers"][c]["quantum_efficiency"] = [q * speed for q in START["quantum_efficiency"]]
    fourth_layer()

    ex = dev.developer.exhaustion
    each = isinstance(data.get("granularity", {}).get("rms_x1000"), dict)
    goals = layer_rms(name) if each else dict.fromkeys(RGB, PORTRA_400_RMS / 1000 * ratio)  # of each layer's dye, so that its scanner channel gets this
    for turn in range(TURNS):
        fm = prepare(Stock.model_validate(stock(name, data, fit)), dev)
        models = {c: fm.layers[fm.index(LAYERS[c])] for c in order(data)}
        h = 10.0**x
        frac = {c: np.asarray(m.developed_fraction([h * p.neutral_weight for p in m.pops]), float) for c, m in models.items()}
        goal_amount = want.copy()  # of each colour's own layer
        if "C" in models:
            goal_amount[:, 1] -= mean_density(fm, x)[1][fm.index(LAYERS["C"])]
        for i, c in enumerate(RGB):
            m, tot = models[c], fit["inhibition"][c]
            mine, f0 = tot * who[c].get(c, 0.0), fit["runs_out_at"]
            other = sum(tot * s * (1 - np.exp(-frac[k] / f0[k])) for k, s in who[c].items() if k != c)
            phi = [h * p.neutral_weight for p in m.pops]
            start = np.log([*fit["layers"][c]["log_sigma"], *fit["layers"][c]["per_um2"], *fit["layers"][c]["quantum_efficiency"]])
            dmax = fit["layers"][c]["max_density"]
            goal = goals[c]

            def run(p, m=m, phi=phi, other=other, mine=mine, f0=f0[c], dmax=dmax):
                s, n, q = np.clip(np.exp(p[:3]), 0.2, 0.8), np.clip(np.exp(p[3:6]), 0.1, 500), np.clip(np.exp(p[6:9]), 1e-6, 1.0)
                pops = [type(o)(o.id, float(b), o.mean_d, float(a), float(e), o.k, 0.0, o.weights, o.tail_blue, o.tail_red, o.thickness)
                        for o, a, b, e in zip(m.pops, s, n, q, strict=True)]
                cap = sum(o.per_um2 * o.mean_silver for o in pops)
                mom = [o.moments(f) for o, f in zip(pops, phi, strict=True)]
                part = sum(a for a, _ in mom) / cap
                cover = dmax * LN10 / cap * np.exp(ex * (1 - part) + mine * (np.exp(-part / f0) - math.exp(-1 / f0)) - other)
                amount = part * cap * cover / LN10
                sd = np.sqrt(sum(b for _, b in mom) * cover**2 / AREA) / LN10
                return amount, sd, (s, n, q)

            def loss(p, i=i, goal=goal, goal_amount=goal_amount, start0=np.log(np.r_[START["log_sigma"], START["per_um2"]]), run=run):
                amount, sd, _ = run(p)
                grain = float(np.interp(1.0, amount, sd)) if amount[-1] > 1 else 1.0
                return float(np.mean((amount - goal_amount[:, i]) ** 2) + (0.05 * math.log(grain / goal)) ** 2
                             + 1e-6 * float(((p[:6] - start0) ** 2).sum()))

            p = start
            for step in (0.4, 0.15) if turn == 0 else (0.1,):
                p = nelder_mead(loss, p, step=step, iters=900, tol=1e-10)
            _, _, (s, n, q) = run(p)
            fit["layers"][c] |= {k: [float(f"{v:.4g}") for v in a] for k, a in
                                 (("log_sigma", s), ("per_um2", n), ("quantum_efficiency", q))}
        fourth_layer()
        clear_cache()
        made = calibrate(Stock.model_validate(stock(name, data, fit)), dev).channels
        if "granularity" in data and not each:
            seen = visual_rms(prepare(Stock.model_validate(stock(name, data, fit)), dev)) * 1000
            better = ratio * data["granularity"]["rms_x1000"] / seen
            goals = {c: g * better / ratio for c, g in goals.items()}
            made = {c: replace(m, rms_granularity=m.rms_granularity * better / ratio) for c, m in made.items()}
            ratio = fit["granularity_ratio"] = round(better, 4)
        sheet = layer_rms(name) if each else dict.fromkeys(RGB, PORTRA_400_RMS / 1000 * ratio)
        goals = {c: g * sheet[c] / made[c].rms_granularity for c, g in goals.items()}
        clear_cache()
        if turn < TURNS - 2:
            # couplers: they run out in the midtones, and each layer gets the strength that gives its edge effect
            fm = prepare(Stock.model_validate(stock(name, data, fit)), dev)
            mid = float(np.interp(sp["midscale"]["G"], want[:, 1], x))
            got = edge_gain(fm, mid, np.array([1e4]))[0] - 1
            for i, c in enumerate(RGB):
                fit["inhibition"][c] = round(float(np.clip(fit["inhibition"][c] * min(max(target[c] / got[i], 0.6), 1.5), 0.05, 1.5)), 4)
            for c in order(data):
                m = fm.layers[fm.index(LAYERS[c])]
                f = float(m.developed_fraction([np.array([10.0**mid * p.neutral_weight]) for p in m.pops])[0])
                fit["runs_out_at"][c] = round(math.sqrt(fit["runs_out_at"][c] * f), 4)
            if len(cycles):
                fit["edge"] = {c: np.round(edge_gain(fm, mid, cycles)[:, i], 4).tolist() for i, c in enumerate(RGB)}
            print(name, turn, "edge effect", got.round(3), "sheet", [round(target[c], 3) for c in RGB], fit["inhibition"], fit["runs_out_at"], flush=True)
            set_d_max()
            clear_cache()
    return fit


def errors(name: str, data: dict, fit: dict) -> tuple[np.ndarray, np.ndarray]:
    """(log H, N×3 Status M error) of the finished stock."""
    fm = prepare(Stock.model_validate(stock(name, data, fit)), development(name))
    x, want = tone(data)
    return x, film_status_m(fm, x) - want + want[0] - film_status_m(fm, x[:1])[0]


def film_spectrum(fm, amounts) -> np.ndarray:
    """N×wavelengths density on the engine's grid, for each layer's dye amounts."""
    d = np.broadcast_to(fm.fixed_density, (len(amounts[0]), spectral_grid().count)).copy()
    for m, q in zip(fm.layers, amounts, strict=True):
        d += np.outer(q, m.spectra.dye) + np.outer(np.maximum(1 - q / m.max_density, 0), m.spectra.mask)
    return d


def film_status_m(fm, log_h: np.ndarray) -> np.ndarray:
    """N×3 Status M density of a neutral wedge on a colour film."""
    d = film_spectrum(fm, mean_density(fm, log_h)[1])
    return status_m(np.stack([np.interp(GRID, spectral_grid().wavelengths, row) for row in d]))


def visual_rms(fm) -> float:
    """σ_D of a neutral patch as the eye sees it (all layers together), 1.0 above D-min, 48 µm aperture."""
    g = spectral_grid()
    eye = colour.cmf(g)[1] * colour.illuminant_photons(g) / g.wavelengths

    def density(amounts):
        return -np.log10(10.0 ** -film_spectrum(fm, amounts) @ (eye / eye.sum()))

    x = np.linspace(-3.5, 1.0, 300)
    d = density(mean_density(fm, x)[1])
    phis = [neutral_phi(m, np.array([10.0 ** float(np.interp(d[0] + 1.0, d, x))])) for m in fm.layers]
    covers = [m.coverage(p, c) for m, p, c in zip(fm.layers, phis, covering(fm, phis, 1.0, uniform=True), strict=True)]
    q = [np.broadcast_to(m.lam_eff(a) / LN10, (1,)) for m, (a, _) in zip(fm.layers, covers, strict=True)]
    total, step = 0.0, 0.02
    for i, (m, (a, b)) in enumerate(zip(fm.layers, covers, strict=True)):
        moved = [v + step * (k == i) for k, v in enumerate(q)]
        slope = float((density(moved) - density(q))[0]) / step
        total += slope**2 * float(np.sum([v.sum() for v in m.amount_variance(a, b, AREA)]))
    return math.sqrt(total)


CINESTILL = {
    "schema_version": 1, "type": "stock", "id": "cinestill-800t-style", "name": "CineStill 800T style",
    "notes": "An approximation of CineStill 800T; not made or endorsed by CineStill or Kodak. There is no datasheet with curves for it. It is widely described as Vision3 500T "
             "without its remjet backing, so that is what this is: vision3-500t-style with no antihalation, rated at ISO 800. Light then comes back from the "
             "base and gives bright lights their red glow, whose strength is the model's estimate. Develop with c41-standard. In real C-41 this film gets more contrast "
             "and shifted colours; there are no measurements of that here, so the tones are the ones Kodak published for ECN-2. It is balanced for 3200 K lamps: "
             "daylight turns blue; red +0.75 and blue −0.95 under Input about correct that. Everything else as in vision3-500t-style.",
    "inherits": "vision3-500t-style", "box_iso": 800,
    "base": {"antihalation": {"type": "none", "strength": 0.0}}, "optics": {"halation": True},
}


def main() -> None:
    refit = sys.argv[2:] or list(FILMS) if "--fit" in sys.argv else []
    for name, film in FILMS.items():
        if refit and name not in refit:
            continue  # so that films can be fitted at the same time
        data, path = load(name), DATA / f"{name}.fit.json"
        if name in refit:
            target = edge_effect(load(film.mtf_from) if film.mtf_from else data)
            path.write_text(json.dumps(fit_film(name, data, target), indent=1) + "\n", encoding="utf-8", newline="\n")
        fit = json.loads(path.read_text(encoding="utf-8"))
        write_atomic(ROOT / "presets/stocks" / f"{film.id}.json", jsonio.format_preset(stock(name, data, fit)))
    write_atomic(ROOT / "presets/stocks/cinestill-800t-style.json", jsonio.format_preset(CINESTILL))


if __name__ == "__main__":
    main()
