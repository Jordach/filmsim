"""Make the paper presets that follow a maker's datasheet.

    python tools/make_paper_stocks.py [--fit [paper …]]

Reads ``tools/film_data/<paper>.json`` (traced by ``trace_datasheet.py``) and writes
``presets/stocks/``.  ``--fit`` fits the papers again; otherwise the stored result in
``film_data/<paper>.fit.json`` is used.

**Colour paper.**  From the sheet: the tone curves (Status A), turned into the amount of
each dye, which each layer's grains are fitted to; the dyes; the sensitivities, whose absolute
height places each layer's curve.  The sheet doesn't say for which density; 1.0 above D-min is assumed.

Crystal Archive's sheet has no tone curves and only relative sensitivities.  It borrows Endura's
curves (its own dyes make them) and the height of Endura's green sensitivity.

**Variable-contrast paper.**  Ilford's design: three emulsions in one layer, about equally
sensitive to blue but not to green, so blue light prints with high contrast and green light with low.
The fit finds them from the tone curves of all seven filters and from the sensitivities at
three densities.  Along with them it finds how strong the yellow or magenta filter must be for each number
(``filmsim.sim.printing.CONTRAST_FILTERS``, printed by ``--fit``).

Kentmere VC Select is made the same way, for the same filters: their strengths are Multigrade IV's and not fitted again.
Its sheet has one sensitivity curve, taken to be for a density of 0.6, where the paper speed is measured.

**Positive paper**, for prints from slides: Ektachrome Radiance III and Ilfochrome.  Their curves fall, so the dye is made of the grains
that the first developer leaves (Radiance), or is the dye that isn't bleached where silver was developed (Ilfochrome, whose layers have their
dyes from the start).  For the engine both are a reversal development.  Its development presets have no exhaustion: nothing is known about it.
Ilfochrome's sheet is of the Micrographic film, Type P, for copying slides: on a clear base, which is taken to be white here.

Not on the sheets, so assumed: grain sizes and numbers, cloud sizes, layer thickness, sharpness.
"""

from __future__ import annotations

import json
import math
import sys

import make_colour_stocks as cs
import make_reversal_stocks as rs
import numpy as np
from make_colour_stocks import DATA, GRID, LAYERS, RGB, ROOT, curve, sampled
from make_film_stocks import LAMP_K, SPECTROGRAM_DECADES, lamp
from preset_groups import format_preset

from filmsim.presets.library import write_atomic
from filmsim.schema.models import Development, Stock
from filmsim.sim import colour, printing
from filmsim.sim.densitometry import status_a
from filmsim.sim.fit import nelder_mead
from filmsim.sim.grain import LN10, PopulationModel
from filmsim.sim.pipeline import mean_density, prepare

COLOUR = {
    "endura-premier": ("endura-premier-style", "Endura Premier style paper"),
    "crystal-archive": ("crystal-archive-style", "Crystal Archive style paper"),
    "ultra-endura": ("ultra-endura-style", "Ultra Endura style paper"),
    "portra-endura": ("portra-endura-style", "Portra Endura style paper"),
    "supra-endura": ("supra-endura-style", "Supra Endura style paper"),
    "endura-metallic": ("endura-metallic-style", "Endura Metallic style paper"),
    "portra-iii": ("portra-iii-style", "Portra III style paper"),
    "supra-iii": ("supra-iii-style", "Supra III style paper"),
    "ultra-iii": ("ultra-iii-style", "Ultra III style paper"),
    "color-metallic": ("color-metallic-style", "Color Metallic style paper"),
    "royal-vii": ("ektacolor-royal-vii-style", "Ektacolor Royal VII style paper"),  # Edge 7's charts are the same
    "royal-generations": ("royal-generations-style", "Royal Generations style paper"),
    "edge-generations": ("edge-generations-style", "Edge Generations style paper"),
    "digital-iii": ("kodak-digital-iii-style", "Kodak Digital III style paper"),
    "digital-2976": ("kodak-digital-2976-style", "Kodak Digital Paper 2976 style"),
    "radiance-iii": ("radiance-iii-style", "Ektachrome Radiance III style paper"),
    "radiance-iii-hc": ("radiance-iii-hc-style", "Ektachrome Radiance III HC style paper"),
    "ilfochrome": ("ilfochrome-style", "Ilfochrome style paper"),
    "kodak-2383": ("kodak-2383-style", "Kodak 2383 style print film"),
    "kodak-2393": ("kodak-2393-style", "Kodak 2393 style print film"),
}
CINEMA = ("kodak-2383", "kodak-2393")  # clear films for projection
# Papers that turn a slide into a print: paper → its development preset.  Where light fell, the dye is missing
POSITIVE = {"radiance-iii": "r3-standard", "radiance-iii-hc": "r3-standard", "ilfochrome": "ilfochrome-p5"}
VC = {  # id, name, base in µm and its material
    "multigrade-iv-rc": ("multigrade-iv-rc-style", "Multigrade IV RC style paper", 220, "rc_paper"),
    "vc-select": ("kentmere-vc-select-style", "Kentmere VC Select style paper", 245, "rc_paper"),
    "multigrade-fb-classic": ("multigrade-fb-classic-style", "Multigrade FB Classic style paper", 270, "fibre_paper"),
    "multigrade-rc-deluxe": ("multigrade-rc-deluxe-style", "Multigrade RC Deluxe style paper (2020)", 220, "rc_paper"),
    "multigrade-warmtone": ("multigrade-warmtone-style", "Multigrade Warmtone style paper", 220, "rc_paper"),
    "multigrade-cooltone": ("multigrade-cooltone-style", "Multigrade RC Cooltone style paper", 220, "rc_paper"),
    "fomatone-mg": ("fomatone-mg-style", "Fomatone MG Classic style paper", 270, "fibre_paper"),
}
GRADED = {  # sheet, grade, then as above
    **{f"galerie-{g}": ("galerie", g, f"galerie-{g}-style", f"Ilfobrom Galerie {g} style paper", 270, "fibre_paper") for g in "1234"},
    "fomaspeed-n": ("fomaspeed-n", "N", "fomaspeed-n-style", "Fomaspeed N style paper", 150, "rc_paper"),
    "harman-direct-positive": ("harman-direct-positive", "print", "harman-direct-positive-style", "Harman Direct Positive style paper", 270, "fibre_paper"),
}
NAMES = {k: v[0] for k, v in COLOUR.items()} | {k: v[0] for k, v in VC.items()} | {k: v[2] for k, v in GRADED.items()}
HITS = 4
PHOTON = 6.62607015e-34 * 2.99792458e8 / 1e-9  # J · nm
DIAMETERS = {"B": (0.75, 0.6), "G": (0.45, 0.35), "R": (0.45, 0.35)}  # µm, cubic silver chloride; blue is the coarsest (assumed)
EXHAUSTION = 0.05  # ra4-standard


def development(name: str) -> Development:
    return Development.model_validate(json.loads((ROOT / f"presets/development/{name}.json").read_text(encoding="utf-8")))


def load(name: str) -> dict:
    data = cs.load(GRADED[name][0] if name in GRADED else name)
    if "tone" not in data["charts"]:  # borrowed, see above
        endura = cs.load("endura-premier")["charts"]
        data["charts"]["tone"] = endura["tone"]
        sens = data["charts"]["log_sensitivity"]["curves"]
        up = max(v for _, v in endura["log_sensitivity"]["curves"]["G"]) - max(v for _, v in sens["G"])
        data["charts"]["log_sensitivity"]["curves"] = {c: [[x, v + up] for x, v in pts] for c, pts in sens.items()}
    if name == "ilfochrome":
        ilfochrome_sensitivity(data)
    if "spectrogram" in data["charts"]:
        nm, height = curve(data["charts"]["spectrogram"]["curves"]["unnamed"])
        log_s = height * (SPECTROGRAM_DECADES if data["film"].startswith("Foma") else 1.0) - lamp(nm, LAMP_K)
        data["charts"]["log_sensitivity"] = {"curves": {"unnamed": [[float(a), float(b)] for a, b in zip(nm, log_s, strict=True)]}}
    data["positive"] = name in POSITIVE
    return data


def ilfochrome_sensitivity(data: dict) -> None:
    """Take the energy of light source A out of the chart, and give it the height that fits the sheet's speed of 0.4 to 0.8 ASA at 3200 K."""
    sens = data["charts"]["log_sensitivity"]["curves"]
    lamp_a = np.log10(colour.blackbody(2856.0))
    sens |= {c: [[x, v - float(np.interp(x, GRID, lamp_a))] for x, v in pts] for c, pts in sens.items()}
    rel, _ = paper_sensitivity(data, "G")
    per_lux_s = float((colour.photons(colour.blackbody(3200.0)) * rel).sum())
    want = per_lux_s * 10.0 / math.sqrt(math.prod(data["speed_asa_3200k"]))  # photons/µm² at the green peak where the density is 1.0
    up = math.log10(paper_sensitivity(data, "G")[1] / want)
    sens |= {c: [[x, v + up] for x, v in pts] for c, pts in sens.items()}


def base(density: float, thickness_um: float = 220) -> dict:
    return {"material": "rc_paper", "thickness_um": thickness_um, "base_density": round(density, 3),
            "antihalation": {"type": "none", "strength": 0.0}, "halation": {"mode": "derived", "back_reflectance": 0.85}}


def pop(pid, d, s, n, q, **more) -> dict:
    return {"id": pid, "mean_diameter_um": d, "log_sigma": s, "per_um2": n, "quantum_efficiency": q, "hits_to_develop": HITS} | more


# ---------------------------------------------------------------- colour


def rising(data: dict) -> tuple[np.ndarray, np.ndarray]:
    ch = data["charts"]["tone"]["curves"]
    x = curve(ch["G"])[0]
    one_way = np.minimum if data.get("positive") else np.maximum
    d = np.stack([one_way.accumulate(np.interp(x, *curve(ch[c]))) for c in RGB], axis=1)
    dark = x[0] - np.arange(1.5, 0.0, -0.3)
    return np.concatenate([dark, x]), np.concatenate([np.repeat(d[:1], len(dark), axis=0), d])


def at_density(density: float, x: np.ndarray, d: np.ndarray) -> float:
    """Where a curve, rising or falling, has this density."""
    return float(np.interp(density, d, x) if d[-1] > d[0] else np.interp(-density, -d, x))


def paper_dyes(data: dict) -> dict[str, np.ndarray]:
    out = {}
    for c in RGB:
        s = np.maximum(cs.on_grid(data["charts"]["dyes"]["curves"][rs.DYE[c]]), 0.0)
        out[c] = s / s.max()
    return out


def paper_amounts(data: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(log H, N×3 dye amounts, neutral base density) that give the sheet's curves."""
    x, want = rising(data)
    want = want - want.min(axis=0)
    d0 = float(rising(data)[1].min(axis=0).mean())
    dyes = np.array([paper_dyes(data)[c] for c in RGB])
    q = want.copy()
    for _ in range(40):
        f = status_a(q @ dyes)
        jac = np.stack([(status_a((q + 1e-3 * e) @ dyes) - f) / 1e-3 for e in np.eye(3)], axis=2)
        q = q + np.linalg.solve(jac, (want - f)[..., None])[..., 0]
    return x, np.maximum(q, 0.0), d0


def paper_sensitivity(data: dict, c: str) -> tuple[np.ndarray, float]:
    """(relative sensitivity per photon, photons/µm² at its peak that give the sheet's density)."""
    x, y = curve(data["charts"]["log_sensitivity"]["curves"][c])
    lo, hi = max((y[2] - y[0]) / (x[2] - x[0]), 0.02), min((y[-1] - y[-3]) / (x[-1] - x[-3]), -0.02)
    logs = np.where(x[0] > GRID, y[0] + lo * (GRID - x[0]), np.where(x[-1] < GRID, y[-1] + hi * (GRID - x[-1]), np.interp(GRID, x, y)))
    s = 10.0**logs / GRID
    i = int(np.argmax(s))
    joules = 10.0 ** -logs[i] * 1e-7 * 1e-8  # erg/cm² → J/µm²
    return np.where(s / s.max() < 1e-4, 0.0, s / s.max()), joules * GRID[i] / PHOTON


def fit_colour(data: dict) -> dict:
    x, want, _ = paper_amounts(data)
    fit = {"layers": {}}
    for i, c in enumerate(RGB):
        goal, phi1 = want[:, i], paper_sensitivity(data, c)[1]
        phi = phi1 * 10.0 ** (x - at_density(1.0, x, goal))
        d, positive, high = DIAMETERS[c], data.get("positive", False), float(goal.max())

        def run(p, phi=phi, d=d, high=high, positive=positive):
            s, n, q = np.clip(np.exp(p[:2]), 0.05, 0.6), np.clip(np.exp(p[2:4]), 0.05, 200), np.clip(np.exp(p[4:6]), 1e-6, 1.0)
            pops = [PopulationModel(str(j), float(n[j]), d[j], float(s[j]), float(q[j]), HITS, 0.0, np.zeros(3)) for j in range(2)]
            part = sum(o.moments(phi)[0] for o in pops) / sum(o.per_um2 * o.mean_silver for o in pops)
            top = float(np.clip(math.exp(p[6]), high, high + 0.4))
            if positive:
                return top * (1.0 - part), (s, n, q, top)
            return top * part * np.exp(EXHAUSTION * (1 - part)), (s, n, q, top)

        p = np.log([0.2, 0.2, 6.0, 12.0, 0.1, 0.05, high + 0.05])
        p[4:6] += math.log(20.0 / phi1 / d[0] ** 2 / 0.1)
        for step in (0.5, 0.3, 0.1, 0.05):
            p = nelder_mead(lambda p, run=run, goal=goal: float(np.mean((run(p)[0] - goal) ** 2)) + 1e-6 * float(((p[2:4] - math.log(9)) ** 2).sum()),
                            p, step=step, iters=1500, tol=1e-11)
        got, (s, n, q, top) = run(p)
        print(c, "worst", round(float(np.abs(got - goal).max()), 3), "photons/µm² at 1.0:", round(phi1, 1), flush=True)
        fit["layers"][c] = {"log_sigma": [float(f"{v:.4g}") for v in s], "per_um2": [float(f"{v:.4g}") for v in n],
                            "quantum_efficiency": [float(f"{v:.4g}") for v in q], "max_density": round(top, 3)}
    return fit


def colour_paper(name: str, data: dict, fit: dict) -> dict:
    pid, title = COLOUR[name]
    dyes, layers = paper_dyes(data), []
    names = {"R": ("Red-sensitive, forms cyan dye", "cyan"), "G": ("Green-sensitive, forms magenta dye", "magenta"),
             "B": ("Blue-sensitive, forms yellow dye", "yellow")}
    if name == "ilfochrome":
        names = {c: (v[0].replace("forms", "loses"), v[1]) for c, v in names.items()}
    for c in RGB:  # red on top, as in RA-4 papers
        f = fit["layers"][c]
        layers.append({
            "id": LAYERS[c], "role": "emulsion", "label": names[c][0], "thickness_um": 2.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": sampled(paper_sensitivity(data, c)[0])},
            "grain": {"shape": "cubic", "fog_probability": 0.0, "populations": [
                pop(i, d, s, n, q) for i, d, s, n, q in zip(("fast", "slow"), DIAMETERS[c], f["log_sigma"], f["per_um2"], f["quantum_efficiency"], strict=True)]},
            "response": {"mode": "emergent"},
            "dye": {"forms": names[c][1], "spectral_density": sampled(dyes[c]), "max_density": f["max_density"], "cloud_radius_um": 1.0,
                    "masking_coupler": None},
            "mtf": {"mode": "derived"}})
    return {
        "schema_version": 1, "type": "stock", "id": pid, "name": title,
        "inherits": None, "kind": "paper", "process_type": "colour_paper", "box_iso": 100, "base": base(paper_amounts(data)[2]) | ({"material": "polyester (ESTAR)", "thickness_um": 120} if name in CINEMA else {}),
        "layers": layers, "couplers": {"dir": []}, "optics": {"halation": False}}


def colour_errors(data: dict, st: dict) -> np.ndarray:
    """N×3: Status A error of the finished paper, each layer in its own light (as on the sheet, whose curves are balanced)."""
    positive = next((dev for name, dev in POSITIVE.items() if COLOUR[name][0] == st["id"]), None)
    fm = prepare(Stock.model_validate(st), development(positive or "ra4-standard"))
    x, want = rising(data)
    _, goal, _ = paper_amounts(data)
    amounts = []
    for i, c in enumerate(RGB):
        m = fm.layers[fm.index(LAYERS[c])]
        phi = paper_sensitivity(data, c)[1] * 10.0 ** (x - at_density(1.0, x, goal[:, i]))
        part = m.developed_fraction([phi] * len(m.pops))
        amounts.append(m.max_density * (1 - part if positive else part * np.exp(EXHAUSTION * (1 - part))))
    d = np.array(amounts).T @ np.array([paper_dyes(data)[c] for c in RGB]) + fm.fixed_density[0]
    return status_a(d) - want


# ---------------------------------------------------------------- variable contrast

FILTERS = ("00", "0", "1", "2", "3", "4", "5")
LAMP = "tungsten_3200K"
VC_N = 4  # Ilford has three emulsions; with four of the model's, the soft filters' curves come out even
VC_D = 0.42  # µm (assumed)
VC_TOP = 2.1
TOP = {"Ilford Multigrade RC Warmtone": 2.27, "Ilford Multigrade RC Cooltone": 2.13, "Fomatone MG Classic": 1.74}  # sheets whose highest density isn't near 2.1
VC_SELECT_AT = 0.6  # density above white that VC Select's sensitivity curve is taken to be for (assumed)
VC_HITS = 12  # so that three alike emulsions can be as steep as filter 5 (assumed)


def vc_curves(data: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ch = data["charts"]
    out = {}
    for f in FILTERS:
        if f not in ch["tone"]["curves"] and f not in ch.get("tone_hard", ch["tone"])["curves"]:
            continue
        x, d = curve((ch["tone"] if f in ch["tone"]["curves"] else ch["tone_hard"])["curves"][f])
        if "tone_hard" not in ch:  # VC Select's all start and end at the same densities, and what goes on beyond is flat
            d = np.minimum(d, d[-1])
        out[f] = (x, np.maximum(np.maximum.accumulate(d) - d[0], 0.0))
    return out


def vc_sensitivity(data: dict) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """(blue part, green part) per photon at a peak of 1, and the chart as log sensitivity per photon on the grid."""
    seen = {}
    for k, pts in data["charts"]["log_sensitivity"]["curves"].items():
        x, y = curve(pts)
        seen[VC_SELECT_AT if k == "unnamed" else float(k)] = np.where((x[0] <= GRID) & (x[-1] >= GRID), np.interp(GRID, x, y) - np.log10(GRID), np.nan)
    # below 455 nm only the crystals' own blue sensitivity counts, above 500 only the dye's
    b, g = (seen[1.5], seen[0.5]) if 1.5 in seen else (seen[VC_SELECT_AT],) * 2
    k = (GRID >= 440) & (GRID <= 455)
    slope = min(np.polyfit(GRID[k], b[k], 1)[0], -0.02)
    first = float(b[~np.isnan(b)][0])
    blue = np.where(GRID <= 455, np.where(np.isnan(b), first, b), b[GRID == 455][0] + slope * (GRID - 455.0))
    k = (GRID >= 500) & (GRID <= 545)
    last = float(g[~np.isnan(g)][-1])
    green = np.where(np.isnan(g) & (GRID > 500), last - 0.06 * (GRID - GRID[~np.isnan(g)][-1]), g)
    i = int(np.nanargmax(np.where(k, green, np.nan)))
    green = np.where(GRID < 500, green[GRID == 500][0] - 0.02 * (500.0 - GRID), green)
    out = [10.0 ** (v - m) for v, m in ((blue, blue.max()), (green, green[i]))]
    return *(np.where(v < 1e-4, 0.0, v) for v in out), seen


def fit_vc(data: dict, filters: dict | None = None) -> dict:
    """``filters``: the strengths of the yellow and magenta filters, if they are known already."""
    curves = vc_curves(data)
    blue, green, seen = vc_sensitivity(data)
    wl_ok = [(d, j) for d, s in seen.items() for j in range(0, len(GRID), 2) if not np.isnan(s[j]) and GRID[j] <= 540]
    light_on = colour.blackbody(printing.LAMPS[LAMP]) * GRID
    light_on = light_on / light_on.sum()
    top = TOP.get(data["film"], VC_TOP)
    log_phi = np.linspace(-2.5, 3.5, 121)

    SPLIT = np.cumsum([VC_N, VC_N - 1, VC_N - 1, VC_N, 1])

    def unpack(p):
        sigma, share, blues, greens, qe, strength = np.split(p, SPLIT)
        strength = np.minimum(np.exp(strength), 3.0) if filters is None else np.r_[filters["yellow"], filters["magenta"]]
        return {"log_sigma": np.clip(np.exp(sigma), 0.03, 0.7), "share": np.exp(np.r_[0.0, share]), "green": np.exp(greens), "qe": np.exp(qe[0]),
                "blue": np.exp(np.r_[0.0, blues]),
                "yellow": strength[:3], "magenta": strength[3:6]}

    def pieces(f):
        """Developed share of each emulsion against log photons."""
        out = []
        for j in range(VC_N):
            o = PopulationModel("", 1.0, VC_D, float(f["log_sigma"][j]), 1.0, VC_HITS, 0.0, np.zeros(3))
            out.append(o.moments(10.0**log_phi * f["qe"] * 100)[0] / o.mean_silver)
        return np.array(out) * (f["share"] / f["share"].sum())[:, None]

    def density(part, f, b, g, lh):
        """Density in light with these blue and green contents, per unit of exposure."""
        return top * sum(np.interp(lh + math.log10(b * f["blue"][j] + g * f["green"][j]), log_phi, part[j]) for j in range(VC_N))

    def light(f, name):
        k = FILTERS.index(name)
        cc = np.array([0, f["magenta"][k - 4] if k > 3 else 0, f["yellow"][2 - k] if k < 3 else 0]) * 100
        t = light_on * printing.filter_transmittance(cc)
        return float((t * blue).sum()), float((t * green).sum())

    grid = np.linspace(-1.5, 5.0, 261)

    def parts(p):
        f = unpack(p)
        part, res = pieces(f), {}
        for name, (x, want) in curves.items():
            b, g = light(f, name)
            d = density(part, f, b, g, grid)
            if d[-1] < 1.2:
                return f, None, None
            shift = float(np.interp(0.6, d, grid)) - float(np.interp(0.6, want, x))
            res[name] = np.interp(x + shift, grid, d) - want
        miss = []
        table = {}
        for d0, j in wl_ok:
            if j not in table:
                table[j] = density(part, f, blue[j], green[j], grid)
            miss.append(-float(np.interp(d0, table[j], grid)) - seen[d0][j])
        miss = np.array(miss)
        return f, res, miss - miss.mean()

    def loss(p):
        _, res, miss = parts(p)
        if res is None:
            return 10.0
        steps = np.mean([np.mean((np.diff(r) / 0.05) ** 2) for r in res.values()])  # an even slope matters as much as the density
        return float(np.mean([np.mean(r**2) for r in res.values()]) + 0.01 * steps + 0.01 * np.mean(miss**2) + (1e-4 * float((np.log(np.exp(p[-6:]) + 0.02) ** 2).mean()) if filters is None else 0.0) + 2e-3 * float((p[2 * VC_N - 1 : 3 * VC_N - 2] ** 2).sum()))

    p = np.log([0.15] * VC_N + [1.0] * (VC_N - 1) + [1.0] * (VC_N - 1) + [3.0, 1.0, 0.25, 0.04] + [0.2] + ([0.4, 0.6, 1.0, 0.4, 0.8, 2.5] if filters is None else []))
    for step in (0.4, 0.3, 0.2, 0.1):
        p = nelder_mead(loss, p, step=step, iters=1500, tol=1e-10)
        print("loss", round(loss(p), 6), flush=True)
    f, res, miss = parts(p)
    print({k: round(float(np.abs(r).max()), 3) for k, r in res.items()}, "sensitivity rms", round(float(np.sqrt(np.mean(miss**2))), 3))
    return {k: [float(f"{x:.4g}") for x in np.atleast_1d(v)] for k, v in f.items()}


def vc_paper(data: dict, fit: dict, name: str = "multigrade-iv-rc") -> dict:
    pid, title, base_um, material = VC[name]
    blue, green, _ = vc_sensitivity(data)
    total = 24.0  # grains/µm² (assumed)
    share = np.array(fit["share"]) / sum(fit["share"])
    qe = fit["qe"][0]
    pops = [pop(i, d, s, float(f"{total * a:.4g}"), qe, hits_to_develop=VC_HITS,
                sensitivity={"native_blue": 0.0, "sensitised": sampled(b * blue + g * green)})
            for i, d, s, a, b, g in zip(("green_1", "green_2", "green_3", "green_4"), [VC_D] * VC_N, fit["log_sigma"], share, fit["blue"], fit["green"], strict=True)]
    return {
        "schema_version": 1, "type": "stock", "id": pid, "name": title,
        "inherits": None, "kind": "paper", "process_type": "bw_paper", "box_iso": 50, "base": base(0.05, base_um) | {"material": material},
        "layers": [{
            "id": "emulsion", "role": "emulsion", "label": "Mixed emulsions in one layer", "thickness_um": 6.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": sampled(blue + green)},
            "grain": {"shape": "cubic", "fog_probability": 0.0, "populations": pops},
            "response": {"mode": "emergent"},
            "dye": {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0}, "max_density": TOP.get(data["film"], VC_TOP), "cloud_radius_um": 0.0, "masking_coupler": None},
            "mtf": {"mode": "derived"}}],
        "couplers": {"dir": []}, "optics": {"halation": False}}


def graded_curve(name: str, data: dict) -> tuple[np.ndarray, np.ndarray]:
    """(log H, density that the developed grains make); in direct positive paper that is what the exposure takes away."""
    x, d = curve(data["charts"]["tone"]["curves"][GRADED[name][1]])
    if d[0] > d[-1]:
        d = -d
    return x, np.maximum.accumulate(d) - d[0]


def graded_paper(name: str, data: dict, fit: dict) -> dict:
    """A paper of one fixed grade: grains of two sizes' spread, all with the sheet's sensitivity."""
    _, _, pid, title, base_um, material = GRADED[name]
    nm, log_s = curve(data["charts"]["log_sensitivity"]["curves"]["unnamed"])
    seen = np.where((nm[0] <= GRID) & (nm[-1] >= GRID), 10.0 ** np.interp(GRID, nm, log_s) / GRID, 0.0)
    share = np.array(fit["share"]) / sum(fit["share"])
    pops = [pop(f"grains_{i}", VC_D, s, float(f"{24.0 * a:.4g}"), q, hits_to_develop=VC_HITS)
            for i, (s, a, q) in enumerate(zip(fit["log_sigma"], share, fit["qe"], strict=True), 1)]
    return {
        "schema_version": 1, "type": "stock", "id": pid, "name": title,
        "inherits": None, "kind": "paper", "process_type": "bw_paper", "box_iso": 50, "base": base(0.05, base_um) | {"material": material},
        "layers": [{
            "id": "emulsion", "role": "emulsion", "label": "Emulsion", "thickness_um": 6.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": sampled(seen / seen.max())},
            "grain": {"shape": "cubic", "fog_probability": 0.0, "populations": pops},
            "response": {"mode": "emergent"},
            "dye": {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0}, "max_density": round(float(graded_curve(name, data)[1][-1]), 3), "cloud_radius_um": 0.0, "masking_coupler": None},
            "mtf": {"mode": "derived"}}],
        "couplers": {"dir": []}, "optics": {"halation": False}}


DIRECT_POSITIVE = {"name": "harman-direct-positive", "iso": 2.0, "mid": 0.75}  # the sheet says ISO 1 to 3; density of a metered mid-grey as for instant prints (assumed)


def direct_positive(st: dict) -> dict:
    """The graded paper as a film for the camera that gives a positive, with grains for its exposure index."""
    st = st | {"kind": "film", "process_type": "bw_reversal", "box_iso": DIRECT_POSITIVE["iso"]}
    x = np.linspace(-6, 6, 961)
    d = mean_density(prepare(Stock.model_validate(st), development("bw-reversal")), x)[0]
    faster = 10.0 ** (float(np.interp(-DIRECT_POSITIVE["mid"], d[-1] - d, x)) - math.log10(8.0 / DIRECT_POSITIVE["iso"]))
    for p in st["layers"][0]["grain"]["populations"]:
        p["quantum_efficiency"] = float(f"{p['quantum_efficiency'] * faster:.4g}")
    return st


def graded_errors(name: str, data: dict, st: dict) -> np.ndarray:
    """Density error of the finished paper, lined up at 0.6 above white (the exposure is free)."""
    x, want = graded_curve(name, data)
    lh = np.linspace(-6, 6, 961)
    d = mean_density(prepare(Stock.model_validate(st), development("bw-paper-standard" if st["kind"] == "paper" else "bw-reversal")), lh)[0]
    d = np.abs(d - d[0])
    return np.interp(x + np.interp(0.6, d, lh) - np.interp(0.6, want, x), lh, d) - want


def fit_graded(name: str, data: dict) -> dict:
    x, want = graded_curve(name, data)
    lh, top = np.linspace(-4, 4, 321), float(want[-1])

    def unpack(p):
        return {"log_sigma": np.clip(np.exp(p[:3]), 0.03, 0.7), "share": np.exp(np.r_[0.0, p[3:5]]), "qe": 0.05 * np.exp(np.r_[0.0, p[5:7]])}

    def miss(p):
        f, d = unpack(p), 0.0
        for s, a, q in zip(f["log_sigma"], f["share"] / f["share"].sum(), f["qe"], strict=True):
            o = PopulationModel("", 1.0, VC_D, float(s), 1.0, VC_HITS, 0.0, np.zeros(3))
            d = d + top * a * o.moments(10.0**lh * q * 1000)[0] / o.mean_silver
        return np.interp(x + np.interp(0.6, d, lh) - np.interp(0.6, want, x), lh, d) - want

    def loss(p):
        r = miss(p)
        return float(np.mean(r**2) + 0.01 * np.mean((np.diff(r) / 0.05) ** 2) + 1e-5 * (p**2).sum())

    p = np.log([0.2, 0.2, 0.2, 1.0, 1.0, 0.5, 0.25])
    for step in (0.4, 0.3, 0.2, 0.1):
        p = nelder_mead(loss, p, step=step, iters=1500, tol=1e-10)
    print(name, "worst error while fitting", round(float(np.abs(miss(p)).max()), 3), flush=True)
    return {k: [float(f"{v:.4g}") for v in a] for k, a in unpack(p).items()}


PAPER_NEGATIVE_ISO = 6.0  # the usual exposure index for paper negatives, not a measurement
PAPER_NEGATIVE_MID = 0.7  # density above white of a metered mid-grey (assumed)


def paper_negative(vc: dict) -> dict:
    """The variable-contrast paper as a film for the camera, with grains slow enough for its usual exposure index."""
    st = json.loads(json.dumps(vc)) | {
        "id": "paper-negative-multigrade", "name": "Paper negative (Multigrade IV RC style)", "kind": "film", "process_type": "bw_negative",
        "box_iso": PAPER_NEGATIVE_ISO}
    fm = prepare(Stock.model_validate(st), development("bw-paper-standard"))
    x = np.linspace(-6, 3, 901)
    d = mean_density(fm, x)[0]
    faster = 10.0 ** (float(np.interp(d[0] + PAPER_NEGATIVE_MID, d, x)) - math.log10(8.0 / PAPER_NEGATIVE_ISO))
    for p in st["layers"][0]["grain"]["populations"]:
        p["quantum_efficiency"] = float(f"{p['quantum_efficiency'] * faster:.4g}")
    return st


def vc_errors(data: dict, st: dict) -> dict[str, np.ndarray]:
    """Per filter: density error of the finished paper, lined up at 0.6 above white (the exposure is free)."""
    fm = prepare(Stock.model_validate(st), development("bw-paper-standard"))
    m, out = fm.layers[0], {}
    lh = np.linspace(-6, 6, 961)
    for name, (x, want) in vc_curves(data).items():
        mg, y = printing.CONTRAST_FILTERS[name]
        t = printing.lamp_photons(LAMP) * printing.filter_transmittance(np.array([0, mg, y]) * 100)
        lam = m.coverage([10.0**lh * float((t * p.sens).sum()) for p in m.pops], m.covering)[0]
        d = m.lam_eff(lam) / LN10
        out[name] = np.interp(x + np.interp(0.6, d, lh) - np.interp(0.6, want, x), lh, d) - want
    return out


def main() -> None:
    refit = sys.argv[2:] or list(NAMES) if "--fit" in sys.argv else []
    for name, pid in NAMES.items():
        if refit and name not in refit:
            continue
        data, path = load(name), DATA / f"{name}.fit.json"
        if name in refit:
            if name in COLOUR:
                made = fit_colour(data)
            elif name in GRADED:
                made = fit_graded(name, data)
            elif name == "multigrade-iv-rc":
                made = fit_vc(data)
            else:  # the filters are Multigrade IV's; the fit leaves the speed open, and the exposure is always set for the negative: as Multigrade's, by the unfiltered ISO P
                known = json.loads((DATA / "multigrade-iv-rc.fit.json").read_text(encoding="utf-8"))
                made = fit_vc(data, filters=known)
                made["qe"] = [round(known["qe"][0] * data.get("iso_speed", {}).get("none", 500) / 500, 4)]
            path.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8", newline="\n")
        fit = json.loads(path.read_text(encoding="utf-8"))
        st = colour_paper(name, data, fit) if name in COLOUR else graded_paper(name, data, fit) if name in GRADED else vc_paper(data, fit, name)
        if name == DIRECT_POSITIVE["name"]:
            st = direct_positive(st)
        write_atomic(ROOT / "presets/stocks" / f"{pid}.json", format_preset(st))
        if name in COLOUR:
            print(name, "worst error", np.abs(colour_errors(data, st)).max(axis=0).round(3))
            continue
        if name in GRADED:
            print(name, "worst error", round(float(np.abs(graded_errors(name, data, st)).max()), 3))
            continue
        if name == "multigrade-iv-rc":
            negative = paper_negative(st)
            write_atomic(ROOT / "presets/stocks" / f"{negative['id']}.json", format_preset(negative))
            made = {f: (0.0, round(v, 3)) for f, v in zip(("1", "0", "00"), fit["yellow"], strict=True)} | {"2": (0.0, 0.0)} \
                | {f: (round(v, 3), 0.0) for f, v in zip(("3", "4", "5"), fit["magenta"], strict=True)}
            if any(printing.CONTRAST_FILTERS[f] != v for f, v in made.items()):
                print("put into printing.CONTRAST_FILTERS:", dict(sorted(made.items())))
        print(name, "worst error", {k: round(float(np.abs(v).max()), 3) for k, v in vc_errors(data, st).items()})


if __name__ == "__main__":
    main()
