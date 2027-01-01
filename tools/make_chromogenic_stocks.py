"""B&W films whose image is dye (C-41), from traced datasheets: ``presets/stocks/``.

    python tools/trace_datasheet.py t400cn ".../f2350-T400CN.pdf"      # once, needs the PDF
    python tools/make_chromogenic_stocks.py --fit t400cn                # a few minutes, writes film_data/t400cn.fit.json
    python tools/make_chromogenic_stocks.py                             # fit → preset

Every layer of these films forms the same mixture of dyes, so one emulsion layer with that mixture
stands for all of them.  Its spectrum is the sheet's mid-scale without D-min; D-min is a fixed tint
below the emulsion.  The scan is set to the film's brightness alone, as a lab scans B&W film; on
colour paper the dyes' own colours show.

Fitted: the grains (by the tone curves and the granularity).  Not on the sheets: the size of the dye
clouds, which is Portra 400's.  The sheets show no edge effects, so there are no couplers that make them.
"""

from __future__ import annotations

import json
import math
import sys

import make_colour_stocks as cs
import make_film_stocks as fs
import numpy as np

from filmsim.presets.jsonio import format_preset
from filmsim.presets.library import write_atomic
from filmsim.schema.models import Stock
from filmsim.sim import colour, pipeline
from filmsim.sim.fit import nelder_mead
from filmsim.sim.pipeline import mean_density, prepare

ROOT, DATA, GRID = cs.ROOT, cs.DATA, cs.GRID
# id, name, box speed, σ_D × 1000 at 1.0 above D-min, and the film whose dyes stand in
FILMS = {
    "t400cn": ("t400cn-style", "T400 CN style", 400, 9.0, None),
    "bw400cn": ("bw400cn-style", "BW400CN style", 400, 9.0, None),  # its sheet has a print grain index, the same as Portra 400BW's, whose sheet also gives 9
    "xp2-super": ("xp2-super-style", "XP2 Super style", 400, 9.0, "t400cn"),  # granularity and dyes: assumed to be T400 CN's
}
GEOMETRY = ((1.2, 10.0), (0.6, 4.0), (0.35, 1.5))  # diameter (µm) and diameter ÷ thickness, as in Portra 400
CLOUD_UM = 1.6
START = {"log_sigma": [0.6, 0.6, 0.5], "per_um2": [3.0, 20.0, 40.0], "quantum_efficiency": [0.04, 0.008, 0.0015], "dye_limit": [1.8, 1.5, 0.6], "max_density": 2.3}
SCATTER_UM = 14  # where there is no MTF chart: as in the B&W films of this speed
SPEED_D = 0.1  # above D-min


def speed_point(x: np.ndarray, d: np.ndarray) -> float:
    return float(np.interp(d[0] + SPEED_D, d, x))


def as_measured(tint: np.ndarray, dye: np.ndarray, want: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two spectra, changed a little so that they give the D-min and the contrasts of the tone chart, which is the one measured in Status M."""
    def over(v):  # from values for R, G, B to the spectrum
        return np.interp(GRID, [450, 545, 650], v[::-1])

    top = want[-1] - want[0]
    for _ in range(20):
        tint = np.maximum(tint + over(want[0] - cs.status_m(tint)), 0.02)
        got = cs.status_m(tint + 1.2 * dye) - cs.status_m(tint)
        dye = dye * over(top / got / (top / got)[1])
    return tint, dye


def load(name: str) -> dict:
    """The sheet's tone curves as (log H in lux·s, N×K), how their densities are measured, and the spectra."""
    data = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    ch, like = data["charts"], FILMS[name][4]
    dyes = (json.loads((DATA / f"{like}.json").read_text(encoding="utf-8"))["charts"] if like else ch)["dyes"]["curves"]
    d_min, mid = (cs.on_grid(dyes[k]) for k in ("d_min", "midscale"))
    tint = np.minimum(d_min, d_min[GRID >= 410].max())  # the steep rise at 400 nm is the base's edge, beyond what a scan or a paper sees
    dye = np.maximum(mid - d_min, 0.0)
    dye[GRID < 410] = dye[GRID == 410]
    shown = (json.loads((DATA / f"{like}.json").read_text(encoding="utf-8"))["charts"] if like else ch)["tone"]
    tint, dye = as_measured(tint, dye, cs.tone({"charts": {"tone": shown}})[1])
    out = {"base": float(tint.min()), "stain": tint - tint.min(), "dye": dye / dye[(GRID >= 500) & (GRID <= 600)].mean(), "sens": ch["log_sensitivity"]["curves"]["film"]}
    if "film" in ch["tone"]["curves"]:  # one curve, in relative exposures
        x, d = (np.array(v) for v in zip(*ch["tone"]["curves"]["film"], strict=True))
        d = np.maximum.accumulate(d)
        ref = load(like)
        x = x + speed_point(ref["x"], ref["want"][:, 1]) - speed_point(x, d)
        dark = x[0] - np.arange(1.5, 0.0, -0.3)
        out |= {"x": np.r_[dark, x], "want": np.r_[np.zeros(len(dark)), d - d[0]][:, None], "visual": True}
        out["sens"] = fs.unlit({"curves": {"film": out["sens"]}}, 2856)["curves"]["0.3 above fog"]
    else:
        x, d = cs.tone({"charts": ch})
        out |= {"x": x, "want": d, "visual": False}
    if "mtf" in ch:
        out["mtf"] = ch["mtf"]["curves"]["G"]
    return out


def densities(fm, x: np.ndarray, visual: bool) -> np.ndarray:
    """N×3 Status M, or N×1 visual above D-min."""
    if not visual:
        return cs.film_status_m(fm, x)
    g = cs.spectral_grid()
    eye = colour.cmf(g)[1] * colour.illuminant_photons(g) / g.wavelengths
    d = -np.log10(10.0 ** -cs.film_spectrum(fm, mean_density(fm, x)[1]) @ (eye / eye.sum()))
    return (d - d[0])[:, None]


def stock(name: str, data: dict, fit: dict) -> dict:
    pid, title, iso, _, _ = FILMS[name]
    mtf = {"mode": "derived", "scatter_um": SCATTER_UM}
    if "mtf" in data:
        f, y = (np.array(v) for v in zip(*data["mtf"], strict=True))
        mtf = {"mode": "sampled", "points": [[a, round(float(min(b, 1.0)), 3)] for a, b in zip(f.tolist(), y / 100 / cs.disc_mtf(CLOUD_UM, f), strict=True)]}
    luma = [0.2126, 0.7152, 0.0722]
    return {
        "schema_version": 1, "type": "stock", "id": pid, "name": title, "inherits": None, "kind": "film", "process_type": "bw_negative", "box_iso": iso,
        "base": {"material": "triacetate", "thickness_um": 125, "base_density": round(data["base"], 3), "antihalation": {"type": "dyed_base", "strength": 0.9},
                 "halation": {"mode": "derived", "back_reflectance": 0.04}},
        "layers": [
            {"id": "emulsion", "role": "emulsion", "label": "Panchromatic emulsion, forms black dye", "thickness_um": 14.0,
             "sensitivity": {"native_blue": 0.0, "sensitised": {"model": "sampled", "start_nm": 380, "step_nm": 5, "values": fs.photon_sensitivity(data["sens"])}},
             "grain": {"shape": "tabular", "fog_probability": 0.0, "populations": [
                 {"id": i, "mean_diameter_um": d, "log_sigma": s, "per_um2": n, "quantum_efficiency": q, "hits_to_develop": 4, "aspect_ratio": a, "dye_limit": k}
                 for i, (d, a), s, n, q, k in zip(("fast", "medium", "slow"), GEOMETRY, fit["log_sigma"], fit["per_um2"], fit["quantum_efficiency"], fit["dye_limit"], strict=True)]},
             "response": {"mode": "emergent"},
             "dye": {"forms": "custom", "spectral_density": cs.sampled(data["dye"]), "max_density": fit["max_density"], "cloud_radius_um": CLOUD_UM, "masking_coupler": None},
             "mtf": mtf},
            {"id": "base_tint", "role": "filter", "label": "Tint of the developed film", "thickness_um": 1.0,
             "transmittance": cs.sampled(10.0 ** -data["stain"]), "removed_in_processing": False},
        ],
        "couplers": {"dir": []},
        "optics": {"halation": True, "mtf": True, "light_path": True},
        "scan_profile": {"mode": "matrix", "r": luma, "g": luma, "b": luma},
    }


def fit_film(name: str, data: dict) -> dict:
    dev, rms, x, want = cs.development(), FILMS[name][3] / 1000, data["x"], data["want"]
    keys = ("log_sigma", "per_um2", "quantum_efficiency", "dye_limit")

    def unpack(p) -> dict:
        v = np.exp(p)
        return {"log_sigma": np.clip(v[:3], 0.15, 0.75).tolist(), "per_um2": np.clip(v[3:6], 0.05, 500).tolist(),
                "quantum_efficiency": np.clip(v[6:9], 1e-7, 0.15).tolist(), "dye_limit": np.clip(v[9:12], 0.02, 20).tolist(), "max_density": float(np.clip(v[12], 1.0, 6.0))}

    start = np.log([*(a for k in keys for a in START[k]), START["max_density"]])

    def loss(p) -> float:
        fm = prepare(Stock.model_validate(stock(name, data, unpack(p))), dev)
        pipeline.clear_cache()
        d = densities(fm, x, data["visual"])
        return float(np.mean((d - want) ** 2) + (0.03 * math.log(cs.visual_rms(fm) / rms)) ** 2 + 1e-5 * np.sum((p - start) ** 2))

    p = start
    for step in (0.4, 0.2, 0.1, 0.05):
        p = nelder_mead(loss, p, step=step, iters=700, tol=1e-9)
        fm = prepare(Stock.model_validate(stock(name, data, unpack(p))), dev)
        e = densities(fm, x, data["visual"]) - want
        print(name, f"error {np.sqrt(np.mean(e**2, axis=0)).round(3)} most {np.abs(e).max():.3f} RMS {1000 * cs.visual_rms(fm):.2f}", flush=True)
    return {k: [float(f"{a:.4g}") for a in v] if isinstance(v, list) else float(f"{v:.4g}") for k, v in unpack(p).items()}


def main() -> None:
    refit = sys.argv[2:] or list(FILMS) if "--fit" in sys.argv else []
    for name in refit or FILMS:
        data, path = load(name), DATA / f"{name}.fit.json"
        if refit:
            path.write_text(json.dumps(fit_film(name, data), indent=1) + "\n", encoding="utf-8", newline="\n")
        write_atomic(ROOT / "presets/stocks" / f"{FILMS[name][0]}.json", format_preset(stock(name, data, json.loads(path.read_text(encoding="utf-8")))))


if __name__ == "__main__":
    main()
