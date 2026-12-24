"""Make the experiments: films that were never sold, built from the ones that were.  And LomoChrome Purple, which has no datasheet.

    python tools/make_experimental_stocks.py

They change one thing in a stock that follows a datasheet, and what comes out is
what the model makes of it.  Run this after the stock they are made from has changed.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from preset_groups import format_preset

from filmsim.presets.library import write_atomic
from filmsim.schema.models import Development, Stock
from filmsim.sim.pipeline import clear_cache, mean_density, prepare, scan_profile

ROOT = Path(__file__).resolve().parents[1]
# LomoChrome Purple: how much each layer sees of the others' colours, relative to its own peak, and its couplers against Superia's.
# First fitted to the 24 patches of a ColorChecker in Lomography's own picture on the film (film_data/lomochrome-purple-chart.json):
# green 1.28 and 0.03, red 0.54 and 0.56, blue 0.13 and 0.05, couplers 0.6.  Then moved towards a landscape scan, with
# pinker foliage and greens nearer turquoise, chosen by eye.
PURPLE_SEES = {"green": {"blue": 2.2, "red": 0.03}, "red": {"blue": 0.45, "green": 0.65}, "blue": {"green": 0.09, "red": 0.035}}
PURPLE_COUPLERS = 0.8
PURPLE_SATURATION = 1.5  # of the scan: how much further apart it puts the channels than they are on the film; greys don't change


def load(kind: str, pid: str) -> dict:
    return json.loads((ROOT / f"presets/{kind}/{pid}.json").read_text(encoding="utf-8"))


def emulsions(stock: dict) -> dict[str, dict]:
    return {lay["id"]: lay for lay in stock["layers"] if lay["role"] == "emulsion"}


def grey_amounts(stock: dict, process: str = "c41-standard") -> np.ndarray:
    """Dye of each layer in a metered mid-grey."""
    clear_cache()
    fm = prepare(Stock.model_validate(stock), Development.model_validate(load("development", process)))
    return np.array([d[0] for d in mean_density(fm, np.array([math.log10(8.0 / stock["box_iso"])]))[1]])


def tri_x_colour() -> dict:
    """Portra's layers with Tri-X's grains, each layer as fast as it was."""
    s, grain = load("stocks", "portra-400-style"), emulsions(load("stocks", "tri-x-400-style"))["emulsion"]["grain"]
    want = grey_amounts(s)
    layers = list(emulsions(s).values())
    for lay in layers:
        lay["grain"] = copy.deepcopy(grain)
    speed = np.ones(len(layers))
    for _ in range(25):
        for lay, k in zip(layers, speed, strict=True):
            for p, q in zip(lay["grain"]["populations"], grain["populations"], strict=True):
                p["quantum_efficiency"] = float(f"{min(q['quantum_efficiency'] * k, 1.0):.4g}")
        speed *= (want / grey_amounts(s)) ** 1.2
    s["layers"] = [lay for lay in s["layers"]]
    return s | {"id": "experimental-tri-x-colour", "name": "Tri-X grain in colour (experiment)"}


def swapped() -> dict:
    s = load("stocks", "portra-400-style")
    e = emulsions(s)
    ids = list(e)
    dyes = [copy.deepcopy(e[i]["dye"]) for i in ids]
    names = {"yellow": "yellow", "magenta": "magenta", "cyan": "cyan"}
    for i, lay in enumerate(ids):
        d = dyes[(i + 1) % len(ids)]
        e[lay]["dye"] = d
        e[lay]["label"] = e[lay]["label"].split(",")[0] + f", forms {names[d['forms']]} dye"
    return s | {"id": "experimental-swapped-dyes", "name": "Swapped dyes (experiment)"}


def ortho() -> dict:
    s = load("stocks", "portra-400-style")
    red, green = (next(lay for lay in s["layers"] if lay["role"] == "emulsion" and lay["dye"]["forms"] == f) for f in ("cyan", "magenta"))
    want = grey_amounts(s)
    red["sensitivity"] = copy.deepcopy(green["sensitivity"])
    red["label"] = "Green-sensitive too, forms cyan dye"
    i = list(emulsions(s)).index(red["id"])
    base = [p["quantum_efficiency"] for p in red["grain"]["populations"]]
    k = 1.0
    for _ in range(25):
        for p, q in zip(red["grain"]["populations"], base, strict=True):
            p["quantum_efficiency"] = float(f"{min(q * k, 1.0):.4g}")
        k *= float(want[i] / grey_amounts(s)[i]) ** 1.2
    return s | {"id": "experimental-ortho-colour", "name": "Orthochromatic colour (experiment)"}


def lomochrome_purple() -> dict:
    """Superia with the dyes of its blue- and green-sensitive layers exchanged, layers that see more than one colour, and no orange mask."""
    s = load("stocks", "superia-xtra-400-style")
    e = emulsions(s)
    want = grey_amounts(s)
    # No yellow filter: with one the fit is as good, only with more blue sensitivity behind it.
    s["layers"] = [lay for lay in s["layers"] if lay["id"] != "yellow_filter"]
    own = {i: np.array(lay["sensitivity"]["sensitised"]["values"]) for i, lay in e.items()}
    for i, others in PURPLE_SEES.items():
        v = own[i] / own[i].max() + sum(k * own[j] / own[j].max() for j, k in others.items())
        e[i]["sensitivity"]["sensitised"]["values"] = [float(f"{x:.4g}") for x in v * own[i].max()]
    for c in s["couplers"]["dir"]:
        c["strength"] = round(c["strength"] * PURPLE_COUPLERS, 4)
    # ... and each layer as fast in grey light as it was
    base = {i: [p["quantum_efficiency"] for p in lay["grain"]["populations"]] for i, lay in e.items()}
    speed = np.ones(len(e))
    for _ in range(25):
        for k, (i, lay) in zip(speed, e.items(), strict=True):
            for p, q in zip(lay["grain"]["populations"], base[i], strict=True):
                p["quantum_efficiency"] = float(f"{min(q * k, 1.0):.4g}")
        speed *= (want / grey_amounts(s)) ** 1.2
    e["blue"]["dye"], e["green"]["dye"] = e["green"]["dye"], e["blue"]["dye"]
    for lay in e.values():
        lay["dye"]["masking_coupler"] = None
        lay["label"] = lay["label"].split(",")[0] + f", forms {lay['dye']['forms']} dye"
    # The base is described as clear and greenish.  Below the emulsions, so it takes no light from them.
    s["layers"].append({"id": "base_tint", "role": "filter", "label": "Greenish base (assumed)", "thickness_um": 1.0, "removed_in_processing": False,
                        "transmittance": {"model": "bands", "bands": [{"peak_nm": 530.0, "fwhm_nm": 220.0, "gain": 0.9}]}})
    dyes = scan_profile(prepare(Stock.model_validate(s), Development.model_validate(load("development", "c41-standard"))))[0]
    m = (PURPLE_SATURATION * np.eye(3) + (1 - PURPLE_SATURATION) / 3) @ dyes
    s["scan_profile"] = {"mode": "matrix"} | {c: [round(float(v), 4) for v in row] for c, row in zip("rgb", m, strict=True)}
    return s | {"id": "lomochrome-purple-style", "name": "LomoChrome Purple style"}


def masked_kodachrome() -> dict:
    """Kodachrome 64 with what only colour negative film has: coloured masking couplers and DIR couplers.

    The masks cancel all of the unwanted absorption of the film's own magenta dye (blue light) and cyan dye (green
    light), as Portra's do.  The DIR couplers are Portra 400's, on top of the film's own inhibition.
    """
    s, portra = load("stocks", "kodachrome-64-style"), load("stocks", "portra-400-style")
    e = emulsions(s)
    want = grey_amounts(s, "k14-standard")
    wl = np.arange(380, 781, 5)

    def below(nm: float) -> np.ndarray:
        return 1.0 / (1.0 + np.exp((wl - nm) / 6.0))

    for lid, where in (("green", below(500)), ("red", (1.0 - below(500)) * below(590))):
        dye = e[lid]["dye"]
        unwanted = np.array(dye["spectral_density"]["values"]) * where
        dye["masking_coupler"] = {
            "spectral_density": {"model": "sampled", "start_nm": 380, "step_nm": 5,
                                 "values": [float(f"{v:.4g}") if v > 1e-5 else 0.0 for v in unwanted / unwanted.max()]},
            "density": round(float(unwanted.max()) * dye["max_density"], 4)}
    add = {(d["from"], d["to"]): d["strength"] for d in portra["couplers"]["dir"]}
    for d in s["couplers"]["dir"]:
        d["strength"] = round(d["strength"] + add[d["from"], d["to"]], 4)
    base = {i: [p["quantum_efficiency"] for p in lay["grain"]["populations"]] for i, lay in e.items()}
    speed = np.ones(len(e))
    for _ in range(40):  # less of a positive's dye is more speed
        for k, (i, lay) in zip(speed, e.items(), strict=True):
            for p, q in zip(lay["grain"]["populations"], base[i], strict=True):
                p["quantum_efficiency"] = float(f"{min(q * k, 1.0):.4g}")
        speed *= (grey_amounts(s, "k14-standard") / want) ** 0.5
    print("masked Kodachrome: grey", grey_amounts(s, "k14-standard").round(3), "wanted", want.round(3), "speed", speed.round(3))
    return s | {"id": "experimental-masked-kodachrome", "name": "Kodachrome with an orange mask (experiment)"}


def presets() -> list[dict]:
    child = {"schema_version": 1, "type": "stock"}
    return [
        child | {"id": "experimental-redscale-gold", "name": "Redscale Gold 200 (experiment)", "inherits": "gold-200-style", "optics": {"through_base": True}},
        child | {"id": "experimental-portra-no-antihalation", "name": "Portra 400 without antihalation (experiment)", "inherits": "portra-400-style", "base": {"antihalation": {"type": "none", "strength": 0.0}}, "optics": {"halation": True}},
        tri_x_colour(), swapped(), ortho(), masked_kodachrome(), lomochrome_purple(),
    ]


def main() -> None:
    for p in presets():
        write_atomic(ROOT / "presets/stocks" / f"{p['id']}.json", format_preset(p))


if __name__ == "__main__":
    main()
