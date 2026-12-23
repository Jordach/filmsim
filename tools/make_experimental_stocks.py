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
from filmsim.sim.pipeline import clear_cache, mean_density, prepare

ROOT = Path(__file__).resolve().parents[1]
PURPLE_BLUE = {"green": 2.0, "red": 3.0}  # LomoChrome Purple: added blue sensitivity, relative to the layer's own peak; chosen by eye for a grey sky
WHAT = "An experiment, not a film that exists. "


def load(kind: str, pid: str) -> dict:
    return json.loads((ROOT / f"presets/{kind}/{pid}.json").read_text(encoding="utf-8"))


def emulsions(stock: dict) -> dict[str, dict]:
    return {lay["id"]: lay for lay in stock["layers"] if lay["role"] == "emulsion"}


def grey_amounts(stock: dict) -> np.ndarray:
    """Dye of each layer in a metered mid-grey."""
    clear_cache()
    fm = prepare(Stock.model_validate(stock), Development.model_validate(load("development", "c41-standard")))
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
    return s | {"id": "experimental-tri-x-colour", "name": "Tri-X grain in colour (experiment)", "notes": WHAT +
                "portra-400-style with the grains of tri-x-400-style in every layer, clumps and all; each layer keeps its speed at mid-grey. Layer order, "
                "sensitivities, dyes and couplers are Portra's, the grain and the shape of the tone curve are Tri-X's. Develop with c41-standard."}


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
    return s | {"id": "experimental-swapped-dyes", "name": "Swapped dyes (experiment)", "notes": WHAT +
                "portra-400-style, but each layer forms the dye of the next one, as in false-colour infrared film (without the infrared). Greys stay grey; colours change "
                "places. Each dye keeps its masking coupler. Develop with c41-standard."}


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
    return s | {"id": "experimental-ortho-colour", "name": "Orthochromatic colour (experiment)", "notes": WHAT +
                "portra-400-style without any sensitivity to red: the layer that forms cyan dye records green light too, at a speed that keeps greys grey. "
                "Reds go dark, and what is left is a picture between yellow and blue, like two-colour film. Develop with c41-standard."}


def lomochrome_purple() -> dict:
    """Superia with the dyes of its blue- and green-sensitive layers exchanged, every layer sensitive to blue, and no orange mask."""
    s = load("stocks", "superia-xtra-400-style")
    e = emulsions(s)
    want = grey_amounts(s)
    # Blue light reaches all layers, so that a blue sky comes out grey: no yellow filter, and blue sensitivity in the other two as well.
    s["layers"] = [lay for lay in s["layers"] if lay["id"] != "yellow_filter"]
    blue = np.array(e["blue"]["sensitivity"]["sensitised"]["values"])
    for lay, k in PURPLE_BLUE.items():
        c = e[lay]["sensitivity"]["sensitised"]
        v = np.array(c["values"])
        c["values"] = [float(f"{x:.4g}") for x in v + k * v.max() * blue / blue.max()]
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
    return s | {"id": "lomochrome-purple-style", "name": "LomoChrome Purple style", "notes":
                "A reconstruction of LomoChrome Purple XR 100-400; not made or endorsed by Lomography, which publishes neither curves nor how the film works. "
                "It is superia-xtra-400-style with the dyes of the blue- and green-sensitive layers exchanged, without the yellow filter and the orange mask, and with all layers sensitive to blue. That is a guess, but it gives "
                "the colours people describe: foliage turns purple, blue sky nearly grey or white, yellow pink, while red and greys stay. Everything else is borrowed or assumed: tone "
                "curves, the other sensitivities, grain, sharpness and couplers are Superia's, and the base's tint is only a description put into numbers. Tones and the exact hues are therefore not "
                "measured. People expose it at ISO 100 to 400 for paler or stronger colours. Develop with c41-standard."}


def presets() -> list[dict]:
    child = {"schema_version": 1, "type": "stock"}
    return [
        child | {"id": "experimental-redscale-gold", "name": "Redscale Gold 200 (experiment)", "notes":
                 "gold-200-style loaded back to front, as people really do: light comes through the base, and meets the red-sensitive layer first and the blue-sensitive one last, "
                 "behind the yellow filter and the masking couplers. Green light and blue light arrive weakened, so whites turn yellow and orange. How much "
                 "depends on the assumed filter and absorption: real redscale is often described as redder. More exposure gives a lighter yellow. The base's own colour and the back of the film are left out. Develop with c41-standard.",
                 "inherits": "gold-200-style", "optics": {"through_base": True}},
        child | {"id": "experimental-portra-no-antihalation", "name": "Portra 400 without antihalation (experiment)", "notes": WHAT +
                 "portra-400-style with nothing that stops light at the base: bright lights glow red, as in CineStill 800T, but on daylight film. Develop with c41-standard.",
                 "inherits": "portra-400-style", "base": {"antihalation": {"type": "none", "strength": 0.0}}, "optics": {"halation": True}},
        tri_x_colour(), swapped(), ortho(), lomochrome_purple(),
    ]


def main() -> None:
    for p in presets():
        write_atomic(ROOT / "presets/stocks" / f"{p['id']}.json", format_preset(p))


if __name__ == "__main__":
    main()
