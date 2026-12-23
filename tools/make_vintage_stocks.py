"""Make the 19th century processes: plates that are the picture themselves, and hand-coated papers.

    python tools/make_vintage_stocks.py

None of these follows a datasheet: there are none.  What is known (sources in
``docs/decisions.md``): wet collodion is rated at about ISO 0.5 to 1 and sees only blue and violet
(to about 530 nm); a daguerreotype plate has an exposure index near 0.05;
a good cyanotype reaches a density of about 1.5, and Prussian blue is what colours it.
The rest is chosen to be plausible, and each preset's notes say so.

The model fits them well all the same.  A plate's silver covers part of a dark
surface (``sim/positive.py``).  The papers are many tiny "grains"; how many hits each needs sets
the scale of the tone curve, about 1.1 log H for the classic cyanotype and longer for the salt print.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from preset_groups import format_preset

from filmsim.presets.library import write_atomic
from filmsim.schema.models import Development, Stock
from filmsim.sim.pipeline import clear_cache, mean_density, prepare
from filmsim.sim.positive import LUMA, plate

ROOT = Path(__file__).resolve().parents[1]
GREY = 0.18  # how light a metered mid-grey looks on a plate, against white
CAVEAT = "An illustration of the process, not a measured plate or paper: there is no datasheet. "
UV = ("The process is mostly sensitive to ultraviolet, which a camera doesn't record and the simulation leaves out below 380 nm, "
      "so its sensitivity here is only the violet and blue end. ")


def bands(*b) -> dict:
    return {"model": "bands", "bands": [{"peak_nm": p, "fwhm_nm": w, "gain": g} for p, w, g in b]}


def material(pid: str, name: str, notes: str, iso: float, sens: dict, grain: dict, dye: dict, *, paper: bool, **more) -> dict:
    return {
        "schema_version": 1, "type": "stock", "id": pid, "name": name, "notes": notes, "inherits": None,
        "kind": "paper" if paper else "film", "process_type": "bw_paper" if paper else "bw_negative", "box_iso": iso,
        "base": {"material": "paper" if paper else "metal plate", "thickness_um": 200, "base_density": 0.0,
                 "antihalation": {"type": "none", "strength": 0.0}, "halation": {"mode": "derived", "back_reflectance": 0.0}},
        "layers": [{
            "id": "emulsion", "role": "emulsion", "label": "Light-sensitive layer", "thickness_um": 1.0,
            "sensitivity": {"native_blue": 0.0, "sensitised": sens},
            "grain": {"shape": "cubic", "fog_probability": grain["fog"], "populations": [
                {"id": "grains", "mean_diameter_um": grain["um"], "log_sigma": grain["sigma"], "per_um2": grain["per_um2"],
                 "quantum_efficiency": grain["qe"], "hits_to_develop": grain["hits"]}]},
            "response": {"mode": "emergent"}, "dye": dye, "mtf": {"mode": "derived"}}],
        "couplers": {"dir": []}, **more,
    }


def silver(max_density: float) -> dict:
    return {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0}, "max_density": max_density,
            "cloud_radius_um": 0.0, "masking_coupler": None}


def pigment(spectrum: dict, max_density: float) -> dict:
    return silver(max_density) | {"forms": "custom", "spectral_density": spectrum}


def development(pid: str, name: str, process: str, notes: str) -> dict:
    d = json.loads((ROOT / "presets/development/bw-paper-standard.json").read_text(encoding="utf-8"))
    return d | {"id": pid, "name": name, "process": process, "notes": notes,
                "developer": {"name": process, "exhaustion": 0.0, "exhaustion_spread_um": 60, "solvent_action": 0.0}}


def output(pid: str, name: str, notes: str, paper: str, dev: str) -> dict:
    o = json.loads((ROOT / "presets/output/print-bw-multigrade.json").read_text(encoding="utf-8"))
    o |= {"id": pid, "name": name, "notes": notes}
    o["print"] |= {"paper_stock": paper, "paper_development": dev}
    o["print"]["enlarger"] |= {"illuminant": "D65", "balance": "manual", "contrast_filter": "none", "diffusion": 1.0}
    return o


def grey_look(stock: dict, dev: dict, stops=(0.0,)) -> np.ndarray:
    """How light neutral patches look on a plate, ``stops`` from a metered mid-grey."""
    clear_cache()
    fm = prepare(Stock.model_validate(stock), Development.model_validate(dev))
    d = mean_density(fm, math.log10(8.0 / stock["box_iso"]) + np.array(stops) * math.log10(2.0))[0]
    clear = mean_density(fm, np.array([-6.0]))[0]
    return plate(fm, clear, clear, None)(np.repeat((d - clear)[:, None], 3, axis=1)) @ LUMA


def metered(stock: dict, dev: dict) -> dict:
    """The plate with the quantum efficiency at which its rated speed puts a mid-grey at ``GREY``."""
    pop = stock["layers"][0]["grain"]["populations"][0]
    lo, hi = 1e-9, 1.0
    for _ in range(40):
        pop["quantum_efficiency"] = math.sqrt(lo * hi)
        lo, hi = (lo, pop["quantum_efficiency"]) if grey_look(stock, dev)[0] > GREY else (pop["quantum_efficiency"], hi)
    pop["quantum_efficiency"] = float(f"{math.sqrt(lo * hi):.4g}")
    return stock


def presets() -> dict[str, dict]:
    out = {}
    mercury = development("daguerreotype-mercury", "Daguerreotype, mercury vapour", "Mercury vapour",
                          "Heated mercury settles on the exposed parts of the plate as a whitish amalgam. For daguerreotype-plate. No measured values.")
    iron = development("collodion-iron", "Wet collodion, iron developer", "Ferrous sulphate",
                       "Iron sulphate developer, poured on while the plate is still wet and stopped after some 15 seconds. For tintype-plate. No measured values.")
    blue = development("cyanotype-wash", "Cyanotype, water wash", "Water",
                       "Washing in water takes out what light hasn't changed, and the blue deepens as it dries. For cyanotype-paper.")
    fixed = development("salt-print-fix", "Salt print, fixed", "Printed out",
                        "The picture appears during the exposure itself; it is only fixed and washed. For salt-paper.")
    for d in (mercury, iron, blue, fixed):
        out[f"development/{d['id']}"] = d
    out["stocks/daguerreotype-plate"] = metered(material(
        "daguerreotype-plate", "Daguerreotype plate",
        "Developer: daguerreotype-mercury. Output: scan-neutral. " + CAVEAT + "A silvered copper plate made sensitive with iodine and bromine vapour (1840s). The picture is a "
        "positive straight from the camera: pale amalgam on a mirror that reflects something dark. The original is mirror-reversed; this is not. "
        "It sees only violet and blue: skies turn white, red and green go dark. The speed (ISO 0.05) is from the literature. Assumed: the contrast, "
        "the colours, the size of the particles and the exact sensitivity. The plate is so slow that a real one needs seconds to minutes in the sun; "
        "motion and the loss of speed in long exposures are not simulated.",
        0.05, bands((425, 90, 1.0)), {"um": 0.3, "sigma": 0.35, "per_um2": 25.0, "hits": 2, "fog": 0.002, "qe": 0.01}, silver(1.5),
        paper=False, scan_profile={"mode": "plate", "image": [0.95, 0.91, 0.84], "backing": [0.005, 0.005, 0.006]}), mercury)
    out["stocks/tintype-plate"] = metered(material(
        "tintype-plate", "Tintype, wet collodion",
        "Developer: collodion-iron. Output: scan-neutral. " + CAVEAT + "Iodised collodion on a black-lacquered iron plate (from the 1850s); on glass with a dark backing it is an ambrotype. "
        "The silver is a creamy grey and the lacquer is the black, so the picture is a positive with subdued whites. It sees only "
        "violet and blue, to about 530 nm: skies turn white, red and green go dark. The speed (ISO 1) is what the literature gives. Assumed: the "
        "contrast, the colours, the size of the grains. Pour marks and plate flaws are not simulated. With the scan's invert set to always it is "
        "the negative on glass, and can be printed, for example on salt-paper.",
        1.0, bands((425, 110, 1.0)), {"um": 0.4, "sigma": 0.4, "per_um2": 12.0, "hits": 3, "fog": 0.003, "qe": 0.01}, silver(1.3),
        paper=False, scan_profile={"mode": "plate", "image": [0.72, 0.66, 0.56], "backing": [0.009, 0.008, 0.007]}), iron)
    fine = {"um": 0.1, "per_um2": 100.0, "fog": 0.0, "qe": 0.1}
    out["stocks/cyanotype-paper"] = material(
        "cyanotype-paper", "Cyanotype paper",
        "Developer: cyanotype-wash. Output: print-cyanotype, with a B&W film. " + CAVEAT + "Iron salts brushed on paper (1842): light turns them into Prussian blue. " + UV
        + "Assumed: the spectrum of the blue (an absorption band around 690 nm), its greatest density and the exact tone curve. Contrast comes "
        "from the negative (contrast under Development). The paper's texture is not simulated.",
        0.01, bands((380, 80, 1.0)), fine | {"hits": 3, "sigma": 0.12}, pigment(bands((690, 330, 1.0), (570, 120, 0.2), (400, 100, 0.25)), 2.0), paper=True)
    out["stocks/salt-paper"] = material(
        "salt-paper", "Salted paper",
        "Developer: salt-print-fix. Output: print-salt, with a B&W film. " + CAVEAT + "Paper soaked in salt and silver nitrate (1830s), which darkens in the light by itself. " + UV
        + "Assumed: the reddish brown of the very fine silver, its greatest density and the exact tone curve. Real salt prints have a very long scale and "
        "are made from contrasty negatives; this one is shorter, so that ordinary negatives print well. The paper's texture is not simulated.",
        0.01, bands((380, 60, 1.0)), fine | {"hits": 2, "sigma": 0.2}, pigment(bands((450, 200, 1.0), (650, 250, 0.6)), 1.4), paper=True)
    out["output/print-cyanotype"] = output("print-cyanotype", "Cyanotype print", "Contact print in sunlight on cyanotype-paper. The exposure is set for the negative.",
                                           "cyanotype-paper", "cyanotype-wash")
    out["output/print-salt"] = output("print-salt", "Salt print", "Contact print in sunlight on salt-paper. The exposure is set for the negative.",
                                      "salt-paper", "salt-print-fix")
    return out


def main() -> None:
    for path, p in presets().items():
        write_atomic(ROOT / "presets" / f"{path}.json", format_preset(p))


if __name__ == "__main__":
    main()
