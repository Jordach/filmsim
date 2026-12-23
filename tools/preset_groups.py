"""Headings of the built-in presets in the lists (see ``filmsim/presets/groups.py``), in one place for all the maker tools."""

from __future__ import annotations

from filmsim.presets import jsonio

GROUPS = {
    "Generic": ("generic-", "session-"),
    "Experimental": ("experimental-", "impossible-"),
    "No simulation": ("passthrough",),
    "Kodak": ("tri-x-", "tmax-1", "tmax-4", "plus-x-", "portra-", "ektar-", "gold-", "vision3-", "kodachrome-", "endura-"),
    "Fujifilm": ("acros-", "superia-", "pro-400h-", "velvia-", "provia-", "crystal-archive-"),
    "Ilford": ("hp5-", "pan-f-", "delta-", "multigrade-", "paper-negative-"),
    "Foma": ("fomapan-",),
    "CineStill": ("cinestill-",),
    "Lomography": ("lomochrome-",),
    "Vintage": ("daguerreotype-", "tintype-", "cyanotype-", "salt-", "collodion-"),
    "Colour film": ("c41-", "e6-", "ecn2-", "k14-"),
    "B&W film": ("bw-standard", "d76-", "tmax-standard", "hc110-", "microphen-", "ilfotec-", "microfine-"),
    "Paper": ("ra4-", "bw-paper-"),
    "Scans": ("scan-",),
    "Prints": ("print-",),
}


def group(preset_id: str) -> str:
    found = [g for g, starts in GROUPS.items() if preset_id.startswith(starts)]
    if len(found) != 1:
        raise ValueError(f"{preset_id}: {len(found)} groups; put it in exactly one in {__file__}")
    return found[0]


def format_preset(data: dict) -> str:
    """The preset as it is written to its file, with its group."""
    out = {}
    for k, v in data.items():
        if k != "group":
            out[k] = v
        if k == "name":
            out["group"] = group(data["id"])
    if "group" not in out:
        out["group"] = group(data["id"])
    return jsonio.format_preset(out)
