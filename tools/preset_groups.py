"""What the lists and panels say about the built-in presets, in one place for all the maker tools.

The headings are here (see ``filmsim/presets/groups.py``).  The notes and each stock's developers, tags and film format are in preset_text.json;
docs/preset-sources.md has the long version: what was measured and what is assumed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from filmsim.presets import jsonio

TEXT = Path(__file__).with_name("preset_text.json")
# From the makers' sheets, see docs/preset-sources.md.  A filter of density d in a layer's light: that layer lost d / 0.301 stops less
TEXTS = json.loads(TEXT.read_text(encoding="utf-8"))
RECIPROCITY = json.loads(Path(__file__).with_name("reciprocity.json").read_text(encoding="utf-8"))

GROUPS = {
    "Generic": ("generic-", "session-"),
    "Experimental": ("experimental-", "impossible-", "aerochrome-", "hie-", "sfx-", "rollei-infrared-"),
    "No simulation": ("passthrough",),
    "Kodak": ("tri-x-", "tmax-1", "tmax-4", "plus-x-", "portra-", "ektar-", "gold-", "kodak-2", "vision-", "vision3-", "kodachrome-", "endura-", "royal-gold-", "ektachrome-", "double-x-", "t400cn-", "bw400cn-", "tmax-p", "technical-pan-", "verichrome-", "ektapan-", "kodak-copy-", "kodak-commercial-", "aerecon-", "vision2-", "exr-", "verita-", "kodak-500t-", "ultramax-", "aerocolor-", "high-definition-", "bright-sun-", "max-versatility-", "advantix-", "vericolor-", "ultra-color-", "kodak-pro-", "supra-", "ektapress-", "elite-chrome-", "ultra-endura-", "ultra-iii-", "color-metallic-", "ektacolor-royal-", "royal-generations-", "edge-generations-", "kodak-digital-", "radiance-"),
    "Fujifilm": ("acros-", "superia-", "reala-", "pro-", "velvia-", "provia-", "astia-", "sensia-", "t64-", "neopan-", "crystal-archive-", "fujicolor-", "fujichrome-", "natura-", "nexia-", "eterna-", "super-f-", "fujifilm-", "fp-"),
    "Ilford": ("hp5-", "pan-f-", "fp4-", "delta-", "multigrade-", "paper-negative-", "xp2-", "ortho-plus-", "ilfochrome-style", "galerie-"),
    "Kentmere": ("kentmere-",),
    "Harman": ("phoenix-", "harman-"),
    "Agfa": ("agfacolor-", "agfachrome-", "agfapan-", "agfa-", "agfaortho-", "agfaphoto-"),
    "Rollei": ("rollei-retro-", "rollei-superpan-"),
    "Ferrania": ("ferrania-",),
    "Foma": ("fomapan-", "foma-ortho-", "foma-retropan-", "foma-air-", "fomatone-", "fomaspeed-"),
    "CineStill": ("cinestill-",),
    "Lomography": ("lomochrome-",),
    "Polaroid": ("polaroid-",),
    "Wolfen": ("wolfen-",),
    "Bergger": ("bergger-",),
    "Maco": ("maco-",),
    "ADOX": ("adox-",),
    "Konica": ("konica-",),
    "3M / Scotch": ("scotch-", "scotchchrome-"),
    "Vintage": ("autochrome-", "daguerreotype-", "tintype-", "cyanotype-", "salt-", "collodion-"),
    "Colour film": ("c41-", "e6-", "ecn2-", "k14-standard", "ecp2-"),
    "B&W film": ("bw-standard", "bw-reversal", "k14-bw", "d76-", "d96-", "tmax-standard", "hc110-", "microphen-", "ilfotec-", "microfine-", "xtol-", "refinal-", "rodinal-", "g74c-", "orwo-", "d97-", "perceptol-", "pq-universal-", "phenisol-", "retro-special-", "silvermax-", "fx39-", "iso-7829-", "tmax-rs-", "technidol-", "d19-", "dektol-", "dk50-", "versamat-", "dk20-"),
    "Instant film": ("instant-",),
    "Paper": ("ra4-", "bw-paper-", "r3-", "ilfochrome-p5"),
    "Scans": ("scan-",),
    "Prints": ("print-",),
}

# Text that isn't merged into the files yet: a folder of JSON files with "text", "reciprocity" and "groups"
for _path in sorted(Path(os.environ["FILM_FRAGMENTS"]).glob("*.json")) if "FILM_FRAGMENTS" in os.environ else ():
    _part = json.loads(_path.read_text(encoding="utf-8"))
    RECIPROCITY |= _part.get("reciprocity", {})
    TEXTS |= _part.get("text", {})
    for _name, _starts in _part.get("groups", {}).items():
        GROUPS[_name] = (*GROUPS.get(_name, ()), *_starts)


def group(preset_id: str) -> str:
    found = [g for g, starts in GROUPS.items() if preset_id.startswith(starts)]
    if len(found) != 1:
        raise ValueError(f"{preset_id}: {len(found)} groups; put it in exactly one in {__file__}")
    return found[0]


def labels(preset_id: str) -> dict:
    """The group, the notes and, for a stock, its developers, tags, film format and reciprocity."""
    more = {"reciprocity": RECIPROCITY[preset_id]} if preset_id in RECIPROCITY else {}
    return {"group": group(preset_id), "notes": ""} | TEXTS.get(preset_id, {}) | more


def format_preset(data: dict) -> str:
    """The preset as it is written to its file, with its labels."""
    own = labels(data["id"])
    out = {}
    for k, v in data.items():
        if k not in own:
            out[k] = v
        if k == "name":
            out |= own
    return jsonio.format_preset(own | out)
