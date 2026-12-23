"""Regenerate the built-in presets in presets/ (illustrative, NOT calibrated).

Run:  python tools/make_builtin_presets.py
Values are hand-picked to look plausible; they do not describe any real stock.
"""

from __future__ import annotations

import math
from pathlib import Path

from preset_groups import format_preset

from filmsim.presets.library import write_atomic

ROOT = Path(__file__).resolve().parents[1] / "presets"
NOTE = "Illustrative starter values. Not calibrated to any real stock."


def env(t, pid, name, notes="", inherits=None):
    return {"schema_version": 1, "type": t, "id": pid, "name": name, "notes": notes, "inherits": inherits}


def bands(*b):
    return {"model": "bands", "bands": [{"peak_nm": p, "fwhm_nm": w, "gain": g} for p, w, g in b]}


def pop(pid, d, s, n, qe=0.4, hits=4, sens=None, ar=None):
    p = {"id": pid, "mean_diameter_um": d, "log_sigma": s, "per_um2": n, "quantum_efficiency": qe, "hits_to_develop": hits}
    if ar is not None:
        p["aspect_ratio"] = ar
    if sens is not None:
        p["sensitivity"] = sens
    return p


def emulsion(lid, label, thick, nb, sens, shape, pops, dye, dmax, cloud, mask=None, response=None, mtf=None, aspect=None, fog=0.002,
             clumping=None):
    grain = {"shape": shape}
    if aspect is not None:
        grain["aspect_ratio"] = aspect
    grain.update({"fog_probability": fog, "populations": pops})
    if clumping is not None:
        grain["clumping"] = clumping
    return {
        "id": lid, "role": "emulsion", "label": label, "thickness_um": thick,
        "sensitivity": {"native_blue": nb, "sensitised": sens},
        "grain": grain,
        "response": response or {"mode": "emergent"},
        "dye": {"forms": dye[0], "spectral_density": dye[1], "max_density": dmax, "cloud_radius_um": cloud, "masking_coupler": mask},
        "mtf": mtf or {"mode": "derived"},
    }


def base(material="triacetate", thick=125, dens=0.05, ah=("dyed_base", 0.6), refl=0.04):
    return {"material": material, "thickness_um": thick, "base_density": dens,
            "antihalation": {"type": ah[0], "strength": ah[1]},
            "halation": {"mode": "derived", "back_reflectance": refl}}


YELLOW_FILTER = {"id": "yellow_filter", "role": "filter", "label": "Yellow filter", "thickness_um": 1.0,
                 "transmittance": {"model": "edge", "cut_nm": 505, "slope_nm": 12, "pass": "above"},
                 "removed_in_processing": True}

presets: dict[str, dict] = {}

# ---- stocks -----------------------------------------------------------------
presets["stocks/generic-colour-neg-400"] = {
    **env("stock", "generic-colour-neg-400", "Generic colour negative 400",
          "Developer: c41-standard. " + NOTE + " Grain populations fitted with the calibration harness (filmsim calibrate) to straight "
          "curves with the couplers on: the film measures about ISO 400, channel "
          "gradients 0.54 / 0.58 / 0.63 (R / G / B) and RMS granularity about 9 (48 µm aperture, net D 1.0). "
          "The magenta and cyan dyes also absorb some blue and green, as real dyes do, and the masking "
          "couplers are set to cancel that. The targets are plausible, not measured."),
    "kind": "film", "process_type": "colour_negative", "box_iso": 400, "base": base(),
    "layers": [
        emulsion("blue", "Blue-sensitive, forms yellow dye", 4.0, 1.0, bands(), "cubic",
                 [pop("fast", 1.2, 0.5, 8.76, 0.0463, ar=10.0),
                  pop("medium", 0.6, 0.5, 27.9, 0.0145, ar=4.0),
                  pop("slow", 0.35, 0.5, 63.8, 0.00381, ar=1.5)],
                 ("yellow", bands((450, 70, 1.0))), 2.2, 3.0),
        YELLOW_FILTER,
        emulsion("green", "Green-sensitive, forms magenta dye", 5.0, 1.0, bands((545, 60, 1.0)), "tabular",
                 [pop("fast", 1.1, 0.5, 8.24, 0.085, ar=12.0),
                  pop("medium", 0.55, 0.5, 23.5, 0.0363, ar=4.0),
                  pop("slow", 0.33, 0.5, 80.6, 0.0084, ar=1.5)],
                 ("magenta", bands((550, 80, 1.0), (440, 80, 0.15))), 2.4, 3.5,
                 mask={"spectral_density": bands((445, 60, 1.0)), "density": 0.35}, aspect=6.0),
        emulsion("red", "Red-sensitive, forms cyan dye", 5.0, 1.0, bands((645, 55, 1.0)), "cubic",
                 [pop("fast", 1.15, 0.5, 8.13, 0.0816, ar=12.0),
                  pop("medium", 0.55, 0.5, 25.7, 0.033, ar=4.0),
                  pop("slow", 0.33, 0.5, 74.7, 0.00763, ar=1.5)],
                 ("cyan", bands((680, 110, 1.0), (535, 80, 0.12), (440, 70, 0.08))), 2.4, 4.0,
                 mask={"spectral_density": bands((530, 70, 1.0)), "density": 0.3},
                 mtf={"mode": "sampled", "points": [[2, 1.02], [10, 0.95], [20, 0.8], [40, 0.5], [80, 0.2]]}),
    ],
    "couplers": {"dir": [
        {"from": "green", "to": "red", "strength": 0.15, "spread_um": 12},
        {"from": "red", "to": "green", "strength": 0.1, "spread_um": 12},
        {"from": "blue", "to": "green", "strength": 0.08, "spread_um": 12},
        {"from": "green", "to": "green", "strength": 0.1, "spread_um": 8},
    ]},
}

presets["stocks/generic-bw-pan-400"] = {
    **env("stock", "generic-bw-pan-400", "Generic B&W panchromatic 400",
          "Developer: bw-standard. " + NOTE + " Grain populations fitted with the calibration harness (filmsim calibrate) "
          "to a straight curve: the film measures about ISO 400, a local gradient "
          "of 0.63–0.69 from 1.5 stops under to 6 stops over mid-grey (average gradient 0.59 from the "
          "speed point, which includes the toe) and diffuse RMS granularity about 17 (48 µm aperture, "
          "net D 1.0). Three populations with overlapping speeds (quantum efficiency) hand over to "
          "one another, so the gradient has no sag: in the model a grain's sensitivity comes only "
          "from its size and efficiency. The emulsion is "
          "tabular (T-grain): speed follows a grain's projected area, its silver its volume, so the "
          "thin fast grains (1.14 µm across, 0.06 µm thick) are fast but add little density each. "
          "A tenth of the grains sit in 8 µm clumps, which gives the grain its texture at scan "
          "resolution and about 40% of the granularity variance. The targets are plausible, not measured."),
    "kind": "film", "process_type": "bw_negative", "box_iso": 400,
    "base": base(dens=0.08, ah=("dyed_base", 0.7)),
    "layers": [emulsion("emulsion", "Panchromatic emulsion", 10.0, 1.0, bands((540, 60, 0.8), (630, 50, 0.7)), "tabular",
                        [pop("fast", 1.14, 0.6, 21.6, 0.0178, ar=18.5), pop("medium", 0.4, 0.6, 65.5, 0.00752, ar=2.16),
                         pop("slow", 0.37, 0.6, 59.6, 0.000423, ar=1.0)],
                        ("silver", {"model": "neutral", "value": 1.0}), 2.8, 0.0, fog=0.003,
                        clumping={"radius_um": 4.0, "grains_per_clump": 450, "fraction": 0.1})],
    "couplers": {"dir": []},
}

presets["stocks/generic-colour-reversal-100"] = {
    **env("stock", "generic-colour-reversal-100", "Generic colour reversal 100",
          "Developer: e6-standard. " + NOTE + " About ISO 100, with ordinary slide contrast. No published film."),
    "kind": "film", "process_type": "colour_reversal", "box_iso": 100,
    "base": base(dens=0.03, ah=("dyed_base", 0.7), refl=0.03),
    "layers": [
        emulsion("blue", "Blue-sensitive, forms yellow dye", 3.5, 1.0, bands(), "cubic",
                 [pop("fast", 0.55, 0.7, 1.03, 0.077), pop("slow", 0.28, 0.7, 30.9, 0.022)],
                 ("yellow", bands((445, 65, 1.0))), 3.2, 2.0),
        YELLOW_FILTER,
        emulsion("green", "Green-sensitive, forms magenta dye", 4.0, 1.0, bands((545, 55, 1.0)), "cubic",
                 [pop("fast", 0.5, 0.7, 0.71, 0.44), pop("slow", 0.25, 0.7, 29.4, 0.05)],
                 ("magenta", bands((545, 75, 1.0))), 3.3, 2.0),
        emulsion("red", "Red-sensitive, forms cyan dye", 4.0, 1.0, bands((640, 50, 1.0)), "cubic",
                 [pop("fast", 0.5, 0.7, 0.75, 0.47), pop("slow", 0.25, 0.7, 31.1, 0.0535)],
                 ("cyan", bands((665, 100, 1.0))), 3.3, 2.5),
    ],
    "couplers": {"dir": [
        {"from": "green", "to": "red", "strength": 0.12, "spread_um": 10},
        {"from": "red", "to": "green", "strength": 0.1, "spread_um": 10},
    ]},
    "scan_profile": {"mode": "dyes"},
}

presets["stocks/generic-ra4-paper"] = {
    **env("stock", "generic-ra4-paper", "Generic RA-4 colour paper",
          "Developer: ra4-standard. " + NOTE + " Silver-chloride emulsions: the red and green layers have little native blue response, "
          "so no yellow filter is needed. The cyan dye density is read from curves/generic-cyan-dye.csv."),
    "kind": "paper", "process_type": "colour_paper", "box_iso": 100,
    "base": {"material": "rc_paper", "thickness_um": 220, "base_density": 0.04,
             "antihalation": {"type": "none", "strength": 0.0}, "halation": {"mode": "derived", "back_reflectance": 0.85}},
    "layers": [
        emulsion("red", "Red-sensitive, forms cyan dye", 2.0, 0.05, bands((690, 40, 1.0)), "cubic",
                 [pop("main", 0.35, 0.15, 12.0, 0.4, 4)],
                 ("cyan", {"model": "file", "path": "curves/generic-cyan-dye.csv", "column": "density"}), 2.4, 1.0),
        {"id": "uv_interlayer", "role": "interlayer", "label": "Interlayer", "thickness_um": 1.0},
        emulsion("green", "Green-sensitive, forms magenta dye", 2.0, 0.05, bands((545, 35, 1.0)), "cubic",
                 [pop("main", 0.35, 0.15, 12.0, 0.4, 4)],
                 ("magenta", bands((545, 70, 1.0))), 2.4, 1.0),
        emulsion("blue", "Blue-sensitive, forms yellow dye", 2.0, 1.0, bands((470, 30, 0.5)), "cubic",
                 [pop("main", 0.45, 0.15, 10.0, 0.4, 4)],
                 ("yellow", bands((440, 60, 1.0))), 2.2, 1.0),
    ],
    "couplers": {"dir": []},
}

presets["stocks/generic-vc-bw-paper"] = {
    **env("stock", "generic-vc-bw-paper", "Generic variable-contrast B&W paper",
          "Developer: bw-paper-standard. " + NOTE + " One mixed emulsion layer, two populations: a blue-only, narrow-spread population "
          "(high contrast) and a green-sensitised, wide-spread population (low contrast). Contrast is "
          "chosen by enlarger filtration (yellow = soft, magenta = hard)."),
    "kind": "paper", "process_type": "bw_paper", "box_iso": 50,
    "base": {"material": "fibre_paper", "thickness_um": 250, "base_density": 0.05,
             "antihalation": {"type": "none", "strength": 0.0}, "halation": {"mode": "derived", "back_reflectance": 0.85}},
    "layers": [
        emulsion("emulsion", "Mixed VC emulsion", 6.0, 1.0, bands((540, 50, 1.0)), "cubic",
                 [pop("hard", 0.4, 0.12, 8.0, 0.4, 4, sens={"native_blue": 1.0, "sensitised": bands()}),
                  pop("soft", 0.4, 0.45, 8.0, 0.4, 4, sens={"native_blue": 1.0, "sensitised": bands((540, 50, 1.0))})],
                 ("silver", {"model": "neutral", "value": 1.0}), 2.1, 0.0),
    ],
    "couplers": {"dir": []},
}

presets["stocks/impossible-no-yellow-filter"] = {
    **env("stock", "impossible-no-yellow-filter", "Impossible: no yellow filter",
          "Developer: c41-standard. Green and red layers also record blue light.", "generic-colour-neg-400"),
    "layers": [{"id": "yellow_filter", "remove": True}],
}

presets["stocks/passthrough"] = {
    **env("stock", "passthrough", "Passthrough: no film",
          "Developer: passthrough-development, though it has no effect. No film simulation. Scanned, the picture comes out as it came in, with only the settings under Input and the scan's own levels. "
          "Printed, the paper gets a perfect negative of the picture, without grain, mask or curve, so the print shows what the paper alone does."),
    "kind": "film", "process_type": "passthrough", "box_iso": 100, "layers": [], "couplers": {"dir": []},
}

# ---- development --------------------------------------------------------------
def dev(pid, name, process, exhaustion=0.2, spread=40, solvent=0.0, reversal=False, notes="", developer=None):
    return {**env("development", pid, name, notes), "process": process, "push_pull_stops": 0,
            "time_scale": 1.0, "contrast_scale": 1.0, "fog_scale": 1.0, "dir_scale": 1.0,
            "developer": ({"name": developer} if developer else {}) | {"exhaustion": exhaustion, "exhaustion_spread_um": spread, "solvent_action": solvent},
            "reversal": reversal, "layer_overrides": {}}

presets["development/c41-standard"] = dev("c41-standard", "C-41 standard", "C-41")
presets["development/c41-push-1"] = {**env("development", "c41-push-1", "C-41 push +1", "", "c41-standard"),
                                     "push_pull_stops": 1, "time_scale": 1.3}
presets["development/c41-cross-process"] = {**env("development", "c41-cross-process", "C-41 for slide film (cross-processing)", (
    "Slide film in the chemistry for colour negatives. The film becomes a negative without an orange mask, as steep as the slide would have been: about three times "
    "a normal negative. A scan with set_up_for on auto shows that contrast, and the colours that drift between shadows and highlights; meter carefully, there are "
    "few stops of room. The process is c41-standard, which gives the same picture. Where it comes from: the film's own E-6 curves, turned "
    "around. Assumed: C-41 develops as far as E-6's first developer, and forms the film's own dyes. No measurements of cross-processed film were found."),
    "c41-standard")}
presets["development/e6-standard"] = dev("e6-standard", "E-6 standard", "E-6", reversal=True, developer="E-6", notes=(
    "Process E-6 (also CR-56 and equivalents), for colour slides: first developer 6 min at 38 °C (time 1), reversal bath, colour "
    "developer, bleach, fixer. Time acts on the first developer only; the colour developer always runs to completion. "
    "To push one stop set push to 1 and time to 1.33 (8 min), for two stops 2 and 1.92 (11½ min). "
    "The exhaustion values are assumptions, the same as in c41-standard."))
presets["development/k14-standard"] = dev("k14-standard", "K-14 standard", "K-14", reversal=True, developer="K-14", notes=(
    "Process K-14, for Kodachrome: a B&W first developer, then a colour developer for each layer in turn, which brings that layer's dye coupler "
    "with it. The picture forms as in E-6: the first developer takes the exposed grains, and everything left becomes dye. So the model is the "
    "one of e6-standard. Time acts on the first developer only. Kodak recommended pushing for Kodachrome 200 only (to EI 500 and 800). "
    "The exhaustion values are assumptions, the same as in e6-standard."))
presets["development/passthrough-development"] = dev("passthrough-development", "Passthrough: no developer effects", "none", 0.0, 0) | {
    "dir_scale": 0.0,
    "notes": "The one to pair with the passthrough film, which isn't developed at all. With a real film it is development without any effect of its own: "
             "no exhaustion, no solvent action, and no DIR couplers, so no edge effects and less colour separation."}
presets["development/bw-standard"] = dev("bw-standard", "B&W standard", "B&W", 0.35, 60, 0.15)
presets["development/d76-standard"] = dev("d76-standard", "D-76, normal time", "D-76", 0.35, 60, 0.15, developer="D-76") | {
    "match_published": True,
    "notes": "Kodak D-76, undiluted, 20 °C, for the film's normal time. tri-x-400-style is fitted to Kodak's D-76 curves with "
             "this preset. Time follows the curves published for the film where the stock has them (match published curves), and the "
             "general model otherwise. For tri-x-400-style, time 1 stands for 7¾ min in a large tank, so 6, 8, 10 and 12 min are "
             "0.774, 1.032, 1.29 and 1.548. The exhaustion and solvent values are assumptions "
             "for a mildly solvent developer, not measurements; they are the same as in bw-standard."}
ASSUMED = ("Time follows the curves published for the film where the stock has them (match published curves), and the general "
           "model otherwise. The exhaustion and solvent values are assumptions, the same as in bw-standard.")
presets["development/tmax-standard"] = dev("tmax-standard", "T-MAX developer, normal time", "T-MAX", 0.35, 60, 0.15, developer="T-MAX") | {
    "match_published": True,
    "notes": "Kodak T-MAX developer, 1:4, small tank, for the film's normal time. The temperature is the one of each film's curves: "
             "20 °C for tri-x-400-style and tmax-100-style, 24 °C for tmax-400-style, tri-x-pan-1999-style and plus-x-2002-style. Time 1 is the "
             "normal time of the film (6, 7½, 5½, 5½ and 5 min). " + ASSUMED}
presets["development/hc110-standard"] = dev("hc110-standard", "HC-110 (B), normal time", "HC-110", 0.35, 60, 0.15, developer="HC-110") | {
    "match_published": True,
    "notes": "Kodak HC-110, dilution B, large tank, 20 °C, for the film's normal time: 5½ min for plus-x-2002-style (time 1). " + ASSUMED}
presets["development/microphen-standard"] = dev("microphen-standard", "Microphen, normal time", "Microphen", 0.35, 60, 0.15,
                                                developer="Microphen") | {
    "match_published": True,
    "notes": "Ilford Microphen, stock solution, 20 °C, for the film's normal time: 6 min for fomapan-100-style, 5½ for "
             "fomapan-200-style, 8½ for fomapan-400-style and 9 for delta-3200-style (time 1). " + ASSUMED}
presets["development/ilfotec-hc-standard"] = dev("ilfotec-hc-standard", "ILFOTEC HC, normal time", "ILFOTEC HC", 0.35, 60, 0.15,
                                                 developer="ILFOTEC HC") | {
    "match_published": True,
    "notes": "Ilford ILFOTEC HC, 1+31, 20 °C, for the film's normal time: 6½ min for hp5-plus-style, 4 for pan-f-plus-style (time 1). Ilford prints a curve for that "
             "time only, so other times follow the general model. " + ASSUMED}
presets["development/ilfotec-ddx-standard"] = dev("ilfotec-ddx-standard", "ILFOTEC DD-X, normal time", "ILFOTEC DD-X", 0.35, 60, 0.15,
                                                  developer="ILFOTEC DD-X") | {
    "match_published": True,
    "notes": "Ilford ILFOTEC DD-X, 1+4, 20 °C, for the film's normal time: 9½ min for delta-3200-style at EI 3200 (time 1). " + ASSUMED}
presets["development/microfine-standard"] = dev("microfine-standard", "Microfine, normal time", "Microfine", 0.35, 60, 0.15,
                                                developer="Microfine") | {
    "match_published": True,
    "notes": "Fujifilm Microfine, small tank, 20 °C, for the film's normal time: 10 min for acros-100-ii-style (time 1). Microfine is a fine-grain "
             "developer; how much finer it makes the grain is not known, so it is not modelled. " + ASSUMED}
presets["development/ecn2-standard"] = dev("ecn2-standard", "ECN-2 standard", "ECN-2", 0.2, 40) | {
    "notes": "Kodak's process for motion picture negative film: 3 min of colour developer at 41 °C. Kodak: one stop of push gives less than a third of "
             "a stop of real speed, two about a half. The exhaustion values are assumptions, the same as in c41-standard."}
presets["development/ra4-standard"] = dev("ra4-standard", "RA-4 standard", "RA-4", 0.05, 20) | {
    "notes": "Colour paper: 45 s at 35 °C, always the same. The filters and the exposure do the rest."}
presets["development/ra4-reversal"] = dev("ra4-reversal", "RA-4 reversal (slides on ordinary paper)", "RA-4 reversal", 0.05, 20, reversal=True) | {
    "notes": "For printing slides straight onto RA-4 paper, as some do at home: a B&W developer first, then light to fog what is left, then the usual RA-4 colour "
             "developer. The paper then gives a positive of what it sees. No sheet covers this: the curves are the paper's own, turned around, and the first "
             "developer is taken to develop as far as RA-4 does. Such prints are very contrasty, because a slide is steep and so is the paper."}
presets["development/bw-paper-standard"] = dev("bw-paper-standard", "B&W paper, full development", "B&W paper", 0.0, 60, 0.0) | {
    "notes": "Paper developer (such as Ilford Multigrade 1+9, 20 °C, 1 min). Paper is always developed fully; its contrast comes from the filters."}


def print_on(paper, development, **enlarger):
    return {"paper_stock": paper, "paper_development": development,
            "enlarger": {"illuminant": "tungsten_3200K", "balance": "auto", "filtration_cc": {"c": 0, "m": 0, "y": 0}, "contrast_filter": "none",
                         "exposure_stops": 0.0, "diffusion": 0.0, "print_long_edge_mm": 254} | enlarger,
            "viewing": {"illuminant": "D50", "flare": 0.0}, "output_colourspace": "sRGB"}


# ---- output --------------------------------------------------------------------
lv = {"black": 0.0, "white": 1.0, "gamma": 1.0}
presets["output/scan-neutral"] = {
    **env("output", "scan-neutral", "Neutral scan"), "mode": "scan",
    "scan": {"invert": "auto", "mask_removal": {"mode": "auto"}, "auto_balance": False, "hold_mid_grey": True, "set_up_for": "auto",
             "channels": {"r": dict(lv), "g": dict(lv), "b": dict(lv)}, "blur_px": 0.0,
             "sharpen": {"amount": 0.0, "radius_px": 1.0}, "output_colourspace": "sRGB"},
    "print": None,
}
presets["output/print-ra4-neutral"] = {
    **env("output", "print-ra4-neutral", "RA-4 print, neutral",
          "On Endura Premier style paper, with the filters that make a mid-grey neutral for the film."), "mode": "print", "scan": None,
    "print": print_on("endura-premier-style", "ra4-standard"),
}
presets["output/print-ra4-reversal"] = {
    **env("output", "print-ra4-reversal", "RA-4 reversal print, for slides",
          "A slide printed straight onto Endura Premier style paper, which is processed as a positive. Very contrasty. With a negative it gives a negative print. "
          "Use print-ra4-neutral for a softer print, made from a scan of the slide."),
    "mode": "print", "scan": None, "print": print_on("endura-premier-style", "ra4-reversal"),
}
presets["output/print-bw-multigrade"] = {
    **env("output", "print-bw-multigrade", "B&W print, Multigrade",
          "On Multigrade IV RC style paper. The contrast filter sets the contrast: 00 is the softest, 5 the hardest."), "mode": "print", "scan": None,
    "print": print_on("multigrade-iv-rc-style", "bw-paper-standard", contrast_filter="2"),
}

# ---- session -------------------------------------------------------------------
presets["sessions/session-example"] = {
    **env("session", "session-example", "Example session"),
    "input": {"path": "photos/DSC01234.ARW", "exposure_offset_ev": 0.0, "white_balance": "none",
              "noise": {"denoise_strength": 0.0}, "highlights": {"reconstruction": "none"},
              "camera_spectral_sensitivity": None, "spectral_upsampling": "smooth"},
    "film": {"stock": "generic-colour-neg-400", "format": {"label": "135", "width_mm": 36, "height_mm": 24},
             "development": "c41-standard"},
    "output": "scan-neutral",
    "overrides": {"stock": {}, "development": {}, "output": {}},
    "render": {"preview_scale": 0.5, "grain": "analytic_preview", "seed": 1234},
}

presets["sessions/session-bw-example"] = {
    **env("session", "session-bw-example", "B&W example session",
          "Renders with the Phase 2 B&W simulation. Open a RAW or TIFF in the Input tab; "
          "without one, the built-in test chart is used."),
    "input": {"path": None, "exposure_offset_ev": 0.0, "white_balance": "none",
              "noise": {"denoise_strength": 0.0}, "highlights": {"reconstruction": "none"},
              "camera_spectral_sensitivity": None, "spectral_upsampling": "smooth"},
    "film": {"stock": "generic-bw-pan-400", "format": {"label": "135", "width_mm": 36, "height_mm": 24},
             "development": "bw-standard"},
    "output": "scan-neutral",
    "overrides": {"stock": {}, "development": {}, "output": {}},
    "render": {"preview_scale": 0.5, "grain": "analytic_preview", "seed": 1234},
}


def main() -> None:
    for rel, data in presets.items():
        write_atomic(ROOT / f"{rel}.json", format_preset(data))
    # example CSV curve (used by generic-ra4-paper)
    lines = ["wavelength_nm,density"]
    for wl in range(380, 785, 5):
        d = math.exp(-0.5 * ((wl - 660) / 55) ** 2) + 0.08 * math.exp(-0.5 * ((wl - 450) / 40) ** 2)
        lines.append(f"{wl},{round(d, 4)}")
    write_atomic(ROOT / "curves" / "generic-cyan-dye.csv", "\n".join(lines) + "\n")
    print(f"wrote {len(presets)} presets to {ROOT}")


if __name__ == "__main__":
    main()
