"""Templates for new presets and new layers (valid, illustrative values)."""

from __future__ import annotations

import copy

from ..schema.models import SCHEMA_VERSION


def envelope(type_name: str, pid: str, name: str = "", inherits: str | None = None) -> dict:
    return {"schema_version": SCHEMA_VERSION, "type": type_name, "id": pid, "name": name or pid,
            "notes": "", "inherits": inherits}


def new_emulsion(lid: str) -> dict:
    return {
        "id": lid, "role": "emulsion", "label": "New emulsion", "thickness_um": 5.0,
        "sensitivity": {"native_blue": 1.0, "sensitised": {"model": "bands", "bands": [{"peak_nm": 545, "fwhm_nm": 60, "gain": 1.0}]}},
        "grain": {"shape": "cubic", "fog_probability": 0.002, "populations": [
            {"id": "main", "mean_diameter_um": 0.8, "log_sigma": 0.3, "per_um2": 5.0, "quantum_efficiency": 0.4, "hits_to_develop": 4}]},
        "response": {"mode": "emergent"},
        "dye": {"forms": "silver", "spectral_density": {"model": "neutral", "value": 1.0}, "max_density": 2.4,
                "cloud_radius_um": 0.0, "masking_coupler": None},
        "mtf": {"mode": "derived"},
    }


def new_filter(lid: str) -> dict:
    return {"id": lid, "role": "filter", "label": "New filter", "thickness_um": 1.0,
            "transmittance": {"model": "edge", "cut_nm": 505, "slope_nm": 12, "pass": "above"},
            "removed_in_processing": True}


def new_interlayer(lid: str) -> dict:
    return {"id": lid, "role": "interlayer", "label": "Interlayer", "thickness_um": 1.0}


NEW_LAYER = {"emulsion": new_emulsion, "filter": new_filter, "interlayer": new_interlayer}

DEFAULT_SCAN = {
    "invert": "auto", "mask_removal": {"mode": "auto"}, "auto_balance": False, "hold_mid_grey": True, "set_up_for": "auto",
    "channels": {c: {"black": 0.0, "white": 1.0, "gamma": 1.0} for c in "rgb"},
    "blur_px": 0.0, "sharpen": {"amount": 0.0, "radius_px": 1.0}, "output_colourspace": "sRGB",
}
DEFAULT_PRINT = {
    "paper_stock": "endura-premier-style", "paper_development": "ra4-standard",
    "enlarger": {"illuminant": "tungsten_3200K", "balance": "auto", "filtration_cc": {"c": 0, "m": 0, "y": 0}, "contrast_filter": "none",
                 "exposure_stops": 0.0, "diffusion": 0.0, "print_long_edge_mm": 254},
    "viewing": {"illuminant": "D50", "flare": 0.0}, "output_colourspace": "sRGB",
}


def new_preset(type_name: str, pid: str, name: str = "") -> dict:
    d = envelope(type_name, pid, name)
    if type_name == "stock":
        d.update({"kind": "film", "process_type": "bw_negative", "box_iso": 400,
                  "base": {"material": "triacetate", "thickness_um": 125, "base_density": 0.05,
                           "antihalation": {"type": "dyed_base", "strength": 0.6},
                           "halation": {"mode": "derived", "back_reflectance": 0.04}},
                  "layers": [new_emulsion("emulsion")], "couplers": {"dir": []}})
    elif type_name == "development":
        d.update({"process": "B&W", "push_pull_stops": 0, "time_scale": 1.0, "contrast_scale": 1.0,
                  "fog_scale": 1.0, "dir_scale": 1.0,
                  "developer": {"exhaustion": 0.2, "exhaustion_spread_um": 40, "solvent_action": 0.0},
                  "reversal": False, "layer_overrides": {}})
    elif type_name == "output":
        d.update({"mode": "scan", "scan": copy.deepcopy(DEFAULT_SCAN), "print": None})
    elif type_name == "session":
        d.update({
            "input": {"path": None, "exposure_offset_ev": 0.0, "white_balance": "none", "custom_wb": None,
                      "noise": {"denoise_strength": 0.0}, "highlights": {"reconstruction": "none"},
                      "camera_spectral_sensitivity": None, "spectral_upsampling": "jakob_hanika"},
            "film": {"stock": "generic-colour-neg-400", "format": {"label": "135", "width_mm": 36, "height_mm": 24},
                     "development": "c41-standard"},
            "output": "scan-neutral",
            "overrides": {"stock": {}, "development": {}, "output": {}},
            "render": {"preview_scale": 0.5, "grain": "analytic_preview", "seed": 1234},
        })
    return d


def derived_preset(type_name: str, pid: str, parent: str, name: str = "") -> dict:
    return envelope(type_name, pid, name or f"{parent} (derived)", inherits=parent)
