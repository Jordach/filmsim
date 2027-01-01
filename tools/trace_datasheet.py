"""Read curves out of the vector charts in a film maker's datasheet (PDF).

    python tools/trace_datasheet.py tri-x-400 path/to/F-4017.pdf

Needs ``pip install pdfplumber`` (not a dependency of filmsim).  The PDFs are
copyrighted and stay out of the repository; the traced points go to
``tools/film_data/<name>.json``, with their source.

Charts drawn as vector paths give their curves exactly.  Each chart is located
by its frame, and an axis is set by the values at the two ends of that frame.
Charts that are bitmaps (``images``, or ``clip`` if they are cut into strips) are read from points placed by hand, joined by a
smooth line and moved to the middle of the ink wherever the line stands alone.
Bitmaps whose curves have colours of their own (``colours``) are read by colour, without points.
Vector curves drawn as many short dashes (``strokes``) are found by the colour of their line.
Check a new sheet by eye first: legends can be wrong (see ``SHEETS``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "film_data"

# frame: left, top, right, bottom in points; x, y: axis values at left/right and bottom/top
# curves: number of the line on the page (see list_paths; a tuple = pieces of one line) → name
LOG_H = np.round(np.arange(-4.0, 1.01, 0.1), 3)
NM = np.arange(380, 706, 5)
CYCLES = np.log10([2.5, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 150])
TONE = {"kind": "log H (lux·s) → diffuse density", "x": (-4, 1), "y": (0, 4), "at": LOG_H}
SENS = {"kind": "nm → log10 1/(erg/cm²)", "x": (250, 750), "at": NM}
MTF = {"kind": "cycles/mm → response (%)", "x": (0, np.log10(600)), "y": (0, np.log10(200)), "at": CYCLES, "log": True}


def dev(developer, chart, minutes, conditions):
    """One developer: its chart and the maker's normal time."""
    return {"developer": developer, "chart": chart, "minutes": minutes, "conditions": conditions}


# Foma's leaflets: curves drawn as thin outlines; scales read off the gridlines beside their labels
FOMA_NOTES = ("Exposures are relative, so the speed comes from the leaflet's speed-time chart. The spectrogram was made with a 2850 K lamp and "
              "has no numbers on its vertical axis. ")
FOMA_TONE = {"kind": "relative log H → diffuse density", "page": 2, "at": np.r_[-3.18, -3.15, LOG_H], "outline": True}
FOMA_SENS = {"kind": "nm → height in the chart (0 to 1, logarithmic, 2850 K lamp)", "page": 2, "x": (400, 750), "y": (0, 1),
             "at": NM, "outline": True}
FOMA_MTF = MTF | {"page": 2, "x": (0, 2), "y": (1, 2), "outline": True}
FOMA_TIME = {"kind": "min → speed (ISO), average gradient, fog with base", "page": 3, "at": (5, 6, 7, 8, 9, 10, 11)}
FOMA_SPEED = {100: ((121.8, 64), (110.4, 80), (98.4, 100), (87.8, 125), (76.4, 156)),
              200: ((127.1, 100), (115.6, 125), (104.1, 160), (92.1, 200), (81.3, 250)),
              400: ((145.1, 125), (134.0, 160), (122.9, 200), (111.2, 250), (100.8, 320), (89.8, 400))}
FOMA_GRADIENT = {100: ((121.8, 1.2), (133.4, 1.0), (144.6, 0.8), (156.0, 0.6), (167.3, 0.4)),
                 200: ((104.1, 1.2), (115.6, 1.0), (127.1, 0.8), (138.6, 0.6), (150.0, 0.4)),
                 400: ((134.0, 1.2), (145.1, 1.0), (156.2, 0.8), (167.2, 0.6), (178.2, 0.4))}
FOMA_FOG = {100: ((189.4, 0.3), (195.5, 0.2), (201.6, 0.1)), 400: ((193.2, 0.4), (199.3, 0.3), (205.4, 0.2), (211.5, 0.1))}

# Kodak's colour negative sheets, all charts on page 4.  R, G, B: the densitometer's channel, or the layer recording that colour
C41 = "C-41"
STATUS_M = TONE | {"kind": "log H (lux·s, daylight) → Status M density", "page": 4, "at": LOG_H}
LAYERS = {"kind": "nm → log10 1/(erg/cm²), for 0.2 above D-min", "page": 4, "x": (250, 750), "at": np.arange(360, 721, 5)}
DYES = {"kind": "nm → diffuse spectral density", "page": 4, "x": (400, 700), "y": (0, 2.5), "at": np.arange(400, 701, 5)}
COLOUR_MTF = MTF | {"page": 4}



def ticks(first, *positions, values, log=False):
    """An axis read off its own gridlines: (position, value) pairs."""
    v = np.log10(values) if log else np.asarray(values, float)
    return tuple(zip((first, *positions), v.tolist(), strict=True))


# Ferrania's three films, from a two-page sheet with hardly a label (F. Bielser, 2024).  What its axes are, was worked out from the sheet itself:
# - the tone charts' 1 to 20 are the steps of a wedge: the curves only bend at whole numbers, and "su DMIN" means above base and fog;
# - the photographed spectrograms show the steps of another wedge.  From one to the next the films' density changes as over 2½ to 3 steps of the tone chart
#   (a photo exaggerates contrast), and by the author's own marks beside Orto's (0, 0,5, 1) a step is 0.28.  So 0.3 for these and 0.15 for the tone chart, the usual wedges.
#   P33 then has a gradient of 0.63, as film does in D-76.
# Step 20 is left out: three of the four films stop there at once, at densities from 1.4 to 2.5, so that is the wedge and not the films.
WEDGE = 0.15
STEPS = np.round(WEDGE * np.arange(1, 20), 2)
FERRANIA_TONE = {"kind": "relative log H → density above base and fog", "at": STEPS, "near": 60}


def ferrania(film: str, page: int, tone: dict, strip: dict, notes: str = "") -> dict:
    return {
        "film": f"Ferrania {film}", "source": "F. Bielser, Curve caratteristiche e sensibilità spettrali, 26 January 2024 (private tests)",
        "developments": [dev("D-76", "tone_d76", 8, "stock, 20 °C")],
        "notes": "Not a maker's sheet. Its axes have no units: a step of the tone chart is read as 0.15 log H and a band of the spectrogram as 0.3, see trace_datasheet.py. "
                 "Exposures are relative, densities are above base and fog. The spectrogram's lamp is not named; taken as 2850 K. No granularity and no MTF. " + notes,
        "charts": {"tone_d76": FERRANIA_TONE | {"page": page} | tone,
                   "spectrogram": {"kind": "nm → log10 sensitivity to 2850 K light", "page": page, "band_log_h": 0.3} | strip},
    }


MAZUR = {"developer": "XTOL", "chart": "tone_xtol", "minutes": 5.75, "conditions": "20 °C; the test doesn't name the dilution",
         "source": "Nick Mazur, Ferrania P30 film test results, 2 January 2023", "absolute": True}
MAZUR_TONE = {"kind": "log H (lux·s) → transmission density", "second": True, "at": np.round(np.arange(-2.25, 0.71, 0.05), 3), "near": 60,
              "x_ticks": ticks(119.6, 975.6, values=(0.6 - 3, 4.5 - 3)), "y_ticks": ticks(727.6, 124.6, values=(0, 2.4)),  # it has millilux seconds
              "colours": {"5.75": (0, 0, 0)}, "skip": ((0, 0, 78, 850), (0, 0, 1100, 84), (0, 0, 240, 400), (0, 758, 1100, 850), (1064, 0, 1100, 850))}


# Fujifilm's bulletins: one MTF curve for the whole film; sensitivities only relative to each other
FUJI_NOTES = ("The sensitivity chart has no absolute scale, only the size of a factor of 10. One MTF curve stands for the whole film. ")
FUJI_TONE = {"kind": "log H (lux·s, daylight) → Status M density", "at": LOG_H}
FUJI_SENS = {"kind": "nm → relative log10 1/(J/cm²), for 1.0 above D-min", "at": np.arange(380, 721, 5)}
FUJI_DYES = {"kind": "nm → diffuse spectral density", "at": np.arange(400, 721, 5)}
FUJI_MTF = {"kind": "cycles/mm → response (%)", "at": CYCLES, "log": True}
MTF_X, MTF_Y = (1, 5, 10, 20, 50, 100, 200), (150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2)

# Fujifilm's slide films: the charts are one-bit scans.  Points are pixels of the image that holds the curve; ticks are pixels of
# the image that holds the grid.
SLIDE_NOTES = ("The sensitivity chart gives no scale in lux·s, so only the layers' relation to each other is used. "
               "One MTF curve stands for the whole film. The dye chart shows each dye on its own, at a peak of 1. ")
A_TONE = {"kind": "log H (lux·s, daylight) → Status A density", "at": np.round(np.arange(-3.4, 1.11, 0.05), 3)}
MTF_AXIS = (1, 5, 10, 20, 50, 100, 200)

PAPER_LOG_H = np.round(np.arange(-3.0, 0.01, 0.05), 3)


# Polaroid's sheets.  Tone: a print's density, or the negative's; exposures are relative.  Sensitivity: log10, for a neutral density of 0.75
RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0)
INSTANT_NOTES = ("Exposures are relative. The sheet has no dye spectra, no granularity and no name for its densitometry. ")
INSTANT_TONE = {"kind": "relative log H → density of the print", "x": (-3, 0), "y": (0, 3), "at": PAPER_LOG_H}
INSTANT_SENS = {"kind": "nm → relative log10 1/energy, for a neutral density of 0.75", "at": np.arange(360, 701, 5)}
INSTANT_MTF = {"kind": "cycles/mm → response (%)"}


def kodachrome(speed, rms, exposure, page, log_h, tone, sens, right, curves):
    """One film of publication E-55.  ``tone``, ``sens``: (left, top) of those charts' frames; ``right``: left edge of the dye and
    MTF charts, and the heights of density 1 and of a response of 100%.  ``curves``: numbers of the tone and sensitivity lines, R, G, B."""
    left, dye_top, mtf_top = right
    return {
        "film": f"Kodachrome {speed} Professional", "source": "Kodak publication E-55, June 2009", "process": "K-14",
        "granularity": {"rms_x1000": rms, "gross_density": 1.0, "aperture_um": 48},
        "notes": f"The tone chart is for {exposure}, the sensitivities for an equivalent neutral density of 1.0. One MTF curve stands for the whole "
                 "film. The dyes are shown in the amounts that together look neutral, at a visual density of 1.0 in 3200 K light. ",
        "charts": {
            "tone": A_TONE | {"page": page, "frame": (tone[0], tone[1], tone[0] + 184.5, tone[1] + 184.5), "x": log_h, "y": (0, 4),
                              "at": np.round(np.arange(-3.0, 2.0, 0.05), 3), "curves": dict(zip(curves[0], "RGB", strict=True))},
            "log_sensitivity": SENS | {"page": page, "frame": (sens[0], sens[1], sens[0] + 200.5, sens[1] + 151.5), "y": (-2, 2),
                                       "at": np.arange(380, 751, 5), "curves": dict(zip(curves[1], "RGB", strict=True))},
            "dyes": {"kind": "nm → diffuse spectral density of each dye in a visual neutral, and of the neutral", "page": page,
                     "at": np.arange(400, 701, 5), "x_ticks": ticks(left, left + 184.3, values=(400, 700)),
                     "y_ticks": ticks(dye_top + 127.0, dye_top + 63.5, dye_top, values=(0, 0.5, 1)), "curves": {10: "Y", 8: "M", 11: "C", 9: "neutral"}},
            "mtf": {"kind": "cycles/mm → response (%)", "log": True, "page": page, "at": np.log10([2.5, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80]),
                    "x_ticks": ticks(left - 0.2, left + 202.3, values=(1, 600), log=True),
                    "y_ticks": ticks(mtf_top + 133.7, mtf_top, values=(1, 100), log=True), "curves": {12: "all"}},
        },
    }


# Kodak's motion picture films: each dye drawn on its own, and granularity curves instead of one value
VISION_DYES = DYES | {"kind": "nm → diffuse spectral density; each dye at a peak of 1; midscale above d_min", "page": 5, "x": (400, 800), "y": (-0.2, 1.8), "at": np.arange(400, 796, 5)}
VISION_RMS = "The granularity is read off its chart where each curve is 1.0 above D-min. "
KODAK_SLIDE_DYES = {"kind": "nm → diffuse spectral density of each dye in a visual neutral, and of the neutral", "at": np.arange(400, 701, 5)}


def fuji(film, source, process, rms, page, tone, layers, dye, mtf, notes="", slide=False):
    """One film of Fujifilm's bulletins with vector charts, all on one page.  Per chart: where its scales lie, and the numbers of its curves.

    ``tone``: frame, x and y range, R G B.  ``layers``: 400, 500, 600 and 700 nm; two heights a factor of 10 apart (lower first); B G R (C).
    ``dye``: the same wavelengths; heights and their densities; the curves.  ``mtf``: the lines at MTF_X and MTF_Y; the curve.
    """
    frame, x, y, rgb = tone
    tone_at = {"at": np.round(np.arange(max(x[0], -4) + 0.05, x[1] + 0.01, 0.05), 3)} if slide else {}
    dyes = {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(400, 711, 5)} if slide else {}
    return {
        "film": film, "source": f"Fujifilm product information bulletin {source}", "process": process,
        "granularity": {"rms_x1000": rms, "gross_density" if slide else "net_density": 1.0, "aperture_um": 48},
        "notes": (SLIDE_NOTES if slide else FUJI_NOTES) + notes,
        "charts": {
            "tone": (A_TONE if slide else FUJI_TONE) | tone_at | {"page": page, "frame": frame, "x": x, "y": y, "curves": dict(zip(rgb, "RGB", strict=True))},
            "log_sensitivity": FUJI_SENS | {"page": page, "x_ticks": ticks(*layers[0], values=(400, 500, 600, 700)), "y_ticks": ticks(*layers[1], values=(0, 1)),
                                            "curves": dict(zip(layers[2], "BGRC", strict=False))},
            "dyes": FUJI_DYES | dyes | {"page": page, "x_ticks": ticks(*dye[0], values=(400, 500, 600, 700)), "y_ticks": ticks(*dye[1], values=dye[2]),
                                        "curves": dict(zip(dye[3], "YMC" if slide else ("midscale", "d_min"), strict=True))},
            "mtf": FUJI_MTF | ({"at": np.log10([1.05, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100])} if slide else {})
                   | {"page": page, "x_ticks": ticks(*mtf[0], values=MTF_X, log=True), "y_ticks": ticks(*mtf[1], values=MTF_Y, log=True), "curves": {mtf[2]: "all"}},
        },
    }


FOURTH = "C is the fourth, cyan-sensitive layer. "


# Agfa's sheets: vector charts in columns, their axes at the same heights on a page.  Exposures are absolute (daylight), sensitivities are "related to equal-energy spectrum"
AGFA_PF_1998 = "Agfa Technical Data PF, 1st edition, September 1998"
AGFA_PF_2004 = "Agfa Professional Films, Technical Data F-PF-E4, August 2004"
AGFA_AF = "Agfa standard films, Technical Data F-AF-E6"
AGFA_RMS = {"gross_density": 1.0, "aperture_um": 48}
AGFA_NOTES = "One MTF curve, measured through a visual filter, stands for the whole film. "


def agfa_colour(film, source, process, rms, page, sens, dye, mtf, tone, notes="", above=1.0):
    """Each chart: (its x axis, its y axis, curves); ``tone`` has a frame or ticks."""
    slide = process.startswith("AP 44")
    kinds = {"tone": A_TONE if slide else STATUS_M, "log_sensitivity": {"kind": f"nm → log10 sensitivity to an equal-energy spectrum, for {above} above D-min", "at": np.arange(380, 721, 5)},
             "dyes": KODAK_SLIDE_DYES if slide else {"kind": "nm → diffuse spectral density", "at": np.arange(400, 716, 5)},
             "mtf": {"kind": "cycles/mm → response (%)", "at": CYCLES, "log": True}}
    if slide:
        kinds["log_sensitivity"]["kind"] = "nm → log10 sensitivity to an equal-energy spectrum, for a density of 1.0"
    return {
        "film": film, "source": source, "process": process, "granularity": {"rms_x1000": rms} | AGFA_RMS, "notes": notes + AGFA_NOTES,
        "charts": {k: kinds[k] | {"page": page, "x_ticks": x, "y_ticks": y, "curves": c}
                   for k, (x, y, c) in (("tone", tone), ("log_sensitivity", sens), ("dyes", dye), ("mtf", mtf))},
    }


def agfa_1998(film, iso_rms, page, column, sens_y, curves, tone_x, notes=""):
    """A film of the 1998 booklet.  ``curves``: numbers of B, G, R; D-min, mid; MTF; R, G, B."""
    a = 176.2 * column + (0 if page == 7 else -17.0)
    b, g, r, low, mid, mtf, tr, tg, tb = curves
    return agfa_colour(film, AGFA_PF_1998, "AP 70 (C-41)", iso_rms, page,
                       (ticks(86.2 + a, 181.0 + a, values=(400, 700)), sens_y, {b: "B", g: "G", r: "R"}),
                       (ticks(86.5 + a, 181.0 + a, values=(400, 700)), ticks(290.4, 227.5, values=(0, 2)), {low: "d_min", mid: "midscale"}),
                       (ticks(70.4 + a, 196.8 + a, values=(2, 100), log=True), ticks(425.4, 339.8, values=(10, 150), log=True), {mtf: "all"}),
                       (tone_x, ticks(576.1, 476.1, values=(0, 4)), {tr: "R", tg: "G", tb: "B"}), notes)


def agfa_vista(film, rms, page, column, sens_y, curves, notes=""):
    """A film of the sheet for amateur films.  Bluish-green sensitivity below the chart's edge is left out by the sheet; a tuple is a curve in two pieces."""
    a, d = 184.2 * column, 0.0 if page == 5 else -0.1
    b, g, r, low, mid, mtf, tr, tg, tb = curves
    tone_y = ticks(574.7, 470.5, values=(0, 4)) if page == 5 else ticks(575.3, 471.1, values=(0, 4))
    return agfa_colour(film, AGFA_AF, "AP 70 (C-41)", rms, page,
                       (ticks(96.6 + a, 195.2 + a, values=(400, 700)), sens_y, {b: "B", g: "G", r: "R"}),
                       (ticks(96.6 + a, 195.2 + a, values=(400, 700)), ticks(298.9 + d, 233.2 + d, values=(0, 2)), {low: "d_min", mid: "midscale"}),
                       (ticks(80.1 + a, 211.7 + a, values=(2, 100), log=True), ticks(428.6 + d, 339.5 + d, values=(10, 150), log=True), {mtf: "all"}),
                       (ticks(81.3 + a, 211.4 + a, values=(-4, 1)), tone_y, {tr: "R", tg: "G", tb: "B"}), notes, above=0.5)


def agfa_rsx(speed, rms, column, curves, grid_y, notes=""):
    """A slide film of the 2004 booklet.  ``curves``: B, G, R; Y, M, C, neutral; MTF; R, G, B."""
    a = (0.0, 176.2, 351.3)[column]
    t = (0.0, 176.3, 351.3)[column]
    b, g, r, y, m, c, grey, mtf, tr, tg, tb = curves
    return agfa_colour(f"Agfachrome RSX II {speed}", AGFA_PF_2004, "AP 44 (E-6)", rms, 8,
                       (ticks(69.0 + a, 164.4 + a, values=(400, 700)), ticks(174.8, 79.5, values=(-1, 2)), {b: "B", g: "G", r: "R"}),
                       (ticks(69.0 + a, 164.4 + a, values=(400, 700)), ticks(284.0, 220.4, values=(0, 1.5)), {y: "Y", m: "M", c: "C", grey: "neutral"}),
                       (ticks(53.1 + a, 180.2 + a, values=(2, 100), log=True), ticks(*grid_y, values=(20, 100), log=True), {mtf: "all"}),
                       (ticks(79.6 + t, 129.9 + t, values=(-2, 0)), ticks(562.1, 461.4, values=(0, 4)), {tr: "R", tg: "G", tb: "B"}), notes)


REFINAL, RODINAL_25, RODINAL_50 = "Refinal", "Rodinal 1+25", "Rodinal 1+50"
AGFA_BW_NOTES = ("One tone curve, whose developer is not named: taken as Refinal at its normal time, as the granularity is. "
                 "Other times and developers have only their contrast (gamma-time chart) and an exposure index. ")


def agfapan(film, iso, rms, tone, sens, mtf, gamma, times, indices, notes="", low=(1.0, -2.0)):
    """The 1995 sheets.  ``gamma``: (frame, curves); ``times``: normal minutes of the three developers in a small tank."""
    names = (REFINAL, RODINAL_25, RODINAL_50)
    return {
        "film": film, "source": f"Agfa, Technical Data {film.removeprefix('Agfapan ')}, 1st edition, August 1995", "granularity": {"rms_x1000": rms} | AGFA_RMS,
        "developments": [dev(n, f"tone_{n.lower().replace(' 1+', '_')}", t, "20 °C, small tank" if n == REFINAL else f"{n.split()[1]}, 20 °C, small tank")
                         for n, t in zip(names, times, strict=True)],
        "exposure_index": dict(zip(names, indices, strict=True)), "notes": AGFA_BW_NOTES + notes,
        "charts": {
            "tone": TONE | {"page": 2, "at": np.round(np.arange(-4.0, 2.01, 0.1), 3), "x": (-4, 2), "y": (0, 3), "frame": (66.1, 523.8, 274.4, 629.1), "curves": {tone: str(times[0])}},
            "gamma": {"kind": "min → gamma", "page": 2, "at": np.arange(2.5, 18.1, 0.5), "x": (2, 18), "y": (0.55, 0.75), "frame": gamma[0], "curves": dict(zip(gamma[1], names, strict=True))},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "page": 2, "at": np.arange(380, 721, 5), "x_ticks": ticks(85.3, 255.0, values=(400, 700)),
                                "y_ticks": ticks(93.3, 262.9, values=low), "curves": {sens: "0.3 above fog"}},
            "mtf": {"kind": "cycles/mm → response (%)", "page": 2, "at": CYCLES, "log": True, "x_ticks": ticks(65.5, 274.8, values=(2, 100), log=True),
                    "y_ticks": ticks(462.2, 321.1, values=(10, 150), log=True), "curves": {mtf: "mtf"}},
        },
    }


SHEETS = {
    "kodachrome-25": kodachrome(25, 9, "1/25 s", 3, (-2, 2), (86.6, 135.4), (86.7, 402.8), (368.4, 191.0, 418.8), ((2, 1, 0), (6, 4, 5))),
    "kodachrome-64": kodachrome(64, 10, "1/50 s", 4, (-3, 1), (72.1, 117.5), (74.7, 386.8), (350.8, 176.9, 404.8), ((2, 0, 1), (6, 5, 4))),
    "kodachrome-200": kodachrome(200, 16, "1/100 s through a 0.20 ND filter", 5, (-3, 1), (84.1, 117.5), (86.7, 386.8), (362.8, 176.9, 404.8),
                                 ((2, 0, 1), (6, 4, 5))),
    # Kodak's intermediate films: bitmaps
    "vision-2242": {
        "film": "Kodak Vision Color Intermediate Film 5242 / 2242 / 3242", "source": "Kodak publication H-1-2242, revised March 2026", "process": "ECN-2", "gross_midscale": True, "sensitivity_above_d_min": 1.0,
        "granularity": {"rms_x1000": {"R": 3.7, "G": 2.7, "B": 3.8}, "net_density": 1.0, "aperture_um": 48},
        "notes": "The tone chart is for tungsten light, 1/50 s; its filters are not named. " + VISION_RMS + "The sheet has two dye charts. The second is, pixel for pixel, the one in "
                 "the sheet of 2254, so the first is used. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, tungsten) → Status M density", "at": np.round(np.arange(-0.45, 2.41, 0.05), 3), "page": 3, "grid": 0, "snap": (4, 5), "dark": True,
                     "x_ticks": ticks(94, 635, values=(-2, 4)), "y_ticks": ticks(603, 62, values=(0, 3)), "images": {
                "B": (0, ((231, 487), (235, 484.5), (255, 477.5), (275, 464), (295, 437.5), (315, 399.5), (335, 359.5), (375, 278.5), (415, 197.5), (455, 119.5), (475, 87.5), (491, 65))),
                "G": (0, ((231, 499), (235, 497.5), (255, 492), (275, 478), (295, 447.5), (315, 409.5), (335, 371.5), (375, 294.5), (415, 217.5), (455, 144.5), (475, 114), (495, 90.5), (504, 82))),
                "R": (0, ((231, 587.5), (235, 585.5), (255, 578.5), (275, 562), (295, 532.5), (315, 495.5), (335, 457.5), (375, 381.5), (415, 304.5), (455, 234.5), (475, 210), (495, 191), (504, 183))),
            }},
            "log_sensitivity": {"kind": "nm → log10 1/(erg/cm²), for 1.0 above D-min", "at": np.arange(400, 706, 5), "page": 5, "grid": 0, "snap": (4, 5), "dark": True,
                                "x_ticks": ticks(100, 687, values=(250, 750)), "y_ticks": ticks(506, 62, values=(-3, 1)), "images": {
                "B": (0, ((278, 170), (290, 171.5), (305, 169), (315, 166.5), (326, 164), (336, 157), (343, 149), (349, 145), (355, 151), (362, 170), (375, 252.5), (395, 376.5), (407, 433))),
                "G": (0, ((349, 411), (355, 398.5), (375, 358.5), (395, 325), (415, 310.5), (435, 284), (447, 264), (455, 259), (461, 267), (465, 281), (475, 328), (484, 390), (490, 437))),
                "R": (0, ((491, 464), (495, 453), (515, 420), (535, 401.5), (555, 386), (575, 368.5), (595, 355), (606, 344), (614, 339), (620, 347), (625, 380), (631, 421))),
            }},
            "dyes": {"kind": "nm → diffuse spectral density; each dye at a peak of 1; midscale with d_min", "at": np.arange(400, 751, 5), "page": 5, "grid": 1, "snap": (3, 5), "dark": True,
                     "x_ticks": ticks(98, 638, values=(250, 750)), "y_ticks": ticks(602, 62, values=(0, 2.5)), "images": {
                "midscale": (1, ((261, 375), (275, 323), (295, 269.5), (305, 263), (315, 267.5), (335, 301.5), (355, 330.5), (375, 314), (395, 288.5), (405, 285), (415, 289), (435, 329), (455, 401), (475, 450), (485, 457), (495, 453), (515, 433), (535, 403), (555, 381), (568, 378), (575, 381.5), (595, 403), (615, 442), (637, 491))),
                "d_min": (1, ((261, 487), (270, 477), (285, 466), (305, 461), (325, 463), (340, 465), (355, 463.5), (375, 457.5), (395, 465.5), (410, 478), (430, 487), (440, 490), (450, 500), (462, 524), (475, 543), (490, 558), (500, 567), (515, 571.5), (535, 572.5), (555, 575), (575, 576.5), (637, 576.5))),
                "Y": (1, ((261, 491), (275, 444), (295, 398), (309, 387), (315, 391), (335, 433), (355, 501), (375, 554), (395, 586), (415, 600), (435, 601), (455, 598.5), (535, 598.5), (555, 599), (637, 601))),
                "M": (1, ((261, 598.5), (275, 598.5), (295, 597), (312, 598), (325, 588), (335, 571.5), (355, 521.5), (375, 457.5), (395, 403), (408, 390), (415, 392), (435, 433), (455, 500.5), (475, 550), (495, 576.5), (515, 587.5), (535, 592.5), (555, 596.5), (575, 600), (637, 601))),
                "C": (1, ((261, 556), (275, 572), (295, 587.5), (315, 596), (335, 601.5), (355, 603), (375, 604.5), (395, 607.5), (405, 606), (415, 600), (435, 584.5), (455, 557.5), (475, 516), (495, 477.5), (515, 442.5), (535, 414), (555, 392.5), (568, 387), (575, 387.5), (595, 406.5), (615, 452), (637, 507))),
            }},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70]), "log": True, "page": 4, "grid": 0, "snap": (2, 3), "dark": True,
                    "x_ticks": ticks(90, 148, 224, 281, 342, 419, 477, values=(1, 2, 5, 10, 20, 50, 100), log=True),
                    "y_ticks": ticks(430, 376, 345, 305, 279, 251, 197, values=(10, 20, 30, 50, 70, 100, 200), log=True), "images": {
                "B": (0, ((168, 255.5), (195, 257.5), (215, 258.5), (235, 260), (255, 260.5), (295, 261), (315, 262), (335, 263.5), (355, 265.5), (375, 270.5), (395, 280), (415, 292), (435, 305), (450, 316))),
                "G": (0, ((168, 252), (195, 253), (235, 254.5), (255, 254.5), (295, 255.5), (315, 256.5), (335, 257.5), (355, 260.5), (375, 265.5), (395, 272.5), (415, 279), (435, 285.5), (450, 291))),
                "R": (0, ((168, 249.5), (195, 252), (215, 253.5), (235, 255.5), (255, 257.5), (275, 259.5), (295, 261), (315, 263), (335, 266.5), (355, 271.5), (375, 278.5), (395, 289.5), (415, 300.5), (435, 308.5), (450, 313))),
            }},
        },
    },
    "vision3-2254": {
        "film": "Kodak Vision3 Color Digital Intermediate Film 2254", "source": "Kodak publication H-1-2254, revised March 2026", "process": "ECN-2", "gross_midscale": True, "sensitivity_above_d_min": 1.0,
        "granularity": {"rms_x1000": {"R": 3.7, "G": 2.7, "B": 3.8}, "net_density": 1.0, "aperture_um": 48},
        "notes": "The tone chart is for an ARRILASER recorder. In white light the sheet expects a much slower toe, mostly in green, and more contrast, without a curve. "
                 "It has no granularity chart and calls the grain similar to 2242's, whose values are used. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, laser recorder) → Status M density", "at": np.round(np.arange(-3.7, -0.24, 0.05), 3), "page": 3, "grid": 0, "snap": (3, 6), "dark": True,
                     "x_ticks": ticks(105.5, 646, values=(-4, 0)), "y_ticks": ticks(610, 70, values=(0, 4)), "images": {
                "B": (0, ((141, 517), (155, 516), (175, 514.5), (195, 511), (215, 505.5), (235, 496), (255, 483.5), (275, 468), (295, 450.5), (335, 412.5), (375, 373.5), (415, 331.5), (455, 288.5), (495, 250), (535, 220.5), (575, 198), (612, 182))),
                "G": (0, ((141, 514), (155, 513), (175, 511.5), (195, 509.5), (215, 505.5), (235, 499), (255, 489.5), (275, 477), (295, 460.5), (335, 422.5), (375, 384.5), (415, 346.5), (455, 308.5), (495, 273.5), (535, 241), (575, 216), (612, 200.5))),
                "R": (0, ((141, 601), (155, 598.5), (175, 596), (195, 594), (215, 590), (235, 582), (255, 571.5), (275, 555.5), (295, 535.5), (335, 498.5), (375, 458.5), (415, 416.5), (455, 373.5), (495, 331.5), (535, 297.5), (575, 274), (612, 259.5))),
            }},
            "log_sensitivity": {"kind": "nm → log10 1/(erg/cm²), for 1.0 above D-min", "at": np.arange(400, 706, 5), "page": 3, "grid": 1, "snap": (4, 6), "dark": True,
                                "x_ticks": ticks(100, 688, values=(250, 750)), "y_ticks": ticks(506, 61, values=(0, 4)), "images": {
                "B": (1, ((278, 183), (285, 185), (295, 184), (315, 172), (325, 170), (335, 159), (343, 143), (349, 140), (355, 144.5), (361, 157), (375, 255.5), (395, 389.5), (406, 442))),
                "G": (1, ((371, 409), (375, 393), (383, 365), (395, 338.5), (405, 327), (415, 303.5), (424, 275), (430, 264), (435, 265.5), (445, 283), (450, 300), (454, 302), (458, 297), (462, 293), (467, 297), (472, 306), (475, 320), (480, 355), (485, 410), (489, 453))),
                "R": (1, ((489, 437), (495, 417.5), (501, 404), (515, 385), (535, 363.5), (555, 342.5), (567, 332), (578, 329.5), (585, 336), (595, 369.5), (606, 422), (615, 444.5), (618, 449))),
            }},
            "dyes": {"kind": "nm → diffuse spectral density; each dye at a peak of 1; midscale with d_min", "at": np.arange(400, 751, 5), "page": 4, "grid": 0, "snap": (3, 5), "dark": True,
                     "x_ticks": ticks(96, 637, values=(400, 750)), "y_ticks": ticks(607.5, 67.5, values=(0, 2.5)), "images": {
                "midscale": (0, ((97, 335), (115, 290.5), (135, 239.5), (145, 220), (155, 210), (165, 207.5), (175, 212), (195, 234.5), (215, 262.5), (235, 282), (245, 284), (255, 280), (275, 253.5), (283, 235), (295, 198), (302, 193), (308, 198), (315, 214.5), (335, 256.5), (345, 270), (355, 290.5), (375, 341), (395, 388), (405, 402), (415, 407), (425, 406), (435, 401), (455, 384.5), (475, 364), (495, 344), (515, 329), (535, 323), (555, 328), (575, 346), (595, 375), (615, 409), (636, 442))),
                "d_min": (0, ((97, 487), (115, 472.5), (135, 458.5), (155, 450.5), (165, 449.5), (175, 452), (195, 459), (215, 461), (235, 462.5), (255, 459), (270, 451), (280, 437), (290, 413), (298, 405), (305, 412), (315, 439), (323, 461), (332, 471), (345, 474), (355, 477), (365, 484), (375, 501), (385, 520), (395, 545), (405, 562), (415, 573), (425, 581), (435, 586), (455, 588), (475, 589), (515, 589), (555, 589.5), (595, 590.5), (615, 591), (636, 586))),
                "Y": (0, ((97, 475), (115, 441), (135, 413.5), (155, 396), (175, 389.5), (195, 395.5), (215, 424.5), (235, 462.5), (255, 494.5), (275, 509.5), (285, 509), (295, 506.5), (315, 521), (335, 536), (355, 541.5), (375, 554), (395, 572), (415, 584), (435, 588), (455, 589), (495, 590), (515, 591), (535, 592), (555, 593), (575, 594.5), (595, 595.5), (615, 596.5), (636, 594))),
                "M": (0, ((97, 565), (115, 560), (135, 552.5), (155, 551), (175, 550.5), (195, 541), (215, 523.5), (235, 495), (255, 459), (275, 423), (295, 399), (311, 389), (315, 391.5), (335, 420), (355, 454.5), (375, 497), (395, 535), (415, 558.5), (435, 571), (455, 576), (475, 578.5), (515, 580), (535, 580), (555, 581), (575, 582.5), (595, 584.5), (615, 586.5), (636, 588))),
                "C": (0, ((97, 520), (115, 528), (135, 534), (155, 539), (175, 544.5), (195, 550.5), (215, 554), (235, 556), (255, 556.5), (275, 552), (295, 537), (302, 536), (315, 539.5), (330, 542.5), (335, 541), (355, 531.5), (375, 521), (395, 509), (415, 490.5), (435, 468.5), (455, 446.5), (475, 425), (495, 408), (515, 394), (535, 389), (555, 394), (575, 409), (595, 433.5), (615, 464), (636, 494))),
            }},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80]), "log": True, "page": 5, "grid": 0, "snap": (2, 4), "dark": True,
                    "x_ticks": ticks(82, 145, 229, 292, 358, 443, 507, values=(1, 2, 5, 10, 20, 50, 100), log=True),
                    "y_ticks": ticks(310, 251, 217, 174, 145, 115, 58, values=(10, 20, 30, 50, 70, 100, 200), log=True), "images": {
                "B": (0, ((168, 121), (215, 124), (235, 125), (270, 127), (295, 123.5), (315, 124.5), (335, 127), (355, 128), (375, 131), (395, 138), (415, 148), (435, 162), (455, 184), (475, 197), (489, 203))),
                "G": (0, ((168, 117), (195, 118), (235, 120), (255, 119.5), (295, 120), (315, 121.5), (335, 122), (355, 124), (375, 126.5), (395, 129), (415, 139), (435, 150), (455, 161), (475, 167), (489, 169.5))),
                "R": (0, ((168, 117), (195, 118), (235, 120), (255, 119.5), (295, 121), (315, 122.5), (335, 127), (355, 128), (375, 133), (395, 139.5), (415, 152), (435, 163), (455, 167), (475, 171), (489, 173.5))),
            }},
        },
    },
    "kodak-2234": {
        "film": "Eastman Fine Grain Duplicating Panchromatic Negative Film 2234", "source": "Kodak publication H-1-2234, revised March 2026", "lamp_k": 3200,
        "granularity": {"rms_x1000": 4.0, "net_density": 1.0, "aperture_um": 48, "developer": "D-96"},
        "developments": [dev("D-96", "tone_d96", 8, "machine, 21 °C")],
        "notes": "Exposures are to tungsten light; its tone and sensitivity charts agree best at 3200 K. The sheet names no normal time, only a control gamma; 8 min is the middle one of its three curves (gamma 0.65). "
                 "The granularity is read off its chart where the curve is 1.0 above base and fog. ",
        "charts": {
            "tone_d96": {"kind": "log H (lux·s, tungsten) → Status M density (blue)", "at": np.round(np.arange(-1.0, 1.66, 0.05), 3), "page": 2, "grid": 2, "snap": (2, 4), "dark": True,
                         "x_ticks": ticks(97, 641, values=(-1, 3)), "y_ticks": ticks(590, 46, values=(0, 4)), "images": {
                "4": (2, ((98, 553), (115, 552), (135, 550.5), (155, 547.5), (175, 544), (195, 539.5), (215, 533), (235, 525.5), (255, 518.5), (275, 509.5), (315, 490.5), (355, 471.5), (395, 453), (435, 435.5), (463, 424.5))),
                "8": (2, ((98, 551.5), (115, 550), (135, 546.5), (155, 541), (175, 534), (195, 525), (215, 514.5), (235, 504.5), (255, 493.5), (275, 481.5), (315, 455), (355, 428), (395, 403.5), (435, 380), (463, 364))),
                "12": (2, ((98, 550), (115, 548), (135, 543), (155, 537), (175, 529.5), (195, 519.5), (215, 507.5), (235, 494.5), (255, 479.5), (275, 464.5), (315, 433), (355, 402), (395, 372.5), (435, 344.5), (463, 326))),
            }},
            "log_sensitivity": SENS | {"at": np.arange(400, 691, 5), "page": 2, "grid": 3, "snap": (4, 5), "dark": True,
                                       "x_ticks": ticks(114, 748, values=(250, 750)), "y_ticks": ticks(532, 54, values=(-3, 1)), "images": {
                "0.3 above fog": (3, ((305, 147), (315, 144.5), (323, 143.5), (335, 145.5), (355, 159), (375, 180), (395, 205), (415, 226.5), (435, 239), (442, 240), (455, 236.5), (475, 226.5), (482, 226), (490, 230), (497, 238), (515, 264.5), (535, 300), (550, 317), (565, 323), (575, 320.5), (595, 309), (615, 289), (635, 261.5), (644, 252.5), (650, 257), (655, 274.5), (664, 325), (673, 385))),
                "1.0 above fog": (3, ((305, 293.5), (315, 294), (335, 302), (355, 315), (368, 325), (375, 333), (395, 359), (415, 380), (435, 390.5), (455, 384), (475, 369.5), (484, 368), (495, 378), (515, 411.5), (535, 439), (555, 458), (568, 463), (575, 461.5), (595, 447), (615, 423), (635, 390), (645, 378), (655, 396), (662, 425), (668, 463))),
            }},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 150, 195]), "log": True, "page": 2, "grid": 0, "snap": (3, 4), "dark": True,
                    "x_ticks": ticks(108, 171.5, 255, 468, 531, 594, values=(1, 2, 5, 50, 100, 200), log=True),
                    "y_ticks": ticks(299, 240, 205.5, 162, 134.5, 104, 47, values=(10, 20, 30, 50, 70, 100, 200), log=True), "images": {
                "mtf": (0, ((192, 94), (235, 94), (275, 94.5), (295, 95.5), (335, 97.5), (355, 100), (375, 103), (395, 106.5), (415, 111.5), (435, 116.5), (455, 121.5), (475, 127.5), (495, 134.5), (515, 142), (535, 150.5), (555, 159.5), (575, 169.5), (593, 179))),
            }},
        },
    },
    "kodak-2366": {
        "film": "Kodak Fine Grain Duplicating Positive Film 2366", "source": "Kodak publication H-1-2366, revised March 2026", "lamp_k": 2850,
        "granularity": {"rms_x1000": 9, "net_density": 1.0, "aperture_um": 48, "developer": "D-96"},
        "base_density": 0.04, "net_fog": {"4": 0.01, "5": 0.01, "6.5": 0.01, "9": 0.01, "12": 0.02},
        "developments": [dev("D-96", "tone_d96", 6.5, "machine, 21 °C")],
        "notes": "Exposures are to tungsten light; its tone and sensitivity charts agree best at 2850 K. The sheet names no normal time, only a control gamma of 1.2 to 1.6; 6½ min is the middle one of its five curves (gamma 1.4). "
                 "The curves start above base and fog, which are given as numbers. ",
        "charts": {
            "tone_d96": {"kind": "log H (lux·s, tungsten) → diffuse visual density", "at": np.round(np.arange(-0.15, 2.56, 0.05), 3), "page": 2, "grid": 1, "snap": (2, 5), "dark": True,
                         "x_ticks": ticks(122.5, 824.5, values=(-1, 3)), "y_ticks": ticks(727.5, 25, values=(0, 4)), "images": {
                "4": (1, ((264, 720), (275, 716), (300, 706.5), (325, 695), (350, 682), (375, 667), (400, 651), (425, 634), (450, 617), (475, 599), (500, 579.5), (525, 557.5), (550, 532.5), (575, 504.5), (600, 475.5), (625, 446.5), (650, 417), (675, 388.5), (700, 360), (725, 332.5), (750, 307), (754, 303))),
                "5": (1, ((264, 718), (275, 714), (300, 704), (325, 690), (350, 674), (375, 657), (400, 638.5), (425, 619), (450, 597.5), (475, 574.5), (500, 549.5), (525, 522.5), (550, 493.5), (575, 463.5), (600, 432.5), (625, 400.5), (650, 368.5), (675, 338.5), (700, 309.5), (725, 281.5), (750, 254.5), (754, 250))),
                "6.5": (1, ((264, 716), (275, 712), (300, 700), (325, 685), (350, 667), (375, 647), (400, 624.5), (425, 600.5), (450, 574.5), (475, 546.5), (500, 516.5), (525, 484.5), (550, 451.5), (575, 416.5), (600, 381), (625, 345.5), (650, 310.5), (675, 277.5), (700, 244.5), (725, 213.5), (750, 181.5), (754, 177))),
                "9": (1, ((264, 714), (275, 708.5), (300, 692), (325, 674), (350, 651.5), (375, 627), (400, 600.5), (425, 572.5), (450, 541.5), (475, 507), (500, 467), (525, 425), (550, 384), (575, 343), (600, 303), (625, 266), (650, 229.5), (675, 193.5), (700, 158), (719, 131))),
                "12": (1, ((264, 713), (275, 707), (300, 689), (325, 667), (350, 643.5), (375, 616.5), (400, 585.5), (425, 552.5), (450, 517), (475, 478.5), (500, 438), (525, 393.5), (550, 347), (575, 300), (600, 253), (625, 207), (650, 161), (666, 131))),
            }},
            "log_sensitivity": SENS | {"at": np.arange(400, 541, 5), "page": 2, "grid": 2, "snap": (4, 5), "dark": True,
                                       "x_ticks": ticks(112, 753, values=(250, 750)), "y_ticks": ticks(535, 51, values=(-3, 1)), "images": {
                "0.3 above fog": (2, ((305, 140), (315, 143.5), (335, 151.5), (355, 164), (375, 180), (395, 201), (415, 228.5), (435, 270), (455, 331), (475, 395), (485, 427))),
                "1.0 above fog": (2, ((305, 233), (315, 233.5), (335, 239.5), (355, 250), (375, 266), (395, 284.5), (415, 309), (435, 346), (455, 397.5), (460, 410))),
            }},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 150, 195]), "log": True, "page": 2, "grid": 0, "snap": (3, 4), "dark": True,
                    "x_ticks": ticks(87, 151, 236.5, 300, 368, 454, 519, 582, values=(1, 2, 5, 10, 20, 50, 100, 200), log=True),
                    "y_ticks": ticks(321, 261, 226, 182, 153, 121, 64, values=(10, 20, 30, 50, 70, 100, 200), log=True), "images": {
                "mtf": (0, ((172, 124), (195, 123.5), (235, 122), (255, 122.5), (275, 123.5), (295, 124.5), (315, 125.5), (335, 126.5), (355, 128.5), (375, 129.5), (395, 132), (415, 135.5), (435, 141.5), (455, 150.5), (475, 161.5), (495, 176.5), (515, 195.5), (535, 219), (555, 247), (575, 278.5), (581, 290))),
            }},
        },
    },
    "endura-premier": {
        "film": "Kodak Professional Endura Premier Paper", "source": "Kodak Alaris publication E-4070, revised December 2017", "process": "RA-4",
        "charts": {
            "tone": {"kind": "log H (lux·s) → Status A reflection density", "page": 4, "frame": (364.7, 72.5, 549.2, 257.2), "x": (-3, 0), "y": (0, 3),
                     "at": PAPER_LOG_H, "curves": {1: "R", 2: "G", 3: "B"}},
            "log_sensitivity": SENS | {"page": 4, "frame": (350.6, 315.7, 551.1, 467.3), "y": (-2, 2), "at": np.arange(380, 746, 5),
                                       "curves": {7: "B", 8: "G", 9: "R"}},
            "dyes": {"kind": "nm → spectral density of each dye, at a peak of 1", "page": 5, "frame": (88.8, 50.6, 273.3, 234.9), "x": (400, 700),
                     "y": (0, 2.5), "at": np.arange(400, 701, 5), "curves": {3: "Y", 2: "M", 1: "C"}},
        },
    },
    "crystal-archive": {
        "film": "Fujifilm Fujicolor Crystal Archive Paper", "source": "Fujifilm bulletin AF3-198E, TMS 2012-04", "process": "RA-4",
        "notes": "The sheet has no tone curves. Its sensitivity axis runs from 0 to 1.2 without saying what it is. It is read as a logarithm, because the footnote is the "
                 "one of Fujifilm's film bulletins, whose charts are logarithmic, and the layers' heights then lie closer to Endura's. The curves' shapes don't settle it. ",
        "charts": {
            "log_sensitivity": {"kind": "nm → relative log10 1/(J/cm²), for 1.0 above D-min", "page": 3, "image": 2, "at": np.arange(405, 731, 5),
                                "x_ticks": ticks(51, 186, 320, 455, values=(400, 500, 600, 700)), "y_ticks": ticks(349, 227, 105, values=(0, 0.5, 1)),
                                "colours": {"B": (0, 0, 200), "G": (0, 255, 0), "R": (235, 0, 0)}},
            "dyes": {"kind": "nm → spectral reflection density of each dye, at a peak of 1", "page": 3, "image": 1, "at": np.arange(400, 751, 5),
                     "x_ticks": ticks(46.5, 198.5, 351, 503, values=(400, 500, 600, 700)), "y_ticks": ticks(386, 249, 111, values=(0, 0.5, 1)),
                     "colours": {"Y": (255, 255, 0), "M": (255, 0, 255), "C": (0, 255, 255)}},
        },
    },
    "vision3-500t": {
        "film": "Kodak Vision3 500T 5219", "source": "Kodak publication H-1-5219, revised March 2022", "process": "ECN-2", "light_k": 3200,
        "granularity": {"rms_x1000": {"R": 6.3, "G": 7.2, "B": 19.3}, "net_density": 1.0, "aperture_um": 48},
        "notes": "Tone, MTF and the ISO-type exposures are for 3200 K light. The marks on the tone chart's lux-seconds axis are uneven, so "
                 "only its two ends are used. The granularity is read off its chart where each curve is 1.0 above D-min. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, 3200 K) → Status M density", "at": LOG_H, "page": 3, "grid": 1, "snap": (6, 6), "dark": True,
                     "x_ticks": ticks(85.5, 652, values=(-4, 1)), "y_ticks": ticks(667, 479, 291, 101.5, values=(0, 1, 2, 3)), "images": {
                "B": (1, ((90, 509), (120, 508), (148, 506), (190, 494), (226, 479), (260, 452), (300, 419), (370, 358), (440, 296), (500, 243),
                          (550, 203), (597, 173), (648, 151))),
                "G": (1, ((90, 558), (120, 557), (155, 552), (200, 538), (240, 514), (300, 461), (370, 399), (440, 337), (500, 285), (550, 245),
                          (600, 210), (648, 186))),
                "R": (1, ((90, 632), (125, 630), (155, 627), (200, 613), (245, 590), (300, 549), (370, 496), (440, 444), (500, 399), (550, 366),
                          (600, 337), (648, 318)))}},
            "log_sensitivity": SENS | {"at": np.arange(375, 681, 5), "page": 4, "grid": 0, "snap": (6, 6), "dark": True,
                                       "x_ticks": ticks(111, 751, values=(250, 750)), "y_ticks": ticks(559, 75.5, values=(0, 4)), "images": {
                "B": (0, ((265, 255), (280, 211), (295, 180), (307, 172), (325, 175), (345, 178), (367, 188), (391, 190), (410, 222), (432, 285),
                          (455, 383), (469, 475))),
                "G": (0, ((368, 434), (380, 421), (392, 411), (405, 368), (420, 315), (432, 287), (450, 267), (470, 248), (495, 222), (515, 243),
                          (533, 268), (542, 320), (552, 410), (559, 469))),
                "R": (0, ((444, 486), (455, 473), (469, 467), (482, 478), (492, 486), (506, 452), (520, 422), (533, 375), (545, 320), (560, 295),
                          (586, 267), (597, 271), (607, 272), (616, 264), (626, 262), (636, 266), (648, 300), (661, 353)))}},
            "dyes": {"kind": "nm → diffuse spectral density; each dye at a peak of 1; midscale above d_min", "at": np.arange(400, 796, 5), "page": 4,
                     "grid": 2, "snap": (6, 6), "dark": True, "x_ticks": ticks(97, 661.5, values=(400, 800)),
                     "y_ticks": ticks(645, 79.5, values=(-0.2, 1.8)), "images": {
                "midscale": (2, ((97, 278), (120, 200), (138, 143), (156, 122), (180, 139), (205, 174), (226, 201), (238, 197), (252, 184), (268, 192),
                                 (280, 194), (294, 190), (310, 209), (330, 248), (351, 292), (365, 340), (378, 367), (391, 373), (408, 360),
                                 (435, 356), (460, 342), (494, 328), (530, 341), (570, 394), (610, 466), (658, 531))),
                "d_min": (2, ((97, 421), (110, 398), (130, 366), (156, 344), (180, 353), (205, 367), (226, 386), (240, 385), (250, 382), (262, 402),
                              (280, 432), (300, 439), (325, 441), (345, 436), (352, 442), (365, 476), (380, 508), (394, 519), (408, 520), (425, 532),
                              (440, 543), (470, 547), (520, 551), (600, 561), (654, 569))),
                "Y": (2, ((97, 452), (110, 400), (130, 335), (145, 312), (162, 304), (178, 318), (200, 376), (230, 470), (250, 517), (270, 537),
                          (300, 554), (340, 574), (380, 585), (430, 588), (520, 590), (658, 588))),
                "M": (2, ((97, 594), (120, 597), (138, 593), (158, 600), (175, 588), (200, 535), (230, 440), (255, 360), (275, 318), (292, 305),
                          (310, 324), (330, 390), (352, 478), (370, 520), (395, 548), (420, 562), (450, 569), (530, 575), (600, 581), (658, 586))),
                "C": (2, ((97, 532), (125, 558), (150, 575), (175, 583), (205, 585), (240, 582), (275, 572), (310, 551), (350, 516), (380, 464),
                          (410, 398), (440, 346), (470, 312), (499, 305), (525, 316), (550, 344), (580, 396), (610, 452), (640, 515), (658, 545)))}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 78]), "log": True, "page": 3, "grid": 2,
                    "snap": (4, 6), "dark": True, "x_ticks": ticks(102, 723, values=(1, 600), log=True),
                    "y_ticks": ticks(548, 78, values=(1, 200), log=True), "images": {
                "R": (2, ((192, 136), (250, 135), (330, 134), (370, 134), (393, 136), (430, 152), (480, 186), (526, 223))),
                "G": (2, ((192, 137), (270, 135), (340, 134), (370, 136), (393, 141), (430, 160), (480, 194), (500, 214), (526, 246))),
                "B": (2, ((192, 138), (270, 136), (310, 138), (340, 144), (376, 153), (400, 163), (440, 195), (480, 238), (505, 268), (526, 299)))}},
        },
    },
    "hp5-plus": {
        "film": "Ilford HP5 Plus, 35 mm", "source": "Harman technology, HP5 Plus technical information, November 2018",
        "developments": [dev("ILFOTEC HC", "tone_ilfotec_hc", 6.5, "1+31, 20 °C, intermittent agitation")],
        "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. The spectrogram was made with 2850 K light; its scale of "
                 "0.5 and 1.0 is read as log10 units. ",
        "charts": {
            "tone_ilfotec_hc": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.05, 4.11, 0.1), 3), "page": 5, "grid": 0,
                                "snap": (5, 7), "dark": True, "x_ticks": ticks(98, 369, values=(1, 4)), "y_ticks": ticks(276, 187, 98, values=(0, 1, 2)), "images": {
                "6.5": (0, ((11, 260), (50, 260), (80, 256), (100, 251), (125, 242), (150, 230), (188, 204), (235, 174), (279, 148), (325, 117),
                            (378, 86)))}},
            "spectrogram": {"kind": "nm → log10 sensitivity to 2850 K light", "at": np.arange(360, 656, 5), "page": 1, "grid": 2, "snap": (5, 7), "dark": True,
                            "x_ticks": ticks(73, 130.5, 188, 245, 302, 360, values=(400, 450, 500, 550, 600, 650)),
                            "y_ticks": ticks(129.5, 73, values=(0.5, 1)), "images": {
                "35 mm": (2, ((20, 185), (40, 150), (60, 122), (75, 107), (95, 99), (120, 94), (145, 92), (170, 94), (190, 97), (210, 94), (235, 84),
                              (258, 76), (275, 74), (288, 78), (300, 82), (315, 82), (332, 80), (340, 90), (350, 140), (360, 172), (366, 183)))}},
        },
    },
    "multigrade-iv-rc": {
        "film": "Ilford Multigrade IV RC", "source": "Ilford fact sheet Multigrade IV RC, December 2001", "process": "Multigrade developer 1+9, 1 min, 20 °C",
        "iso_range": {"00": 180, "0": 160, "1": 130, "2": 110, "3": 90, "4": 60, "5": 40, "none": 110},
        "iso_speed": {"00": 200, "0": 200, "1": 200, "2": 200, "3": 200, "4": 100, "5": 100, "none": 500},
        "notes": "Exposures are relative. The curves are named after the filter; those for 4 and 5 stand in a chart of their own.",
        "charts": {
            "tone": {"kind": "relative log H → reflection density", "page": 2, "frame": (311.8, 325.5, 496.0, 427.5), "x": (0, 4.5), "y": (0, 2.5),
                     "at": np.round(np.arange(1.5, 4.36, 0.05), 3), "curves": {9: "00", 8: "0", 5: "1", 7: "2", 6: "3"}},
            "tone_hard": {"kind": "relative log H → reflection density", "page": 2, "frame": (312.0, 470.0, 496.3, 572.1), "x": (0, 4.5), "y": (0, 2.5),
                          "at": np.round(np.arange(2.0, 4.36, 0.05), 3), "curves": {"32/0-6": "5", "32/7-12": "4"}},
            "log_sensitivity": {"kind": "nm → relative log10 1/energy, unfiltered, for three densities", "page": 1, "at": np.arange(390, 561, 5),
                                "x_ticks": ticks(323.9, 378.1, 432.7, 486.7, values=(400, 450, 500, 550)),
                                "y_ticks": ticks(705.2, 672.3, 639.9, values=(1, 2, 3)), "curves": {0: "0.5", 1: "1.0", 2: "1.5"}},
        },
    },
    "velvia-100": {
        "film": "Fujichrome Velvia 100 Professional [RVP100]", "source": "Fujifilm product information bulletin for Velvia 100 [RVP100]", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 8, "gross_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES,
        "charts": {
            "tone": A_TONE | {"page": 8, "x_ticks": ticks(107.6, 151.6, 194.8, 238.3, 281.8, values=(-3, -2, -1, 0, 1)),
                              "y_ticks": ticks(347.5, 304.6, 261.1, 217.7, 174.2, values=(0, 1, 2, 3, 4)), "curves": {163: "R", 162: "G", 164: "B"}},
            "log_sensitivity": FUJI_SENS | {"page": 8, "x_ticks": ticks(347.1, 405.7, 463.8, 521.8, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(320.4, 262.8, 205.1, values=(-1, 0, 1)), "curves": {322: "B", 323: "G", 324: "R"}},
            "dyes": FUJI_DYES | {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(400, 711, 5), "page": 8,
                                 "x_ticks": ticks(345.0, 404.4, 463.3, 522.2, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(596.8, 537.3, 477.7, values=(0, 0.5, 1)), "curves": {13: "Y", 14: "M", 15: "C"}},
            "mtf": FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 98]), "page": 8,
                               "x_ticks": ticks(85.8, 145.8, 170.9, 197.1, 229.8, 255.2, 281.3, values=MTF_AXIS, log=True),
                               "y_ticks": ticks(447.8, 462.4, 474.2, 486.0, 502.8, 517.0, 541.1, 552.9, 564.9, 581.2, 595.2, values=MTF_Y, log=True),
                               "curves": {525: "all"}},
        },
    },
    "vision3-250d": {
        "film": "Kodak Vision3 250D 5207", "source": "Kodak publication H-1-5207", "process": "ECN-2",
        "granularity": {"rms_x1000": {"R": 5.4, "G": 6.3, "B": 13.3}, "net_density": 1.0, "aperture_um": 48},
        "notes": "The granularity is read off its chart where each curve is 1.0 above D-min. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, daylight) → Status M density", "at": np.round(np.arange(-3.6, 1.11, 0.1), 3), "page": 3, "grid": 1, "snap": (6, 6), "dark": True,
                "x_ticks": ticks(90.5, 631, values=(-3.7, 1.1)),
                "y_ticks": ticks(639.5, 459.5, 279.5, 99, values=(0, 1, 2, 3)), "images": {
                "B": (1, ((92.5, 487.5), (125, 486.5), (150, 485.5), (175, 479), (200, 471), (225, 459), (250, 440), (280, 413.5), (310, 389.5), (360, 345.5), (400, 310), (450, 267), (500, 224.5), (550, 187), (575, 170.5), (600, 159), (630, 147.5))),
                "G": (1, ((92.5, 536), (125, 534.5), (150, 531.5), (175, 525), (207.5, 513.5), (240, 493.5), (265, 472.5), (293, 448), (360, 386.5), (400, 351.5), (450, 307), (500, 262.5), (550, 224.5), (575, 206.5), (600, 193), (630, 180))),
                "R": (1, ((92.5, 608), (125, 606.5), (150, 604), (175, 598), (207.5, 587), (240, 570), (265, 552), (293, 532), (360, 480), (400, 450), (450, 412), (500, 374.5), (550, 343), (575, 328.5), (600, 318), (630, 308))),
            }},
            "log_sensitivity": {"kind": "nm → log10 1/(erg/cm²), for 0.2 above D-min", "at": np.arange(360, 701, 5), "page": 4, "grid": 0, "snap": (6, 6), "dark": True,
                "x_ticks": ticks(105.8, 693.2, values=(250, 750)),
                "y_ticks": ticks(602.6, 158.4, values=(0, 4)), "images": {
                "B": (0, ((235.3, 433.2), (247.4, 414.7), (257.9, 383.2), (271.1, 363.2), (280, 343.2), (286.8, 337.4), (305.3, 341.6), (326.3, 334.2), (342.1, 341.1), (353.7, 333.2), (361.6, 326.3), (368.4, 335.8), (376.3, 365.8), (386.8, 439.5), (398.9, 493.7), (410.5, 538.4), (422.6, 593.2))),
                "G": (0, ((282.6, 532.6), (305.3, 548.4), (329.5, 564.2), (341.1, 557.9), (352.6, 542.1), (362.1, 538.4), (371.1, 518.4), (377.9, 486.8), (386.8, 439.5), (394.7, 410.5), (402.6, 394.7), (431.6, 363.2), (450, 342.1), (458.4, 334.7), (468.4, 343.2), (481.6, 357.9), (492.1, 376.3), (498.4, 413.2), (505.3, 463.2), (511.6, 518.4), (516.8, 564.7))),
                "R": (0, ((435.8, 596.8), (444.7, 599.5), (451.6, 597.4), (458.9, 590.5), (470, 567.4), (481.6, 544.7), (489.5, 500), (497.4, 455.3), (506.8, 415.8), (518.4, 392.1), (531.6, 371.1), (541.1, 359.5), (551.6, 356.8), (563.2, 348.9), (574.7, 338.9), (581.6, 337.4), (586.8, 340.5), (592.1, 353.7), (600, 381.6), (610.5, 423.7), (621.1, 463.2), (626.3, 502.6), (630.5, 547.4), (634.2, 584.2))),
            }},
            "dyes": {"kind": "nm → diffuse spectral density; each dye at a peak of 1; midscale above d_min", "at": np.arange(400, 791, 5), "page": 4, "grid": 2, "snap": (6, 6), "dark": True,
                "x_ticks": ticks(105.8, 645.8, values=(400, 800)),
                "y_ticks": ticks(669.5, 130, values=(-0.2, 1.8)), "images": {
                "midscale": (2, ((105.8, 317.4), (118.4, 273.7), (134.2, 226.3), (147.4, 200.5), (162.1, 191.1), (174.7, 197.9), (187.9, 214.2), (202.6, 228.4), (214.7, 244.2), (226.3, 271.1), (239.5, 281.1), (247.4, 273.2), (255.3, 267.4), (268.4, 272.6), (281.6, 277.9), (294.7, 277.4), (310.5, 292.1), (328.9, 327.9), (350, 373.2), (363.2, 410.5), (376.3, 435.8), (386.8, 441.1), (402.6, 432.1), (415.8, 424.2), (428.9, 420), (447.4, 406.3), (465.8, 395.8), (486.8, 392.1), (510.5, 398.4), (534.2, 419.5), (563.2, 460.5), (586.8, 497.4), (610.5, 534.2), (645.8, 568.9))),
                "d_min": (2, ((105.8, 440), (118.4, 420), (134.2, 393.7), (150, 380), (162.1, 375.3), (173.7, 380), (186.8, 391.6), (202.6, 392.1), (213.2, 397.4), (223.7, 418.4), (239.5, 434.2), (253.7, 427.9), (265.8, 442.1), (278.9, 463.2), (297.4, 471.6), (313.2, 474.2), (328.9, 473.7), (342.1, 476.3), (351.6, 489.5), (363.2, 518.4), (376.3, 542.1), (386.8, 551.6), (405.3, 553.2), (431.6, 560), (452.6, 559.5), (484.2, 558.4), (518.4, 560), (547.4, 564.7), (578.9, 573.7), (631.6, 587.4))),
                "Y": (2, ((105.8, 482.6), (118.4, 436.8), (134.2, 386.8), (150, 355.3), (167.4, 344.2), (181.6, 355.3), (194.7, 381.6), (210.5, 434.2), (228.9, 500), (247.4, 547.4), (268.4, 574.7), (289.5, 593.7), (315.8, 603.2), (347.4, 610.5), (389.5, 614.7), (447.4, 616.8), (500, 616.8), (578.9, 614.7), (631.6, 614.7))),
                "M": (2, ((105.8, 616.8), (128.9, 618.4), (146.3, 614.7), (165.8, 621.6), (181.6, 612.6), (200, 584.2), (215.8, 542.1), (231.6, 493.7), (247.4, 442.1), (263.2, 394.7), (278.9, 357.9), (293.2, 345.8), (305.3, 356.8), (320, 397.4), (339.5, 471.1), (357.9, 526.3), (376.3, 557.9), (394.7, 575.3), (421.1, 588.4), (457.9, 594.2), (500, 596.8), (552.6, 602.6), (600, 608.4), (645.8, 612.1))),
                "C": (2, ((105.8, 555.8), (126.3, 574.7), (152.6, 592.6), (178.9, 602.6), (210.5, 607.4), (242.1, 607.9), (271.1, 605.3), (294.7, 594.7), (315.8, 580), (336.8, 563.2), (357.9, 531.6), (373.7, 498.9), (394.7, 457.9), (415.8, 417.4), (442.1, 378.9), (465.8, 355.3), (488.4, 345.8), (507.9, 352.6), (531.6, 386.8), (557.9, 442.1), (584.2, 494.7), (610.5, 536.8), (645.8, 581.6))),
            }},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 78]), "page": 3, "grid": 2, "snap": (3, 6), "dark": True, "log": True,
                "x_ticks": ticks(94, 688, values=(1, 600), log=True),
                "y_ticks": ticks(521, 72.5, values=(1, 200), log=True), "images": {
                "R": (2, ((180, 132), (250, 131), (280, 131.5), (307.5, 134), (330, 137), (350, 143.5), (372, 153.5), (400, 170.5), (420, 188.5), (457, 231.5), (480, 259), (500.5, 285))),
                "G": (2, ((180, 130), (250, 130.5), (300, 130.5), (340, 132), (372, 136.5), (400, 148.5), (430, 168), (457, 187.5), (480, 203.5), (500.5, 216.5))),
                "B": (2, ((180, 128), (250, 130.5), (280, 129.5), (307.5, 127.5), (340, 128), (372, 130.5), (390, 136.5), (410, 146.5), (435, 157), (457, 170.5), (480, 192), (500.5, 214))),
            }},
        },
    },
    "acros-100-ii": {
        "film": "Fujifilm Neopan 100 Acros II", "source": "Fujifilm product information bulletin AF3-0258E, February 2020",
        "granularity": {"rms_x1000": 7, "net_density": 1.0, "aperture_um": 48, "developer": "Microfine"},
        "developments": [dev("D-76", "tone_d76", 7.25, "small tank, 20 °C"), dev("Microfine", "tone_microfine", 10, "small tank, 20 °C")],
        "notes": "The spectrogram was made with 5400 K light. The sheet has no MTF chart. ",
        "charts": {
            "tone_d76": {"kind": "log H (lux·s) → diffuse density", "at": np.round(np.arange(-3.2, 0.51, 0.1), 3), "page": 3, "grid": 9, "snap": (5, 6), "dark": True,
                "x_ticks": ticks(125.6, 880, values=(-4, 1)),
                "y_ticks": ticks(555, 101.2, values=(0, 3)), "images": {
                "4": (9, ((234.4, 534.4), (300, 534.4), (350, 533.8), (387.5, 530.6), (406.2, 526.2), (426.9, 518.8), (468.8, 502.5), (501.9, 490), (543.8, 469.4), (578.1, 448.8), (615.6, 426.9), (653.8, 406.2), (690.6, 385), (729.4, 363.8), (771.9, 340), (812.5, 316.9))),
                "7": (9, ((234.4, 533.8), (300, 533.1), (350, 530), (378.1, 523.8), (400, 515), (426.9, 503.1), (468.8, 484.4), (501.9, 466.2), (543.8, 444.4), (578.1, 423.8), (615.6, 401.2), (653.8, 373.1), (690.6, 345.6), (729.4, 316.2), (768.8, 285), (804.4, 255.6))),
                "10": (9, ((234.4, 532.5), (300, 531.2), (350, 528.1), (378.1, 519.4), (400, 507.5), (426.9, 491.9), (468.8, 468.8), (501.9, 447.5), (543.8, 420), (578.1, 395.6), (615.6, 362.5), (653.8, 329.4), (690.6, 296.2), (729.4, 260.6), (765.6, 226.9), (800.6, 192.5))),
            }},
            "tone_microfine": {"kind": "log H (lux·s) → diffuse density", "at": np.round(np.arange(-3.0, 0.51, 0.1), 3), "page": 3, "grid": 10, "snap": (5, 6), "dark": True,
                "x_ticks": ticks(108.1, 864.4, values=(-4, 1)),
                "y_ticks": ticks(555, 101.2, values=(0, 3)), "images": {
                "5": (10, ((253.1, 536.9), (343.8, 535.6), (387.5, 534.4), (418.8, 532.5), (450, 527.5), (486.2, 520), (525, 510.6), (561.2, 501.2), (600, 486.9), (636.9, 473.8), (675, 458.1), (712.5, 443.8), (756.2, 425.6), (800, 408.1))),
                "10": (10, ((253.1, 536.2), (312.5, 535.6), (343.8, 533.1), (375, 528.8), (393.8, 523.8), (410.6, 516.9), (450, 498.1), (486.2, 479.4), (525, 458.8), (561.2, 439.4), (600, 415.6), (636.9, 395), (675, 373.1), (712.5, 351.2), (756.2, 325.6), (803.8, 299.4))),
                "15": (10, ((253.1, 535.6), (312.5, 534.4), (343.8, 531.2), (365.6, 525.6), (387.5, 518.1), (410.6, 506.2), (450, 483.8), (486.2, 463.1), (525, 440.6), (561.2, 417.5), (600, 391.9), (636.9, 366.2), (675, 339.4), (712.5, 312.5), (756.2, 280), (801.9, 248.1))),
                "20": (10, ((253.1, 534.4), (312.5, 533.1), (343.8, 529.4), (365.6, 522.5), (387.5, 511.2), (410.6, 495.6), (450, 465.6), (486.2, 438.8), (525, 410), (561.2, 380.6), (600, 350), (636.9, 320.6), (675, 289.4), (712.5, 260), (756.2, 223.8), (801.9, 185.6))),
            }},
            "spectrogram": {"kind": "nm → relative log10 sensitivity to 5400 K light", "at": np.arange(400, 666, 5), "page": 3, "grid": 8, "snap": (5, 6), "dark": True,
                "x_ticks": ticks(130.6, 341.9, 553.1, 764.4, values=(400, 500, 600, 700)),
                "y_ticks": ticks(477.5, 270, values=(0, 1)), "images": {
                "135": (8, ((132.5, 415.6), (165.6, 411.2), (196.9, 400), (225, 396.9), (275, 400.6), (306.2, 412.5), (325, 425), (340.6, 427.5), (362.5, 413.8), (387.5, 393.8), (425, 370), (448.8, 361.2), (459.4, 360.6), (484.4, 347.5), (511.2, 338.8), (531.2, 348.1), (553.1, 364.4), (578.1, 375.6), (593.8, 370.6), (605, 358.1), (615.6, 358.8), (629.4, 383.1), (638.8, 370), (650, 367.5), (658.1, 375), (660, 406.2), (663.8, 453.1), (668.8, 500), (683.1, 556.2))),
            }},
        },
    },
    "delta-3200": {
        "film": "Ilford Delta 3200 Professional, 35 mm", "source": "Harman technology, Delta 3200 Professional technical information, June 2025",
        "developments": [dev("ILFOTEC DD-X", "tone_ddx", 9.5, "1+4, 20 °C"), dev("Microphen", "tone_microphen", 9, "stock, 20 °C")],
        "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. The spectrogram was made with 2856 K light; its scale of "
                 "0.5 and 1.0 is read as log10 units. The normal times are those for EI 3200. ",
        "charts": {
            "tone_ddx": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.05, 4.31, 0.1), 3), "page": 5, "grid": 2, "snap": (3, 7), "dark": True,
                "x_ticks": ticks(114.6, 224.6, 334.6, 443.3, values=(1, 2, 3, 4)),
                "y_ticks": ticks(334.2, 226.2, 118.3, values=(0, 1, 2)), "images": {
                "7": (2, ((8.3, 304.2), (45.8, 304.2), (66.7, 300.8), (85.4, 295.8), (100, 290.4), (114.6, 284.2), (141.7, 268.8), (169.6, 252.9), (195.8, 239.2), (224.6, 225.4), (252.1, 211.7), (280, 198.3), (308.3, 186.7), (334.6, 175.8), (362.5, 164.2), (389.6, 155.4), (416.7, 148.3), (443.3, 142.9), (470.8, 137.9))),
                "9": (2, ((8.3, 302.5), (45.8, 302.1), (66.7, 297.5), (85.4, 291.7), (100, 284.2), (114.6, 275.4), (141.7, 257.1), (169.6, 239.2), (195.8, 222.1), (224.6, 205), (252.1, 190.4), (280, 176.2), (308.3, 164.2), (334.6, 153.3), (362.5, 143.3), (389.6, 133.8), (416.7, 126.7), (443.3, 121.2), (468.3, 116.7))),
                "12": (2, ((8.3, 300.4), (45.8, 297.5), (66.7, 292.5), (85.4, 283.8), (100, 275), (114.6, 265), (141.7, 241.7), (169.6, 218.8), (195.8, 198.3), (224.6, 178.3), (252.1, 161.7), (280, 147.9), (308.3, 135), (334.6, 125), (362.5, 114.2), (389.6, 105.4), (416.7, 97.5), (443.3, 92.9), (468.3, 90))),
                "16": (2, ((8.3, 298.8), (45.8, 295.8), (66.7, 290.4), (85.4, 280.8), (100, 270.8), (114.6, 258.3), (141.7, 231.2), (169.6, 204.2), (195.8, 181.2), (224.6, 160), (252.1, 145), (280, 131.2), (308.3, 117.5), (334.6, 107.5), (362.5, 95.8), (389.6, 87.5), (416.7, 80.8), (443.3, 75.4), (468.3, 72.1))),
            }},
            "tone_microphen": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.05, 4.31, 0.1), 3), "page": 5, "grid": 3, "snap": (3, 7), "dark": True,
                "x_ticks": ticks(113.3, 223.3, 333.3, 442.1, values=(1, 2, 3, 4)),
                "y_ticks": ticks(335.8, 227.9, 120.4, values=(0, 1, 2)), "images": {
                "7": (3, ((8.3, 308.8), (33.3, 308.3), (58.3, 305.8), (83.3, 299.6), (100, 292.5), (113.3, 285), (141.7, 268.8), (168.3, 252.1), (195.8, 235), (223.3, 219.2), (250, 205), (278.3, 190.4), (308.3, 177.9), (333.3, 167.1), (362.5, 155.4), (388.3, 147.1), (416.7, 138.8), (442.1, 132.1), (470, 127.5))),
                "9": (3, ((8.3, 306.7), (33.3, 305.8), (58.3, 302.5), (83.3, 294.6), (100, 286.2), (113.3, 276.2), (141.7, 255.8), (168.3, 236.2), (195.8, 217.9), (223.3, 201.2), (250, 186.2), (278.3, 172.1), (308.3, 159.6), (333.3, 148.3), (362.5, 137.1), (388.3, 128.3), (416.7, 119.2), (442.1, 112.5), (470, 107.1))),
                "12": (3, ((8.3, 302.5), (33.3, 301.7), (58.3, 297.5), (83.3, 288.3), (100, 276.7), (113.3, 265), (141.7, 242.1), (168.3, 218.8), (195.8, 197.9), (223.3, 179.6), (250, 165.4), (278.3, 151.2), (308.3, 138.3), (333.3, 127.5), (362.5, 117.1), (388.3, 108.3), (416.7, 100.8), (442.1, 95.4), (470, 90.8))),
                "16": (3, ((8.3, 299.2), (33.3, 297.9), (58.3, 292.9), (83.3, 282.1), (100, 270), (113.3, 257.1), (141.7, 228.3), (168.3, 202.9), (195.8, 178.3), (223.3, 159.6), (250, 145), (278.3, 130.8), (308.3, 118.3), (333.3, 108.3), (362.5, 97.9), (388.3, 88.8), (416.7, 81.2), (442.1, 75.8), (470, 71.2))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 2856 K light", "at": np.arange(360, 696, 5), "page": 1, "grid": 1, "snap": (4, 7), "dark": True,
                "x_ticks": ticks(77.1, 138.1, 198.8, 259.2, 320, 380.4, values=(400, 450, 500, 550, 600, 650)),
                "y_ticks": ticks(115.8, 54.6, values=(0.5, 1)), "images": {
                "35 mm": (1, ((22.9, 190.8), (39.6, 150.8), (52.1, 114.6), (62.5, 97.9), (77.1, 85.8), (100, 75.4), (125, 70.8), (156.2, 68.8), (183.3, 75.4), (210.4, 79.2), (225, 77.1), (250, 64.6), (266.7, 60.4), (291.7, 57.9), (320.8, 60.8), (362.5, 62.1), (385.4, 60), (400, 62.5), (408.3, 70), (416.7, 89.6), (422.9, 116.7), (431.2, 156.2), (438.3, 189.2))),
            }},
        },
    },
    "fp4-plus": {
        "film": "Ilford FP4 Plus", "source": "Harman technology, FP4 Plus technical information, November 2018",
        "developments": [dev("ILFOTEC HC", "tone_ilfotec_hc", 8, "1+31, 20 °C, intermittent agitation")],
        "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. The spectrogram was made with 2850 K light; its scale of "
                 "0.5 and 1.0 is read as log10 units. The tone curve is for roll film; the sheet calls it representative of 35 mm and sheet film. ",
        "charts": {
            "tone_ilfotec_hc": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.1, 4.11, 0.1), 3), "page": 5, "grid": 0, "snap": (4, 7), "dark": True,
                "x_ticks": ticks(95, 181, 267, 353, values=(1, 2, 3, 4)), "y_ticks": ticks(263, 178.5, 94, values=(0, 1, 2)), "images": {
                "8": (0, ((16, 255), (50, 255), (78, 255), (95, 253), (110, 249), (138, 236), (160, 223), (180, 211), (205, 192), (224, 177), (245, 158), (268, 140),
                          (290, 125), (311, 114), (330, 107), (350, 105), (364, 105))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 2850 K light", "at": np.arange(370, 666, 5), "page": 1, "grid": 2, "snap": (4, 7), "dark": True,
                "x_ticks": ticks(66, 120.5, 175, 230, 284.5, 339, values=(400, 450, 500, 550, 600, 650)), "y_ticks": ticks(108.5, 54, values=(0.5, 1)), "images": {
                "roll film": (2, ((29, 174), (36, 155), (50, 138), (66, 121), (80, 115), (92, 112), (108, 103), (120, 95), (135, 90.5), (150, 90), (165, 91.5), (185, 94),
                                  (198, 88), (213, 82.5), (228, 82), (245, 74), (262, 64), (276, 59), (290, 57), (304, 61), (319, 62), (328, 83), (340, 117), (356, 174))),
            }},
        },
    },
    "ferrania-p30": ferrania("P30", 1, {
        "image": 2, "x_ticks": ticks(125, 235.5, 346.5, 457, values=5 * WEDGE * np.arange(1, 5)), "y_ticks": ticks(261.5, 46.5, values=(0, 2)),
        "colours": {"8": (255, 0, 0)}}, {
        "strip": 1, "at": np.arange(385, 666, 5), "nm_ticks": ((81, 400), (335.7, 650)), "base_line": ((50, 109.3), (353.3, 107)), "bands": (3.5, 7.45, 6), "clear": (60, 66)},
        "The sheet's 'P 30 new'; the curve of an older P30, a good stop slower, is not used. The XTOL curve is from another test, with absolute exposures and densities."),
    "ferrania-p33": ferrania("P33", 1, {
        "image": 3, "x_ticks": ticks(123.5, 234.5, 345.5, 457, values=5 * WEDGE * np.arange(1, 5)), "y_ticks": ticks(262.5, 44, values=(0, 2)),
        "colours": {"8": (255, 0, 0)}}, {
        "strip": 0, "at": np.arange(385, 651, 5), "nm_ticks": ((88.7, 400), (339.7, 650)), "base_line": ((43.3, 137.3), (343.3, 139)), "bands": (4.5, 8.6, 8), "clear": (74, 80)}),
    "ferrania-orto": ferrania("Orto", 2, {
        "image": 3, "x_ticks": ticks(283.5, 537.5, 794, 1048, values=5 * WEDGE * np.arange(1, 5)), "y_ticks": ticks(548.5, 87, values=(0, 2.5)),
        "colours": {"8": (255, 0, 255)}, "skip": ((0, 0, 1082, 80),)}, {
        "strip": 0, "at": np.arange(385, 576, 5), "nm_ticks": ((87.3, 400), (399.3, 550)), "base_line": ((36.7, 231.7), (443.3, 237.3)), "bands": (9, 17.2, 6), "clear": (106, 116)},
        "The sheet's own number for the emulsion is 249."),
    "polaroid-669": {
        "film": "Polaroid T-669 (also T-88, T-108, T-559, T-59, T-809)", "source": "Polaroid film data sheet, T-669 family", "process": "60 s at 21 °C",
        "resolution_lp_mm": 9, "notes": INSTANT_NOTES + "It has no MTF chart either.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (265.2, 218.5, 527.3, 472.7), "legend": (420, 230, 530, 285), "strokes": {"R": RED, "G": GREEN, "B": BLUE}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (348.2, 234.2, 538.9, 378.7), "x": (350, 700), "y": (-1, 3), "legend": (505, 220, 575, 265),
                                               "strokes": {"R": RED, "G": GREEN, "B": BLUE}},
        },
    },
    "polaroid-690": {
        "film": "Polaroid 690", "source": "Polaroid film data sheet, 690", "process": "90 s at 21 to 35 °C",
        "notes": INSTANT_NOTES + "It has no MTF chart and no resolution either. The sensitivities are from the chart of action spectra; the other one, with a linear scale, puts "
                 "the peak for red at 636 nm instead of 650 nm.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "image": 1, "x_ticks": ticks(21, 843, values=(-3, 0)), "y_ticks": ticks(441, 9, values=(0, 3)),
                                    "colours": {"R": (255, 0, 0), "G": (0, 144, 0), "B": (0, 0, 255)}, "columns": (21, 844)},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (73.4, 475.1, 235.6, 605.9), "legend": (205, 440, 265, 487), "strokes": {"R": RED, "G": GREEN, "B": BLUE},
                "x_ticks": ticks(77.6, 102.3, 127.0, 151.7, 174.2, 196.6, 225.8, values=(350, 400, 450, 500, 550, 600, 650)),
                "y_ticks": ticks(605.9, 581.7, 555.3, 532.4, 509.5, 484.5, values=(-1, -0.5, 0, 0.5, 1, 1.5))},
        },
    },
    "polaroid-600": {
        "film": "Polaroid T-600", "source": "Polaroid film data sheet, T-600 family", "process": "about 3 min at 21 °C",
        "resolution_lp_mm": [7, 10], "notes": INSTANT_NOTES,
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (267.0, 227.3, 525.2, 506.6), "y_ticks": ticks(506.6, 409.6, 313.6, values=(0, 1, 2)), "legend": (420, 230, 530, 305),
                                    "strokes": {"R": RED, "G": GREEN, "B": BLUE}},
            "log_sensitivity": INSTANT_SENS | {"page": 4, "frame": (73.1, 214.8, 284.2, 376.9), "legend": (240, 200, 310, 243), "strokes": {"R": RED, "G": GREEN, "B": BLUE},
                "x_ticks": ticks(73.1, 103.2, 132.5, 163.6, 193.7, 223.8, 254.9, 284.2, values=(350, 400, 450, 500, 550, 600, 650, 700)),
                "y_ticks": ticks(376.9, 337.9, 295.9, 256.3, 214.8, values=(-1, 0, 1, 2, 3))},
            "mtf": INSTANT_MTF | {"at": np.round(np.arange(0.1, 3.11, 0.2), 3), "page": 3, "frame": (72.6, 499.7, 322.6, 674.5), "x": (0, 3.5), "y": (0, 100), "strokes": {"all": BLUE}},
        },
    },
    "polaroid-667": {
        "film": "Polaroid T-667 (also T-87, Viva 3000)", "source": "Polaroid film data sheet, T-667 family", "process": "45 s at 21 °C",
        "resolution_lp_mm": [14, 20], "notes": INSTANT_NOTES + "The curve is the one for 21 °C.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (249.0, 206.8, 538.8, 500.3), "legend": (410, 215, 530, 300), "strokes": {"print": GREEN}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (385.0, 446.9, 546.5, 568.3), "x": (350, 750), "y": (0, 3), "strokes": {"print": BLUE}},
            "mtf": INSTANT_MTF | {"at": np.log10([0.26, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4]), "log_x": True, "page": 3, "frame": (395.8, 215.3, 541.2, 350.9),
                                  "x": (np.log10(0.25), np.log10(4)), "y": (0, 100), "strokes": {"all": BLUE}},
        },
    },
    "polaroid-55": {
        "film": "Polaroid T-55", "source": "Polaroid film data sheet, T-55", "process": "20 to 25 s at 21 °C",
        "resolution_lp_mm": {"print": [20, 25], "negative": [160, 180]},
        "notes": INSTANT_NOTES + "The curves are those for 21 °C; the text beside the chart gives lower densities for the print (1.65 and 0.01) than the chart shows. The page cuts the chart "
                 "off at -0.35, but the lines go on behind it. The MTF is the print's.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (252.4, 242.5, 539.8, 527.4), "legend": (420, 250, 560, 325), "strokes": {"print": GREEN, "negative": GREEN},
                                    "falls": {"print": True, "negative": False}, "also": {"print": (39,)}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (416.3, 400.1, 549.6, 502.2), "x": (350, 700), "y": (-1, 3), "strokes": {"print": BLUE}},
            "mtf": INSTANT_MTF | {"at": np.log10([0.26, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4]), "log_x": True, "page": 3, "frame": (423.1, 208.8, 543.1, 318.4),
                                  "x": (np.log10(0.25), np.log10(4)), "y": (0, 100), "strokes": {"all": BLUE}},
        },
    },
    "pan-f-plus": {
        "film": "Ilford Pan F Plus", "source": "Harman technology, Pan F Plus technical information, December 2018",
        "developments": [dev("ILFOTEC HC", "tone_ilfotec_hc", 4, "1+31, 20 °C, intermittent agitation")],
        "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. The spectrogram was made with 2850 K light; its scale of "
                 "0.5 and 1.0 is read as log10 units. The tone curve is for roll film; the sheet calls it representative of 35 mm. ",
        "charts": {
            "tone_ilfotec_hc": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.05, 4.31, 0.1), 3), "page": 4, "grid": 0, "snap": (4, 7), "dark": True,
                "x_ticks": ticks(101.2, 191.2, 282.1, 372.5, values=(1, 2, 3, 4)),
                "y_ticks": ticks(317.1, 225.4, 133.3, values=(0, 1, 2)), "images": {
                "4": (0, ((12.5, 310.8), (100, 310.8), (141.7, 310.4), (162.5, 308.3), (183.3, 302.9), (200, 296.2), (225, 281.2), (250, 264.6), (282.1, 239.6), (302.1, 222.1), (327.1, 200), (350, 179.2), (372.5, 160.8), (398.8, 141.2))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 2850 K light", "at": np.arange(380, 651, 5), "page": 1, "grid": 2, "snap": (4, 7), "dark": True,
                "x_ticks": ticks(61.5, 118.8, 175.8, 232.7, 289.6, 346.5, values=(400, 450, 500, 550, 600, 650)),
                "y_ticks": ticks(116.2, 61.2, values=(0.5, 1)), "images": {
                "35 mm": (2, ((36.5, 171.2), (46.2, 149.6), (57.7, 135.4), (67.3, 120), (78.8, 99.2), (92.3, 88.5), (105.8, 81.2), (120, 89.6), (130.8, 85.4), (142.3, 80), (150, 83.8), (157.7, 94.2), (171.2, 100), (182.7, 96.2), (192.3, 86.5), (201.9, 80.4), (223.1, 81.2), (238.5, 76.2), (269.2, 71.5), (282.7, 67.3), (292.3, 70.4), (300.8, 80), (307.7, 91.9), (321.2, 90.4), (328.8, 94.6), (335.8, 111.5), (340.4, 132.7), (344.2, 148.1), (346.2, 168.1))),
            }},
        },
    },
    "astia-100f": {
        "film": "Fujichrome Astia 100F Professional [RAP100F]", "source": "Fujifilm product information bulletin AF3-149E, 2003", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 7, "gross_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES,
        "charts": {
            "tone": A_TONE | {"page": 8, "frame": (84.2, 197.9, 280.1, 370.9), "x": (-3.5, 1), "y": (0, 4), "curves": {15: "R", 17: "G", 16: "B"}},
            "log_sensitivity": FUJI_SENS | {"page": 8, "x_ticks": ticks(348.0, 407.4, 466.3, 525.2, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(344.2, 286.3, 228.2, values=(-1, 0, 1)), "curves": {18: "B", 19: "G", 20: "R"}},
            "dyes": FUJI_DYES | {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(400, 711, 5), "page": 8,
                                 "x_ticks": ticks(348.6, 408.0, 466.9, 525.8, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(619.4, 559.9, 500.3, values=(0, 0.5, 1)), "curves": {23: "Y", 24: "M", 25: "C"}},
            "mtf": FUJI_MTF | {"at": np.log10([1.05, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100]), "page": 8,
                               "x_ticks": ticks(89.3, 144.8, 168.1, 192.4, 222.6, 246.2, values=(1, 5, 10, 20, 50, 100), log=True),
                               "y_ticks": ticks(606.4, 590.2, 578.2, 566.4, 542.4, 528.2, 511.4, 499.7, 487.9, values=(3, 5, 7, 10, 20, 30, 50, 70, 100), log=True),
                               "curves": {22: "all"}},
        },
    },
    "velvia-50": {
        "film": "Fujichrome Velvia 50 Professional [RVP50]", "source": "Fujifilm product information bulletin AF3-0221E2, 2007", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 9, "net_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES + "The three tone curves nearly touch: green and blue can't be told apart below a density of about 1.5.",
        "charts": {
            "tone": A_TONE | {"page": 8, "grid": 2, "snap": (4, 13), "x_ticks": ticks(226.1, 593.5, 960.8, 1328.7, 1695.6, values=(-3, -2, -1, 0, 1)),
                              "y_ticks": ticks(1511.4, 1142.4, 772.0, 403.6, 39.1, values=(0, 1, 2, 3, 4)), "images": {
                "R": (2, ((289, 278), (420, 281), (530, 288), (560, 291.5), (593.5, 297), (635, 309), (667.5, 324), (695, 346), (715, 371.5),
                          (732.5, 400), (757.5, 447.5), (775, 485), (802.5, 547.5), (819, 586), (840, 640), (865, 710), (890, 771.5),
                          (912.5, 827.5), (942.5, 895), (961, 930), (972.5, 955), (1000, 1005), (1030, 1052.5), (1087.5, 1142.5),
                          (1142.5, 1221), (1195, 1290), (1237.5, 1330), (1275, 1365), (1330, 1401), (1380, 1426), (1430, 1443.5),
                          (1495, 1453.5), (1600, 1457), (1738, 1455))),
                "G": (2, ((291, 109.5), (400, 116), (506, 133), (564, 155.5), (590, 172.5), (620, 198.5), (645, 224), (670, 256), (685, 282.5),
                          (695, 297.5), (710, 332.5), (722.5, 370), (732.5, 394), (752.5, 445), (770, 490), (780, 517.5), (792.5, 549),
                          (807.5, 587.5), (830, 655), (845, 687.5), (878.5, 770), (905, 827.5), (935, 895), (955, 935), (964, 957),
                          (976, 985), (987, 1003), (1016, 1050), (1052.5, 1110), (1074, 1140), (1127.5, 1220), (1167.5, 1265),
                          (1210, 1315), (1270, 1370), (1311, 1402.5), (1345, 1420), (1380, 1432.5), (1430, 1444), (1480, 1449),
                          (1560, 1448), (1738, 1443))),
                "B": (2, ((291, 145), (400, 154), (506, 175), (570, 195), (597.5, 214), (627.5, 240), (650, 265), (667.5, 287.5),
                          (685, 316.5), (700, 342.5), (715, 375), (727.5, 406), (741, 440), (752.5, 472.5), (765, 505), (776, 535),
                          (788.5, 566.5), (797.5, 595), (809, 625), (820, 654), (832.5, 684), (842.5, 712.5), (855, 742.5),
                          (872.5, 780), (885, 807.5), (898, 837.5), (910, 865), (926, 895.5), (936, 915), (947.5, 940), (960, 957.5),
                          (976, 985), (987, 1003), (1016, 1050), (1052.5, 1110), (1074, 1140), (1127.5, 1220), (1167.5, 1265),
                          (1210, 1315), (1270, 1370), (1311, 1402.5), (1345, 1420), (1380, 1432.5), (1430, 1444), (1480, 1449),
                          (1560, 1448), (1738, 1443)))}},
            "log_sensitivity": FUJI_SENS | {"page": 8, "grid": 3, "snap": (12, 16), "x_ticks": ticks(285.9, 768.9, 1254.9, 1732.2, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(1487.9, 1006.6, 524.5, values=(-1, 0, 1)), "images": {
                "B": (3, ((228, 1143), (247, 1007), (265, 873), (285, 796), (309, 747), (349, 733), (400, 749), (453, 764), (504, 747), (539, 728),
                          (565, 757), (600, 847), (632, 924), (663, 1007), (685, 1093), (709, 1213), (739, 1387))),
                "G": (3, ((701, 1360), (733, 1273), (769, 1160), (807, 1080), (853, 1000), (913, 893), (963, 787), (1004, 739), (1040, 767),
                          (1083, 799), (1131, 783), (1152, 807), (1180, 987), (1200, 1160), (1210, 1253), (1211, 1371))),
                "R": (3, ((1151, 1393), (1173, 1307), (1196, 1187), (1224, 1107), (1256, 1087), (1307, 1057), (1352, 1007), (1393, 920),
                          (1419, 853), (1460, 773), (1495, 741), (1529, 780), (1549, 907), (1575, 1020), (1613, 1100), (1656, 1187),
                          (1677, 1247), (1689, 1307)))}},
            "dyes": FUJI_DYES | {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(385, 721, 5),
                                 "page": 8, "grid": 1, "snap": (12, 13), "x_ticks": ticks(286.9, 765.3, 1247.9, 1728.4, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(1218.8, 740.3, 259.7, values=(0, 0.5, 1)), "images": {
                "Y": (1, ((199, 697), (220, 747), (240, 788), (267, 760), (313, 667), (387, 460), (427, 353), (469, 285), (519, 259), (560, 291),
                          (613, 407), (663, 560), (727, 767), (767, 873), (827, 980), (920, 1080), (1013, 1140), (1120, 1187), (1247, 1216))),
                "M": (1, ((197, 952), (220, 1033), (243, 1096), (283, 1113), (340, 1097), (413, 1047), (477, 1029), (520, 1036), (573, 1016),
                          (640, 947), (693, 847), (764, 667), (833, 460), (887, 340), (933, 273), (981, 257), (1033, 287), (1087, 387),
                          (1133, 520), (1193, 720), (1249, 891), (1313, 1020), (1387, 1113), (1507, 1173), (1640, 1197), (1819, 1207))),
                "C": (1, ((196, 889), (209, 920), (233, 987), (283, 1060), (360, 1109), (453, 1147), (560, 1169), (640, 1173), (764, 1157),
                          (867, 1113), (920, 1077), (1027, 973), (1133, 840), (1196, 737), (1247, 637), (1313, 500), (1387, 367),
                          (1460, 287), (1537, 259), (1613, 293), (1680, 373), (1728, 460), (1819, 643)))}},
            "mtf": FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60]), "page": 8, "grid": 0, "snap": (12, 14),
                               "x_ticks": ticks(204.0, 667.0, 872.2, 1070.9, 1337.2, 1536.0, 1736.8, values=MTF_AXIS, log=True),
                               "y_ticks": ticks(633.7, 368.3, 265.0, 168.6, 50.6, values=(20, 50, 70, 100, 150), log=True), "images": {
                "all": (0, ((206, 168), (333, 163), (470, 147), (666, 121), (871, 108), (979, 119), (1071, 153), (1175, 215), (1273, 307),
                            (1339, 396), (1398, 486)))}},
        },
    },
    "provia-100f": {
        "film": "Fujichrome Provia 100F Professional [RDP III]", "source": "Fujifilm data sheet AF3-036E, 2000", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 8, "net_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES + "The MTF curve starts at 116% and stays there up to 10 cycles/mm. "
                 "Where the green and blue tone curves run into the red one, only the red one is drawn.",
        "charts": {
            "tone": A_TONE | {"page": 6, "grid": 0, "snap": (12, 14), "x_ticks": ticks(220.0, 406.4, 592.0, 781.3, 967.0, values=(-3, -2, -1, 0, 1)),
                              "y_ticks": ticks(781.4, 594.6, 409.4, 223.3, 37.0, values=(0, 1, 2, 3, 4)), "joins": {"G": "R", "B": "R"}, "images": {
                "R": (2, ((147, 170), (233, 172), (298, 181), (363, 207), (411, 262), (468, 372), (541, 510), (606, 615), (678, 703), (735, 745),
                          (808, 764), (935, 764))),
                "G": (1, ((147, 146), (262, 146), (327, 157), (376, 186), (416, 243), (457, 332), (501, 431))),
                "B": (3, ((147, 162), (235, 162), (291, 170), (332, 186), (376, 221)))}},
            "log_sensitivity": FUJI_SENS | {"page": 6, "x_ticks": ticks(349.6, 409.0, 468.4, 527.9, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(322.5, 263.1, 203.7, values=(-1, 0, 1)), "curves": {16: "B", 15: "G", 14: "R"}},
            "dyes": FUJI_DYES | {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(390, 721, 5),
                                 "page": 6, "grid": 5, "snap": (14, 14), "x_ticks": ticks(163.3, 414.4, 655.7, 903.5, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(628.4, 380.6, 127.0, values=(0, 0.5, 1)), "images": {
                "Y": (6, ((138, 423), (172, 337), (212, 220), (243, 149), (276, 129), (309, 160), (345, 259), (384, 392), (423, 502), (455, 557),
                          (510, 599), (564, 610), (674, 615), (784, 613), (878, 621), (953, 622))),
                "M": (7, ((135, 550), (191, 539), (241, 521), (289, 527), (332, 502), (379, 431), (434, 282), (477, 165), (517, 129), (560, 165),
                          (607, 298), (646, 416), (693, 510), (756, 569), (834, 602), (949, 616))),
                "C": (8, ((138, 488), (187, 519), (273, 552), (390, 575), (477, 557), (539, 502), (610, 408), (681, 274), (743, 165), (800, 129),
                          (853, 160), (900, 227), (949, 337)))}},
            "mtf": FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60]), "page": 6, "grid": 4, "snap": (12, 12),
                               "x_ticks": ticks(133.6, 366.5, 462.5, 565.5, 691.0, 789.4, 891.5, values=MTF_AXIS, log=True),
                               "y_ticks": ticks(319.5, 258.0, 189.5, 140.3, 90.5, values=(20, 30, 50, 70, 100), log=True), "images": {
                "all": (4, ((136, 69), (364, 69), (463, 73), (520, 83), (565, 101), (607, 129), (640, 163), (677, 214), (720, 282)))}},
        },
    },
    "superia-xtra-400": {
        "film": "Fujicolor Superia X-TRA 400 [CH]", "source": "Fujifilm product information bulletin AF3-0217E, October 2006", "process": "CN-16 (C-41)",
        "granularity": {"rms_x1000": 4, "net_density": 1.0, "aperture_um": 48},
        "notes": FUJI_NOTES,
        "charts": {
            "tone": FUJI_TONE | {"page": 6, "frame": (85.1, 104.5, 280.8, 277.5), "x": (-4, 0.5), "y": (0, 4), "curves": {40: "B", 41: "G", 39: "R"}},
            "log_sensitivity": FUJI_SENS | {"page": 6, "x_ticks": ticks(350.4, 407.9, 464.9, 521.9, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(219.1, 161.9, values=(0, 1)), "curves": {46: "B", 47: "G", 48: "R"}},
            "dyes": FUJI_DYES | {"page": 6, "x_ticks": ticks(344.9, 405.3, 465.7, 527.3, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(536.8, 507.1, 477.7, 447.4, 418.3, values=(0, 0.5, 1, 1.5, 2)), "curves": {50: "midscale", 51: "d_min"}},
            "mtf": FUJI_MTF | {"page": 6, "x_ticks": ticks(93.4, 149.0, 171.9, 194.2, 223.2, 246.6, 270.7, values=MTF_X, log=True),
                               "y_ticks": ticks(389.5, 403.4, 415.3, 426.2, 444.0, 457.9, 480.6, 494.1, 505.3, 523.2, 537.3, values=MTF_Y, log=True),
                               "curves": {49: "all"}},
        },
    },
    "pro-400h": {
        "film": "Fujicolor Pro 400H Professional", "source": "Fujifilm product information bulletin AF3-176E, 2005", "process": C41,
        "granularity": {"rms_x1000": 4, "net_density": 1.0, "aperture_um": 48},
        "notes": FUJI_NOTES + "C is the fourth, cyan-sensitive layer, which forms a light magenta image.",
        "charts": {
            "tone": FUJI_TONE | {"page": 8, "frame": (78.6, 105.0, 285.5, 249.6), "x": (-4, 1), "y": (0, 3.5), "curves": {53: "B", 54: "G", 55: "R"}},
            "log_sensitivity": FUJI_SENS | {"page": 8, "x_ticks": ticks(346.9, 399.3, 452.0, 504.5, values=(400, 500, 600, 700)),
                                            "y_ticks": ticks(207.0, 155.8, values=(0, 1)), "curves": {403: "B", 404: "G", 405: "R", 406: "C"}},
            "dyes": FUJI_DYES | {"page": 8, "x_ticks": ticks(334.9, 397.2, 459.8, 522.7, values=(400, 500, 600, 700)),
                                 "y_ticks": ticks(538.7, 502.2, 462.6, 424.0, 386.0, values=(0, 0.5, 1, 1.5, 2)), "curves": {712: "midscale", 713: "d_min"}},
            "mtf": FUJI_MTF | {"page": 8, "x_ticks": ticks(85.8, 149.3, 174.0, 199.1, 230.3, 256.0, 283.9, values=MTF_X, log=True),
                               "y_ticks": ticks(374.3, 389.7, 403.5, 415.8, 435.3, 451.6, 477.2, 490.5, 503.7, 523.3, 538.9, values=MTF_Y, log=True),
                               "curves": {541: "all"}},
        },
    },
    "provia-400x": fuji("Fujichrome Provia 400X Professional [RXP]", "AF3-0213E, 2006", "E-6 / CR-56", 11, 7, slide=True,
        tone=((82.4, 109.1, 286.4, 287.1), (-4, 0), (0, 3.5), (6, 4, 5)), layers=((342.8, 404.3, 465.7, 527.1), (228.9, 169.4), (7, 8, 9)),
        dye=((345.1, 404.3, 463.4, 522.3), (547.5, 488.0, 428.4), (0, 0.5, 1), (11, 12, 13)),
        mtf=((83.4, 137.9, 160.9, 183.7, 214.2, 236.7, 259.0), (399.9, 414.5, 426.6, 437.8, 455.4, 468.5, 493.1, 505.2, 516.4, 533.8, 547.8), 10)),
    "velvia-100f": fuji("Fujichrome Velvia 100F Professional [RVP100F]", "AF3-148E", "E-6 / CR-56", 8, 8, slide=True,
        tone=((82.7, 118.8, 278.5, 291.8), (-3.5, 1), (0, 4), (13, 14, 15)), layers=((348.0, 407.4, 466.3, 525.2), (209.4, 149.9), (17, 18, 19)),
        dye=((348.7, 408.1, 467.0, 525.9), (543.1, 483.6, 424.0), (0, 0.5, 1), (20, 21, 22)),
        mtf=((91.8, 147.3, 170.6, 194.8, 225.1, 248.6, 272.8), (397.4, 411.9, 423.7, 435.5, 452.2, 466.4, 490.5, 502.2, 514.2, 530.5, 544.5), 23)),
    "t64": fuji("Fujichrome T64 Professional [RTP]", "AF3-178E, 2005", "E-6 / CR-56", 7, 7, slide=True,
        notes="The tone chart says daylight, but its three curves lie on top of each other, which a film for 3200 K light doesn't do in daylight, so it is read as 3200 K light. Its exposures would make the film ISO 164; the reversal tool moves them to the box speed. ",
        tone=((86.4, 107.9, 284.7, 283.7), (-3.5, 1), (0, 4), (4, 6, 5)), layers=((343.4, 403.0, 464.2, 523.0), (197.0, 137.5), (7, 8, 9)),
        dye=((348.9, 408.1, 466.8, 525.4), (552.7, 493.2, 433.7), (0, 0.5, 1), (11, 12, 13)),
        mtf=((86.1, 142.4, 165.2, 188.3, 218.6, 242.0, 264.0), (406.5, 420.7, 432.4, 443.3, 460.3, 472.9, 496.2, 507.9, 519.3, 535.6, 549.7), 10)),
    "pro-160s": fuji("Fujicolor Pro 160S Professional", "AF3-174E, 2005", C41, 3, 8, notes=FOURTH,
        tone=((84.5, 105.2, 283.6, 283.4), (-4, 0.5), (0, 4), (58, 57, 56)), layers=((344.1, 403.5, 461.7, 520.5), (223.8, 164.8), (236, 237, 238, 239)),
        dye=((333.0, 395.4, 457.8, 520.7), (556.9, 491.5, 425.7), (0, 1, 2), (639, 640)),
        mtf=((85.8, 146.5, 173.1, 198.7, 232.5, 258.3, 284.3), (392.1, 407.0, 420.8, 433.6, 453.1, 468.8, 495.0, 509.1, 522.2, 541.0, 556.6), 459)),
    "pro-160c": fuji("Fujicolor Pro 160C Professional", "AF3-175E, 2005", C41, 3, 8, notes=FOURTH,
        tone=((85.4, 105.5, 284.7, 283.8), (-4, 0.5), (0, 4), (58, 57, 56)), layers=((345.6, 405.0, 463.3, 522.1), (223.2, 164.2), (406, 407, 408, 409)),
        dye=((333.9, 396.2, 458.7, 521.6), (555.2, 489.8, 424.0), (0, 1, 2), (712, 713)),
        mtf=((85.1, 145.8, 172.4, 197.9, 231.8, 257.5, 283.5), (390.2, 405.0, 418.8, 431.6, 451.1, 466.8, 492.9, 507.0, 520.1, 538.9, 554.5), 544)),
    "pro-800z": fuji("Fujicolor Pro 800Z Professional", "AF3-177E, 2005", C41, 5, 8, notes=FOURTH,
        tone=((79.2, 106.2, 286.1, 250.7), (-4, 1), (0, 3.5), (55, 54, 53)), layers=((351.0, 403.7, 456.1, 508.6), (206.6, 155.5), (398, 399, 400, 401)),
        dye=((335.8, 398.8, 461.1, 523.5), (541.8, 505.2, 465.6, 427.4, 389.1), (0, 0.5, 1, 1.5, 2), (711, 712)),
        mtf=((87.4, 150.9, 175.9, 200.7, 231.9, 257.6, 285.5), (376.9, 392.2, 406.0, 418.2, 437.7, 453.9, 479.4, 492.7, 505.8, 525.4, 540.9), 540)),
    # Japanese sheets: the 135 film sold in Japan, later also as Industrial 100, and three for APS
    "fujicolor-100": fuji("Fujicolor 100 [CN22]", "013AR0317A, August 2007 (in Japanese)", "CN-16 (C-41)", 4, 5,
        ((90.0, 214.6, 285.8, 387.6), (-3.5, 1), (0, 4), (6, 8, 7)), ((348.3, 405.6, 462.8, 519.8), (329.5, 272.3), (11, 12, 13)),
        ((337.5, 397.8, 458.2, 519.8), (634.3, 575.2, 515.8), (0, 1, 2), (15, 16)),
        ((94.2, 149.8, 172.7, 195.0, 224.1, 247.5, 271.5), (486.7, 499.9, 512.4, 523.3, 540.8, 554.7, 578.0, 591.2, 602.4, 620.3, 634.4), 14)),
    "natura-1600": fuji("Fujicolor Natura 1600", "013AR313B, April 2006 (in Japanese)", "CN-16X (C-41)", 7, 4, notes=FOURTH,
        tone=((89.4, 116.2, 285.3, 289.2), (-4, 0.5), (0, 4), (19, 20, 18)), layers=((347.4, 405.0, 461.9, 518.9), (230.5, 173.3), (23, 24, 25, 26)),
        dye=((339.5, 399.8, 460.2, 521.8), (525.3, 466.2, 406.8), (0, 1, 2), (28, 29)),
        mtf=((87.8, 142.3, 166.3, 190.0, 218.8, 241.0, 265.1), (377.4, 391.2, 403.2, 415.2, 431.8, 445.7, 468.4, 481.4, 493.1, 511.6, 525.2), 27)),
    "nexia-400": fuji("Fujicolor Nexia 400 (APS)", "013Ai183A, March 2001 (in Japanese)", "CN-16X (C-41)", 4, 4, notes=FOURTH,
        tone=((85.8, 112.7, 287.5, 291.7), (-4, 0.5), (0, 4), (17, 18, 16)), layers=((338.3, 398.4, 457.8, 518.1), (232.8, 173.3), (24, 19, 20, 23)),
        dye=((336.3, 386.7, 436.2, 484.8), (516.3, 472.3, 429.4, 385.1), (0, 1, 2, 3), (27, 26)),
        mtf=((87.6, 149.0, 175.8, 201.8, 233.7, 257.8, 285.1), (361.5, 376.4, 390.4, 402.5, 421.7, 436.6, 462.0, 475.6, 489.0, 508.1, 523.7), 25)),
    "nexia-800": fuji("Fujicolor Nexia Zoom Master 800 (APS)", "013Ai179A, May 2000 (in Japanese)", "CN-16X (C-41)", 5, 4, notes=FOURTH,
        tone=((85.8, 112.7, 287.5, 291.7), (-4, 0.5), (0, 4), (17, 18, 16)), layers=((342.5, 401.9, 461.6, 521.3), (231.9, 171.5), (21, 22, 23, 24)),
        dye=((341.0, 401.4, 461.1, 522.4), (521.6, 467.7, 414.0, 360.2), (0, 1, 2, 3), (26, 27)),
        mtf=((87.8, 150.4, 176.8, 203.1, 235.2, 259.6, 287.1), (358.6, 373.4, 387.4, 399.1, 418.6, 433.4, 458.8, 472.4, 485.7, 504.6, 520.4), 25)),
    "superia-1600": fuji("Fujicolor Superia 1600 [CU]", "AF3-145E, 2003", "CN-16 (C-41)", 7, 6, notes=FOURTH,
        tone=((84.6, 118.4, 280.4, 291.4), (-4, 0.5), (0, 4), (15, 16, 14)), layers=((351.4, 408.9, 465.9, 522.8), (231.7, 174.5), (21, 22, 23, 24)),
        dye=((345.5, 405.8, 466.2, 527.7), (557.9, 528.2, 498.8, 468.5, 439.4), (0, 0.5, 1, 1.5, 2), (26, 27)),
        mtf=((86.2, 140.6, 164.7, 188.3, 217.1, 239.4, 263.4), (408.9, 422.8, 434.7, 446.7, 463.4, 477.3, 500.0, 512.9, 524.6, 543.1, 556.7), 25)),
    "superia-xtra-800": fuji("Fujicolor Superia X-TRA 800 [CZ]", "AF3-068E, 2000", "CN-16 (C-41)", 5, 4, notes=FOURTH + "The dye chart is printed with a scale of 0 to 3, but then D-min would be twice as dense as in the tone chart; 0 to 2 is assumed. ",
        tone=((64.0, 246.6, 273.9, 389.8), (-4, 1), (0, 3.5), (101, 100, 99)), layers=((344.8, 397.1, 448.9, 499.6), (352.2, 302.0), (327, 328, 330, 329)),
        dye=((342.8, 385.6, 428.0, 468.8), (628.8, 588.2, 548.2, 507.6), (0, 2 / 3, 4 / 3, 2), (631, 632)),
        mtf=((69.5, 130.5, 157.9, 184.3, 216.8, 241.5, 268.8), (485.5, 500.8, 514.4, 527.5, 545.5, 561.2, 586.2, 599.9, 613.2, 633.2, 647.8), 552)),
    "reala-100": fuji("Fujicolor Superia Reala [CS]", "AF3-967E, 2000", "CN-16 (C-41)", 4, 4, notes=FOURTH,
        tone=((68.5, 125.0, 274.1, 270.7), (-4, 1), (0, 3.5), (14, 15, 13)), layers=((347.7, 399.1, 449.8, 499.8), (225.6, 174.6), (503, 504, 505, 676)),
        dye=((360.0, 401.9, 442.9, 483.9), (560.2, 519.4, 479.7, 438.8, 398.4), (0, 0.5, 1, 1.5, 2), (406, 368)),
        mtf=((83.1, 133.8, 156.8, 179.5, 207.4, 229.5, 250.8), (387.7, 400.1, 411.7, 423.1, 437.5, 452.5, 473.8, 486.4, 497.4, 515.1, 530.1), 189)),
    "vision3-50d": {
        "film": "Kodak Vision3 50D 5203", "source": "Kodak publication H-1-5203, revised July 2015", "process": "ECN-2",
        "granularity": {"rms_x1000": {"R": 4.7, "G": 4.5, "B": 8.0}, "net_density": 1.0, "aperture_um": 48}, "notes": VISION_RMS,
        "charts": {
            "tone": STATUS_M | {"frame": (356.1, 122.3, 540.6, 306.8), "x": (-3.03, 2.006), "y": (0, 3), "at": np.round(np.arange(-3.0, 2.01, 0.1), 3), "curves": {10: "B", 9: "G", 8: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (352.7, 514.3, 553.2, 665.7), "curves": {15: "B", 13: "G", 14: "R"}},
            "dyes": VISION_DYES | {"frame": (81.4, 172.9, 265.8, 357.2), "curves": {13: "midscale", 12: "d_min", 11: "Y", 10: "M", 9: "C"}},
            "mtf": COLOUR_MTF | {"page": 3, "frame": (360.7, 336.9, 563.2, 489.9), "curves": {3: "B", 2: "G", 4: "R"}},
        },
    },
    "vision3-200t": {
        "film": "Kodak Vision3 200T 5213", "source": "Kodak publication H-1-5213, revised July 2015", "process": "ECN-2", "light_k": 3200,
        "granularity": {"rms_x1000": {"R": 5.3, "G": 6.4, "B": 15.5}, "net_density": 1.0, "aperture_um": 48}, "notes": VISION_RMS + "The tone chart is for 3200 K light. ",
        "charts": {
            "tone": STATUS_M | {"kind": "log H (lux·s, 3200 K) → Status M density", "frame": (357.5, 120.4, 542.1, 304.9), "x": (-3.684, 1.116), "y": (0, 3),
                                "at": np.round(np.arange(-3.6, 1.11, 0.1), 3), "curves": {8: "B", 7: "G", 6: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (351.1, 512.6, 551.7, 664.0), "curves": {12: "B", 11: "G", 13: "R"}},
            "dyes": VISION_DYES | {"frame": (77.9, 171.9, 262.2, 356.3), "curves": {9: "midscale", 10: "d_min", 11: "Y", 13: "M", 12: "C"}},
            "mtf": COLOUR_MTF | {"page": 3, "frame": (360.7, 363.0, 563.2, 516.4), "curves": {5: "B", 6: "G", 7: "R"}},
        },
    },
    "royal-gold-400": {
        "film": "Kodak Royal Gold 400", "source": "Kodak publication E-7007, May 2003", "process": C41,
        "notes": "The sheet has no MTF chart.",
        "charts": {
            "tone": STATUS_M | {"page": 5, "frame": (93.8, 82.5, 278.3, 267.0), "curves": {0: "B", 1: "G", 2: "R"}},
            "log_sensitivity": LAYERS | {"page": 5, "x": (350, 750), "y": (0, 4), "frame": (367.3, 85.0, 567.7, 236.3), "curves": {5: "B", 4: "G", 3: "R"}},
            "dyes": DYES | {"page": 5, "x": (350, 750), "y": (0, 3), "at": np.arange(400, 721, 5), "frame": (236.0, 362.9, 420.2, 547.1), "curves": {6: "midscale", 7: "d_min"}},
        },
    },
    "ektachrome-100d": {
        "film": "Kodak Ektachrome 100D 5285", "source": "Kodak publication H-1-5285, January 2000", "process": "E-6", "assumed_d_max": {"B": 3.8},
        "granularity": {"rms_x1000": {"R": 20, "G": 12, "B": 26}, "gross_density": 1.0, "aperture_um": 48},
        "notes": "The blue curve is cut off at 3.4 while it still rises, on both tone charts; its end at 3.8 is assumed. The tone curves are those of the granularity chart, which has a scale in lux-seconds. The granularity is read off that chart where each curve is at 1.0. "
                 "The dyes are shown in the amounts that together look neutral. ",
        "charts": {
            "tone": A_TONE | {"page": 3, "frame": (356.6, 383.5, 529.2, 556.0), "x": (-3, 0), "y": (0, 4), "at": np.round(np.arange(-3.0, 0.01, 0.05), 3),
                              "curves": {13: "R", 14: "G", 15: "B"}},
            "log_sensitivity": SENS | {"page": 3, "x_ticks": ticks(95.6, 296.1, values=(250, 750)), "y_ticks": ticks(610.9, 459.4, values=(-2, 2)),
                                       "at": np.arange(380, 721, 5), "curves": {3: "B", 4: "G", 5: "R"}},
            "dyes": KODAK_SLIDE_DYES | {"page": 3, "frame": (362.7, 69.4, 547.1, 227.4), "x": (400, 700), "y": (0, 1.5), "curves": {6: "neutral", 7: "Y", 9: "M", 8: "C"}},
            "mtf": MTF | {"page": 2, "frame": (350.6, 436.3, 553.1, 589.3), "curves": {0: "B", 1: "G", 2: "R"}},
        },
    },
    "ektachrome-64t": {
        "film": "Kodak Ektachrome 64T 7280", "source": "Kodak publication H-1-7280, May 2005", "process": "E-6", "light_k": 3200,
        "granularity": {"rms_x1000": {"R": 16.5, "G": 14.6, "B": 31}, "gross_density": 1.0, "aperture_um": 48},
        "notes": "Tone, MTF and granularity are for 3200 K light. The granularity is read off its chart where each curve is at 1.0. "
                 "The dyes are shown in the amounts that together look neutral. ",
        "charts": {
            "tone": A_TONE | {"kind": "log H (lux·s, 3200 K) → Status A density", "page": 2, "frame": (360.6, 93.0, 543.3, 275.6), "x": (-4, 2), "y": (0, 4),
                              "at": np.round(np.arange(-3.5, 1.51, 0.05), 3), "curves": {0: "B", 1: "G", 2: "R"}},
            "log_sensitivity": SENS | {"page": 3, "frame": (359.9, 63.1, 560.4, 214.6), "y": (-2, 2), "at": np.arange(380, 721, 5),
                                       "curves": {(6, 7): "B", 8: "G", (9, 10): "R"}},
            "dyes": KODAK_SLIDE_DYES | {"page": 4, "frame": (220.4, 61.8, 404.7, 246.2), "x": (400, 700), "y": (0, 1.4), "curves": {(5, 6): "neutral", 0: "Y", (1, 2): "M", 3: "C"}},
            "mtf": MTF | {"page": 2, "frame": (348.8, 392.5, 551.3, 545.5), "curves": {11: "B", 12: "G", 13: "R"}},
        },
    },
    "double-x": {
        "film": "Eastman Double-X Negative 5222", "source": "Kodak publication H-1-5222, revised July 2015",
        "granularity": {"rms_x1000": 14, "net_density": 1.0, "aperture_um": 48, "developer": "D-96"},
        "developments": [dev("D-96", "tone_d96", 6.5, "machine, 21 °C")],
        "charts": {
            "tone_d96": TONE | {"page": 2, "x": (-3, 1), "frame": (350.9, 415.2, 535.4, 599.8), "curves": {1: "4", 3: "5", 0: "6.5", 2: "9", 4: "12"}},
            "log_sensitivity": SENS | {"page": 3, "frame": (353.1, 140.2, 553.6, 291.7), "y": (-1, 3), "curves": {14: "0.3 above fog", 13: "1.0 above fog"}},
            "mtf": MTF | {"page": 3, "frame": (72.7, 189.9, 275.3, 342.9), "curves": {8: "mtf"}},
        },
    },
    "tri-x-reversal": {
        "film": "Kodak Tri-X Reversal 7266", "source": "Kodak publication H-1-7266, August 2003", "process": "B&W reversal",
        "granularity": {"rms_x1000": 18, "gross_density": 1.0, "aperture_um": 48},
        "notes": "The granularity is read off its chart where the curve is at 1.0. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, daylight) → diffuse visual density", "page": 3, "frame": (372.4, 153.3, 556.9, 337.8), "x": (-4, 2), "y": (0, 3),
                     "at": np.round(np.arange(-3.1, 0.01, 0.05), 3), "curves": {tuple(range(17)): "print"}},
            "log_sensitivity": SENS | {"page": 4, "frame": (74.2, 62.8, 274.8, 214.3), "y": (-1, 3), "curves": {0: "1.0 above fog"}},
            "mtf": MTF | {"page": 3, "frame": (361.0, 417.3, 563.5, 570.3), "curves": {17: "all"}},
        },
    },
    "polaroid-64t": {
        "film": "Polaroid T-64 Tungsten", "source": "Polaroid film data sheet, T-64 Tungsten", "process": "90 s at 21 °C", "light_k": 3200,
        "resolution_lp_mm": 10, "notes": INSTANT_NOTES + "It has no MTF chart either.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (259.2, 215.9, 531.7, 489.8), "legend": (425, 225, 530, 305), "strokes": {"R": RED, "G": GREEN, "B": BLUE}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (372.0, 237.8, 542.0, 366.8), "x": (350, 700), "y": (-1, 3), "legend": (508, 220, 575, 262),
                                               "strokes": {"R": RED, "G": GREEN, "B": BLUE}},
        },
    },
    "polaroid-664": {
        "film": "Polaroid Polapan Pro 100, T-664 (also T-54, T-554, T-804)", "source": "Polaroid film data sheet, Polapan Pro 100", "process": "45 s at 21 °C",
        "resolution_lp_mm": [20, 25], "notes": INSTANT_NOTES + "The curve is the one for 21 °C.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (248.0, 245.9, 543.4, 528.5), "legend": (410, 265, 540, 345), "strokes": {"print": GREEN}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (70.9, 437.4, 233.8, 553.4), "x": (350, 700), "y": (-1, 3), "strokes": {"print": BLUE}},
            "mtf": INSTANT_MTF | {"at": np.log10([0.26, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4]), "log_x": True, "page": 3, "frame": (386.4, 257.2, 539.5, 395.6),
                                  "x": (np.log10(0.25), np.log10(4)), "y": (0, 100), "strokes": {"all": BLUE}},
        },
    },
    "polaroid-665": {
        "film": "Polaroid T-665 (also T-85)", "source": "Polaroid film data sheet, T-665", "process": "30 s at 21 °C",
        "resolution_lp_mm": {"print": [13, 16], "negative": [160, 180]},
        "notes": INSTANT_NOTES + "The curves are those for 21 °C. The MTF is the print's.",
        "charts": {
            "tone": INSTANT_TONE | {"page": 2, "frame": (256.4, 227.1, 544.8, 512.4), "legend": (425, 235, 540, 305), "strokes": {"print": GREEN, "negative": GREEN},
                                    "falls": {"print": True, "negative": False}},
            "log_sensitivity": INSTANT_SENS | {"page": 3, "frame": (72.2, 451.2, 261.6, 589.9), "x": (350, 750), "y": (-1, 3), "strokes": {"print": BLUE}},
            "mtf": INSTANT_MTF | {"at": np.log10([0.26, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4]), "log_x": True, "page": 3, "frame": (393.2, 237.1, 538.4, 372.6),
                                  "x": (np.log10(0.25), np.log10(4)), "y": (0, 100), "strokes": {"all": BLUE}},
        },
    },
    "superia-100": {
        "film": "Fujicolor Superia 100 [CN]", "source": "Fujifilm product information bulletin AF3-007E, 1998", "process": "CN-16 (C-41)",
        "granularity": {"rms_x1000": 4, "net_density": 1.0, "aperture_um": 48},
        "notes": FUJI_NOTES + FOURTH,
        "charts": {
            "tone": FUJI_TONE | {"page": 4, "grid": 0, "snap": (5, 6), "x_ticks": ticks(102, 185.6, 272, 359.4, 445.6, 529.5, 615.6, 701.4, 788.5, 875.5, 959.6, values=(-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(5.8, 92, 180.6, 265.5, 350.5, 436.9, 523.6, 613.6, values=(3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "B": (0, ((168, 476), (215, 473), (272, 467), (320, 457), (359, 447), (400, 432), (446, 406), (531, 341), (616, 270), (703, 197),
                      (789, 124), (850, 71))),
                "G": (0, ((168, 529), (220, 525), (272, 518), (320, 508), (359, 498), (400, 483), (446, 459), (490, 430), (531, 401), (616, 331),
                      (703, 257), (789, 182), (850, 130))),
                "R": (0, ((170, 576), (220, 572), (272, 566), (320, 559), (359, 551), (400, 540), (446, 520), (490, 494), (531, 468), (616, 405),
                      (703, 336), (789, 256), (850, 199))),
            }},
            "log_sensitivity": FUJI_SENS | {"page": 4, "grid": 1, "snap": (7, 6), "x_ticks": ticks(156, 372, 583, 791, values=(400, 500, 600, 700)),
                "y_ticks": ticks(220.5, 432, values=(1, 0)), "images": {
                "B": (1, ((125, 162), (138, 130), (156, 108), (185, 98), (235, 102), (270, 92), (295, 76), (312, 88), (328, 145), (342, 215),
                      (360, 285), (375, 345), (395, 412))),
                "G": (1, ((274, 403), (310, 335), (345, 272), (373, 222), (410, 165), (440, 130), (465, 120), (492, 133), (515, 175), (537, 245),
                      (553, 325), (565, 412))),
                "R": (1, ((480, 403), (510, 325), (540, 245), (565, 180), (590, 135), (630, 114), (660, 135), (675, 185), (688, 245), (698, 320),
                      (706, 390))),
                "C": (1, ((286, 404), (315, 365), (345, 330), (373, 302), (395, 280), (415, 273), (437, 283), (452, 310), (463, 350), (474, 403))),
            }},
            "dyes": FUJI_DYES | {"page": 4, "grid": 3, "snap": (5, 7), "x_ticks": ticks(127.9, 302.9, 475.5, 644.6, values=(400, 500, 600, 700)),
                "y_ticks": ticks(47, 214.5, 384, 549.9, 718.9, values=(2, 1.5, 1, 0.5, 0)), "images": {
                "midscale": (3, ((128, 215), (145, 185), (165, 135), (190, 80), (205, 55), (218, 48), (233, 58), (250, 90), (270, 140), (290, 183),
                      (308, 198), (330, 185), (360, 165), (383, 160), (408, 170), (425, 200), (442, 260), (458, 330), (470, 380), (482, 406),
                      (495, 412), (512, 400), (540, 355), (575, 305), (615, 268), (645, 258), (670, 263), (689, 281))),
                "d_min": (3, ((130, 433), (142, 450), (165, 463), (190, 458), (215, 453), (240, 458), (270, 471), (303, 477), (335, 481), (370, 495),
                      (410, 522), (445, 562), (470, 602), (490, 628), (520, 642), (560, 637), (600, 624), (625, 618), (655, 621), (689, 632))),
            }},
            "mtf": FUJI_MTF | {"page": 4, "grid": 2, "snap": (5, 6), "x_ticks": ticks(95, 304.4, 399.5, 494, 610.4, 703.9, 792.5, values=MTF_X, log=True),
                "y_ticks": ticks(8.9, 59.9, 108, 155.9, 215.9, 278.5, 365.5, 418.1, 463, 537, 601, values=MTF_Y, log=True), "images": {
                "all": (2, ((224, 38), (304, 41), (399, 44), (440, 49), (494, 62), (540, 83), (575, 104), (611, 130), (650, 168), (680, 205),
                      (704, 238), (722, 270), (730, 292), (737, 316))),
            }},
        },
    },
    "superia-200": {
        "film": "Fujicolor Superia 200 [CA]", "source": "Fujifilm product information bulletin AF3-008E, 1998", "process": "CN-16 (C-41)",
        "granularity": {"rms_x1000": 4, "net_density": 1.0, "aperture_um": 48},
        "notes": FUJI_NOTES + FOURTH,
        "charts": {
            "tone": FUJI_TONE | {"page": 4, "grid": 0, "snap": (5, 6), "x_ticks": ticks(102, 185.5, 271.5, 359, 444.5, 528.5, 614, 700, 787.5, 874.5, 959, values=(-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(5, 92.6, 181, 266.6, 351.5, 437.5, 523.5, 610.9, values=(3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "B": (0, ((166, 473), (215, 472), (272, 465), (315, 452), (359, 436), (445, 392), (530, 335), (615, 268), (701, 201), (740, 170),
                      (788, 135), (845, 94))),
                "G": (0, ((166, 533), (220, 528), (272, 521), (320, 513), (359, 500), (400, 481), (445, 453), (480, 428), (530, 393), (615, 325),
                      (701, 250), (788, 183), (848, 138))),
                "R": (0, ((166, 574), (220, 571), (272, 566), (320, 557), (359, 546), (400, 527), (445, 497), (530, 441), (615, 377), (701, 314),
                      (788, 250), (847, 206))),
            }},
            "log_sensitivity": FUJI_SENS | {"page": 4, "grid": 3, "snap": (7, 6), "x_ticks": ticks(151, 365, 575, 786, values=(400, 500, 600, 700)),
                "y_ticks": ticks(212, 422, values=(1, 0)), "images": {
                "B": (3, ((120, 164), (133, 134), (151, 114), (180, 107), (210, 105), (238, 107), (262, 100), (280, 86), (297, 79), (312, 92),
                      (322, 135), (333, 205), (350, 265), (370, 325), (402, 424))),
                "G": (3, ((265, 388), (310, 322), (365, 240), (400, 185), (430, 145), (465, 118), (492, 132), (515, 185), (531, 265), (545, 335),
                      (557, 405))),
                "R": (3, ((476, 405), (500, 350), (530, 270), (562, 190), (590, 125), (625, 101), (655, 125), (672, 180), (685, 240), (697, 320),
                      (705, 400))),
                "C": (3, ((283, 386), (310, 350), (340, 318), (365, 290), (390, 266), (408, 260), (430, 272), (445, 305), (456, 345), (465, 388))),
            }},
            "dyes": FUJI_DYES | {"page": 4, "grid": 2, "snap": (8, 14), "x_ticks": ticks(258.5, 607, 949.1, 1287.1, values=(400, 500, 600, 700)),
                "y_ticks": ticks(93, 426.4, 771.5, 1106.1, 1445.9, values=(2, 1.5, 1, 0.5, 0)), "images": {
                "midscale": (2, ((259.826, 404.802), (291.834, 367.146), (329.49, 282.42), (376.56, 178.866), (414.216, 131.796), (448.106, 118.616),
                      (485.762, 135.562), (517.77, 197.694), (555.426, 329.49), (583.668, 399.154), (621.324, 425.513), (668.394, 404.802),
                      (724.878, 342.67), (781.362, 314.428), (828.432, 338.904), (866.088, 433.044), (903.744, 583.668), (935.752, 762.534),
                      (956.462, 834.08), (986.587, 854.791), (1026.13, 819.018), (1082.61, 734.292), (1148.51, 636.386), (1223.82, 564.84),
                      (1285.95, 542.246), (1336.79, 564.84), (1372.56, 617.558))),
                "d_min": (2, ((259.826, 847.26), (273.006, 903.744), (297.482, 915.041), (348.318, 907.51), (404.802, 899.978), (461.286, 911.275),
                      (527.184, 945.166), (602.496, 990.353), (677.808, 997.884), (753.12, 1007.3), (819.018, 1035.54), (875.502, 1101.44),
                      (922.572, 1186.16), (960.228, 1238.88), (1026.13, 1280.3), (1116.5, 1301.01), (1204.99, 1287.84), (1299.13, 1263.36),
                      (1372.56, 1280.3))),
            }},
            "mtf": FUJI_MTF | {"page": 4, "grid": 1, "snap": (5, 6), "x_ticks": ticks(94.5, 305.6, 401.6, 496.5, 612, 704.6, 794, values=MTF_X, log=True),
                "y_ticks": ticks(5.4, 57, 106, 153, 214, 277, 367, 420.5, 467, 540, 602.4, values=MTF_Y, log=True), "images": {
                "all": (1, ((230, 30), (306, 30), (360, 31), (402, 35), (450, 40), (497, 49), (540, 66), (570, 84), (612, 115), (650, 155), (680, 196),
                      (704, 242), (715, 275), (725, 318))),
            }},
        },
    },
    "sensia-100": {
        "film": "Fujichrome Sensia 100 [RA]", "source": "Fujifilm product information bulletin AF3-091E", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 10, "net_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES,
        "charts": {
            "tone": A_TONE | {"page": 5, "grid": 0, "snap": (5, 6), "joins": {"G": "R", "B": "R"}, "x_ticks": ticks(97.5, 190.5, 280, 370, 461, 554, 646.5, 736.5, 828.5, 922, values=(-3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(4.5, 101, 192.5, 286, 377.5, 470.5, 562.5, 654, 749.5, values=(4, 3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "R": (0, ((143, 135), (190, 136), (240, 142), (281, 150), (320, 167), (350, 187), (370, 203), (395, 240), (415, 278), (430, 312),
                      (462, 385), (480, 422), (505, 472), (553, 560), (600, 615), (646, 660), (690, 694), (736, 720), (780, 734), (828, 738),
                      (890, 739))),
                "G": (0, ((143, 101), (240, 101), (281, 106), (320, 125), (350, 155), (370, 187), (395, 228), (415, 275))),
                "B": (0, ((143, 109), (190, 111), (250, 117), (290, 127), (320, 145), (350, 172), (370, 194), (395, 232), (415, 275))),
            }},
            "log_sensitivity": FUJI_SENS | {"page": 5, "grid": 1, "snap": (7, 6), "x_ticks": ticks(143, 389.5, 635.5, 885, values=(400, 500, 600, 700)),
                "y_ticks": ticks(2.5, 254, 500.5, 747.5, values=(2, 1, 0, -1)), "images": {
                "B": (1, ((130, 527), (137, 470), (145, 385), (155, 300), (168, 245), (185, 218), (210, 211), (240, 216), (265, 205), (288, 197),
                      (305, 212), (325, 260), (345, 310), (362, 370), (370, 430), (376, 515))),
                "G": (1, ((369, 543), (376, 526), (390, 498), (420, 440), (450, 392), (470, 372), (495, 320), (512, 292), (526, 284), (540, 291),
                      (557, 310), (582, 322), (600, 355), (612, 415), (618, 490), (624, 578))),
                "R": (1, ((618, 500), (625, 460), (636, 441), (655, 423), (680, 385), (710, 327), (740, 273), (762, 254), (775, 275), (787, 345),
                      (800, 420), (815, 495), (834, 537))),
            }},
            "dyes": FUJI_DYES | {"page": 5, "grid": 3, "snap": (5, 6), "x_ticks": ticks(142.5, 394.5, 637.5, 885, values=(400, 500, 600, 700)),
                "y_ticks": ticks(116.5, 369.5, 617.5, values=(1, 0.5, 0)), "images": {
                "Y": (3, ((118, 411), (142, 335), (175, 250), (205, 170), (230, 130), (254, 117), (280, 130), (305, 170), (330, 235), (355, 312),
                      (380, 390), (410, 490), (440, 555), (475, 585), (520, 597), (600, 602), (700, 602), (800, 602), (930, 611))),
                "M": (3, ((118, 541), (150, 534), (190, 520), (235, 509), (270, 518), (310, 490), (330, 465), (360, 405), (395, 318), (425, 220),
                      (450, 155), (475, 125), (499, 117), (520, 128), (550, 170), (585, 260), (610, 350), (640, 440), (690, 526), (740, 562),
                      (800, 585), (880, 601), (930, 602))),
                "C": (3, ((124, 484), (170, 505), (230, 531), (300, 552), (370, 563), (410, 561), (450, 545), (490, 515), (530, 468), (575, 400),
                      (607, 354), (640, 295), (680, 220), (720, 158), (755, 127), (783, 117), (815, 127), (850, 165), (885, 225), (931, 326))),
            }},
            "mtf": FUJI_MTF | {"page": 5, "grid": 2, "snap": (5, 6), "x_ticks": ticks(89, 313.5, 411.5, 506.5, 629.5, 726.5, 828.5, values=MTF_X, log=True),
                "y_ticks": ticks(7.5, 66.5, 115.5, 162.5, 231.5, 289.5, 388, 439.5, 486.5, 556, 615, values=MTF_Y, log=True), "images": {
                "all": (2, ((92, 47), (180, 45), (250, 47), (315, 50), (365, 57), (412, 67), (455, 81), (507, 109), (540, 132), (575, 166), (610, 211),
                      (630, 245), (651, 285))),
            }},
        },
    },
    # Two scans, all charts of a sheet in one bitmap
    "fujichrome-100ix": {
        "film": "Fujichrome 100ix [RX] (APS)", "source": "Fujifilm data sheet 163Ai079A, January 1997 (in Japanese)", "process": "E-6 / CR-56",
        "granularity": {"rms_x1000": 10, "net_density": 1.0, "aperture_um": 48},
        "notes": SLIDE_NOTES,
        "charts": {
            "tone": A_TONE | {"page": 6, "grid": 0, "snap": (4, 6), "joins": {"G": "R", "B": "R"},
                "x_ticks": ticks(170.6, 258.8, 351.8, 441.8, 534.1, 625.3, 717.1, 808.8, 900.0, 989.4, values=(-3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(138.2, 230.6, 318.8, 412.9, 506.5, 599.4, 692.4, 782.9, 877.1, values=(4, 3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "R": (0, ((204.1, 248.2), (258.8, 250), (300, 254.7), (351.8, 270.6), (400, 297.6), (441.8, 336.5), (467.6, 374.7), (491.2, 420),
                      (514.7, 467.6), (534.1, 508.8), (561.8, 564.7), (582.4, 601.2), (625.3, 671.8), (650, 707.1), (682.4, 750), (717.1, 789.4),
                      (750, 812.9), (779.4, 827.1), (808.8, 835.3), (850, 842.4), (897.1, 843.5), (957.1, 843.5))),
                "G": (0, ((204.1, 213.5), (258.8, 212.9), (308.8, 215.3), (351.8, 231.2), (385.3, 252.9), (408.8, 274.1), (441.8, 315.3), (461.8, 349.4),
                      (479.4, 382.4), (497.1, 418.8), (514.7, 460), (534.1, 502.4))),
                "B": (0, ((204.1, 225.9), (258.8, 228.8), (305.9, 234.7), (351.8, 251.2), (385.3, 270.6), (408.8, 289.4), (441.8, 322.9), (461.8, 354.1),
                      (479.4, 385.3), (497.1, 421.2), (514.7, 461.2), (534.1, 502.9))),
            }},
            "log_sensitivity": FUJI_SENS | {"kind": "nm → log10 1/(erg/cm²), for 1.0 above D-min", "page": 6, "grid": 0, "snap": (4, 6),
                "x_ticks": ticks(1207.1, 1448.8, 1693.5, 1940.6, values=(400, 500, 600, 700)),
                "y_ticks": ticks(142.9, 391.8, 639.4, 886.5, values=(2, 1, 0, -1)), "images": {
                "B": (0, ((1192.4, 660), (1200.6, 577.6), (1208.2, 524.7), (1214.1, 465.9), (1221.8, 418.8), (1227.6, 392.4), (1239.4, 368.8),
                      (1252.4, 360.6), (1278.8, 361.2), (1312.4, 373.5), (1328.8, 360), (1342.4, 349.4), (1353.5, 354.1), (1364.1, 389.4),
                      (1374.1, 418.8), (1390.6, 448.2), (1402.4, 473.5), (1414.1, 518.8), (1425.9, 583.5), (1434.7, 661.2))),
                "G": (0, ((1435.9, 692.9), (1449.4, 657.1), (1475.9, 598.2), (1502.4, 558.8), (1525.9, 518.8), (1549.4, 468.8), (1564.1, 439.4),
                      (1578.8, 428.2), (1590.6, 434.7), (1611.8, 455.9), (1637.6, 451.8), (1645.3, 462.9), (1652.4, 507.1), (1661.2, 560),
                      (1668.8, 639.4), (1677.6, 722.9))),
                "R": (0, ((1669.4, 639.4), (1678.8, 604.1), (1693.5, 580.6), (1705.3, 572.9), (1728.8, 542.4), (1752.4, 495.3), (1775.9, 448.2),
                      (1796.5, 415.9), (1811.2, 402.4), (1821.2, 412.9), (1830.6, 460), (1846.5, 554.1), (1858.2, 601.2), (1872.9, 648.2),
                      (1892.4, 676.5))),
            }},
            "dyes": FUJI_DYES | {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(400, 716, 5), "page": 6, "grid": 0, "snap": (4, 6),
                "x_ticks": ticks(1212.4, 1462.4, 1703.5, 1950.6, values=(400, 500, 600, 700)),
                "y_ticks": ticks(1295.3, 1548.8, 1794.7, values=(1, 0.5, 0)), "images": {
                "Y": (0, ((1187.1, 1591.8), (1212.4, 1527.6), (1237.1, 1455.9), (1257.6, 1395.9), (1278.2, 1347.1), (1300, 1310.6), (1321.8, 1296.5),
                      (1342.9, 1311.8), (1366.5, 1350), (1384.1, 1397.1), (1404.7, 1464.7), (1422.4, 1526.5), (1437.1, 1576.5), (1462.4, 1648.8),
                      (1487.1, 1697.1), (1510.6, 1732.4), (1534.1, 1755.9), (1569.4, 1770.6), (1640, 1779.4), (1751.8, 1781.8), (1840, 1778.8),
                      (1904.7, 1785.3), (1995.9, 1789.4))),
                "M": (0, ((1184.7, 1718.8), (1212.4, 1713.5), (1237.1, 1706.5), (1263.5, 1697.6), (1290, 1688.2), (1313.5, 1689.4), (1337.1, 1695.3),
                      (1366.5, 1684.1), (1387.1, 1664.7), (1413.5, 1623.5), (1437.1, 1574.7), (1462.4, 1505.9), (1487.1, 1441.2), (1504.7, 1390),
                      (1525.3, 1338.2), (1545.9, 1306.5), (1564.1, 1297.1), (1581.2, 1304.7), (1604.7, 1332.4), (1628.2, 1385.3), (1651.8, 1461.8),
                      (1678.2, 1550), (1703.5, 1614.7), (1728.2, 1664.7), (1757.6, 1707.6), (1792.9, 1738.2), (1845.9, 1758.8), (1898.8, 1773.5),
                      (1995.9, 1782.4))),
                "C": (0, ((1188.2, 1654.7), (1212.4, 1675.3), (1263.5, 1698.2), (1316.5, 1717.6), (1375.3, 1733.5), (1416.5, 1741.2), (1462.4, 1741.8),
                      (1507.6, 1731.8), (1545.9, 1708.8), (1598.8, 1654.1), (1640, 1598.2), (1678.2, 1538.2), (1703.5, 1492.9), (1750.6, 1400),
                      (1781.2, 1350), (1816.5, 1310.6), (1844.7, 1295.9), (1875.3, 1304.1), (1910.6, 1344.1), (1950.6, 1408.8), (1995.9, 1505.9))),
            }},
            "mtf": FUJI_MTF | {"at": np.log10([1.05, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 55]), "page": 6, "grid": 0, "snap": (4, 6),
                "x_ticks": ticks(180.0, 406.1, 500.0, 600.6, 724.4, 821.1, 917.2, values=MTF_X, log=True),
                "y_ticks": ticks(1182.2, 1246.7, 1293.9, 1341.7, 1410.0, 1470.6, 1568.3, 1617.2, 1665.6, 1734.4, 1792.2, values=MTF_Y, log=True), "images": {
                "all": (0, ((180, 1227.8), (243.3, 1225.6), (304.4, 1226.1), (350.6, 1227.8), (406.1, 1232.2), (454.4, 1236.7), (500, 1244.4),
                      (548.9, 1260), (600.6, 1283.9), (632.2, 1306.7), (670, 1341.7), (698.9, 1375), (724.4, 1416.7), (743.3, 1456.1))),
            }},
        },
    },
    "neopan-ortho": {
        "film": "Fujifilm Neopan Ortho, sheet film", "source": "Fujifilm data sheet 163Ai073A, January 1995 (in Japanese)",
        "developments": [dev("D-76", "tone_d76", 12, "tray, 20 °C")],
        "notes": "The sheet has no granularity and no MTF. Its tone curves are for Artdol 1+2 and Copinal; for D-76 it only gives the times and the average gradient, so the curves "
                 "for D-76 are made from Artdol's, see make_film_stocks.py. Copinal's are not traced. Artdol's average gradients are 0.47, 0.53 and 0.57 after 5, 7 and 10 min. The spectral chart is a spectrogram made with 3200 K light. ",
        "charts": {
            "tone_artdol": TONE | {"page": 3, "grid": 1, "snap": (4, 6),
                "x_ticks": ticks(106.5, 198.8, 291.2, 383.5, 475.9, 568.2, 660.6, 752.9, 845.9, values=(-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(1238.2, 1330.0, 1422.9, 1514.7, 1607.1, 1699.4, 1794.1, 1885.3, values=(3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "5": (1, ((151.8, 1874.1), (290, 1873.5), (354.7, 1869.4), (383.5, 1864.7), (431.2, 1852.4), (475.9, 1832.9), (522.4, 1810),
                      (568.2, 1783.5), (613.5, 1761.2), (660.6, 1741.2), (707.6, 1723.5), (752.9, 1707.1), (772.4, 1700))),
                "7": (1, ((151.8, 1874.1), (290, 1873.5), (354.7, 1869.4), (383.5, 1862.9), (431.2, 1844.1), (475.9, 1821.2), (522.4, 1790),
                      (568.2, 1762.9), (613.5, 1738.2), (660.6, 1712.4), (707.6, 1688.8), (752.9, 1667.1), (770.6, 1658.8))),
                "10": (1, ((151.8, 1874.1), (290, 1873.5), (354.7, 1868.8), (383.5, 1861.2), (419.4, 1841.8), (475.9, 1809.4), (522.4, 1774.7),
                      (568.2, 1741.8), (613.5, 1712.4), (660.6, 1681.2), (707.6, 1655.3), (752.9, 1630.6), (770.6, 1621.2))),
            }},
            "gradient": {"kind": "min → average gradient", "at": np.arange(5, 13.3, 0.25), "page": 3, "grid": 1, "snap": (4, 6),
                "x_ticks": ticks(101.6, 288.4, 472.6, 657.9, 842.6, values=(0, 4, 8, 12, 16)),
                "y_ticks": ticks(2136.3, 2230.0, 2321.1, 2413.7, 2506.8, 2598.9, 2690.5, values=(1.2, 1, 0.8, 0.6, 0.4, 0.2, 0)), "images": {
                "D-76": (1, ((470.5, 2519.5), (500.5, 2505.3), (537.4, 2490), (574.2, 2476.8), (611.1, 2468.4), (657.9, 2458.4), (684.7, 2453.7),
                      (716.3, 2448.9))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 3200 K light", "at": np.arange(390, 566, 5), "page": 3, "grid": 1, "snap": (4, 6),
                "x_ticks": ticks(184.1, 429.4, 678.8, 924.1, values=(400, 500, 600, 700)),
                "y_ticks": ticks(408.2, 656.5, values=(1, 0)), "images": {
                "tungsten": (1, ((158.2, 552.9), (170, 537.1), (184.1, 522.4), (200.6, 512.4), (228.8, 500.6), (258.2, 491.8), (287.6, 488.8), (311.2, 492.9),
                      (331.8, 504.7), (350, 516.5), (372.9, 530.6), (400, 542.4), (429.4, 553.5), (467.1, 567.1), (500, 580), (531.8, 595.9),
                      (552.4, 610.6), (570, 632.9), (581.8, 657.6), (587.1, 678.2), (588.2, 692.4))),
            }},
        },
    },
    "neopan-400": {
        "film": "Fujifilm Neopan 400 Professional, 135", "source": "Fujifilm data sheet AF3-706E", "notes": "The sheet has no granularity and no MTF. Its spectral chart is a spectrogram made with 5400 K light. ",
        "developments": [dev("D-76", "tone_d76", 7.5, "small tank, 20 °C")],
        "charts": {
            "tone_d76": TONE | {"page": 8, "grid": 0, "snap": (5, 6), "dark": True, "x_ticks": ticks(524, 640.7, 758, 874, 989.9, 1106.5, 1224.5, 1342.5, 1461, values=(-3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5)),
                "y_ticks": ticks(1244.5, 1363, 1480, 1597, 1714, 1831.5, 1947.9, values=(3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "12": (0, ((530, 1899), (590, 1897), (630, 1894), (665, 1884), (700, 1864), (740, 1831), (758, 1816), (810, 1770), (875, 1716),
                      (930, 1674), (991, 1632), (1050, 1592), (1107, 1552), (1165, 1517), (1225, 1486), (1280, 1459), (1343, 1433), (1400, 1411),
                      (1460, 1388), (1500, 1375))),
                "8.75": (0, ((530, 1899), (590, 1897), (630, 1895), (670, 1888), (710, 1873), (758, 1852), (790, 1835), (850, 1788), (875, 1769),
                      (930, 1727), (991, 1684), (1050, 1644), (1107, 1608), (1165, 1575), (1225, 1544), (1280, 1518), (1343, 1493), (1400, 1472),
                      (1460, 1450), (1503, 1436))),
                "7.5": (0, ((530, 1899), (590, 1897), (630, 1895), (670, 1890), (710, 1882), (758, 1865), (810, 1840), (875, 1807), (930, 1777),
                      (991, 1743), (1050, 1705), (1107, 1673), (1165, 1643), (1225, 1613), (1280, 1588), (1343, 1562), (1400, 1539), (1460, 1516),
                      (1506, 1501))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 5400 K light", "at": np.arange(395, 651, 5)} | {"page": 7, "grid": 0, "snap": (5, 6), "dark": True, "x_ticks": ticks(602, 832.6, 1071, 1304, values=(400, 500, 600, 700)),
                "y_ticks": ticks(2234.5, 2468.5, values=(1, 0)), "images": {
                "daylight": (0, ((577, 2344), (600, 2333), (670, 2335), (725, 2329), (770, 2342), (800, 2358), (834, 2372), (890, 2364), (940, 2368),
                      (980, 2360), (1010, 2351), (1040, 2348), (1073, 2352), (1095, 2367), (1115, 2379), (1150, 2379), (1170, 2387), (1180, 2408),
                      (1188, 2445), (1192, 2482))),
            }},
        },
    },
    "neopan-1600": {
        "film": "Fujifilm Neopan 1600 Professional (Super Presto)", "source": "Fujifilm data sheet AF3-608E", "notes": "The sheet has no granularity and no MTF. Its spectral chart is a spectrogram made with 5400 K light. ",
        "developments": [dev("D-76", "tone_d76", 7.5, "small tank, 20 °C")],
        "charts": {
            "tone_d76": TONE | {"page": 7, "grid": 0, "snap": (5, 6), "dark": True, "x_ticks": ticks(522.5, 637, 752.5, 868, 984.1, 1100, 1216.4, 1332.4, 1446.9, 1561.5, 1677.5, values=(-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)),
                "y_ticks": ticks(313, 428.6, 543.4, 657.4, 773.9, 888.3, 1004, values=(3, 2.5, 2, 1.5, 1, 0.5, 0)), "images": {
                "7.5": (0, ((558, 956), (639, 957), (690, 953), (754, 938), (800, 919), (842, 890), (869, 862), (930, 803), (987, 750), (1050, 696),
                      (1101, 661), (1150, 632), (1218, 599), (1290, 568), (1335, 548), (1390, 527), (1448, 511), (1489, 502))),
                "5.25": (0, ((558, 956), (639, 957), (700, 954), (754, 947), (790, 937), (830, 918), (869, 892), (930, 852), (987, 818), (1050, 783),
                      (1101, 755), (1218, 701), (1335, 655), (1410, 632), (1489, 614))),
                "4": (0, ((558, 956), (639, 957), (700, 956), (754, 953), (790, 945), (830, 930), (869, 913), (930, 880), (987, 852), (1050, 822),
                      (1101, 798), (1218, 753), (1335, 714), (1410, 692), (1489, 672))),
            }},
            "spectrogram": {"kind": "nm → log10 sensitivity to 5400 K light", "at": np.arange(395, 651, 5)} | {"page": 6, "grid": 0, "snap": (5, 6), "dark": True, "x_ticks": ticks(604.5, 840.5, 1078.5, 1311.5, values=(400, 500, 600, 700)),
                "y_ticks": ticks(441, 589.5, values=(1, 0)), "images": {
                "daylight": (0, ((584, 469), (650, 471), (700, 479), (750, 493), (790, 515), (820, 541), (841, 551), (865, 545), (895, 529), (940, 524),
                      (970, 511), (995, 495), (1035, 488), (1065, 493), (1090, 505), (1115, 516), (1135, 511), (1150, 507), (1165, 515),
                      (1175, 540), (1193, 597))),
            }},
        },
    },
    "ektachrome-e100": {
        "film": "Kodak Ektachrome 100D 5294 (the cine film that goes with E100)", "source": "Kodak Ektachrome 100D 5294/7294 data sheet", "process": "E-6",
        "granularity": {"rms_x1000": {"R": 20, "G": 15, "B": 30}, "gross_density": 1.0, "aperture_um": 48},
        "notes": "The tone chart ends before the curves are flat, so D-min is where it ends. The granularity is read off its chart where each curve is at 1.0. "
                 "The dyes are shown in the amounts that together look neutral. ",
        "charts": {
            "tone": A_TONE | {"page": 3, "image": 1, "vivid": 60, "near": 45, "margin": 0.02, "x_ticks": ticks(119, 237, 355, 474, 593, 712, values=(-4, -3, -2, -1, 0, 1)),
                              "y_ticks": ticks(568, 451, 330, 210, 93, values=(0, 1, 2, 3, 4)), "colours": {"R": (222, 40, 50), "G": (20, 125, 70), "B": (60, 90, 160)}},
            "log_sensitivity": SENS | {"page": 3, "image": 2, "vivid": 60, "near": 45, "x_ticks": ticks(127, 706, values=(250, 750)), "y_ticks": ticks(523, 35, values=(-2, 2)),
                                       "colours": {"B": (60, 90, 160), "G": (12, 160, 85), "R": (222, 40, 50)}},
            "dyes": KODAK_SLIDE_DYES | {"page": 4, "image": 1, "vivid": 60, "near": {"M": 32}, "top": True, "x_ticks": ticks(51, 667, values=(400, 700)), "y_ticks": ticks(587, 416, 246, 76, values=(0, 0.5, 1, 1.5)),
                                        "columns": (53, 666), "colours": {"Y": (20, 20, 180), "M": (40, 160, 100), "C": (215, 25, 35)}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 78]), "log": True, "margin": 0.05, "page": 2, "image": 0, "vivid": 60, "near": 45,
                    "x_ticks": ticks(161, 352, 544, 734, values=(1, 10, 100, 1000), log=True), "y_ticks": ticks(529, 367, 206, 43, values=(1, 10, 100, 1000), log=True),
                    "colours": {"B": (60, 90, 160), "G": (12, 160, 85), "R": (222, 40, 50)}},
        },
    },
    "portra-400": {
        "film": "Kodak Professional Portra 400", "source": "Kodak Alaris publication E-4050, revised February 2016", "process": C41,
        "charts": {
            "tone": STATUS_M | {"frame": (81.2, 102.9, 265.6, 287.4), "curves": {25: "B", 26: "G", 27: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (76.2, 343.1, 276.7, 494.6), "curves": {28: "B", 30: "G", 29: "R"}},
            "dyes": DYES | {"frame": (357.1, 103.7, 541.8, 288.1), "curves": {33: "midscale", 34: "d_min"}},
            "mtf": COLOUR_MTF | {"frame": (348.4, 345.4, 551.7, 511.2), "curves": {36: "B", 37: "G", 38: "R"}},
        },
    },
    "portra-800": {
        "film": "Kodak Professional Portra 800", "source": "Kodak Alaris publication E-4040, revised January 2025", "process": C41,
        "notes": "The tone charts for a push of 1 and 2 stops are traced for checks; the preset doesn't use them.",
        "charts": {
            "tone": STATUS_M | {"frame": (81.6, 74.5, 266.2, 258.9), "curves": {1: "B", 2: "G", 3: "R"}},
            "tone_push_1": STATUS_M | {"frame": (81.1, 314.1, 265.6, 498.5), "curves": {5: "B", 6: "G", 7: "R"}},
            "tone_push_2": STATUS_M | {"frame": (357.6, 71.0, 542.2, 255.5), "curves": {8: "B", 9: "G", 10: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (350.2, 313.7, 550.9, 465.4), "curves": {11: "B", 12: "G", 13: "R"}},
            "dyes": DYES | {"page": 5, "frame": (81.1, 101.8, 265.4, 286.1), "curves": {26: "midscale", 25: "d_min"}},
            "mtf": COLOUR_MTF | {"page": 5, "frame": (71.6, 345.7, 274.1, 498.7), "curves": {28: "B", 29: "G", 30: "R"}},
        },
    },
    "portra-160": {
        "film": "Kodak Professional Portra 160", "source": "Kodak Alaris publication E-4051, revised February 2016", "process": C41,
        "charts": {
            "tone": STATUS_M | {"frame": (81.4, 102.1, 266.0, 286.6), "curves": {26: "B", 27: "G", 28: "R"}},
            "log_sensitivity": LAYERS | {"y": (-1, 3), "frame": (73.8, 348.0, 274.2, 499.6), "curves": {29: "B", 30: "G", 31: "R"}},
            "dyes": DYES | {"frame": (355.1, 101.2, 539.5, 285.5), "curves": {37: "midscale", 38: "d_min"}},
            "mtf": COLOUR_MTF | {"frame": (349.0, 350.4, 551.3, 503.5), "curves": {41: "B", 42: "G", 43: "R"}},
        },
    },
    "ektar-100": {
        "film": "Kodak Professional Ektar 100", "source": "Kodak Alaris publication E-4046, revised February 2016", "process": C41,
        "charts": {
            "tone": STATUS_M | {"x": (-3, 2), "at": np.round(np.arange(-3.0, 1.31, 0.1), 3), "frame": (81.2, 107.9, 265.7, 292.4),
                                "curves": {26: "B", 27: "G", 28: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 3), "frame": (74.2, 356.6, 274.7, 508.0), "curves": {29: "B", 30: "G", 31: "R"}},
            "dyes": DYES | {"frame": (357.5, 106.0, 541.8, 290.4), "curves": {37: "midscale", 38: "d_min"}},
            "mtf": COLOUR_MTF | {"frame": (347.6, 358.2, 550.1, 511.2), "curves": {39: "B", 40: "G", 41: "R"}},
        },
    },
    # Not a stock by itself: the nearest film with charts to Wolfen NC500, which has only tone curves
    "portrait-160": {
        "film": "Agfacolor Portrait 160", "source": "Agfa Professional Films, Technical Data F-PF-E4, August 2004", "process": "AP 70 (C-41)",
        "granularity": {"rms_x1000": 3.5, "gross_density": 1.0, "aperture_um": 48},
        "notes": "The sheet calls its other colour negatives (Optima) films with a new red sensitivity; this one still has the older kind, with its peak at 650 nm. "
                 "One MTF curve, measured through a visual filter, stands for the whole film. ",
        "charts": {
            "tone": STATUS_M | {"page": 6, "x": (-3.5, 1.5), "y": (0, 4), "frame": (406.5, 461.4, 532.3, 562.1), "curves": {12: "R", 13: "G", 14: "B"}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum, for 1.0 above D-min", "page": 6, "at": np.arange(380, 721, 5),
                                "x_ticks": ticks(421.0, 516.4, values=(400, 700)), "y_ticks": ticks(174.7, 79.4, values=(-1, 2)), "curves": {6: "B", 7: "G", 8: "R"}},
            "dyes": {"kind": "nm → diffuse spectral density", "page": 6, "at": np.arange(400, 716, 5),
                     "x_ticks": ticks(421.0, 516.4, values=(400, 700)), "y_ticks": ticks(283.2, 219.6, values=(0, 2)), "curves": {9: "d_min", 10: "midscale"}},
            "mtf": {"kind": "cycles/mm → response (%)", "page": 6, "at": CYCLES, "log": True, "x_ticks": ticks(405.1, 532.3, values=(2, 100), log=True),
                    "y_ticks": ticks(415.2, 329.1, values=(10, 150), log=True), "curves": {11: "all"}},
        },
    },
    "ultra-50": agfa_1998("Agfacolor Ultra 50", 4.3, 8, 1, ticks(175.0, 80.2, values=(-1, 2)), (9, 10, 11, 12, 13, 14, 15, 16, 17), ticks(243.4, 318.3, values=(-3, 0))),
    "optima-ii-100": agfa_1998("Agfacolor Optima II 100", 4.0, 7, 0, ticks(159.2, 96.0, values=(0, 2)), (0, 1, 2, 4, 3, 5, 6, 7, 8), ticks(71.6, 171.6, values=(-4, 0))),
    "optima-ii-200": agfa_1998("Agfacolor Optima II 200", 4.5, 7, 1, ticks(159.2, 96.0, values=(0, 2)), (9, 10, 11, 13, 12, 14, 15, 16, 17), ticks(247.8, 347.8, values=(-4, 0))),
    # its exposure axis starts a quarter of a unit further left than its neighbours'
    "optima-ii-400": agfa_1998("Agfacolor Optima II 400", 4.5, 7, 2, ticks(159.2, 96.0, values=(0, 2)), (18, 19, 20, 21, 22, 23, 25, 26, 24), ticks(455.0, 529.9, values=(-3, 0))),
    "vista-100": agfa_vista("Agfa Vista 100", 4.0, 5, 0, ticks(192.2, 93.6, values=(-1, 2)), (21, 20, (23, 22), 25, 24, 26, 29, 30, 28)),
    "vista-200": agfa_vista("Agfa Vista 200", 4.3, 5, 1, ticks(175.7, 110.0, values=(0, 2)), (0, 1, (3, 2), 5, 4, 6, 8, 9, 10)),
    "vista-400": agfa_vista("Agfa Vista 400", 4.5, 5, 2, ticks(175.7, 110.0, values=(0, 2)), (11, 12, 13, 14, 15, 16, 19, 17, 18)),
    "vista-800": agfa_vista("Agfa Vista 800", 5.0, 6, 0, ticks(175.6, 109.9, values=(0, 2)), (0, 1, 2, 3, 4, 5, 7, 8, 6)),
    "ultra-100": agfa_vista("Agfa Ultra 100", 3.8, 6, 1, ticks(192.0, 93.4, values=(-1, 2)), (22, (20, 21), 23, 25, 24, 26, 28, 29, 30)),
    "rsx-ii-50": agfa_rsx(50, 10.0, 0, (0, 1, 2, 18, 20, 19, 17, 21, 31, 30, 32), (392.4, 340.7), "The lowest value on the sensitivity axis is misprinted -0.1; it is -1. "),
    "rsx-ii-100": agfa_rsx(100, 10.0, 1, (3, 4, 5, 14, 16, 15, 13, 22, 28, 27, 29), (393.2, 341.5)),
    "rsx-ii-200": agfa_rsx(200, 12.0, 2, (6, 7, 8, 10, 12, 11, 9, 23, 26, 25, 24), (393.3, 341.6),
                           "Its MTF curve falls from the start, so it can't be split into blur and edge effect; the latter is RSX II 50's. ") | {"edge_effect": 0.37},
    "apx-25": agfapan("Agfapan APX 25", 25, 7.0, 20, 15, 14, ((329.1, 94.0, 538.5, 263.6), (17, 18, 19)), (6, 6, 10), (25, 20, 25)),
    "apx-100": agfapan("Agfapan APX 100", 100, 9.0, 16, 15, 14, ((328.7, 93.4, 539.0, 263.5), (18, 19, 20)), (6, 8, 17), (100, 100, 100), low=(2.0, -1.0)),
    "apx-400": agfapan("Agfapan APX 400", 400, 14.0, 16, 15, 14, ((328.7, 94.0, 538.5, 264.1), (18, 19, 20)), (6, 7, 11), (400, 320, 320), low=(2.0, -1.0)),
    "apx-200-s": {
        "film": "Agfapan APX 200 S", "source": "Agfa, Datenblatt F-APX200S-DE1, July 2001", "granularity": {"rms_x1000": 11.0} | AGFA_RMS,
        "developments": [dev(REFINAL, "tone", 7, "20 °C, drum")],
        "notes": "The German text gives 7 minutes for ISO 200, as beside the granularity, and the English one 9. The curve's time is not named: taken as the 7. ",
        "charts": {
            "tone": TONE | {"page": 2, "at": np.round(np.arange(-4.0, 2.01, 0.1), 3), "x": (-4, 2), "y": (0, 3), "frame": (58.3, 294.5, 267.6, 399.9), "curves": {16: "7"}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "page": 2, "at": np.arange(380, 791, 5), "x_ticks": ticks(68.3, 252.6, values=(400, 800)),
                                "y_ticks": ticks(232.1, 47.9, values=(-2, 2)), "curves": {15: "0.3 above fog"}},
            "mtf": {"kind": "cycles/mm → response (%)", "page": 2, "at": CYCLES, "log": True, "x_ticks": ticks(321.7, 531.1, values=(2, 100), log=True),
                    "y_ticks": ticks(190.3, 49.0, values=(10, 150), log=True), "curves": {14: "mtf"}},
        },
    },
    "scala-200x": {
        "film": "Agfa Scala 200x", "source": "Agfa, Technical Data F-SW12-E6, 6th edition, August 2000", "process": "Scala", "granularity": {"rms_x1000": 11.0} | AGFA_RMS,
        "notes": "Curves for the standard process and for one pull and three pushes. ",
        "charts": {
            "tone": {"kind": "log H (lux·s, daylight) → visual density", "page": 2, "at": np.round(np.arange(-2.0, 3.01, 0.05), 3), "x_ticks": ticks(56.4, 265.1, values=(-3, 3)),
                     "y_ticks": ticks(698.4, 593.2, values=(0, 3)), "curves": {0: "print", 1: "pull 1", 2: "push 1", 3: "push 2", 4: "push 3"}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "page": 2, "at": np.arange(380, 721, 5), "x_ticks": ticks(341.2, 511.3, values=(400, 700)),
                                "y_ticks": ticks(698.3, 528.2, values=(-1, 2)), "curves": {20: "print"}},
            "mtf": {"kind": "cycles/mm → response (%)", "page": 2, "at": CYCLES, "log": True, "x_ticks": ticks(321.3, 531.2, values=(2, 100), log=True),
                    "y_ticks": ticks(470.1, 328.6, values=(10, 150), log=True), "curves": {19: "all"}},
        },
    },
    # Agfa's aerial films, sold by Rollei for cameras.  The curves are for a processing machine's developer, but where its time gives the 0.65 that Rollei develops to, or the nearest to it
    "rollei-infrared-400": {
        "film": "Agfa Aviphot Pan 400S (Rollei Infrared 400)", "source": "Agfa, Aviphot Pan 400S, January 2006; Rollei Infrared data sheet R012101", "granularity": {"rms_x1000": 11.0, "gross_density": 1.0, "aperture_um": 50}, "fog": {"0.333": [[0.0, 0.08]], "0.7": [[0.0, 0.09]], "1.167": [[0.0, 0.12]]},
        "developments": [dev("G 74 c", "tone", 0.42, "30 °C, processing machine")],
        "notes": "That the two are one film is inferred: their sensitivity charts and resolutions match. Granularity is Rollei's; Agfa has 14, at a contrast of 0.90. The curves start above the unexposed film, whose density is in a table. ",
        "charts": {
            "tone": {"kind": "log H (lux·s) → diffuse density", "at": np.round(np.arange(-3.0, -0.1, 0.1), 3), "page": 4, "grid": 0, "snap": (3, 6), "dark": True,
                    "x_ticks": ticks(82, 656, values=(-3, 0)), "y_ticks": ticks(497, 40, values=(0, 2.4)),
                    "images": {"0.333": (0, ((84, 475), (103, 473), (122, 468), (141, 461), (160, 451), (179, 439.5), (198, 427.5), (217, 415), (236, 403.5), (255, 393), (274, 382), (293, 371.5), (312, 361), (331, 351.5), (350, 341), (369, 331.5), (388, 322), (407, 312), (426, 301.5), (445, 291.5), (464, 281.5), (483, 271.5), (502, 259.5), (521, 247.5), (540, 235.5), (559, 223), (578, 212), (597, 203), (616, 195))), "0.7": (0, ((84, 467), (103, 455.5), (122, 444), (141, 429.5), (160, 411.5), (179, 391.5), (198, 370.5), (217, 351), (236, 333.5), (255, 318), (274, 303.5), (293, 290.5), (312, 277.5), (331, 263.5), (350, 245.5), (369, 228.5), (388, 213), (407, 199), (426, 185), (445, 171.5), (464, 157), (483, 144), (502, 131), (521, 117.5), (540, 104), (559, 89), (578, 73.5), (597, 59.5), (616, 49.5))), "1.167": (0, ((84, 451.5), (103, 435.5), (122, 421.5), (141, 403.5), (160, 383.5), (179, 363.5), (198, 343.5), (217, 325.5), (236, 300), (255, 278), (274, 258.5), (293, 237), (312, 214.5), (331, 193.5), (350, 167), (369, 139.5), (388, 113.5), (407, 89.5), (426, 69.5), (445, 51.5)))}},
            "log_sensitivity": {"kind": "nm → log10 1/(mJ/m²), for 1.0 above fog", "at": np.arange(380, 816, 5), "page": 2, "grid": 0, "snap": (2, 5), "dark": True,
                    "x_ticks": ticks(129, 633, values=(350, 800)), "y_ticks": ticks(501, 45, values=(0, 3.5)),
                    "images": {"0.3 above fog": (0, ((148, 77), (160, 82), (168, 84.5), (175, 80), (184, 81.5), (196, 85), (220, 89), (244, 95), (256, 100.5), (268, 110.5), (280, 120), (292, 123), (304, 121), (316, 113), (328, 104), (336, 100), (352, 96), (376, 91.5), (388, 89.5), (400, 91.5), (412, 94), (430, 94.5), (448, 90.5), (460, 86), (472, 82), (482, 79), (496, 88), (503, 97), (508, 111), (513, 140), (518, 155), (524, 157.5), (538, 161), (544, 165), (556, 189), (567, 227), (573, 262), (580, 306), (585, 325), (592, 344), (604, 374), (616, 403), (628, 431.5), (640, 458.5), (652, 484)))}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 79]), "page": 2, "grid": 1, "snap": (2, 7), "dark": True, "log": True,
                    "x_ticks": ticks(128.5, 193.5, 258.5, 323.5, 388.5, 453.5, 519, values=(2, 5, 10, 20, 40, 60, 80), log=True), "y_ticks": ticks(393, 150, values=(1, 100), log=True),
                    "images": {"mtf": (1, ((130, 138.5), (162, 138.5), (194, 138.5), (210, 137.5), (242, 137.5), (258, 136.5), (290, 135.5), (322, 135.5), (338, 137.5), (354, 141.5), (370, 144), (386, 148), (402, 151.5), (418, 157), (434, 161.5), (450, 167.5), (466, 172.5), (482, 178), (498, 183.5), (517, 190)))}},
        },
    },
    "rollei-retro-80s": {
        "film": "Agfa Aviphot Pan 80 (Rollei Retro 80S)", "source": "Agfa, Aviphot Pan 80, March 2004", "granularity": {"rms_x1000": 9.0, "gross_density": 1.0, "aperture_um": 50},
        "developments": [dev("G 74 c", "tone", 0.333, "30 °C, processing machine")],
        "notes": "The sensitivity chart's scale is absolute. Granularity is read off its chart (42 s), where Rollei says 14 without a density. ",
        "charts": {
            "tone": {"kind": "log H (lux·s) → diffuse density", "at": np.round(np.arange(-3.0, -0.2, 0.1), 3), "page": 4, "grid": 1, "snap": (4, 9), "dark": True,
                    "x_ticks": ticks(125.5, 986, values=(-3, 0)), "y_ticks": ticks(746, 61, values=(0, 2.4)),
                    "images": {"0.333": (1, ((132, 724), (190, 725), (306, 722), (364, 720.5), (393, 716.5), (422, 710), (451, 698.5), (480, 680.5), (509, 657), (538, 633), (567, 606.5), (596, 585), (625, 563), (654, 542), (683, 520.5), (741, 478), (799, 432.5), (857, 387), (915, 342), (922, 336))), "0.5": (1, ((132, 724), (190, 725), (306, 721.5), (364, 717), (393, 712.5), (422, 704), (451, 686.5), (480, 665), (509, 637.5), (538, 609), (567, 577), (596, 544.5), (625, 514.5), (683, 458), (712, 430), (741, 404), (770, 377.5), (828, 328), (886, 278), (915, 254), (922, 248))), "0.667": (1, ((132, 724), (190, 725), (306, 720.5), (335, 717.5), (364, 713), (393, 709.5), (422, 698), (451, 677), (480, 653), (509, 625), (538, 585.5), (567, 544), (596, 503.5), (625, 465.5), (654, 430.5), (683, 400.5), (712, 372.5), (741, 345), (770, 320), (799, 296.5), (828, 272), (857, 248), (886, 223), (915, 197), (922, 191))), "1.167": (1, ((132, 724), (190, 725), (277, 719), (306, 715.5), (335, 710), (364, 701.5), (393, 690), (422, 672), (451, 650), (480, 619), (509, 583), (538, 532.5), (567, 472.5), (596, 411.5), (625, 363), (654, 322), (683, 287.5), (712, 256), (741, 228), (770, 202), (799, 178), (828, 155.5), (857, 132), (886, 109), (915, 82), (922, 76)))}},
            "log_sensitivity": {"kind": "nm → log10 1/(mJ/m²), for 1.0 above fog", "at": np.arange(380, 776, 5), "page": 2, "grid": 2, "snap": (2, 5), "dark": True,
                    "x_ticks": ticks(53, 498, values=(300, 800)), "y_ticks": ticks(360, 32, values=(0, 3)),
                    "images": {"0.3 above fog": (2, ((104, 266.5), (113, 256), (122, 246), (127, 240), (131, 232), (140, 225), (149, 218), (158, 215.5), (194, 215.5), (203, 217.5), (212, 222.5), (219, 226), (230, 226.5), (239, 215.5), (248, 208), (257, 203.5), (284, 202.5), (293, 194.5), (302, 187.5), (311, 183.5), (320, 183.5), (329, 194), (338, 206.5), (343, 212), (352, 211), (356, 212), (365, 206.5), (374, 201), (383, 193), (392, 189), (401, 187.5), (410, 182), (419, 177.5), (428, 176.5), (437, 176.5), (442, 181), (446, 195), (455, 233.5), (464, 279.5), (473, 322.5), (477, 340)))}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 99]), "page": 2, "grid": 1, "snap": (2, 5), "dark": True, "log": True,
                    "x_ticks": ticks(83, 537, values=(1, 100), log=True), "y_ticks": ticks(504, 116, values=(10, 100), log=True),
                    "images": {"mtf": (1, ((174, 99.5), (195, 99), (212, 99), (229, 99), (246, 100), (263, 101.5), (280, 104.5), (297, 107.5), (314, 111), (331, 115), (348, 119.5), (365, 124), (382, 131), (399, 138), (416, 148), (433, 159), (450, 172), (467, 186), (484, 200.5), (501, 215), (518, 229.5), (537, 246)))}},
        },
    },
    "rollei-superpan-200": {
        "film": "Agfa Aviphot Pan 200 (Rollei Superpan 200)", "source": "Agfa, Aviphot Pan 200, February 2004; Rollei Superpan 200 data sheet, July 2021", "granularity": {"rms_x1000": 14.0, "gross_density": 1.0, "aperture_um": 50},
        "developments": [dev("G 74 c", "tone", 10, "20 °C, by hand on a rewind unit")],
        "notes": "Exposures are relative. Granularity is Rollei's; Agfa's chart has 19, at a contrast of 1.20. MTF for the lowest contrast (0.8). ",
        "charts": {
            "tone": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.1, 3.0, 0.1), 3), "page": 8, "grid": 2, "snap": (3, 6), "dark": True,
                    "x_ticks": ticks(82, 654, values=(0, 3)), "y_ticks": ticks(497, 42, values=(0, 2.5)),
                    "images": {"10": (2, ((86, 478), (105, 476), (124, 474), (143, 472), (162, 469), (181, 465), (200, 460), (219, 454), (238, 447), (257, 438), (276, 426.5), (295, 411), (314, 392.5), (333, 375), (352, 359.5), (371, 343.5), (390, 328), (428, 299.5), (466, 271), (504, 240.5), (542, 212), (561, 199), (580, 187), (618, 165), (637, 154), (652, 146))), "15": (2, ((86, 476.5), (105, 473), (124, 469), (143, 466), (162, 461), (181, 454), (200, 444.5), (219, 432), (238, 415.5), (257, 398.5), (276, 382.5), (314, 351), (352, 316.5), (390, 281.5), (428, 243.5), (466, 207), (504, 173), (542, 139.5), (580, 109), (618, 80.5), (652, 56))), "20": (2, ((86, 464.5), (105, 462), (124, 458), (143, 451), (162, 439), (181, 426), (200, 412), (219, 398), (238, 381), (257, 364), (276, 345.5), (314, 305.5), (333, 283), (352, 258.5), (371, 234.5), (390, 213.5), (428, 176), (466, 142), (504, 112), (542, 84), (599, 45)))}},
            "log_sensitivity": {"kind": "nm → log10 1/(mJ/m²), for 1.0 above fog", "at": np.arange(380, 776, 5), "page": 2, "grid": 1, "snap": (2, 5), "dark": True,
                    "x_ticks": ticks(53, 498, values=(300, 800)), "y_ticks": ticks(360, 32, values=(0, 3)),
                    "images": {"0.3 above fog": (1, ((96, 291), (106, 263), (116, 245), (126, 231.5), (136, 221), (146, 213.5), (156, 210.5), (166, 209.5), (180, 209.5), (190, 211), (206, 214.5), (226, 216.5), (236, 216.5), (246, 213), (256, 207.5), (266, 196.5), (276, 185.5), (286, 179.5), (296, 174.5), (306, 171.5), (316, 174), (326, 175.5), (336, 176.5), (346, 181.5), (356, 185), (366, 186.5), (376, 185), (386, 178), (396, 180), (411, 180.5), (416, 177), (426, 168), (436, 162), (442, 165), (446, 172.5), (456, 225.5), (466, 289), (474, 340)))}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.6, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 99]), "page": 3, "grid": 2, "snap": (2, 5), "dark": True, "log": True,
                    "x_ticks": ticks(82, 536, values=(1, 100), log=True), "y_ticks": ticks(504, 116, values=(10, 100), log=True),
                    "images": {"mtf": (2, ((182, 90.5), (210, 91.5), (227, 92), (244, 93), (278, 94), (295, 95), (312, 96), (329, 99), (346, 102), (363, 105.5), (380, 109.5), (397, 115), (414, 121), (431, 128), (448, 136.5), (465, 147), (482, 160), (499, 172), (516, 183), (533, 195), (536, 197)))}},
        },
    },
    # Filmotec's sheets (ORWO, now Wolfen).  All but NP100's sensitivity are bitmaps.  Their Vorschrift 1182 is D-96, 1102 is D-76 and 2182 is D-97.  Granularities are upper limits ("≤")
    "wolfen-un54": {
        "film": "Filmotec UN 54", "source": "Filmotec, Technische Informationen TI-UN54-IX/2013", "granularity": {"rms_x1000": 12, "net_density": 1.0}, "exposure_index": {"D-96": 64, "ORWO 1183": 100},
        "developments": [dev("ORWO 1183", "tone_1183", 4, "Vorschrift 1183, 21 °C"), dev("D-96", "tone_d96", 6, "Vorschrift 1182, 21 °C")],
        "notes": "Exposures are relative. The curve is for Vorschrift 1182 (ISO 64); for 1183 the sheet has only the speed. m30, the MTF at 30 cycles/mm, is at least 0.80. ",
        "charts": {
            "tone_d96": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 4.21, 0.1), 3), "page": 2, "grid": 5, "snap": (2, 5), "dark": True,
                     "x_ticks": ticks(97, 664, values=(0, 4.2)), "y_ticks": ticks(415, 28, values=(0, 3)), "images": {
                "6": (5, ((98, 377.5), (101, 377.5), (125, 377.5), (149, 376.5), (173, 373), (197, 367.5), (222, 359.5), (245, 349.5), (267, 338.5), (288, 325.5), (309, 312), (329, 297.5), (353, 281.5), (374, 267.5), (396, 255.5), (425, 240.5), (447, 229.5), (478, 216.5), (506, 207.5), (529, 200.5), (553, 195.5), (577, 191.5), (601, 186.5), (628, 181.5), (652, 178.5), (660, 178), (663, 177.8)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 651, 5), "page": 2, "grid": 4, "snap": (2, 6), "dark": True,
                     "x_ticks": ticks(120, 681, values=(400, 700)), "y_ticks": ticks(414, 28, values=(0, 2)), "images": {
                "0.3 above fog": (4, ((121, 75), (124, 73), (147, 65.5), (171, 72), (195, 77.5), (218, 91), (238, 106.5), (254, 125), (270, 144.5), (291, 156.5), (314, 149), (332, 132), (349, 115), (372, 105.5), (396, 98.5), (420, 92.5), (444, 91.5), (468, 94.5), (498, 104.5), (521, 96), (544, 106), (552, 129.5), (557, 153.5), (562, 179.5), (566, 204), (570, 228.5), (574, 256), (578, 285.5), (582, 314.5)))}},
        },
    },
    "wolfen-un54-reversal": {
        "film": "Filmotec UN 54, reversed", "source": "Filmotec, Technische Informationen TI-UN54-IX/2013", "process": "B&W reversal",
        "notes": "Exposures are relative. Vorschrift 4185, to a contrast of 1.1. The sheet gives no speed and no granularity for it. ",
        "charts": {
            "tone": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 4.21, 0.1), 3), "page": 2, "grid": 3, "snap": (2, 5), "dark": True,
                     "x_ticks": ticks(98, 663, values=(0, 4.2)), "y_ticks": ticks(434, 30, values=(0, 3)), "images": {
                "print": (3, ((99, 140), (102, 140), (126, 140), (150, 141), (174, 143), (198, 144), (223, 148), (247, 153.5), (281, 168.5), (304, 186.5), (320, 205.5), (335, 224.5), (351, 244), (366, 263), (385, 286), (401, 304.5), (425, 328), (444, 343.5), (465, 357), (490, 371), (513, 380), (536, 387), (560, 391), (587, 394), (611, 397), (635, 398.5), (659, 399), (662, 399)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 651, 5), "page": 2, "grid": 4, "snap": (2, 6), "dark": True,
                     "x_ticks": ticks(120, 681, values=(400, 700)), "y_ticks": ticks(414, 28, values=(0, 2)), "images": {
                "negative": (4, ((121, 75), (124, 73), (147, 65.5), (171, 72), (195, 77.5), (218, 91), (238, 106.5), (254, 125), (270, 144.5), (291, 156.5), (314, 149), (332, 132), (349, 115), (372, 105.5), (396, 98.5), (420, 92.5), (444, 91.5), (468, 94.5), (498, 104.5), (521, 96), (544, 106), (552, 129.5), (557, 153.5), (562, 179.5), (566, 204), (570, 228.5), (574, 256), (578, 285.5), (582, 314.5)))}},
        },
    },
    "wolfen-np100": {
        "film": "Wolfen NP100", "source": "Filmotec, Datenblatt WOLFEN NP100, undated (2022)", "granularity": {"rms_x1000": 12, "net_density": 1.0}, "exposure_index": {"D-96": 64, "ORWO 1183": 100},
        "developments": [dev("ORWO 1183", "tone_1183", 4, "Vorschrift 1183, 21 °C"), dev("D-96", "tone_d96", 6, "Vorschrift 1182, 21 °C")],
        "notes": "Exposures are relative. The curve is for Vorschrift 1182 (ISO 64); for 1183 the sheet has only the speed. m30 is above 0.80. ",
        "charts": {
            "tone_d96": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 4.21, 0.1), 3), "page": 2, "grid": 0, "snap": (2, 5), "dark": True,
                     "x_ticks": ticks(80, 585, values=(0, 4.2)), "y_ticks": ticks(398, 21, values=(0, 3)), "images": {
                "6": (0, ((81, 382), (84, 382), (108, 382), (132, 381), (156, 379), (180, 375), (203, 367.5), (228, 355.5), (249, 342.5), (270, 328.5), (290, 313.5), (310, 298.5), (336, 278.5), (355, 262.5), (375, 247.5), (396, 234), (417, 221.5), (448, 206), (470, 195), (493, 186.5), (517, 180), (541, 174), (565, 169.5), (581, 167.5), (584, 167.2)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 651, 5), "page": 3, "x_ticks": ticks(117.0, 299.4, values=(400, 700)), "y_ticks": ticks(287.3, 162.1, values=(0, 2)),
                                "curves": {0: "0.3 above fog"}},
        },
    },
    "wolfen-p400": {
        "film": "Filmotec P 400", "source": "Filmotec, Technische Informationen TI-P400-XI/2010", "granularity": {"rms_x1000": 18, "net_density": 1.0}, "exposure_index": {"D-76": 250},
        "developments": [dev("D-76", "tone_d76", 6, "Vorschrift 1102, 20 °C")],
        "notes": "Exposures are relative. No MTF. ",
        "charts": {
            "tone_d76": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 3.81, 0.1), 3), "page": 2, "grid": 0, "snap": (2, 8), "dark": True,
                     "x_ticks": ticks(105.5, 695.5, values=(0, 4.2)), "y_ticks": ticks(557.5, 133.5, values=(0, 1.8)), "images": {
                "6": (0, ((108, 531.5), (111, 531.5), (135, 530.5), (159, 530.5), (183, 528.5), (207, 525.5), (237, 518), (260, 509), (281, 496), (300, 481), (321, 463.5), (339, 446.5), (355, 428), (371, 409), (388, 391.5), (406, 371.5), (425, 348.5), (448, 321.5), (465, 303.5), (491, 278.5), (509, 262.5), (532, 243.5), (552, 229), (574, 212), (594, 198), (616, 186), (638, 175), (644, 174.5)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 656, 5), "page": 2, "grid": 1, "snap": (2, 9), "dark": True,
                     "x_ticks": ticks(131, 647, values=(400, 700)), "y_ticks": ticks(551, 119, values=(1, 4)), "images": {
                "0.3 above fog": (1, ((132, 211.5), (135, 210.5), (159, 206.5), (183, 207), (205, 218.5), (228, 229), (248, 243.5), (268, 260.5), (290, 271.5), (315, 256.5), (336, 243), (355, 227.5), (379, 224.5), (403, 222), (427, 220), (451, 224), (479, 229.5), (503, 226.5), (525, 239.5), (532, 265.5), (538, 293), (545, 325.5), (551, 352), (556, 375.5), (565, 426), (569, 451), (573, 475.5), (578, 492)))}},
        },
    },
    "wolfen-dn21": {
        "film": "Filmotec DN 21", "source": "Filmotec, Technische Informationen TI-DN21-XI/2010", "granularity": {"rms_x1000": 9, "net_density": 1.0}, "exposure_index": {"D-96": 13},
        "developments": [dev("D-96", "tone_d96", 6, "Vorschrift 1182, 21 °C")],
        "notes": "Exposures are relative. The sheet gives no speed; ISO 13 is what shops sell it as. m30 is at least 0.80. ",
        "charts": {
            "tone_d96": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 4.21, 0.1), 3), "page": 2, "grid": 1, "snap": (2, 8), "dark": True,
                     "x_ticks": ticks(126, 754, values=(0, 4.2)), "y_ticks": ticks(509, 39, values=(0, 3)), "images": {
                "4.5": (1, ((127, 471.5), (171, 468), (200, 466), (240, 459), (260, 455), (283, 448), (312, 436), (323, 431), (334, 426), (345, 420), (363, 411), (374, 404), (385, 398), (403, 388), (425, 376), (454, 359.5), (476, 347), (494, 337), (516, 325), (534, 315), (556, 301), (585, 284), (607, 271), (625, 261), (647, 249), (676, 235), (698, 226), (716, 219), (738, 211.5), (749, 207.5))),
                "6": (1, ((127, 471.5), (171, 468), (200, 465), (240, 456.5), (260, 448), (283, 438), (312, 425), (323, 418), (334, 412), (345, 405), (363, 394), (374, 388), (385, 381), (403, 371), (425, 358), (454, 340), (476, 326), (494, 314), (516, 300), (534, 289), (556, 276), (585, 258.5), (607, 245), (625, 234), (647, 222), (676, 208), (698, 198), (716, 191), (738, 183), (749, 179.5))),
                "7.5": (1, ((127, 471.5), (171, 468), (200, 464.5), (240, 454), (260, 445), (283, 433), (312, 416), (323, 410), (334, 403), (345, 396), (363, 384), (374, 376.5), (385, 369), (403, 356.5), (425, 341.5), (454, 322), (476, 307), (494, 295), (516, 280.5), (534, 269), (556, 254), (585, 235), (607, 221), (625, 210), (647, 198), (676, 182), (698, 171), (716, 162), (738, 153), (749, 148.5)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 661, 5), "page": 2, "grid": 2, "snap": (2, 9), "dark": True,
                     "x_ticks": ticks(129, 703, values=(400, 700)), "y_ticks": ticks(478, 42, values=(0, 2)), "images": {
                "0.3 above fog": (2, ((130, 77.8), (133, 75.5), (155, 64.5), (178, 72), (199, 84), (220, 96), (238, 113), (257, 129.5), (272, 149.5), (284, 171.5), (294, 196.5), (304, 218.5), (316, 240), (340, 238), (353, 217.5), (367, 198), (384, 180), (402, 164), (424, 153), (447, 144.5), (470, 153), (488, 169), (508, 184), (520, 208), (529, 230.5), (541, 255), (555, 275), (575, 290), (593, 306), (611, 343.5), (619, 368.5), (628, 389.5)))}},
        },
    },
    "wolfen-dp31": {
        "film": "Filmotec DP 31", "source": "Filmotec, Technische Informationen TI-DP31-XI/2010", "granularity": {"rms_x1000": 9, "net_density": 1.0}, "exposure_index": {"D-96": 3},
        "developments": [dev("D-96", "tone_d96", 6, "Vorschrift 1182, 21 °C")],
        "notes": "Exposures are relative. The sheet gives no speed; ISO 3 is what shops sell it as. m30 is at least 0.70. ",
        "charts": {
            "tone_d96": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.0, 4.21, 0.1), 3), "page": 2, "grid": 3, "snap": (2, 5), "dark": True,
                     "x_ticks": ticks(124, 729, values=(0, 4.2)), "y_ticks": ticks(449, 37, values=(0, 3)), "images": {
                "6": (3, ((125, 444), (128, 444), (152, 444), (176, 444), (200, 443), (224, 440), (248, 435), (271, 426), (293, 414.5), (312, 399.5), (331, 381), (347, 363), (362, 344), (377, 325), (391, 305.5), (405, 285), (419, 264.5), (433, 243.5), (447, 222.5), (461, 203), (475, 183.5), (491, 164), (507, 146), (524, 128), (542, 111.5), (561, 96.5), (581, 82.5), (604, 69), (626, 58), (649, 48.5), (673, 41.5), (710, 33), (720, 32.5), (728, 31.8)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 651, 5), "page": 2, "grid": 2, "snap": (2, 6), "dark": True,
                     "x_ticks": ticks(124, 725, values=(400, 700)), "y_ticks": ticks(428, 28, values=(0, 2.5)), "images": {
                "0.3 above fog": (2, ((125, 70.8), (128, 70.5), (152, 75.5), (171, 92), (188, 109), (205, 126.5), (228, 152.5), (243, 172), (257, 195.5), (269, 217), (281, 239), (296, 259), (328, 263), (348, 249), (364, 229), (381, 210.5), (403, 199.5), (428, 179.5), (449, 166.5), (473, 165), (497, 166), (528, 177), (540, 198), (552, 219.5), (564, 240.5), (576, 263.5), (587, 287.5), (596, 312), (604, 335), (612, 360), (619, 383)))}},
        },
    },
    "wolfen-tf12": {
        "film": "Filmotec TF 12d", "source": "Filmotec, Technische Informationen TI-TF12d-XI/2010",
        "developments": [dev("D-97", "tone_d97", 5, "Vorschrift 2182, 21 °C")],
        "notes": "Exposures are relative. The curve is for green light of 10 µs. No speed and no granularity. The target density for digital sound tracks is 1.30. ",
        "charts": {
            "tone_d97": {"kind": "relative log H → diffuse density", "at": np.round(np.arange(0.95, 3.86, 0.05), 3), "page": 2, "grid": 3, "snap": (2, 5), "dark": True,
                     "x_ticks": ticks(117, 817.5, values=(0, 4.2)), "y_ticks": ticks(669, 44.5, values=(0, 5)), "images": {
                "5": (3, ((272, 661), (296, 661), (321, 660), (345, 659), (371, 657), (395, 652), (422, 637.5), (439, 620.5), (452, 599), (462, 575.5), (474, 545), (483, 520), (491, 495), (498, 469.5), (505, 443), (511, 419), (522, 375), (529, 347), (535, 323), (542, 296), (549, 271), (556, 244.5), (563, 220), (572, 195.5), (583, 172), (594, 150.5), (607, 129.5), (624, 107.5), (643, 91.5), (663, 77.5), (686, 67.5), (709, 60.5), (733, 55), (757, 52.5), (763, 52)))}},
            "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(400, 671, 5), "page": 3, "grid": 2, "snap": (2, 6), "dark": True,
                     "x_ticks": ticks(150, 782, values=(400, 700)), "y_ticks": ticks(574, 101, values=(-0.5, 2.5)), "images": {
                "0.3 above fog": (2, ((151, 199.5), (154, 198.5), (178, 195.5), (201, 203), (222, 215.5), (241, 230.5), (260, 247), (278, 264.5), (296, 282), (312, 301), (333, 314), (356, 303.5), (370, 283), (384, 259.5), (399, 240), (418, 223.5), (439, 210.5), (460, 196.5), (483, 189), (507, 185), (531, 192), (554, 199), (576, 214), (590, 234.5), (604, 256.5), (616, 278), (628, 301), (639, 324), (649, 347), (659, 370.5), (669, 393), (681, 425.5), (688, 448.5), (695, 472.5), (704, 498), (714, 522.5), (720, 533.5)))}},
            "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([10.1, 15, 20, 25, 30, 40, 50, 60, 70, 79]), "log": True, "page": 2, "grid": 2, "snap": (2, 4), "dark": True,
                    "x_ticks": ticks(125, 838, values=(10, 100), log=True), "y_ticks": ticks(440, 84, values=(10, 100), log=True), "images": {"mtf": (2, ((126, 87.8), (129, 88), (169, 89), (209, 89.5), (249, 90), (289, 91), (329, 92), (369, 94), (409, 96), (456, 100.5), (496, 104.5), (536, 110), (589, 117.5), (629, 125), (668, 135), (707, 146), (745, 158.5), (758, 163.5)))}},
        },
    },
    "wolfen-nc400": {
        "film": "Wolfen NC400", "source": "InovisCoat, Datenblatt WOLFEN NC400, 16 September 2024", "process": C41,
        "notes": "The sheet has only the tone curves, the base (125 µm triacetate, grey) and ISO 400. Its colour charts are optima-ii-400's, see make_colour_stocks.py. ",
        "charts": {"tone": STATUS_M | {"page": 2, "x": (-4, 1), "y": (0, 4), "frame": (90.3, 147.5, 286.8, 322.4), "curves": {0: "R", 1: "G", 2: "B"}}},
    },
    # Harman.  Kentmere's three films have no charts at all on their sheets: speeds, developing times and long exposures only.  See make_film_stocks.py for what stands in
    "kentmere-100": {
        "film": "Kentmere Pan 100", "source": "Harman technology, KENTMERE PAN 100 technical information, B26 (February 2026)", "exposure_index": 100,
        "developments": [dev("D-76", "tone_d76", 9, "stock, 20 °C, intermittent agitation (as ID-11)"), dev("ILFOTEC DD-X", "tone_ddx", 10.5, "1+4, 20 °C, intermittent agitation"),
                         dev("ILFOTEC HC", "tone_ilfotec_hc", 6.5, "1+31, 20 °C, intermittent agitation"), dev("Microphen", "tone_microphen", 8.5, "stock, 20 °C, intermittent agitation")],
        "notes": "No charts. ", "charts": {},
    },
    "kentmere-200": {
        "film": "Kentmere Pan 200", "source": "Harman technology, KENTMERE PAN 200 technical information, March 2025", "exposure_index": 200,
        "developments": [dev("D-76", "tone_d76", 7.5, "stock, 20 °C, intermittent agitation (as ID-11)"), dev("ILFOTEC DD-X", "tone_ddx", 9, "1+4, 20 °C, intermittent agitation"),
                         dev("ILFOTEC HC", "tone_ilfotec_hc", 6, "1+31, 20 °C, intermittent agitation"), dev("Microphen", "tone_microphen", 5.5, "stock, 20 °C, intermittent agitation")],
        "notes": "No charts. ", "charts": {},
    },
    "kentmere-400": {
        "film": "Kentmere Pan 400", "source": "Harman technology, KENTMERE PAN 400 technical information, B26 (February 2026)", "exposure_index": 400,
        "developments": [dev("D-76", "tone_d76", 9.5, "stock, 20 °C, intermittent agitation (as ID-11)"), dev("ILFOTEC DD-X", "tone_ddx", 11.5, "1+4, 20 °C, intermittent agitation"),
                         dev("ILFOTEC HC", "tone_ilfotec_hc", 8, "1+31, 20 °C, intermittent agitation"), dev("Microphen", "tone_microphen", 8, "stock, 20 °C, intermittent agitation")],
        "notes": "No charts. ", "charts": {},
    },
    # Maco's sheets for the RPX films, which are reported to be Kentmere's (most developing times are the same).  Seven or eight points, joined by straight lines
    "rpx-100": {
        "film": "Rollei RPX 100", "source": "Maco Photo Products, Rollei RPX 100 data sheet R210401 (2021)", "granularity": {"rms_x1000": 7},
        "filter_factors": {"8": 1.5, "15": 3, "22": 4, "25": 5, "29": 8},
        "notes": "No tone curve and no MTF. Resolving power 160 lines/mm at 1000:1. The chart's vertical axis has no name; taken as log10. ",
        "charts": {"log_sensitivity": {"kind": "nm → log10 sensitivity", "at": np.arange(350, 651, 50), "page": 3, "x_ticks": ticks(366.8, 538.0, values=(350, 650)), "y_ticks": ticks(202.9, 96.1, values=(0, 1.4)),
                                       "curves": {29: "RPX 100"}}},
    },
    "rpx-400": {
        "film": "Rollei RPX 400", "source": "Maco Photo Products, Rollei RPX 400 data sheet R210401 (2021)", "granularity": {"rms_x1000": 14},
        "filter_factors": {"8": 1.5, "15": 3, "22": 4, "25": 5, "29": 8},
        "notes": "No tone curve and no MTF. Resolving power 110 lines/mm at 1000:1. Sensitive from 380 to 660 nm. The chart's vertical axis has no name; taken as log10. ",
        "charts": {"log_sensitivity": {"kind": "nm → log10 sensitivity", "at": np.arange(350, 651, 50), "page": 3, "x_ticks": ticks(338.1, 538.5, values=(300, 650)), "y_ticks": ticks(202.9, 96.1, values=(0, 2)),
                                       "curves": {30: "RPX 400"}}},
    },
    "phoenix-200": {
        "film": "Harman Phoenix 200 (the first one)", "source": "Harman technology, HARMAN Phoenix 200 technical information, September 2024", "process": C41,
        "notes": "Exposures are relative, the kind of density isn't named. No orange mask. Only its tone curves are used, for phoenix-ii. ",
        "charts": {"tone": {"kind": "relative log H → density (taken as Status M)", "page": 3, "grid": 0, "snap": (3, 6), "dark": True, "at": np.round(np.arange(0.0, 3.01, 0.1), 3),
                            "x_ticks": ticks(34, 257, 480, 703, values=(0, 1, 2, 3)), "y_ticks": ticks(452, 36.5, values=(0, 4)), "images": {
            "R": (0, ((34, 398), (120, 397), (180, 396.5), (243, 389), (305, 371.5), (368, 338), (430, 295), (497, 254), (565, 233), (632, 224), (700, 218.5))),
            "G": (0, ((34, 357.5), (80, 357), (120, 356), (180, 354), (243, 347), (305, 328), (368, 295), (430, 254), (497, 212), (565, 184), (632, 169), (700, 157.5))),
            "B": (0, ((34, 401), (65, 401), (120, 399), (180, 397), (243, 386), (305, 359), (368, 318), (430, 271), (497, 224), (565, 199), (632, 188), (700, 181.5)))}}},
    },
    "phoenix-ii": {
        "film": "Harman Phoenix II", "source": "Harman technology, HARMAN Phoenix II technical information, July 2025", "process": C41,
        "notes": "The sheet has only this chart, made with daylight (D55); its scale is taken as log10. Its tone curves are made from phoenix-200's, see make_colour_stocks.py. ",
        "charts": {"spectrogram": {"kind": "nm → log10 sensitivity to D55", "page": 2, "grid": 0, "snap": (3, 6), "dark": True, "at": np.arange(360, 721, 5),
                                   "x_ticks": ticks(34, 703.5, values=(300, 800)), "y_ticks": ticks(452, 36.5, values=(0, 5)), "images": {
            "B": (0, ((115, 384), (130, 362), (142, 330), (155, 285), (168, 266), (182, 260), (221, 244), (235, 233), (248, 219), (262, 239), (288, 276), (302, 296), (314, 327), (322, 380), (328, 426))),
            "G": (0, ((275.5, 416), (290, 365), (302, 322), (316, 282), (329, 260), (341, 239), (354, 231.5), (366, 245), (380, 290), (395, 340), (410, 378), (422, 411), (435.5, 447))),
            "R": (0, ((395.5, 433), (410, 410), (422, 380), (435, 350), (449, 336), (475, 308), (489, 293), (502, 271), (515, 241), (529, 226), (542, 243), (555, 295), (569, 383), (580, 422), (594, 452)))}}},
    },
    "vc-select": {
        "film": "Kentmere VC Select RC", "source": "Harman technology, VC SELECT RC technical information, March 2009", "process": "Multigrade developer 1+9, 1 min, 20 °C",
        "iso_range": {"00": 150, "0": 130, "1": 110, "2": 95, "3": 80, "4": 70, "5": 60},
        "iso_speed": {"00": 320, "0": 320, "1": 320, "2": 320, "3": 320, "4": 160, "5": 160, "none": 640},
        "notes": "The sheet of February 2022 has the same speeds, filters and base, and no charts. Exposures are relative and their axis has no numbers: 0.2 a large tick, which gives the sheet's ISO ranges. "
                 "One sensitivity curve, for a density that isn't named. ",
        "charts": {
            "tone": {"kind": "relative log H → reflection density", "at": np.round(np.arange(0.15, 2.01, 0.05), 3), "page": 4, "grid": 0, "snap": (7, 13), "dark": True, "clip": (34, 298, 264, 545, 600),
                     "x_ticks": ticks(158, 1883, values=(0, 2)), "y_ticks": ticks(1928, 1155, 379, values=(0, 1, 2)), "images": {
                "00": (0, ((254, 1874), (331, 1869), (419, 1831), (504, 1778), (590, 1714), (675, 1638), (763, 1559), (850, 1473), (937, 1383), (1022, 1289), (1107, 1196), (1192, 1093), (1248, 1025), (1278, 982), (1364, 860), (1450, 737), (1537, 611), (1572, 559), (1628, 476), (1671, 414), (1712, 364), (1797, 290), (1883, 239), (1908, 237))),
                "0": (0, ((254, 1874), (331, 1870), (419, 1835), (504, 1781), (590, 1716), (675, 1631), (763, 1543), (850, 1445), (937, 1343), (1022, 1227), (1107, 1103), (1192, 963), (1278, 803), (1364, 647), (1415, 552), (1448, 489), (1537, 365), (1626, 292), (1712, 250), (1761, 243), (1908, 237))),
                "1": (0, ((254, 1874), (331, 1870), (433, 1835), (504, 1792), (590, 1718), (675, 1621), (763, 1533), (850, 1414), (937, 1279), (1022, 1127), (1107, 953), (1192, 761), (1272, 583), (1305, 516), (1364, 404), (1450, 303), (1537, 259), (1621, 243), (1908, 237))),
                "2": (0, ((254, 1874), (331, 1870), (447, 1839), (504, 1806), (590, 1721), (637, 1664), (675, 1603), (725, 1533), (797, 1414), (850, 1331), (909, 1227), (937, 1165), (1022, 968), (1077, 844), (1107, 751), (1192, 564), (1284, 383), (1320, 329), (1377, 278), (1465, 246), (1908, 237))),
                "3": (0, ((254, 1874), (331, 1870), (447, 1840), (504, 1808), (590, 1722), (637, 1662), (675, 1600), (725, 1528), (763, 1452), (808, 1362), (850, 1261), (891, 1170), (927, 1058), (953, 994), (1022, 785), (1107, 549), (1150, 451), (1192, 375), (1227, 323), (1279, 278), (1346, 246), (1465, 237), (1908, 237))),
                "4": (0, ((254, 1874), (445, 1871), (518, 1866), (590, 1840), (675, 1794), (751, 1698), (792, 1631), (829, 1569), (865, 1497), (901, 1393), (937, 1274), (979, 1150), (1020, 1051), (1056, 911), (1107, 751), (1139, 621), (1170, 495), (1196, 425), (1243, 347), (1295, 295), (1377, 259), (1471, 240), (1908, 237))),
                "5": (0, ((254, 1874), (673, 1874), (763, 1856), (813, 1823), (850, 1790), (885, 1709), (932, 1610), (971, 1465), (994, 1393), (1020, 1284), (1051, 1170), (1082, 1041), (1107, 932), (1144, 823), (1170, 725), (1207, 611), (1248, 466), (1284, 357), (1346, 280), (1408, 254), (1471, 240), (1908, 237)))}},
            "log_sensitivity": {"kind": "nm → relative log10 sensitivity, unfiltered", "at": np.arange(380, 536, 5), "page": 2, "grid": 0, "snap": (4, 7), "dark": True, "clip": (34, 328, 270, 545, 300),
                                "x_ticks": ticks(177.5, 296, 416.5, 535.5, 653.5, 772, 892.5, values=(400, 425, 450, 475, 500, 525, 550)),
                                "y_ticks": ticks(817, 696.5, 578, 466.5, 341.5, 218.5, 102, values=(0.5, 1, 1.5, 2, 2.5, 3, 3.5)), "images": {
                "unnamed": (0, ((58, 673), (80, 622), (100, 578), (130, 520), (177, 467), (220, 425), (260, 407), (296, 401), (350, 399), (416, 403), (470, 411), (500, 412), (536, 400), (565, 372), (595, 333),
                                (625, 287), (653, 263), (680, 266), (705, 300), (724, 341), (745, 405), (772, 498), (800, 605), (818, 697), (845, 817)))}},
        },
    },
    "wolfen-nc500": {
        "film": "Wolfen NC500", "source": "InovisCoat, Datenblatt WOLFEN NC500, undated (2023)", "process": C41,
        "notes": "The sheet has only the tone curves, the base (125 µm triacetate, grey) and ISO 400. Its colour charts are portrait-160's, see make_colour_stocks.py. ",
        "charts": {"tone": STATUS_M | {"page": 2, "x": (-4, 1), "y": (0, 4), "frame": (87.2, 163.4, 283.7, 339.6), "curves": {0: "R", 1: "G", 2: "B"}}},
    },
    "gold-200": {
        "film": "Kodak Gold 200", "source": "Kodak Alaris publication E-7022, revised February 2016", "process": C41,
        "notes": "The sheet has no MTF chart.",
        "charts": {
            "tone": STATUS_M | {"x": (-3, 1), "frame": (81.7, 101.3, 266.2, 285.8), "curves": {26: "B", 27: "G", 28: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (74.9, 347.3, 275.4, 498.8), "curves": {
                tuple(range(30, 57, 2)): "B", tuple(range(58, 99, 2)): "G", tuple(range(100, 157, 2)): "R"}},
            "dyes": DYES | {"frame": (357.1, 102.9, 541.4, 287.2), "curves": {158: "midscale", 159: "d_min"}},
        },
    },
    "tri-x-400": {
        "film": "Kodak Professional Tri-X 400 (400TX), 35 mm",
        "source": "Kodak Alaris publication F-4017, revised February 2016",
        "granularity": {"rms_x1000": 17, "net_density": 1.0, "aperture_um": 48, "developer": "HC-110 (B)"},
        "developments": [dev("D-76", "tone_d76", 7.75, "large tank, 20 °C"), dev("T-MAX", "tone_tmax", 6, "1:4, small tank, 20 °C")],
        "notes": "The legend of the spectral sensitivity chart has its two densities the wrong way round: the "
                 "lower density needs less exposure, so it is the more sensitive (upper) curve. Used here as such.",
        "charts": {
            "tone_d76": TONE | {"page": 8, "frame": (81.4, 63.5, 265.8, 248.0), "curves": {2: "6", 3: "8", 4: "10", 1: "12"}},
            "tone_tmax": TONE | {"page": 7, "frame": (366.4, 69.5, 550.9, 254.0), "curves": {5: "6", 4: "7", 6: "9", 7: "11"}},
            "log_sensitivity": SENS | {"page": 7, "frame": (86.9, 291.7, 287.4, 443.0), "y": (0, 4),
                                       "curves": {2: "0.3 above fog", 3: "1.0 above fog"}},
            "mtf": MTF | {"page": 7, "frame": (84.8, 76.0, 287.3, 228.8), "curves": {0: "mtf"}},
        },
    },
    "tmax-400": {
        "film": "Kodak Professional T-Max 400 (TMY), rolls",
        "source": "Kodak Alaris publication F-4043, revised February 2016",
        "granularity": {"rms_x1000": 10, "net_density": 1.0, "aperture_um": 48, "developer": "D-76"},
        "developments": [dev("D-76", "tone_d76", 7.5, "small tank, 20 °C"), dev("T-MAX", "tone_tmax", 5.5, "1:4, small tank, 24 °C")],
        "charts": {
            "tone_d76": TONE | {"page": 8, "frame": (83.9, 56.5, 268.3, 241.0), "curves": {1: "6", 2: "8", 3: "11"}},
            "tone_tmax": TONE | {"page": 8, "frame": (356.7, 55.8, 541.2, 240.3), "curves": {13: "5", 14: "7", 15: "9"}},
            "log_sensitivity": SENS | {"page": 7, "frame": (361.6, 469.9, 562.1, 621.3), "y": (0, 4),
                                       "curves": {6: "0.3 above fog", 7: "1.0 above fog"}},
            "mtf": MTF | {"page": 7, "frame": (360.9, 248.6, 563.4, 401.6), "curves": {1: "mtf"}},
        },
    },
    "tmax-100": {
        "film": "Kodak Professional T-Max 100 (TMX), rolls",
        "source": "Kodak Alaris publication F-4016, revised February 2016",
        "granularity": {"rms_x1000": 8, "net_density": 1.0, "aperture_um": 48, "developer": "D-76"},
        "developments": [dev("D-76", "tone_d76", 6.5, "small tank, 20 °C"), dev("T-MAX", "tone_tmax", 7.5, "1:4, small tank, 20 °C")],
        "notes": "The digits of the D-76 chart's times are missing from the PDF. The glyph widths leave d, d.d and dd min, and "
                 "the curves' contrast index (0.54, 0.69, 0.89), read against the sheet's own contrast-time chart, "
                 "gives 6, 7.5 and 10 min.",
        "charts": {
            "tone_d76": TONE | {"page": 8, "frame": (355.6, 57.0, 540.0, 241.5), "curves": {10: "6", 8: "7.5", 9: "10"}},
            "tone_tmax": TONE | {"page": 8, "frame": (355.8, 519.8, 540.3, 704.3), "y": (0, 3),
                                 "curves": {19: "6", 18: "7", 20: "10", 21: "12"}},
            "log_sensitivity": SENS | {"page": 8, "frame": (74.6, 498.5, 275.1, 650.0), "y": (-2, 2),
                                       "curves": {6: "0.3 above fog", 7: "1.0 above fog"}},
            "mtf": MTF | {"page": 8, "frame": (71.2, 260.1, 273.7, 413.1), "curves": {2: "mtf"}},
        },
    },
    "plus-x-2002": {
        "film": "Kodak Plus-X Pan (PX), 35 mm, as made in 2002",
        "source": "Kodak publication F-8, December 2002",
        "notes": "The sheet has no spectral sensitivity chart.",
        "granularity": {"rms_x1000": 10, "net_density": 1.0, "aperture_um": 48, "developer": "HC-110 (B)"},
        "developments": [dev("HC-110", "tone_hc110", 5.5, "dilution B, large tank, 20 °C"), dev("T-MAX", "tone_tmax", 5, "small tank, 24 °C")],
        "charts": {
            "tone_hc110": TONE | {"page": 8, "x": (-3, 1), "frame": (74.6, 85.4, 259.1, 269.9), "curves": {2: "5", 0: "8", 3: "12", 1: "16"}},
            "tone_tmax": TONE | {"page": 8, "x": (-3, 1), "frame": (350.6, 83.3, 535.1, 267.9), "curves": {17: "5", 15: "7", 18: "9", 16: "11"}},
            "mtf": MTF | {"page": 9, "frame": (224.6, 71.3, 427.1, 224.3), "curves": {0: "mtf"}},
        },
    },
    "tri-x-pan-1999": {
        "film": "Kodak Tri-X Pan (TX), 35 mm, as made in 1999",
        "source": "Kodak publication F-9, June 1999",
        "granularity": {"rms_x1000": 17, "net_density": 1.0, "aperture_um": 48, "developer": "HC-110 (B)"},
        "developments": [dev("D-76", "tone_d76", 9, "large tank, 20 °C"), dev("T-MAX", "tone_tmax", 5.5, "small tank, 24 °C")],
        "charts": {
            "tone_d76": TONE | {"page": 8, "frame": (74.7, 71.4, 259.0, 255.9), "curves": {2: "7", 4: "9", 3: "11"}},
            "tone_tmax": TONE | {"page": 8, "frame": (350.7, 70.8, 535.0, 255.3), "curves": {16: "5", 17: "7", 18: "9", 19: "11"}},
            "log_sensitivity": SENS | {"page": 9, "frame": (362.7, 76.0, 563.1, 227.5), "y": (-1, 3),
                                       "curves": {6: "0.3 above fog", 7: "1.0 above fog"}},
            "mtf": MTF | {"page": 9, "frame": (86.7, 71.4, 289.0, 224.4), "curves": {(2, 3): "mtf"}},
        },
    },
    "fomapan-100": {
        "film": "Fomapan 100 Classic, 35 mm",
        "source": "Foma Bohemia, Fomapan 100 Classic leaflet, 7/02",
        "granularity": {"rms_x1000": 13.5, "net_density": 1.0, "aperture_um": None, "developer": "Microphen to gradient 0.6"},
        "developments": [dev("Microphen", "tone_microphen", 6, "stock, spiral tank, 20 °C"), dev("D-76", "", 6.5, "stock, spiral tank, 20 °C")],
        "notes": FOMA_NOTES + "The tone curves are the same drawing as on the Fomapan 400 leaflet, with other times (5, 7 and 11 min instead "
                 "of 7, 9 and 11), and much steeper than this film's own contrast-time chart says. So only their shape is usable.",
        "charts": {
            "tone_microphen": FOMA_TONE | {"frame": (332.9, 255.3, 509.4, 420.4), "x": (-3.197, 0), "y": (0, 3), "curves": {
                (40, 41, 42, 43): "5", (50, 49, 48, 47, 46, 45, 44): "7", (51, 52, 53): "11"}},
            "spectrogram": FOMA_SENS | {"frame": (332.5, 144.5, 507.4, 198.9), "curves": {tuple(range(26, 36)): "35 mm"}},
            "mtf": FOMA_MTF | {"frame": (341.3, 474.2, 507.1, 556.9), "curves": {(58, 59): "mtf"}},
            "time_microphen": FOMA_TIME | {"minutes": (212.3, 3, 11.4), "curves": {
                (14, 15): ("speed", FOMA_SPEED[100]), (16,): ("gradient", FOMA_GRADIENT[100])}, "fog_rect": (193.05, FOMA_FOG[100])},
            "time_d76": FOMA_TIME | {"minutes": (212.3, 3, 11.4), "down": 152.5, "curves": {
                (17, 18): ("speed", FOMA_SPEED[100]), (19,): ("gradient", FOMA_GRADIENT[100]), (29,): ("fog", FOMA_FOG[100])}},
        },
    },
    "fomapan-200": {
        "film": "Fomapan 200 Creative, 35 mm",
        "source": "Foma Bohemia, Fomapan 200 Creative leaflet, 7/02",
        "granularity": {"rms_x1000": 14, "net_density": 1.0, "aperture_um": None, "developer": "Microphen to gradient 0.6"},
        "developments": [dev("Microphen", "tone_microphen", 5.5, "stock, spiral tank, 20 °C")],
        "notes": FOMA_NOTES + "Its contrast-time chart for D-76 is a straight line that runs into the speed curve; it is not used.",
        "charts": {
            "tone_microphen": FOMA_TONE | {"frame": (330.6, 261.6, 496.4, 386.0), "x": (-3, 1), "y": (0, 3), "curves": {
                (104, 105, 103): "4", (104, 105, 101): "6", (104, 105, 102): "8"}},
            "spectrogram": FOMA_SENS | {"frame": (324.1, 158.4, 498.4, 208.4),
                                        "curves": {tuple(i for i in range(13, 64) if i != 33): "35 mm"}},
            "mtf": FOMA_MTF | {"frame": (331.1, 437.9, 498.0, 521.4), "curves": {(293, 292, 291): "mtf"}},
            "time_microphen": FOMA_TIME | {"minutes": (224.5, 4, 17.33), "curves": {
                (0,): ("speed", FOMA_SPEED[200]), (1,): ("gradient", FOMA_GRADIENT[200])}},
        },
    },
    "fomapan-400": {
        "film": "Fomapan 400 Action, 35 mm",
        "source": "Foma Bohemia, Fomapan 400 Action leaflet, 7/02",
        "granularity": {"rms_x1000": 17.5, "net_density": 1.0, "aperture_um": None, "developer": "Microphen to gradient 0.6"},
        "developments": [dev("Microphen", "tone_microphen", 8.5, "stock, spiral tank, 20 °C"), dev("D-76", "", 7.5, "stock, spiral tank, 20 °C")],
        "notes": FOMA_NOTES + "The Fomapan 100 leaflet has the same drawing of the tone curves; it fits this film's contrast-time chart better. "
                 "The spectrogram's lamp is not named; taken as 2850 K, as for the other two.",
        "charts": {
            "tone_microphen": FOMA_TONE | {"frame": (332.5, 255.4, 509.5, 421.1), "x": (-3.2, 0), "y": (0, 3), "curves": {
                (17, 18, 19, 20): "7", (27, 26, 25, 24, 23, 22, 21): "9", (28, 29, 30): "11"}},
            "spectrogram": FOMA_SENS | {"frame": (331.6, 148.0, 507.6, 198.3), "curves": {tuple(range(4, 13)): "35 mm"}},
            "mtf": FOMA_MTF | {"frame": (339.85, 472.6, 511.2, 557.9), "curves": {(35, 36): "mtf"}},
            "time_microphen": FOMA_TIME | {"minutes": (222.2, 3, 11.05), "curves": {
                (17,): ("speed", FOMA_SPEED[400]), (18,): ("gradient", FOMA_GRADIENT[400]), (19,): ("fog", FOMA_FOG[400])}},
            "time_d76": FOMA_TIME | {"minutes": (222.2, 3, 11.05), "down": 148.2, "curves": {
                (20,): ("speed", FOMA_SPEED[400]), (21,): ("gradient", FOMA_GRADIENT[400]), (28,): ("fog", FOMA_FOG[400])}},
        },
    },
}


SHEETS["ferrania-p30"]["developments"].append(MAZUR)
SHEETS["ferrania-p30"]["charts"]["tone_xtol"] = MAZUR_TONE


def add_sheets() -> None:
    import films

    for m in films.modules():
        for name, sheet in (m.sheets(sys.modules[__name__]) if hasattr(m, "sheets") else {}).items():
            if name in SHEETS:
                raise ValueError(f"{name} is there already")
            SHEETS[name] = sheet


add_sheets()


def centre_line(path, at: np.ndarray) -> list[tuple[float, float]]:
    """(x, y) along the middle of a line that is drawn as a thin filled shape."""
    q = polyline(path)
    a, b = q, np.roll(q, -1, axis=0)
    out = []
    for x in at:
        cut = (a[:, 0] - x) * (b[:, 0] - x) < 0
        if cut.sum() >= 2:
            y = a[cut, 1] + (x - a[cut, 0]) / (b[cut, 0] - a[cut, 0]) * (b[cut, 1] - a[cut, 1])
            out.append((float(x), float(y.min() + y.max()) / 2))
    return out


def polyline(path, steps: int = 24) -> np.ndarray:
    """Points along a PDF path, with its Bézier segments sampled."""
    pts: list = []
    for op, *p in path:
        if op in ("m", "l"):
            pts.append(p[0])
        elif op in ("c", "v", "y"):  # v: the first handle is the start point; y: the second is the end point
            handles = {"c": p, "v": (pts[-1], *p), "y": (*p, p[-1])}[op]
            a, b, c, d = (np.array(v, float) for v in (pts[-1], *handles))
            for t in np.linspace(0, 1, steps + 1)[1:]:
                pts.append(tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d))
        elif op != "h":
            raise ValueError(f"unsupported path operator {op!r}")
    return np.array(pts, float)


def list_paths(page) -> None:
    for i, c in enumerate(page.curves):
        print(f"{i:3} x {c['x0']:.1f}–{c['x1']:.1f}  y {c['top']:.1f}–{c['bottom']:.1f}  dash {c.get('dash')}")


def trace_time(page, chart: dict) -> dict[str, list[list[float]]]:
    """Foma's speed, contrast and fog against development time: uneven scales, set by their gridlines."""
    x0, t0, per_min = chart["minutes"]
    down = chart.get("down", 0.0)
    t = np.array(chart["at"], float)

    def read(y, scale):
        ys, vs = np.array(sorted(scale)).T
        return np.exp(np.interp(np.asarray(y) - down, ys, np.log(vs)))

    out = {}
    for pieces, (name, scale) in chart["curves"].items():
        q = sorted(sum((centre_line(page.curves[i]["path"], x0 + (t - t0) * per_min + 0.01) for i in pieces), []))
        x, y = np.array(q).T
        out[name] = [[round(float(a), 2), round(float(b), 3)] for a, b in zip(t0 + (x - x0) / per_min, read(y, scale), strict=True)]
    if "fog_rect" in chart:  # a constant fog, drawn as a bar
        y, scale = chart["fog_rect"]
        out["fog"] = [[float(a), round(float(read(y, scale)), 3)] for a in t]
    return out


def scaled(pos: np.ndarray, scale) -> np.ndarray:
    """Positions on the page → values, straight between the scale's marks and beyond the outer ones."""
    p, v = np.array(sorted(scale), float).T
    i = np.clip(np.searchsorted(p, pos) - 1, 0, len(p) - 2)
    return v[i] + (pos - p[i]) * (v[i + 1] - v[i]) / (p[i + 1] - p[i])


def spline(points, step: float = 1.0) -> np.ndarray:
    """A smooth line through the points (natural cubic in arc length), sampled every ``step`` pixels."""
    p = np.array(points, float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    h, n = np.diff(s), len(p)
    a, rhs = np.eye(n), np.zeros((n, 2))
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6 * ((p[i + 1] - p[i]) / h[i] - (p[i] - p[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, rhs)
    at = np.linspace(0, s[-1], int(s[-1] / step) + 1)
    i = np.clip(np.searchsorted(s, at) - 1, 0, n - 2)
    u, v, hi = (at - s[i])[:, None], (s[i + 1] - at)[:, None], h[i][:, None]
    return (m[i] * v**3 + m[i + 1] * u**3) / (6 * hi) + (p[i] / hi - m[i] * hi / 6) * v + (p[i + 1] / hi - m[i + 1] * hi / 6) * u


def on_ink(ink: np.ndarray, line: np.ndarray, reach: float, widest: float) -> np.ndarray:
    """Move a line to the middle of the ink across it, where there is one stroke no wider than ``widest``.

    Grid lines and other curves make wider or several strokes; there the shift is interpolated.
    """
    t = np.gradient(line, axis=0)
    normal = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.hypot(*t.T)[:, None]
    off = np.arange(-reach - widest, reach + widest + 0.1, 0.5)
    q = np.rint(line[:, None] + off[None, :, None] * normal[:, None]).astype(int)
    hit = ink[np.clip(q[..., 1], 0, ink.shape[0] - 1), np.clip(q[..., 0], 0, ink.shape[1] - 1)]
    shift = np.full(len(line), np.nan)
    for i, row in enumerate(hit):
        edge = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        mids = [(off[a] + off[b - 1]) / 2 for a, b in zip(edge[::2], edge[1::2], strict=True) if 1.5 < (b - a) * 0.5 <= widest]
        if len(edge) == 2 and mids and abs(mids[0]) <= reach:
            shift[i] = mids[0]
    ok = np.isfinite(shift)
    if not ok.any():
        raise ValueError("no ink near the points")
    s = np.interp(np.arange(len(line)), np.flatnonzero(ok), shift[ok])
    w = np.hanning(17)[1:-1]
    s = np.convolve(np.pad(s, 7, mode="edge"), w / w.sum(), mode="valid")
    return line + s[:, None] * normal


def rendered(pdf: str, page: int, clip: tuple) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    """A part of the page (left, top, right, bottom in points, dpi) as one bitmap: for a chart that is cut into strips."""
    import pypdfium2

    left, top, right, bottom, dpi = clip
    p = pypdfium2.PdfDocument(pdf)[page - 1]
    w, h = p.get_size()
    img = p.render(scale=dpi / 72, crop=(left, h - bottom, w - right, top)).to_pil()
    return [(np.asarray(img.convert("L")) > 127, (left, h - bottom, right, h - top))]


def page_images(pdf: str, page: int) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    """(ink, (left, bottom, right, top) in points) of every bitmap on the page."""
    import pypdfium2
    import pypdfium2.raw as raw

    objects = pypdfium2.PdfDocument(pdf)[page - 1].get_objects()
    return [(np.asarray(o.get_bitmap().to_pil().convert("L")) > 127, o.get_bounds()) for o in objects if o.type == raw.FPDF_PAGEOBJ_IMAGE]


def trace_images(pdf: str, chart: dict) -> dict[str, list[list[float]]]:
    images = rendered(pdf, chart["page"], chart["clip"]) if "clip" in chart else page_images(pdf, chart["page"])
    if chart.get("dark"):  # dark lines on white; the one-bit scans are the other way round
        images = [(~ink, box) for ink, box in images]
    grid_ink, box = images[chart["grid"]]

    def to_grid(q, ink, b):
        """Pixels of one image → pixels of the image with the grid, by their places on the page."""
        x = b[0] + q[:, 0] / ink.shape[1] * (b[2] - b[0])
        y = b[3] - q[:, 1] / ink.shape[0] * (b[3] - b[1])
        return (x - box[0]) / (box[2] - box[0]) * grid_ink.shape[1], (box[3] - y) / (box[3] - box[1]) * grid_ink.shape[0]

    raw, out = {}, {}
    for name, (k, points) in chart["images"].items():
        ink, b = images[k]
        x, y = to_grid(on_ink(ink, spline(points), *chart["snap"]), ink, b)
        raw[name] = scaled(x, chart["x_ticks"]), scaled(y, chart["y_ticks"])
    for name, (x, y) in raw.items():
        if into := chart.get("joins", {}).get(name):  # continued by the curve it runs into
            more = raw[into][0] > x.max()
            x, y = np.r_[x, raw[into][0][more]], np.r_[y, raw[into][1][more]]
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        at = np.asarray(chart["at"], float)
        margin = 0.004 * (at[-1] - at[0])  # the line's own width at its ends
        at = at[(at >= x[0] - margin) & (at <= x[-1] + margin)]
        v = np.interp(at, x, y)
        if chart.get("log"):
            at, v = 10**at, 10**v
        out[name] = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(at, v, strict=True)]
    return out


def trace_coloured(pdf: str, chart: dict) -> dict[str, list[list[float]]]:
    """Curves in colours of their own: the middle of each colour in every column of the bitmap.

    Where another curve lies on top, straight on.
    """
    import pypdfium2
    import pypdfium2.raw as raw

    if "image" in chart:
        objects = [o for o in pypdfium2.PdfDocument(pdf)[chart["page"] - 1].get_objects() if o.type == raw.FPDF_PAGEOBJ_IMAGE]
        img = np.asarray(objects[chart["image"]].get_bitmap().to_pil().convert("RGB"), float)
    else:  # the file is a picture itself
        from PIL import Image

        img = np.asarray(Image.open(pdf).convert("RGB"), float)
    rows, out = np.arange(img.shape[0]), {}
    for name, colour in chart["colours"].items():
        near = chart.get("near", 80)  # how close to the colour; per curve if a dict
        near = near.get(name, 80) if isinstance(near, dict) else near
        ink = (np.abs(img - colour).max(axis=2) < near) & (np.ptp(img, axis=2) >= chart.get("vivid", 0))  # vivid: leaves out grey edges of other lines
        for left, top, right, bottom in chart.get("skip", ()):  # words in the same colour
            ink[top:bottom, left:right] = False
        n = ink.sum(axis=0)
        cols = np.flatnonzero(n >= 2)
        cols = cols[slice(*np.searchsorted(cols, chart["columns"]))] if "columns" in chart else cols  # leaves out a legend beside the chart
        if chart.get("top"):  # only the uppermost line in each column: below it are words in the same colour
            ink &= np.cumsum(np.diff(ink.astype(int), axis=0, prepend=0) == 1, axis=0) == 1
            n = ink.sum(axis=0)
        x, y = scaled(cols, chart["x_ticks"]), scaled((ink * rows[:, None]).sum(axis=0)[cols] / n[cols], chart["y_ticks"])
        at, margin = np.asarray(chart["at"], float), chart.get("margin", 1)
        at = at[(at >= x[0] - margin) & (at <= x[-1] + margin)]
        v = np.interp(at, x, y)
        if chart.get("log"):
            at, v = 10**at, 10**v
        out[name] = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(at, v, strict=True)]
    return out


def trace_strip(pdf: str, chart: dict) -> dict[str, list[list[float]]]:
    """Log sensitivity from a photo of a wedge spectrogram: at every wavelength, the film behind each step of the wedge got ``band_log_h`` less light.

    The density of a photo has no scale, but all wavelengths share one tone curve.  It is found together with the sensitivities: each is what puts
    that wavelength's bands on the curve.  So every band counts, not only the edge of the dark area.
    ``bands``: middle of the first, distance and number, in pixels above ``base_line``; ``clear``: where the film is unexposed.
    """
    import pypdfium2
    import pypdfium2.raw as raw

    objects = [o for o in pypdfium2.PdfDocument(pdf)[chart["page"] - 1].get_objects() if o.type == raw.FPDF_PAGEOBJ_IMAGE]
    v = np.asarray(objects[chart["strip"]].get_bitmap().to_pil().convert("L"), float) / 255.0
    light = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    (xa, a), (xb, b) = chart["nm_ticks"]
    (x0, y0), (x1, y1) = chart["base_line"]
    x = np.arange(v.shape[1])
    nm, base = a + (x - xa) / (xb - xa) * (b - a), y0 + (x - x0) / (x1 - x0) * (y1 - y0)

    def above(lo: float, hi: float) -> np.ndarray:
        """Mean light in every column, between these heights above the base line."""
        rows = np.rint(base - np.linspace(lo, hi, 9)[:, None]).astype(int)
        return light[np.clip(rows, 0, len(light) - 1), x].mean(axis=0)

    first, step, count = chart["bands"]
    clear = above(*chart["clear"])
    d = np.stack([-np.log10(above(first + (k - 0.25) * step, first + (k + 0.25) * step) / clear) for k in range(count)])
    at = np.asarray(chart["at"], float)
    near = np.exp(-0.5 * ((nm - at[:, None]) / 2.5) ** 2)
    d = np.maximum(d @ (near / near.sum(axis=1, keepdims=True)).T, 0.0)  # bands × wavelengths
    down = -chart["band_log_h"] * np.arange(count)
    s = np.interp(d.sum(axis=0), np.sort(d.sum(axis=0)), np.linspace(-1.0, 0.0, len(at)))  # to begin with: the darker, the more sensitive
    grid = np.arange(-4.0, 1.01, 0.05)
    trust = np.where((d > 0.04) & (d < 0.95 * d.max()), 1.0, 1e-3)  # neither clear nor as dark as it gets
    for _ in range(200):
        h = s + down[:, None]
        w = np.exp(-0.5 * ((grid[:, None] - h.ravel()) / 0.06) ** 2) + 1e-12
        tone = np.maximum.accumulate((w @ d.ravel()) / w.sum(axis=1))
        shifts = np.arange(-3.0, 0.61, 0.01)
        miss = np.stack([(trust * (np.interp(z + down[:, None], grid, tone) - d) ** 2).sum(axis=0) for z in shifts])
        new = shifts[np.argmin(miss, axis=0)]
        s = 0.5 * s + 0.5 * (new - new.max())
    return {"photo": [[float(a), round(float(b), 3)] for a, b in zip(at, s - s.max(), strict=True)]}


def trace_strokes(page, chart: dict) -> dict[str, list[list[float]]]:
    """Curves found by the colour of their line, inside the frame and outside the legend.  ``falls``: which of two curves in one colour goes down."""
    x0, top, x1, bottom = chart["frame"]
    x_scale = chart.get("x_ticks") or tuple(zip((x0, x1), chart["x"], strict=True))
    y_scale = chart.get("y_ticks") or tuple(zip((bottom, top), chart["y"], strict=True))
    lx0, ltop, lx1, lbottom = chart.get("legend", (0, 0, 0, 0))
    out = {}
    for name, colour in chart["strokes"].items():
        pts = []
        also = [page.curves[i] for i in chart.get("also", {}).get(name, ())]  # drawn in another colour
        for o in page.curves + page.lines:
            c = colour if o in also else o.get("stroking_color")
            if not isinstance(c, (tuple, list)) or len(c) != 3 or max(abs(a - b) for a, b in zip(c, colour, strict=True)) > 0.06:
                continue
            q = polyline(o["path"]) if o.get("path") else np.array([(o["x0"], o["top"]), (o["x1"], o["bottom"])])
            mx, my = q.mean(axis=0)
            if not (x0 - 1 <= mx <= x1 + 2 and top - 1 <= my <= bottom + 1) or (lx0 < mx < lx1 and ltop < my < lbottom):
                continue
            for a, b in zip(q[:-1], q[1:], strict=True):
                if not (x0 - 1 <= min(a[0], b[0]) and max(a[0], b[0]) <= x1 + 2):
                    continue  # some lines go on behind the edge of the chart
                a, b = (a, b) if a[0] <= b[0] else (b, a)
                if "falls" in chart and (b[1] == a[1] or (b[1] > a[1]) != chart["falls"][name]):
                    continue
                pts += [a, b]
        q = np.array(sorted(map(tuple, pts)))
        x, y = scaled(q[:, 0], x_scale), scaled(q[:, 1], y_scale)
        at = np.sort(np.asarray(chart["at"], float))
        at = at[(at >= x[0] - 0.02 * (at[1] - at[0])) & (at <= x[-1] + 0.02 * (at[1] - at[0]))]
        v = np.interp(at, x, y)
        out[name] = [[round(float(10**a if chart.get("log_x") else a), 3), round(float(b), 4)] for a, b in zip(at, v, strict=True)]
    return out


def sub_path(page, index) -> list:
    """The path of a line; "12/3-5" is only the pieces 3 to 5 of number 12."""
    if not isinstance(index, str):
        return page.curves[index]["path"]
    i, pieces = index.split("/")
    a, b = map(int, pieces.split("-"))
    path = page.curves[int(i)]["path"]
    return ([("m", path[a - 1][-1])] if a else []) + path[a : b + 1]


def trace(page, chart: dict) -> dict[str, list[list[float]]]:
    if "frame" in chart:
        x0, top, x1, bottom = chart["frame"]
    x_scale = chart.get("x_ticks") or tuple(zip((x0, x1), chart["x"], strict=True))
    y_scale = chart.get("y_ticks") or tuple(zip((bottom, top), chart["y"], strict=True))
    out = {}
    for index, name in chart["curves"].items():
        pieces = index if isinstance(index, tuple) else (index,)
        if chart.get("outline"):
            q = np.array(sorted(sum((centre_line(page.curves[i]["path"], np.arange(x0, x1, 0.5) + 0.01) for i in pieces), [])))
        else:
            q = np.concatenate([polyline(sub_path(page, i)) for i in pieces])
        x, y = scaled(q[:, 0], x_scale), scaled(q[:, 1], y_scale)
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        at = np.sort(np.asarray(chart["at"], float))
        at = at[(at >= x[0]) & (at <= x[-1])]
        v = np.interp(at, x, y)
        if chart.get("log"):
            at, v = 10**at, 10**v
        out[name] = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(at, v, strict=True)]
    return out


def main(name: str, pdf: str, second: str = "") -> None:
    import pdfplumber

    sheet = dict(SHEETS[name])
    charts = sheet.pop("charts")
    with pdfplumber.open(pdf) as d:
        sheet["charts"] = {k: {"axes": c["kind"], "curves": trace_coloured(second, c) if c.get("second") else trace_strip(pdf, c) if "strip" in c else trace_images(pdf, c) if "images" in c else trace_coloured(pdf, c) if "colours" in c else trace_strokes(d.pages[c["page"] - 1], c) if "strokes" in c else
                               (trace_time if "minutes" in c else trace)(d.pages[c["page"] - 1], c)} for k, c in charts.items()}
    DATA.mkdir(exist_ok=True)
    text = json.dumps(sheet, indent=1, ensure_ascii=False)
    import re

    text = re.sub(r"\[\s+(-?[\d.e-]+),\s+(-?[\d.e-]+)\s+\]", r"[\1, \2]", text)  # one point per line
    (DATA / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in SHEETS:
        sys.exit(f"usage: trace_datasheet.py {{{','.join(SHEETS)}}} datasheet.pdf [second file]")
    main(*sys.argv[1:])
