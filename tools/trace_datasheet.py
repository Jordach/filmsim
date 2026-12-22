"""Read curves out of the vector charts in a film maker's datasheet (PDF).

    python tools/trace_datasheet.py tri-x-400 path/to/F-4017.pdf

Needs ``pip install pdfplumber`` (not a dependency of filmsim).  The PDFs are
copyrighted and stay out of the repository; the traced points go to
``tools/film_data/<name>.json``, with their source.

Charts drawn as vector paths give their curves exactly.  Each chart is located
by its frame, and an axis is set by the values at the two ends of that frame.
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


# Fujifilm's bulletins: one MTF curve for the whole film; sensitivities only relative to each other
FUJI_NOTES = ("The sensitivity chart has no absolute scale, only the size of a factor of 10. One MTF curve stands for the whole film. ")
FUJI_TONE = {"kind": "log H (lux·s, daylight) → Status M density", "at": LOG_H}
FUJI_SENS = {"kind": "nm → relative log10 1/(J/cm²), for 1.0 above D-min", "at": np.arange(380, 721, 5)}
FUJI_DYES = {"kind": "nm → diffuse spectral density", "at": np.arange(400, 721, 5)}
FUJI_MTF = {"kind": "cycles/mm → response (%)", "at": CYCLES, "log": True}
MTF_X, MTF_Y = (1, 5, 10, 20, 50, 100, 200), (150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2)

SHEETS = {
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
    "portra-400": {
        "film": "Kodak Professional Portra 400", "source": "Kodak Alaris publication E-4050, revised February 2016", "process": C41,
        "charts": {
            "tone": STATUS_M | {"frame": (81.2, 102.9, 265.6, 287.4), "curves": {25: "B", 26: "G", 27: "R"}},
            "log_sensitivity": LAYERS | {"y": (0, 4), "frame": (76.2, 343.1, 276.7, 494.6), "curves": {28: "B", 30: "G", 29: "R"}},
            "dyes": DYES | {"frame": (357.1, 103.7, 541.8, 288.1), "curves": {33: "midscale", 34: "d_min"}},
            "mtf": COLOUR_MTF | {"frame": (348.4, 345.4, 551.7, 511.2), "curves": {36: "B", 37: "G", 38: "R"}},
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
            q = np.concatenate([polyline(page.curves[i]["path"]) for i in pieces])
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


def main(name: str, pdf: str) -> None:
    import pdfplumber

    sheet = dict(SHEETS[name])
    charts = sheet.pop("charts")
    with pdfplumber.open(pdf) as d:
        sheet["charts"] = {k: {"axes": c["kind"], "curves": (trace_time if "minutes" in c else trace)(d.pages[c["page"] - 1], c)} for k, c in charts.items()}
    DATA.mkdir(exist_ok=True)
    text = json.dumps(sheet, indent=1, ensure_ascii=False)
    import re

    text = re.sub(r"\[\s+(-?[\d.e-]+),\s+(-?[\d.e-]+)\s+\]", r"[\1, \2]", text)  # one point per line
    (DATA / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SHEETS:
        sys.exit(f"usage: trace_datasheet.py {{{','.join(SHEETS)}}} datasheet.pdf")
    main(sys.argv[1], sys.argv[2])
