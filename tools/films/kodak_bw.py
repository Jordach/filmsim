"""Kodak's B&W films.

Most of the sheets are vector drawings with the same layout: a frame of four units of density by four of log exposure.
A few charts can't be used as they are, and ``LOAD`` has what is done with them.
"""

from __future__ import annotations

import json
import math

import numpy as np

from filmsim.settings import spectral_grid
from filmsim.sim import colour

UNIT = 46.125  # points per unit of density and of log exposure on most of Kodak's charts
SPECTRUM = np.arange(380, 721, 5)


def sheets(t) -> dict:
    fine = np.round(np.arange(-4.0, 3.01, 0.05), 3)

    def tone(page, frame, x, curves, y=(0, 4), **more):
        return t.TONE | {"page": page, "frame": frame, "x": x, "y": y, "at": fine, "curves": curves} | more

    def sens(page, frame, y, low, high=None, **more):
        """``high`` is named so only where D-76 is among the developers: the test compares its curves with the distance between the two."""
        return t.SENS | {"page": page, "frame": frame, "y": y, "at": SPECTRUM, "curves": {low: "0.3 above fog"} | ({high: "1.0 above fog"} if high is not None else {})} | more

    def mtf(page, frame, curve, name="mtf"):
        return t.MTF | {"page": page, "frame": frame, "curves": {curve: name}}

    def rms(value, developer, **more):
        return {"rms_x1000": value, "net_density": 1.0, "aperture_um": 48, "developer": developer} | more

    def high(left, bottom):
        """A frame that is higher than its axis: only the part up to 4.0."""
        return left, bottom - 4 * UNIT, left + 4 * UNIT, bottom

    sep_x, sep_y = t.ticks(114.0, 193.2, 275.0, 355.0, 435.9, 515.3, values=(-1, 0, 1, 2, 3, 4)), t.ticks(552.0, 455.3, 359.0, 262.4, values=(0, 1, 2, 3))
    f32 = "Kodak publication F-32, March 2002"
    return {
        "tmax-p3200": {
            "film": "Kodak T-Max P3200 Professional Film (TMZ)", "source": f32,
            "granularity": rms(18, "D-76"),
            "developments": [t.dev("T-MAX RS", "tone_rs", 12, "large tank, 24 °C, the time for EI 3200"), t.dev("T-MAX", "tone_tmax", 9.5, "1:4, small tank, 24 °C, the time for EI 3200"),
                             t.dev("D-76", "tone_d76", 11, "small tank, 24 °C, the time for EI 3200")],
            "notes": "Publication F-4001 (2018) is newer, but its tone, sensitivity and MTF charts are those of T-Max 100. The curves for T-MAX and D-76 start above the toe. ",
            "charts": {
                "tone_rs": tone(25, (86.6, 50.3, 271.1, 234.9), (-4, 0), {3: "8", 5: "10", 2: "12", 4: "14", 6: "16"}),
                "tone_tmax": tone(24, (350.6, 76.0, 535.1, 260.5), (-4, 0), {10: "6", 12: "8", 9: "10", 11: "12"}),
                "tone_d76": tone(24, (351.4, 321.5, 535.9, 492.5), (-4, 0), {15: "6", 13: "8", 16: "10", 14: "12"}),
                "log_sensitivity": sens(24, (74.7, 86.8, 275.2, 238.3), (-1, 3), 0, 1),
                "mtf": mtf(24, (74.6, 331.3, 277.1, 484.3), 4),
            },
        },
        "tmax-100-2002": {
            "film": "Kodak T-Max 100 Professional Film (TMX), rolls, as made in 2002", "source": f32,
            "granularity": rms(8, "D-76"),
            "developments": [t.dev("D-76", "tone_d76", 9, "small tank, 20 °C"), t.dev("T-MAX", "tone_tmax", 6.5, "1:4, small tank, 24 °C"), t.dev("T-MAX RS", "tone_rs", 6.5, "large tank, 24 °C")],
            "charts": {
                "tone_d76": tone(15, (86.6, 311.4, 271.1, 495.9), (-3, 1), {6: "6", 7: "8", 9: "10", 8: "12"}),
                "tone_tmax": tone(15, (86.6, 75.4, 271.1, 259.9), (-3, 1), {2: "5", 4: "7", 3: "9", 5: "11"}),
                "tone_rs": tone(15, (364.6, 69.7, 549.1, 254.3), (-3, 1), {17: "6", 14: "8", 16: "10", 15: "12"}),
                "log_sensitivity": sens(14, (74.7, 77.0, 275.2, 228.5), (-2, 2), 3, 2),
                "mtf": mtf(14, (74.6, 323.4, 277.1, 476.4), 6),
            },
        },
        "tmax-400-2002": {
            "film": "Kodak T-Max 400 Professional Film (TMY), rolls, as made in 2002", "source": f32,
            "granularity": rms(10, "D-76"),
            "developments": [t.dev("D-76", "tone_d76", 8, "small tank, 20 °C"), t.dev("T-MAX", "tone_tmax", 6, "1:4, small tank, 24 °C"), t.dev("T-MAX RS", "tone_rs", 7, "large tank, 24 °C")],
            "charts": {
                "tone_d76": tone(16, (74.6, 313.4, 259.1, 497.9), (-4, 0), {11: "6", 10: "8", 8: "10", 9: "12"}),
                "tone_tmax": tone(16, (74.6, 77.4, 259.1, 261.9), (-4, 0), {2: "5", 1: "7", 3: "9", 0: "11"}),
                "tone_rs": tone(16, (350.6, 76.6, 535.1, 261.1), (-4, 0), {12: "6", 13: "8", 14: "10", 15: "12"}),
                "log_sensitivity": sens(14, (350.7, 86.8, 551.2, 238.3), (-2, 2), 8, 7),
                "mtf": mtf(14, (350.6, 331.3, 553.1, 484.3), 13),
            },
        },
        "technical-pan": {
            "film": "Kodak Professional Technical Pan Film (2415, 4415, 6415)", "source": "Kodak publication P-255, June 2003",
            "granularity": rms(5, "Technidol"),
            "developments": [t.dev("Technidol", "tone_technidol", 9, "Technidol Liquid, small tank, 20 °C"), t.dev("HC-110 (F)", "tone_hc110_f", 8, "dilution F, small tank, 20 °C"),
                             t.dev("HC-110 (D)", "tone_hc110_d", 6, "dilution D, small tank, 20 °C"), t.dev("HC-110", "tone_hc110_b", 6, "dilution B, small tank, 20 °C"),
                             t.dev("D-76", "tone_d76", 8, "small tank, 20 °C"), t.dev("D-19", "tone_d19", 4, "small tank, 20 °C"), t.dev("D-19 1:2", "tone_d19_12", 5.5, "small tank, 20 °C"),
                             t.dev("Dektol", "tone_dektol", 3, "small tank, 20 °C")],
            "notes": "Technidol gives the contrast for pictures (0.64 at 9 min), everything else is steeper. Some of the curves are for tungsten light. ",
            "charts": {
                "tone_technidol": tone(11, (87.2, 31.5, 271.6, 215.9), (-3, 1), {6: "5", 8: "7", 9: "9", 7: "11"}),
                "tone_hc110_f": tone(10, (349.4, 522.2, 533.9, 706.7), (-2.5, 1.5), {55: "6", 56: "8", 57: "10"}),
                "tone_hc110_d": tone(10, (349.4, 294.2, 533.9, 478.7), (-3, 1), {47: "4", 46: "6", 48: "8"}),
                "tone_hc110_b": tone(10, (349.4, 66.1, 533.9, 250.7), (-3, 1), {37: "4", 35: "6", 38: "8", 36: "12"}),
                "tone_d76": tone(11, (86.6, 260.8, 271.1, 445.3), (-3, 1), {22: "6", 21: "8", 23: "10", 20: "12"}),
                "tone_d19": tone(10, high(72.9, 478.5), (-3, 1), {11: "2", 13: "4", 12: "8"}),
                "tone_d19_12": tone(10, high(72.6, 705.5), (-3, 1), {20: "4", 22: "5.5", 21: "7"}),
                "tone_dektol": tone(10, high(72.9, 250.5), (-3, 1), {2: "3"}),
                "log_sensitivity": sens(9, (362.7, 66.8, 563.2, 218.3), (-1, 3), 1, 0),
                "mtf": mtf(9, (362.6, 311.3, 565.1, 464.3), 4),
            },
        },
        "tri-x-320": {
            "film": "Kodak Professional Tri-X 320 (320TXP), sheets", "source": "Kodak Alaris publication F-4017, revised December 2016",
            "granularity": rms(16, "HC-110 (B)"),
            "developments": [t.dev("D-76", "tone_d76", 7.5, "large tank, 20 °C"), t.dev("HC-110", "tone_hc110", 4.25, "dilution B, large tank, 20 °C")],
            "notes": "The sheet doesn't say for which of its two films the sensitivity and MTF charts are. The legend of the sensitivity chart has its two densities the wrong way round. ",
            "charts": {
                "tone_hc110": tone(8, (352.9, 339.0, 537.4, 523.5), (-4, 1), {20: "4", 21: "6", 22: "9", 19: "14"}),
                "tone_d76": tone(9, (79.2, 355.5, 263.6, 540.0), (-4, 1), {31: "6", 33: "8", 30: "10", 32: "12"}),
                "log_sensitivity": sens(7, (86.9, 291.7, 287.4, 443.0), (0, 4), 2, 3),
                "mtf": mtf(7, (84.8, 81.0, 287.3, 233.8), 0),
            },
        },
        "tri-x-pan-professional": {
            "film": "Kodak Tri-X Pan Professional (TXP), 120 and 220", "source": "Kodak publication F-9, April 2003",
            "granularity": rms(16, "HC-110 (B)"), "developments": [t.dev("HC-110", "tone_hc110", 6.25, "dilution B, large tank, 20 °C")],
            "notes": "Sensitivity and MTF are those of Tri-X Pan (TX) on the same sheet, which has none for this film. ",
            "charts": {
                "tone_hc110": tone(10, (212.6, 90.3, 397.1, 274.8), (-4, 0), {2: "3.5", 1: "6.5", 0: "9"}),
                "log_sensitivity": sens(9, (362.7, 80.0, 563.2, 231.5), (-1, 3), 5),
                "mtf": mtf(9, (86.6, 75.4, 289.1, 228.4), (0, 1)),
            },
        },
        "tri-x-pan-professional-sheet": {
            "film": "Kodak Tri-X Pan Professional (TXT), sheets", "source": "Kodak publication F-9, April 2003",
            "granularity": rms(16, "HC-110 (B)"), "developments": [t.dev("HC-110", "tone_hc110", 7, "dilution B, large tank, 21 °C")],
            "notes": "Sensitivity and MTF are those of Tri-X Pan (TX) on the same sheet, which has none for this film. ",
            "charts": {
                "tone_hc110": tone(11, (224.6, 89.3, 409.1, 273.8), (-4, 0), {3: "5.5", 0: "7", 2: "8.5", 1: "10"}),
                "log_sensitivity": sens(9, (362.7, 80.0, 563.2, 231.5), (-1, 3), 5),
                "mtf": mtf(9, (86.6, 75.4, 289.1, 228.4), (0, 1)),
            },
        },
        "plus-x-pan-professional": {
            "film": "Kodak Plus-X Pan Professional (PXP), 120 and 220", "source": "Kodak publication F-8, December 2002",
            "granularity": rms(10, "HC-110 (B)"), "developments": [t.dev("HC-110", "tone_hc110", 5.5, "dilution B, large tank, 20 °C")],
            "notes": "The sheet has no spectral sensitivity chart. ",
            "charts": {"tone_hc110": tone(10, (74.6, 93.4, 259.1, 277.9), (-3, 1), {2: "5", 0: "8", 3: "12", 1: "16"}), "mtf": mtf(10, (212.6, 391.9, 415.1, 544.9), 16)},
        },
        "plus-x-pan-professional-sheet": {
            "film": "Kodak Plus-X Pan Professional (PXE and PXT), 70 mm and sheets", "source": "Kodak publication F-8, December 2002",
            "granularity": rms(14, "HC-110 (B)"), "developments": [t.dev("HC-110", "tone_hc110", 7, "dilution B, large tank, 20 °C")],
            "notes": "The sheet has no spectral sensitivity chart. ",
            "charts": {"tone_hc110": tone(11, (86.6, 93.4, 271.1, 277.9), (-3, 1), {2: "3", 0: "6", 3: "9", 1: "15"}), "mtf": mtf(11, (224.6, 395.7, 427.1, 548.7), 15)},
        },
        "verichrome-pan": {
            "film": "Kodak Verichrome Pan (VP), 120", "source": "Kodak publication F-7, December 2002",
            "granularity": rms(9, "D-76 (1:1)"),
            "developments": [t.dev("D-76", "tone_d76", 7, "small tank, 20 °C"), t.dev("HC-110", "tone_hc110", 5, "dilution B, small tank, 20 °C")],
            "notes": "The sheet has no spectral sensitivity and no MTF chart. ",
            "charts": {
                "tone_d76": tone(3, (361.9, 51.5, 546.4, 236.0), (-3, 1), {2: "7", 1: "9", 0: "15"}),
                "tone_hc110": tone(3, (361.8, 275.8, 546.3, 460.3), (-3, 1), {7: "5", 5: "8", 6: "12"}),
            },
        },
        "plus-x-5231": {
            "film": "Eastman Plus-X Negative 5231 / 7231", "source": "Kodak publication H-1-5231, February 1999",
            "granularity": rms(10, "D-96"), "developments": [t.dev("D-96", "tone_d96", 5, "machine, 21 °C")],
            "charts": {
                "tone_d96": tone(3, (184.3, 50.7, 365.0, 221.7), (-3, 1), {8: "4", 9: "5", 10: "6"}, y=(0, 3)),
                "log_sensitivity": sens(3, (452.6, 49.2, 652.9, 200.7), (-1, 3), 16),
                "mtf": mtf(3, (176.6, 293.3, 378.9, 446.3), 11),
            },
        },
        "ektapan": {
            "film": "Kodak Ektapan (EKP), sheets and long rolls", "source": "Kodak publication F-10, December 2002",
            "granularity": rms(12, "HC-110 (B)"), "developments": [t.dev("HC-110", "tone_hc110", 6, "dilution B, large tank, 20 °C")],
            "notes": "The sheet has no spectral sensitivity and no MTF chart. ",
            "charts": {"tone_hc110": tone(3, (369.8, 152.1, 554.3, 341.9), (-3, 1), {5: "5", 3: "7", 4: "8", 2: "12"})},
        },
        "plus-x-reversal-7265": {
            "film": "Kodak Plus-X Reversal 7265", "source": "Kodak publication H-1-7265, September 2003", "process": "B&W reversal",
            "granularity": {"rms_x1000": 12, "gross_density": 1.0, "aperture_um": 48},
            "notes": "The granularity is read from a chart, at density 1.0. ",
            "charts": {
                "tone": t.TONE | {"page": 4, "frame": (81.4, 84.9, 266.0, 269.4), "x": (-4, 2), "y": (0, 3), "at": fine, "curves": {1: "print"}},
                "log_sensitivity": t.SENS | {"page": 4, "frame": (350.8, 89.0, 551.4, 240.5), "y": (-1, 3), "at": SPECTRUM, "curves": {tuple(range(18, 41)): "1.0 above fog"}},
                "mtf": t.MTF | {"page": 4, "frame": (71.1, 348.5, 273.6, 501.5), "x": (0, 3), "y": (0, 3), "curves": {tuple(range(5, 15)): "all"}},
            },
        },
        "plus-x-reversal-7276": {
            "film": "Eastman Plus-X Reversal 7276", "source": "Kodak publication H-1-7276, February 1999", "process": "B&W reversal",
            "granularity": {"rms_x1000": 9, "net_density": 1.0, "aperture_um": 48},
            "charts": {
                "tone": t.TONE | {"page": 3, "frame": (176.6, 261.3, 360.9, 445.8), "x": (-3, 1), "at": fine, "curves": {0: "print"}},
                "log_sensitivity": t.SENS | {"page": 3, "frame": (452.6, 281.6, 652.9, 433.1), "y": (-3, 1), "at": SPECTRUM, "curves": {4: "1.0 above fog"}},
                "mtf": mtf(3, (452.6, 49.6, 654.9, 202.6), 3, "all"),
            },
        },
        "tri-x-reversal-7278": {
            "film": "Eastman Tri-X Reversal 7278", "source": "Kodak publication H-1-7278, February 1999", "process": "B&W reversal",
            "granularity": {"rms_x1000": 16, "gross_density": 1.0, "aperture_um": 48},
            "charts": {
                "tone": t.TONE | {"page": 3, "frame": (183.9, 302.9, 368.2, 487.4), "x": (-4, 0), "y": (0, 3), "at": fine, "curves": {2: "print"}},
                "log_sensitivity": t.SENS | {"page": 3, "frame": (454.1, 49.2, 654.4, 200.6), "y": (-1, 3), "at": SPECTRUM, "curves": {3: "1.0 above fog"}},
                "mtf": mtf(3, (449.2, 280.2, 651.5, 433.2), 6, "all"),
            },
        },
        "double-x-2405": {
            "film": "Kodak Double-X Aerographic 2405", "source": "Kodak publication AS-75 (TI 0912), November 2005",
            "granularity": rms(26, "Versamat 885"), "developments": [t.dev("Versamat 885", "tone_885", 0.53, "roller processor with 2 developer racks, 15 feet per minute, 29.5 °C")],
            "notes": "The sheet gives machine speeds, 10 to 25 feet per minute; the minutes are the 8 feet of the developer's path divided by them. ",
            "charts": {
                "tone_885": tone(5, (379.4, 280.1, 555.5, 455.4), (-4, 0), {6: "0.32", 7: "0.4", 2: "0.53", 5: "0.8"}),
                "log_sensitivity": sens(5, (374.7, 79.0, 555.2, 193.7), (-1, 3), 0),
                "mtf": mtf(6, (350.6, 375.3, 553.1, 528.3), 74),
            },
        },
        "aerecon-3409": {
            "film": "Kodak Aerecon High Altitude Film 3409", "source": "Kodak publication AS-210 (TI 2344), November 2005",
            "granularity": rms(11, "Versamat 885"),
            "developments": [t.dev("Versamat 885", "tone_885", 0.67, "roller processor with 2 developer racks, 12 feet per minute, 29.5 °C"),
                             t.dev("Versamat 641", "tone_641", 0.4, "roller processor with 2 developer racks, 20 feet per minute, 35.5 °C")],
            "notes": "The sheet gives machine speeds; the minutes are the 8 feet of the developer's path divided by them. ",
            "charts": {
                "tone_885": tone(4, (377.5, 103.4, 526.5, 256.8), (-3, 1), {72: "0.67"}),
                "tone_641": tone(4, (378.3, 354.0, 527.3, 507.4), (-3, 1), {74: "0.4"}),
                "log_sensitivity": sens(4, (86.4, 106.0, 264.2, 225.0), (-2, 2), 67, x_ticks=t.ticks(106.3, 141.1, 176.6, 212.1, 246.9, values=(300, 400, 500, 600, 700))),
                "mtf": t.MTF | {"page": 4, "frame": (77.8, 328.3, 276.5, 476.1), "x": (0, 3), "y": (0, 3), "curves": {69: "mtf"}},
            },
        },
        "kodak-5302": {
            "film": "Eastman Fine Grain Release Positive Film 5302 / 7302", "source": "Kodak publication H-1-5302, February 1999", "lamp_k": 2850,
            "granularity": rms(8, "D-97"), "developments": [t.dev("D-97", "tone_d97", 3.5, "machine, 21 °C")],
            "notes": "Exposures are to tungsten light. The sheet names no normal time, only a control gamma of 2.4 to 2.6. ",
            "charts": {
                "tone_d97": tone(3, (176.6, 51.4, 360.9, 235.9), (-1, 3), {6: "2", 5: "3.5", 4: "5", 3: "7", 2: "9"}),
                "log_sensitivity": sens(3, (176.6, 291.4, 376.9, 442.8), (-3, 1), 15),
                "mtf": mtf(3, (452.6, 50.7, 654.9, 203.7), 19),
            },
        },
        "kodak-copy": {
            "film": "Kodak Professional Copy Film 4125", "source": "Kodak publication F-17, March 2003",
            "granularity": rms(16, "HC-110 (E)"), "developments": [t.dev("HC-110 (E)", "tone_hc110", 5, "dilution E, large tank, 20 °C")],
            "notes": "The tone chart shows the film's density against the reflection density of the print that is copied. The labels of the sensitivity chart (0.1 and 0.2 above D-min) are the wrong way round. ",
            "charts": {
                "tone_hc110": tone(3, (86.6, 129.3, 271.1, 313.8), (-1, 3), {2: "4", 0: "5", 3: "6.5", 1: "8"}, kind="reflection density of the original → diffuse density"),
                "log_sensitivity": sens(3, (348.8, 120.0, 558.5, 271.4), (-2, 2), 7),
            },
        },
        "kodak-commercial": {
            "film": "Kodak Commercial Film", "source": "Kodak publication F-16, December 2002", "lamp_k": 2850,
            "granularity": rms(12, "HC-110 (B)"),
            "developments": [t.dev("HC-110", "tone_hc110", 2.25, "dilution B, tray, 20 °C"), t.dev("DK-50", "tone_dk50", 5, "tray, 20 °C")],
            "notes": "Exposures are to tungsten light. The sheet has no spectral sensitivity and no MTF chart. ",
            "charts": {
                "tone_hc110": tone(3, (350.6, 57.4, 535.1, 241.9), (-2, 2), {12: "2", 11: "3", 13: "5", 9: "8", 10: "12"}),
                "tone_dk50": tone(3, (74.6, 60.4, 259.1, 244.9), (-2, 2), {4: "5"}),
            },
        },
        "kodak-2238": {  # four files of one page each, joined: blue, green, red, sensitivity
            "film": "Kodak Panchromatic Separation Film 2238", "source": "Four charts from Kodak's web site, February 2006",
            "granularity": rms(7, "D-96", assumed=True), "developments": [t.dev("D-96", "tone_green", 8, "machine, 21 °C")],
            "notes": "Only the charts, without the rest of the sheet: no granularity, MTF or normal time. 8 min is the time for a gamma of 1.0, as for 2237, the film that replaced it. "
                     "The tone charts are for exposures through a blue, a green and a red filter that aren't named. "
                     "The blue chart's legend says 2, 4, 6 and 8 min, but by the fog and the gamma in its own inset the curves are for 4, 6, 8 and 10 min, as in the other two. ",
            "charts": {
                **{f"tone_{c}": t.TONE | {"page": i, "at": np.round(np.arange(-0.5, 4.01, 0.05), 3), "x_ticks": x, "y_ticks": y, "curves": curves} for i, (c, x, y, curves) in enumerate((
                    ("blue", sep_x, sep_y, {0: "4", 1: "6", 2: "8", 3: "10"}), ("green", sep_x, sep_y, {3: "4", 2: "6", 1: "8", 0: "10"}),
                    ("red", t.ticks(105.8, 190.2, 276.5, 361.1, 444.9, 530.5, values=(-1, 0, 1, 2, 3, 4)), t.ticks(588.7, 502.5, 416.8, 331.4, 245.8, values=(0, 1, 2, 3, 4)),
                     {3: "4", 4: "6", 5: "8", 6: "10"})), 1)},
                "log_sensitivity": sens(4, (96.4, 199.4, 562.9, 539.7), (-2, 3), 3, x=(300, 750)),
            },
        },
        "kodak-2475": {
            "film": "Kodak Recording Film 2475", "source": "Kodak data sheet for Recording Film 2475, one page, undated", "lamp_k": 2850,
            "developments": [t.dev("DK-50", "tone_dk50", 6, "small tank, 20 °C")],
            "notes": "A scan, slightly turned. Exposures are to tungsten light. The gammas written on the chart (0.40 to 1.30) are about a quarter higher than those of its own axes, which are used here. "
                     "The chart for D-19 is left out: its two axes don't have the same scale. No granularity, spectral sensitivity or MTF. ",
            "charts": {
                "tone_dk50": t.TONE | {"page": 1, "clip": (0, 570, 200, 787, 300), "grid": 0, "dark": True, "snap": (3, 9), "at": fine,
                                       "x_ticks": t.ticks(265, 482, values=(-3, -2)), "y_ticks": t.ticks(820, 293, values=(0.2, 2.6)), "images": {
                    "2": (0, [(56, 823), (120, 823), (170, 821), (200, 822), (230, 822), (265, 818), (300, 811), (340, 802), (380, 792), (430, 779), (470, 767), (520, 751), (560, 737), (600, 724), (640, 710), (680, 697), (712, 685)]),
                    "3": (0, [(56, 821), (120, 821), (170, 819), (200, 819), (230, 814), (265, 806), (300, 797), (340, 784), (380, 771), (430, 750), (470, 732), (520, 709), (560, 691), (600, 674), (640, 656), (680, 636), (712, 619)]),
                    "5": (0, [(56, 820), (120, 820), (170, 816), (200, 808), (230, 797), (265, 782), (300, 766), (340, 744), (380, 719), (430, 687), (470, 663), (520, 632), (560, 607), (600, 582), (640, 559), (680, 536), (712, 517)]),
                    "8": (0, [(56, 817), (120, 817), (170, 811), (200, 798), (230, 784), (265, 762), (300, 735), (340, 699), (380, 661), (430, 613), (470, 579), (520, 539), (560, 508), (600, 481), (640, 456), (680, 433), (712, 420)]),
                    "12": (0, [(56, 806), (120, 806), (170, 797), (200, 785), (230, 769), (265, 743), (300, 710), (340, 665), (380, 615), (430, 559), (470, 519), (520, 475), (560, 443), (600, 418), (640, 397), (680, 381), (712, 371)])}},
            },
        },
    }


# What the sheets lack --------------------------------------------------------------------------------------------------------

TOE = 2.0  # assumed: below the first point of a chart, density above fog falls with this power of the exposure, as in make_film_stocks.py
COPY_EI = 15  # the sheet's exposure index for pulsed xenon, the light of its tone chart


def toes(data: dict, floor: float = 0.0, base: float | None = None) -> dict:
    """Curves that start above the toe are continued down; where to, comes from their slope at the first point.  ``floor``: the least that it can be.

    ``base``: density of the base, assumed, where the developers' own lowest densities are further apart than fog and base can tell.
    """
    charts = dict(data["charts"])
    for v in data["developments"]:
        family, before = {}, floor
        for t, pts in sorted(charts[v["chart"]]["curves"].items(), key=lambda kv: float(kv[0])):
            x, d = np.array(pts).T
            d = np.maximum.accumulate(d)
            near = x < x[0] + 0.21
            least = d[0] - max(np.polyfit(x[near], d[near], 1)[0], 0) / (TOE * math.log(10))
            least = before = min(max(least, before), d[0])  # fog doesn't get less with time
            if d[0] - least > 0.004:
                down = x[0] - np.arange(1.0, 0.0, -0.1)
                x, d = np.r_[down, x], np.r_[least + (d[0] - least) * 10.0 ** (TOE * (down - x[0])), d]
            family[t] = [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, d, strict=True)]
        charts[v["chart"]] = charts[v["chart"]] | {"curves": family}
    return data | {"charts": charts} | ({} if base is None else {"base": base})


def moved(data: dict, shift: float, charts: tuple = ()) -> dict:
    """``shift`` is added to the log exposures of these tone charts, or of all."""
    names = charts or tuple(v["chart"] for v in data["developments"])
    return data | {"charts": data["charts"] | {n: data["charts"][n] | {"curves": {
        t: [[round(a + shift, 4), b] for a, b in pts] for t, pts in data["charts"][n]["curves"].items()}} for n in names}}


def sensitivity(data: dict, film: str, tool) -> dict:
    """The sensitivity of another film."""
    other = json.loads((tool.DATA / f"{film}.json").read_text(encoding="utf-8"))["charts"]["log_sensitivity"]
    return data | {"charts": data["charts"] | {"log_sensitivity": other}}


def like_plus_x(data: dict, tool) -> dict:
    return toes(sensitivity(data, "plus-x-5231", tool))


def technical_pan(data: dict, tool) -> dict:
    """Most charts are for tungsten light, where the film is 10% faster, as the sheet says."""
    return toes(moved(data, math.log10(1.1), ("tone_d76", "tone_d19", "tone_d19_12", "tone_dektol", "tone_hc110_d", "tone_hc110_f")), floor=0.11)


def recording(data: dict, tool) -> dict:
    return toes(tool.in_daylight(sensitivity(data, "double-x-2405", tool) | {"granularity": {"rms_x1000": 26.0}}))


def commercial(data: dict, tool) -> dict:
    """In daylight its exposure index is 50, in tungsten light 8."""
    return toes(moved(sensitivity(data, "kodak-5302", tool), math.log10(8 / 50)), base=0.02)


def copy(data: dict, tool) -> dict:
    """Reflection density of the original → log H: a print's mid-grey (18%) gets the exposure of a mid-grey at the exposure index."""
    grey = math.log10(8 / COPY_EI) - math.log10(0.18)
    chart = data["charts"]["tone_hc110"]
    return toes(data | {"charts": data["charts"] | {"tone_hc110": chart | {"curves": {t: [[round(grey - a, 4), b] for a, b in pts[::-1]] for t, pts in chart["curves"].items()}}}})


def separation(data: dict, tool) -> dict:
    """The green chart's curves, moved to where the sensitivity chart (in real units) puts a density of 0.3 above fog in daylight."""
    g = spectral_grid()
    nm, log_s = np.array(data["charts"]["log_sensitivity"]["curves"]["0.3 above fog"]).T
    s = np.where(g.wavelengths <= nm[-1], 10.0 ** np.interp(g.wavelengths, nm, log_s), 0.0)
    light = colour.daylight(5503.0, g)
    want = math.log10(0.683 * float((light * colour.cmf(g)[1]).sum() / (light * s).sum()))  # lux·s; 683 lm/W, 1000 erg/cm² = 1 J/m²
    green = data["charts"]["tone_green"]
    x, d = np.array(green["curves"]["8"]).T
    # it leaves the chart at 3.0 while it still rises; the shorter times end there too, or the tools would take it to go on level
    data = data | {"charts": data["charts"] | {"tone_green": green | {"curves": {t: [p for p in pts if p[0] <= x[-1]] for t, pts in green["curves"].items()}}}}
    return toes(moved(data, want - float(np.interp(d[0] + 0.3, np.maximum.accumulate(d), x)), ("tone_green",)))


LOAD = {
    "tmax-p3200": lambda data, tool: toes(data, base=0.21), "double-x-2405": lambda data, tool: toes(data), "aerecon-3409": lambda data, tool: toes(data),
    "ektapan": lambda data, tool: toes(sensitivity(data, "plus-x-5231", tool), base=0.04), "verichrome-pan": like_plus_x, "plus-x-pan-professional": like_plus_x,
    "plus-x-pan-professional-sheet": like_plus_x, "technical-pan": technical_pan, "kodak-2475": recording, "kodak-commercial": commercial,
    "kodak-copy": copy, "kodak-2238": separation,
}

DEVELOPERS = {
    "tmax-rs-standard": ("T-MAX RS", 0.15), "technidol-standard": ("Technidol", 0.15), "hc110-dilution-d": ("HC-110 (D)", 0.15), "hc110-dilution-e": ("HC-110 (E)", 0.15),
    "hc110-dilution-f": ("HC-110 (F)", 0.15), "d19-standard": ("D-19", 0.15), "d19-1-2": ("D-19 1:2", 0.15), "dektol-standard": ("Dektol", 0.15), "dk50-standard": ("DK-50", 0.15),
    "versamat-885": ("Versamat 885", 0.15), "versamat-641": ("Versamat 641", 0.15),
}

# The models' starting points, from films of about the same speed and kind in make_film_stocks.py
FINE = {"geometry": ((0.75, 5.0), (0.38, 2.0), (0.3, 1.0)),
        "start": {"log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 120.0, 120.0], "quantum_efficiency": [0.02, 0.006, 0.0006], "max_density": 2.8}}
CUBIC = {"geometry": ((0.95, 5.0), (0.45, 2.0), (0.37, 1.0))}
FAST = {"geometry": ((1.5, 12.0), (0.6, 3.0), (0.45, 1.0)),
        "start": {"log_sigma": [0.6, 0.6, 0.6], "per_um2": [15.0, 35.0, 40.0], "quantum_efficiency": [0.03, 0.01, 0.0006], "max_density": 2.8}}
SLOW = {"geometry": ((0.55, 4.0), (0.32, 2.0), (0.25, 1.0))}


def slow(qe: list, most: float, sigma: float = 0.5) -> dict:
    return SLOW | {"start": {"log_sigma": [sigma] * 3, "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": qe, "max_density": most}}


def sheet_film(um: float = 180) -> dict:
    return {"base_um": um, "base": {"material": "polyester (ESTAR)"}}


def film(stem: str, name: str, iso: float, *parts: dict, **more) -> dict:
    out = {"id": f"{stem}-style", "name": f"{name} style", "box_iso": iso}
    for p in parts:
        out |= p
    return out | more


# Left out, because the model misses the end of their curves by more than 0.1: Ektagraphic HC (F-12), up to D 3.9 and with a gamma of 4.5, and
# 5302 (H-1-5302), up to D 3.3.  5302's sheet stays for its sensitivity, which Commercial Film borrows.
# F-4001 (2018) for T-Max P3200 has the charts of T-Max 100
BW = {
    "tmax-p3200": film("tmax-p3200", "T-Max P3200", 3200, FAST, start=FAST["start"] | {"max_density": 3.4}),
    "tmax-100-2002": film("tmax-100-2002", "T-Max 100 (2002)", 100, FINE, geometry=((0.7, 14.0), (0.32, 3.0), (0.25, 1.0))),
    "tmax-400-2002": film("tmax-400-2002", "T-Max 400 (2002)", 400, toe_weight=3.0),
    "technical-pan": film("technical-pan", "Technical Pan", 25, slow([0.01, 0.003, 0.0004], 2.8), sheet_film(100)),
    "tri-x-320": film("tri-x-320", "Tri-X 320", 320, CUBIC, sheet_film()),
    "tri-x-pan-professional": film("tri-x-pan-professional", "Tri-X Pan Professional", 320, CUBIC),
    "tri-x-pan-professional-sheet": film("tri-x-pan-professional-sheet", "Tri-X Pan Professional (sheet film)", 320, CUBIC, sheet_film()),
    "plus-x-pan-professional": film("plus-x-pan-professional", "Plus-X Pan Professional", 125, FINE),
    "plus-x-pan-professional-sheet": film("plus-x-pan-professional-sheet", "Plus-X Pan Professional (sheet film)", 125, FINE, sheet_film()),
    "verichrome-pan": film("verichrome-pan", "Verichrome Pan", 125, FINE),
    "plus-x-5231": film("plus-x-5231", "Plus-X 5231", 80, FINE),
    "ektapan": film("ektapan", "Ektapan", 100, FINE, sheet_film()),
    "double-x-2405": film("double-x-aerographic", "Double-X Aerographic 2405", 400, CUBIC, sheet_film(100), toe_weight=3.0,
        start={"log_sigma": [0.5, 0.5, 0.6], "per_um2": [21.6, 65.5, 59.6], "quantum_efficiency": [0.0178, 0.00752, 0.000423], "max_density": 3.2}),
    "aerecon-3409": film("aerecon-3409", "Aerecon 3409", 16, slow([0.01, 0.006, 0.003], 3.6, 0.3), sheet_film(63)),
    "kodak-2475": film("kodak-2475", "Recording Film 2475", 1600, FAST, sheet_film(100), toe_weight=3.0),
    "kodak-2238": film("kodak-2238", "Kodak 2238 separation", 10, slow([0.01, 0.003, 0.0004], 3.8), sheet_film(120)),
    "kodak-copy": film("kodak-copy", "Professional Copy Film", 15, slow([0.01, 0.003, 0.0004], 2.8), sheet_film(), label="Orthochromatic emulsion"),
    "kodak-commercial": film("kodak-commercial", "Commercial Film", 50, FINE, sheet_film(), label="Blue-sensitive emulsion"),
}

INSTANT = {k: {"id": f"{k}-style", "name": f"{name} style", "box_iso": iso, "rms": rms, "colour": False, "mtf_from": k, "process": "bw-reversal"} for k, name, iso, rms in (
    ("plus-x-reversal-7265", "Plus-X Reversal 7265", 100, 12.0), ("plus-x-reversal-7276", "Plus-X Reversal 7276", 50, 9.0), ("tri-x-reversal-7278", "Tri-X Reversal 7278", 200, 16.0))}

# Frieser's K for the sheets without an MTF chart: as Plus-X, 2475 as Delta 3200, 2238 as Pan F Plus
SCATTER = {"verichrome-pan": 11, "ektapan": 11, "kodak-2475": 18.5, "kodak-copy": 11, "kodak-commercial": 11, "kodak-2238": 8.5}

OFF = {
    "kodak-2475": {"pixels": 1},
    "double-x-2405": {"tone": 0.024},  # at the end of the chart, D 2.15, where granularity 26 leaves the model too few grains
    "aerecon-3409": {"tone": 0.038, "iso": 0.18, "rms": 1.3},  # a long toe and a sharp shoulder, which its few kinds of grain don't both have
    "kodak-2238": {"tone": 0.014},  # the chart's line is drawn with a few long strokes, so its slope goes up and down
    "kodak-copy": {"tone": 0.015},  # in the toe, which is assumed
    "kodak-commercial": {"tone": 0.015},  # in the toe, which is assumed
}
