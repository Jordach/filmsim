"""B&W films from Ilford, Foma, Agfa, Bergger, Maco and ADOX."""

from __future__ import annotations

import math

import numpy as np

AT = np.round(np.arange(0.0, 4.31, 0.1), 3)
REL = "relative log H → diffuse density"
SPECTRO = "nm → log10 sensitivity to 2850 K light"
FOMA_AT = np.round(np.arange(-3.2, 0.01, 0.1), 3)

PERCEPTOL, PQ, PHENISOL, RETRO, SILVERMAX, FX39, DK50, AERIAL = (
    "Perceptol", "PQ Universal", "Phenisol", "Retro Special Developer", "SILVERMAX Developer", "FX-39", "DK-50", "ISO 7829")
DEVELOPERS = {
    "perceptol-standard": (PERCEPTOL, 0.15),
    "pq-universal-standard": (PQ, 0.15),
    "phenisol-standard": (PHENISOL, 0.15),
    "retro-special-standard": (RETRO, 0.15),
    "silvermax-standard": (SILVERMAX, 0.15),
    "fx39-standard": (FX39, 0.15),
    "iso-7829-standard": (AERIAL, 0.15),
}


def sheets(t) -> dict:
    ticks, dev = t.ticks, t.dev
    ilford_notes = "Exposures are relative. The sheet has no granularity and no MTF chart. The spectrogram's scale of 0.5 and 1.0 is read as log10 units. "
    foma_sens = {"kind": "nm → height in the chart (0 to 1, logarithmic, 2850 K lamp)", "page": 1, "outline": True, "at": np.arange(400, 721, 5)}
    foma_lamp = "The spectrogram has no numbers on its vertical axis. "
    time = {"page": 2, "outline": True, "frame": (229.9, 60.0, 361.6, 530.0), "at": np.round(np.arange(4.5, 14.01, 0.5), 2), "x_ticks": ticks(242.0, 337.7, values=(5, 13))}

    def contrast(page, curve, six, one):
        """Ilford's contrast-time charts: a gridline every 3 minutes and every 0.2."""
        return {"kind": "min at 20 °C → average gradient", "page": page, "at": np.arange(4, 20, 1), "curves": {curve: "gradient"},
                "x_ticks": ticks(six, six + 7 * 20.57, values=(6, 27)), "y_ticks": ticks(one + 81.2, one, values=(0.2, 1.0))}

    def air(name, rows, curves, s160, fog30, gammas=(1.6, 1.3)):
        """Foma Air 200: speed, contrast and fog against time; a gridline every 12 points.  ``s160``: the line of ISO 160 and gamma 1.6."""
        speed, gamma, fog = curves
        return {f"speed_{name}": time | {"kind": "min → speed (ISO A)", "curves": {speed: "speed"},
                                         "y_ticks": ticks(s160 + 24.0, s160 + 12.0, s160, s160 - 12.0, s160 - 24.6, s160 - 36.0, values=(100, 125, 160, 200, 250, 320))},
                f"gamma_{name}": time | {"kind": "min → gamma", "curves": {gamma: "gamma"}, "y_ticks": ticks(s160 + 36.0, s160, values=(1.3, 1.6))},
                f"fog_{name}": time | {"kind": "min → D-min", "curves": {fog: "fog"}, "y_ticks": ticks(fog30 + 12.0, fog30, values=(0.1, 0.3))}}

    return {
        "delta-100": {
            "film": "Ilford Delta 100 Professional", "source": "Ilford, 100 Delta Professional fact sheet, September 2002; Harman technology, Delta 100 Professional technical information, April 2023",
            "developments": [dev("D-76", "tone_d76", 8.5, "ID-11, stock, 20 °C, intermittent agitation"), dev("ILFOTEC DD-X", "", 10.5, "1+4, 20 °C"), dev("Microphen", "", 6.5, "stock, 20 °C"),
                             dev(PERCEPTOL, "", 15, "stock, 20 °C"), dev("XTOL", "", 7.5, "stock, 20 °C"), dev("Rodinal 1+50", "", 14, "20 °C")],
            "notes": ilford_notes + "The charts are those of 2002, which are the sharper drawings of the ones in 2018 and 2023; times are of 2023. The tone curve is for roll film; the sheet calls it representative of 35 mm and sheet film. ",
            "charts": {
                "tone_d76": {"kind": REL, "at": AT, "page": 4, "grid": 0, "snap": (5, 14), "dark": True, "x_ticks": ticks(270, 499, 728.5, 957.5, values=(1, 2, 3, 4)), "y_ticks": ticks(698, 472.5, 248, values=(0, 1, 2)),
                             "images": {"8.5": (0, ((47, 679), (150, 679), (250, 679), (320, 678), (385, 670), (440, 651), (499, 623), (560, 589), (614, 554), (650, 529), (700, 490), (729, 468), (790, 420), (850, 372), (900, 333), (958, 289)))}},
                "spectrogram": {"kind": SPECTRO, "page": 1, "at": np.arange(360, 651, 5), "x_ticks": ticks(348.5, 480.1, values=(400, 650)), "y_ticks": ticks(308.2, 279.7, values=(0.5, 1)), "curves": {32: "film"}},
            },
        },
        "delta-400": {
            "film": "Ilford Delta 400 Professional, 35 mm", "source": "Ilford, Delta 400 Professional fact sheet, September 2002; Harman technology, Delta 400 Professional technical information, November 2018",
            "developments": [dev("D-76", "tone_d76", 9.5, "ID-11, stock, 20 °C, intermittent agitation"), dev("ILFOTEC DD-X", "", 9.5, "1+4, 20 °C"), dev("Microphen", "", 7.5, "stock, 20 °C"), dev(PERCEPTOL, "", 12, "stock, 20 °C")],
            "exposure_index": {"D-76": 400, "ILFOTEC DD-X": 500, "Microphen": 500, PERCEPTOL: 250},
            "notes": ilford_notes + "The one tone curve is for ID-11, 8 min at 24 °C. The charts are those of 2002; the ones of 2018 are pictures of the same drawings. ",
            "charts": {
                "tone_d76": {"kind": REL, "page": 6, "at": AT, "x_ticks": ticks(112.4, 235.8, values=(1, 4)), "y_ticks": ticks(396.2, 355.6, values=(1, 2)), "curves": {65: "8"}},
                "gradient_warm": contrast(5, 267, 332.9, 169.3) | {"kind": "min at 24 °C → average gradient"},
                "gradient_d76": contrast(5, 266, 332.9, 169.3), "gradient_microphen": contrast(5, 318, 332.2, 377.6),
                "gradient_perceptol": contrast(5, 370, 331.4, 595.1), "gradient_ddx": contrast(6, 44, 90.5, 115.2),
                "spectrogram": {"kind": SPECTRO, "page": 1, "at": np.arange(360, 691, 5), "x_ticks": ticks(339.9, 469.8, values=(400, 650)), "y_ticks": ticks(321.5, 295.2, values=(0.5, 1)), "curves": {46: "film"}},
            },
        },
        "ortho-plus": {
            "film": "Ilford Ortho Plus", "source": "Ilford, Ortho Plus fact sheet, August 2004; Harman technology, Ortho Plus technical information, October 2019",
            "developments": [dev("D-76", "tone_d76", 8, "ID-11, stock, 20 °C, intermittent agitation"), dev("ILFOTEC DD-X", "", 10.5, "1+4, 20 °C"), dev("ILFOTEC HC", "", 6, "1+31, 20 °C"), dev("Microphen", "", 9, "stock, 20 °C"),
                             dev(PERCEPTOL, "", 13, "stock, 20 °C"), dev(PQ, "tone_pq", 4, "1+9, 20 °C, intermittent agitation"), dev(PHENISOL, "tone_phenisol", 3, "1+4, 20 °C, intermittent agitation")],
            "strong": {"ILFOTEC DD-X": 13, "ILFOTEC HC": 8, "Microphen": 12, PERCEPTOL: 16},
            "notes": ilford_notes + "The charts are those of 2004; the ones of 2019 show the same curves. ",
            "charts": {
                "tone_d76": {"kind": REL, "page": 3, "outline": True, "at": AT, "frame": (313.9, 104.4, 485.8, 234.9), "x_ticks": ticks(351.6, 466.6, values=(1, 4)), "y_ticks": ticks(197.0, 159.3, 121.8, values=(1, 2, 3)),
                             "curves": {tuple(range(249, 256)): "8", tuple(range(256, 263)): "10"}},
                "tone_pq": {"kind": REL, "page": 3, "at": AT, "x_ticks": ticks(351.5, 465.9, values=(1, 4)), "y_ticks": ticks(430.3, 392.0, 353.6, values=(1, 2, 3)), "curves": {264: "4", 263: "12"}},
                "tone_phenisol": {"kind": REL, "page": 3, "outline": True, "at": AT, "frame": (313.0, 569.9, 484.9, 700.4), "x_ticks": ticks(350.6, 465.7, values=(1, 4)), "y_ticks": ticks(662.5, 624.8, 587.3, values=(1, 2, 3)),
                                  "curves": {tuple(range(279, 287)): "3", tuple(range(287, 295)): "10"}},
                "spectrogram": {"kind": SPECTRO, "page": 1, "outline": True, "at": np.arange(360, 566, 5), "frame": (314, 310, 489, 386), "x_ticks": ticks(338.1, 463.3, values=(400, 650)), "y_ticks": ticks(361.8, 334.8, values=(0.5, 1)),
                                "curves": {tuple(range(66, 71)): "film"}},
            },
        },
        "fp4-original": {
            "film": "Ilford FP4", "source": "Ilford, FP4 technical information, undated",
            "developments": [dev("D-76", "tone_d76", 6.5, "ID-11, stock, 20 °C, intermittent agitation"), dev("Microphen", "", 5, "stock, 20 °C"), dev(PERCEPTOL, "", 10, "stock, 20 °C")],
            "exposure_index": {"D-76": 125, "Microphen": 200, PERCEPTOL: 64}, "strong": {"Microphen": 7.5, PERCEPTOL: 13},
            "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. A scan. The sensitivity chart is the one for equal energy. ",
            "charts": {
                "tone_d76": {"kind": REL, "at": np.round(np.arange(0.5, 4.21, 0.1), 3), "page": 8, "grid": 0, "snap": (4, 9), "dark": True, "x_ticks": ticks(394.2, 574.2, 753.8, 932.5, values=(1, 2, 3, 4)), "y_ticks": ticks(774.2, 598.3, 421.3, values=(0, 1, 2)),
                             "images": {k: (0, tuple((200 + x / 1.2, 180 + y / 1.2) for x, y in p)) for k, p in {
                                 "6.5": ((122, 643), (180, 641.5), (233, 640.5), (285, 639), (340, 632), (370, 625), (410, 611), (449, 593), (480, 576), (520, 551), (557, 527), (600, 500), (664, 461), (720, 431), (770, 405), (830, 377), (879, 356), (932, 338)),
                                 "10": ((122, 643), (180, 641.5), (233, 640.5), (285, 638), (340, 627), (375, 614), (410, 600), (449, 581), (480, 560), (520, 524), (557, 490), (600, 455), (664, 407), (720, 371), (770, 340), (830, 304), (879, 275), (932, 244))}.items()}},
                "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "at": np.arange(360, 641, 5), "page": 7, "grid": 0, "snap": (4, 9), "dark": True,
                                    "x_ticks": ticks(362.9, 452.5, 542.5, 631.7, 721.7, 810.8, values=(400, 450, 500, 550, 600, 650)), "y_ticks": ticks(1413.8, 1324.6, values=(0.5, 1)),
                                    "images": {"0.3 above fog": (0, tuple((200 + x / 1.2, 1200 + y / 1.2) for x, y in (
                                        (90, 84), (130, 88), (170, 92), (195, 96), (240, 103), (275, 114), (303, 126), (330, 142), (350, 157), (368, 175), (385, 196), (396, 204), (410, 192), (430, 182), (450, 178), (475, 178), (495, 168), (518, 155),
                                        (540, 147), (557, 145), (575, 149), (595, 158), (615, 174), (630, 192), (642, 202), (660, 191), (685, 177), (695, 182), (697, 200), (700, 250), (705, 305), (711, 360))))}},
            },
        },
        "foma-ortho-400": {
            "film": "Foma Ortho 400", "source": "Foma Bohemia, Foma Ortho 400 and Foma Cine Ortho 400 leaflets, 01/25", "granularity": {"rms_x1000": 17.5, "net_density": 1.0, "developer": "Microphen to gradient 0.6"},
            "developments": [dev("Microphen", "tone_microphen", 8.5, "stock, spiral tank, 20 °C"), dev("D-76", "", 7.5, "stock, spiral tank, 20 °C"), dev("XTOL", "", 7, "spiral tank, 20 °C")],
            "notes": "Exposures are relative. Both leaflets have the same drawings. The spectrogram's lamp is not named; taken as 2850 K, as Foma uses for other films. " + foma_lamp,
            "charts": {
                "tone_microphen": {"kind": REL, "page": 1, "outline": True, "at": FOMA_AT, "frame": (342.0, 418.0, 511.8, 577.3), "x_ticks": ticks(352.4, 458.7, values=(-3, -1)), "y_ticks": ticks(523.9, 471.8, values=(1, 2)),
                                   "curves": {(78, 79, 82, 83, 85, 86): "7", (119, 118, 117, 116, 115, 114, 113, 112, 111, 108, 107): "9", (123, 126, 127, 128, 129): "11"}},
                "spectrogram": foma_sens | {"frame": (338.6, 289.4, 507.6, 346.8), "x_ticks": ticks(338.6, 464.1, values=(400, 550)), "y": (0, 1), "curves": {(29, 30, 31, 32, 33, 35, 36, 37, 39, 40, 41, 42): "film"}},
            },
        },
        "foma-retropan-320": {
            "film": "Foma Retropan 320 soft", "source": "Foma Bohemia, Retropan 320 soft leaflet, 09/19",
            "developments": [dev(RETRO, "tone_retro", 4.5, "stock, spiral tank, 20 °C"), dev("Microphen", "", 10.5, "stock, spiral tank, 20 °C"), dev("HC-110", "", 7.5, "dilution B (1+31), spiral tank, 20 °C")],
            "notes": "Exposures are relative. The leaflet has no granularity and no MTF chart. " + foma_lamp,
            "charts": {
                "tone_retro": {"kind": REL, "page": 1, "outline": True, "at": FOMA_AT, "frame": (334.3, 346.2, 511.0, 511.7), "x_ticks": ticks(400.5, 455.7, values=(-2, -1)), "y_ticks": ticks(456.3, 402.1, values=(1, 2)),
                               "curves": {(33, 34, 35, 36, 37, 38, 39): "3", (50, 51, 52, 53, 55, 56): "5", (42, 43, 45, 46, 48, 49): "8"}},
                "spectrogram": foma_sens | {"frame": (335.8, 234.8, 533.5, 291.2), "x_ticks": ticks(335.8, 505.3, values=(400, 700)), "y": (0, 1),
                                            "curves": {(0, 1, 2, 3, 6, 8, 9, 11, 12, 15, 16, 20, 21, 22, 23, 24, 25): "film"}},
            },
        },
        "fomapan-r-100": {
            "film": "Fomapan R 100", "source": "Foma Bohemia, Fomapan R leaflet", "process": "R-100", "granularity": {"rms_x1000": 13.0, "developer": "R-100 to gradient 1.1"},
            "notes": "Exposures are relative. " + foma_lamp,
            "charts": {
                "tone": {"kind": REL, "page": 1, "outline": True, "at": np.round(np.arange(-0.15, 2.96, 0.05), 3), "frame": (330.4, 367.7, 504.5, 531.2), "x_ticks": ticks(340.9, 395.5, 450.2, values=(0, 1, 2)), "y_ticks": ticks(476.8, 422.5, values=(1, 2)),
                         "curves": {(70, 71, 72): "print"}},
                "spectrogram": foma_sens | {"frame": (331.0, 258.5, 498.2, 306.1), "x_ticks": ticks(355.0, 474.4, values=(450, 700)), "y": (0, 1), "curves": {tuple(range(10, 19)): "film"}},
                "mtf": {"kind": "cycles/mm → response (%)", "log": True, "page": 1, "outline": True, "at": t.CYCLES, "frame": (336.9, 568.6, 501.3, 668.7), "x_ticks": ticks(360.8, 418.6, 443.5, 501.3, values=(2, 10, 20, 100), log=True),
                        "y_ticks": ticks(644.8, 587.0, values=(20, 100), log=True), "curves": {(4, 5): "all"}},
            },
        },
        "foma-air-200": {
            "film": "Foma Air 200", "source": "Foma Bohemia, Foma Air 200 leaflet, 09/16", "granularity": {"rms_x1000": 24.0, "gross_density": 1.0, "developer": "ISO 7829 to gradient 1.42"},
            "developments": [dev(AERIAL, "tone_iso", 8, "developer according to ISO 7829, developing tank, 20 °C"), dev(DK50, "", 8, "developing tank, 20 °C")],
            "notes": "Exposures are relative. " + foma_lamp,
            "charts": {
                "tone_iso": {"kind": REL, "page": 1, "outline": True, "at": np.round(np.arange(-2.95, 0.31, 0.05), 3), "frame": (55.2, 406, 246.4, 552.6), "x_ticks": ticks(55.2, 150.9, values=(-3, -1)), "y_ticks": ticks(552.6, 406.0, values=(0, 4)), "curves": {(4,): "8"}},
                "spectrogram": foma_sens | {"frame": (53.2, 679.9, 246.6, 735.2), "x_ticks": ticks(80.9, 219.0, values=(450, 700)), "y": (0, 1), "curves": {tuple(range(10, 19)): "film"}},
                "mtf": {"kind": "cycles/mm → response (%)", "log": True, "page": 1, "outline": True, "at": t.CYCLES, "frame": (341.6, 152.8, 525, 264.6), "x_ticks": ticks(368.9, 432.9, 460.6, 524.9, values=(2, 10, 20, 100), log=True),
                        "y_ticks": ticks(264.6, 237.7, 201.0, 173.3, values=(10, 20, 50, 100), log=True), "curves": {(45, 46): "mtf"}},
                **air("iso", 0, ((449, 450), (451, 452), (460, 461, 462)), 114.8, 181.0), **air("dk50", 0, ((687, 688), (689, 690), (696, 697, 698)), 267.2, 346.0),
            },
        },
        "agfaortho-25": {
            "film": "Agfaortho 25 Professional", "source": "Agfa, Technical Data Agfaortho 25, 1st edition, August 1995", "granularity": {"rms_x1000": 6.0} | t.AGFA_RMS,
            "developments": [dev("Refinal", "tone", 10, "20 °C, small tank, continuous agitation")],
            "notes": "One tone curve, whose developer is not named: taken as Refinal at the sheet's time, as in Agfa's other sheets of that year. ",
            "charts": {
                "tone": t.TONE | {"page": 2, "at": np.round(np.arange(-4.0, 0.21, 0.1), 3), "x_ticks": ticks(65.6, 239.6, values=(-4, 1)), "y_ticks": ticks(649.1, 543.9, values=(0, 3)), "curves": {16: "10"}},
                "log_sensitivity": {"kind": "nm → log10 sensitivity to an equal-energy spectrum", "page": 2, "at": np.arange(380, 621, 5), "x_ticks": ticks(85.3, 255.0, values=(400, 700)), "y_ticks": ticks(262.8, 93.3, values=(-2, 1)), "curves": {15: "0.3 above fog"}},
                "mtf": {"kind": "cycles/mm → response (%)", "page": 2, "at": t.CYCLES, "log": True, "x_ticks": ticks(65.5, 274.8, values=(2, 100), log=True), "y_ticks": ticks(462.2, 321.1, values=(10, 150), log=True), "curves": {14: "mtf"}},
            },
        },
        "bergger-pancro-400": {
            "film": "Bergger Pancro 400", "source": "Bergger, Pancro400 datasheet, January 2017",
            "developments": [dev("D-76", "tone_d76", 9, "stock, 20 °C"), dev("HC-110", "", 9, "dilution B, 20 °C"), dev("XTOL", "", 10, "stock, 20 °C"), dev("Rodinal 1+25", "", 8, "20 °C"), dev("Rodinal 1+50", "", 22, "20 °C")],
            "notes": "Exposures are relative. The sheet has no granularity and no MTF chart. The sensitivity chart doesn't name its light; it is read as an equal-energy spectrum. ",
            "charts": {
                "tone_d76": {"kind": REL, "at": np.round(np.arange(0.1, 6.11, 0.1), 3), "page": 2, "grid": 2, "snap": (3, 9), "dark": True, "x_ticks": ticks(56.1, 108.6, 160, 211.7, 264.7, 314.4, 366.7, 417.8, values=range(8)),
                             "y_ticks": ticks(373.6, 311.9, 251.7, 191.7, 131.1, 70.8, 10.8, values=(0, 0.5, 1, 1.5, 2, 2.5, 3)),
                             "images": {"9": (2, tuple((x / 1.8, y / 1.8) for x, y in (
                                 (110, 591), (140, 591), (155, 588.5), (195, 588.5), (225, 584), (252, 569), (265, 555), (280, 534), (295, 506), (325, 455), (347, 419), (380, 370), (405, 337), (433, 301), (475, 257), (500, 227), (517, 206), (540, 177), (560, 151),
                                 (575, 138), (595, 125), (615, 112), (628, 105), (650, 97), (668, 90))))}},
                "log_sensitivity": {"kind": "nm → log10 sensitivity", "at": np.arange(400, 681, 5), "page": 2, "grid": 1, "snap": (3, 8), "dark": True, "x_ticks": ticks(72, 185.6, 323.9, 433.9, values=(400, 500, 600, 680)),
                                    "y_ticks": ticks(279.7, 218.6, 155, 94.7, 30.6, values=(0.7, 1.2, 1.7, 2.2, 2.7)),
                                    "images": {"0.3 above fog": (1, tuple((x / 1.8, y / 1.8) for x, y in (
                                        (130, 249), (145, 241), (160, 237.5), (175, 240), (190, 251), (205, 258.5), (225, 259), (245, 265), (265, 273), (290, 282), (307, 292), (320, 310), (335, 340), (350, 362), (365, 377), (382, 383.5), (395, 379), (415, 366), (440, 356),
                                        (470, 343), (490, 342), (530, 344), (560, 351), (595, 359.5), (620, 354), (660, 335), (690, 329), (712, 324), (728, 331), (740, 350), (752, 395), (762, 450), (769, 520), (777, 600), (784, 660))))}},
            },
        },
        "maco-ir-820c": {
            "film": "Maco IR 820c", "source": "Maco, IR820c / IR820c Aura, January 2004",
            "developments": [dev("D-76", "tone_d76", 7, "stock, 20 °C"), dev("HC-110", "", 5, "dilution B, 20 °C"), dev("T-MAX", "", 6, "1+4, 20 °C")],
            "notes": "Exposures are relative. The tone curve's developer is not named. The sensitivity chart is a drawing without a vertical scale; it has Kodak HIE in it too. The sheet has no granularity and no MTF chart. ",
            "charts": {
                "tone_d76": {"kind": REL, "page": 7, "at": AT, "x_ticks": ticks(60.4, 287.1, values=(0, 4.2)), "y_ticks": ticks(454.0, 272.6, values=(0, 3)), "curves": {2: "7"}},
                "spectrogram": {"kind": "nm → height in the chart (pixels)", "at": np.arange(405, 823, 3), "page": 9, "grid": 1, "snap": (2, 3), "dark": True,
                                "x_ticks": ticks(16.4, 100.4, 184.4, 228.4, 268.4, 307.2, 345.6, 386, 424.4, values=(400, 500, 600, 650, 700, 750, 800, 850, 900)), "y_ticks": ticks(204.5, 4.5, values=(0, 200)),
                                "images": {"film": (1, tuple((x / 2.5, y / 2.5) for x, y in (
                                    (25, 505), (38, 452), (55, 403), (75, 360), (95, 322), (110, 300), (128, 284), (150, 280), (180, 283), (210, 291), (235, 300), (251, 303), (265, 296), (285, 288), (320, 282), (380, 277), (430, 274), (461, 274), (490, 277),
                                    (520, 286), (545, 293), (571, 293), (600, 284), (640, 279), (671, 276), (710, 274), (740, 275), (780, 278), (825, 283), (855, 292), (880, 305), (892, 325), (900, 360), (906, 420), (909, 505))))}},
            },
        },
        "maco-cube-400c": {
            "film": "Maco Cube 400c", "source": "Maco, Cube 400c, January 2004",
            "developments": [dev("D-76", "tone_d76", 10, "stock, 20 °C"), dev("HC-110", "", 10, "dilution B, 20 °C")],
            "notes": "Exposures are relative. The tone curve's developer is not named. The sheet has no granularity and no MTF chart. ",
            "charts": {
                "tone_d76": {"kind": REL, "page": 2, "at": AT, "x_ticks": ticks(312.3, 539.1, values=(0, 4.2)), "y_ticks": ticks(772.9, 591.4, values=(0, 3)), "curves": {0: "10"}},
                "log_sensitivity": {"kind": "nm → relative sensitivity (log10)", "page": 6, "at": np.arange(400, 711, 5), "x_ticks": ticks(312.2, 506.5, values=(400, 700)), "y_ticks": ticks(678.4, 516.8, values=(0.7, 4.0)), "curves": {0: "0.3 above fog"}},
            },
        },
        "maco-po-100c": {
            "film": "Maco PO 100c", "source": "Maco, PO 100c, 2004 (in German)",
            "developments": [dev("D-76", "tone_d76", 7, "stock, 20 °C"), dev("HC-110", "", 5, "dilution B, 20 °C"), dev("T-MAX", "", 6, "1+4, 20 °C")],
            "notes": "Exposures are relative. The tone curve's developer is not named. The sheet has no granularity and no MTF chart. The sensitivity scale is read as log10 units. ",
            "charts": {
                "tone_d76": {"kind": REL, "page": 3, "at": np.round(np.arange(-2.2, 0.71, 0.1), 3), "x_ticks": ticks(57.6, 284.2, values=(-2.5, 1)), "y_ticks": ticks(261.5, 91.8, values=(0, 4.5)), "curves": {1: "7"}},
                "log_sensitivity": {"kind": "nm → relative sensitivity (log10)", "page": 6, "at": np.arange(400, 616, 5), "x_ticks": ticks(57.1, 251.3, values=(400, 700)), "y_ticks": ticks(288.7, 230.3, values=(0.4, 1.6)), "curves": {4: "0.3 above fog"}},
            },
        },
        "adox-hr-50": {
            "film": "ADOX HR-50", "source": "ADOX, HR-50 Hochauflösungsfilm, 20 November 2018",
            "developments": [dev(FX39, "tone_fx39", 7.25, "1+9, 20 °C"), dev("ILFOTEC DD-X", "", 7.5, "1+4, 20 °C")],
            "notes": "The exposure axis has no numbers. The sheet has no granularity and no MTF chart. ",
            "charts": {
                "tone_fx39": {"kind": "gridlines → density", "page": 1, "at": np.round(np.arange(0.0, 7.9, 0.2), 3), "x_ticks": ticks(405.6, 526.3, values=(0, 7)), "y_ticks": ticks(557.2, 551.6, 546.5, 535.1, 523.9, 513.3, 502.5, 491.0, 480.7, 469.9, values=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7)),
                              "curves": {39: "7.25"}},
                "spectrogram": {"kind": "nm → log10 sensitivity", "page": 1, "at": np.arange(340, 776, 5), "x_ticks": ticks(421.4, 522.1, values=(350, 750)), "y_ticks": ticks(398.6, 336.8, values=(0, 2)), "curves": {37: "film"}},
            },
        },
        "adox-silvermax": {
            "film": "ADOX Silvermax", "source": "ADOX, Silvermax S/W Film, 22 February 2019",
            "developments": [dev(SILVERMAX, "tone_silvermax", 11, "1+29, 20 °C")],
            "notes": "The exposure axis is in zones, one stop each. The sheet has no granularity and no MTF chart. The sensitivity chart has no vertical scale. ",
            "charts": {
                "tone_silvermax": {"kind": "relative log H (zone 1 = 0) → density above base and fog", "page": 1, "image": 0, "at": np.round(np.arange(0, 15.1, 0.5) * math.log10(2), 3), "x_ticks": ticks(95.8, 736.7, values=(0, 15 * math.log10(2))),
                                   "y_ticks": ticks(634.6, 56.7, values=(0, 2)), "margin": 0.02, "near": 50, "vivid": 40, "colours": {"11": (121, 41, 30)}},
                "spectrogram": {"kind": "nm → height in the chart (0 to 1)", "page": 1, "at": np.arange(405, 656, 5), "x_ticks": ticks(414.7, 455.6, 499.0, values=(400, 500, 600)), "y_ticks": ticks(394.6, 350.4, values=(0, 1)), "curves": {160: "film"}},
            },
        },
    }


# (ISO speed at the first developer's normal time, RMS granularity × 1000).  None of these sheets gives a granularity but those of Foma Ortho, Air 200 and Agfaortho
PLACED = {
    "delta-100": (100, 8.0), "delta-400": (400, 10.0),  # tabular grains: as Kodak gives for T-Max 100 and T-Max 400
    "ortho-plus": (80, 8.0),  # as Pan F Plus here
    "fp4-original": (125, 10.0),  # as Plus-X, a cubic film of the same speed
    "foma-ortho-400": (400, None), "foma-retropan-320": (320, 17.5),  # as Fomapan 400
    "foma-air-200": (200, None), "agfaortho-25": (25, None),
    "bergger-pancro-400": (400, 17.0), "maco-cube-400c": (400, 17.0),  # as Tri-X 400
    "maco-ir-820c": (100, 11.0),  # as Rollei Infrared
    "maco-po-100c": (100, 9.0), "adox-silvermax": (100, 9.0),  # as APX 100
    "adox-hr-50": (50, 9.0),  # as Aviphot Pan 80, which Rollei Retro 80S is
}
GAMMA = 0.65  # the contrast that Maco's developing times are for


def rising(points, decades: float = 1.5, floor: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """A curve that starts where the density is rising already, with a toe below it: density above fog ∝ exposure², meeting the curve at its own slope.

    Where that would end below ``floor``, the toe is steeper and ends there.
    """
    a = np.array(points, float)
    x, d = a[:, 0], np.maximum.accumulate(a[:, 1])
    slope = float(np.polyfit(x[:4], d[:4], 1)[0])
    above = min(slope / (2 * math.log(10)), d[0] - floor)
    power, down = slope / (above * math.log(10)), x[0] - np.arange(decades, 0.0, -0.1)
    return np.r_[down, x], np.r_[d[0] - above + above * 10.0 ** (power * (down - x[0])), d]


def steepest(x, d, span: float = 0.9) -> float:
    return max(float(np.polyfit(x[(x >= a) & (x <= a + span)], d[(x >= a) & (x <= a + span)], 1)[0]) for a in np.arange(x[0], x[-1] - span + 1e-6, 0.1))


def placed(data: dict, tool, name: str, families: dict, seen: dict, speed: dict | None = None, base: float | None = None) -> dict:
    """The sheet's relative curves → absolute ones, for every developer.

    ``families``: {developer: {minutes: (x, d)}}.  One shift puts the first developer at the film's ISO speed; with ``speed``
    ({developer: exposure index}) every developer has its own.
    """
    (iso, rms), first = PLACED[name], data["developments"][0]

    def shift(developer: str, minutes: float, index: float) -> float:
        fam = {t: list(zip(x.tolist(), d.tolist(), strict=True)) for t, (x, d) in families[developer].items()}
        return math.log10(0.8 / index) - tool.speed_point(*tool.at_time(fam, minutes))[0]

    one, charts, devs = shift(first["developer"], first["minutes"], iso), {"log_sensitivity": seen}, []
    for v in data["developments"]:
        s = one if speed is None else shift(v["developer"], v["minutes"], speed[v["developer"]])
        key = "tone_" + "".join(c for c in v["developer"].lower() if c.isalnum())
        charts[key] = {"curves": {t: [[round(float(a) + s, 4), round(float(b), 4)] for a, b in zip(x, np.maximum.accumulate(d), strict=True)] for t, (x, d) in families[v["developer"]].items()}}
        devs.append(v | {"chart": key})
    if "mtf" in data["charts"]:
        charts["mtf"] = data["charts"]["mtf"]
    least = min(float(d[0]) for _, d in families[first["developer"]].values())
    return data | {"charts": charts, "developments": devs, "base": base if base is not None else round(max(least - 0.06, 0.8 * least), 3)} | ({"granularity": {"rms_x1000": rms}} if rms else {})


def drawn(data: dict, chart: str) -> dict:
    return {t: (np.array(p, float)[:, 0], np.maximum.accumulate(np.array(p, float)[:, 1])) for t, p in data["charts"][chart]["curves"].items()}


def same(data: dict, family: dict) -> dict:
    """The first developer's curve at its normal time, for every other developer at its own."""
    def at(t):
        keys = sorted(family, key=float)
        lt = np.log([float(k) for k in keys])
        x = family[keys[0]][0]
        y = np.stack([np.interp(x, *family[k]) for k in keys])
        return x, np.array([np.interp(math.log(t), lt, y[:, i]) for i in range(len(x))])
    first = data["developments"][0]
    return {first["developer"]: family} | {v["developer"]: {f"{v['minutes']:g}": at(first["minutes"])} for v in data["developments"][1:]}


def sensitivity(nm, log_s) -> dict:
    return {"curves": {"0.3 above fog": [[float(a), round(float(b), 4)] for a, b in zip(nm, log_s, strict=True)]}}


def spectrogram(data: dict, lamp=None, decades: float = 1.0, kelvin: float = 2850.0) -> dict:
    """The chart's height × ``decades``, with the lamp divided out if ``lamp`` is the tool's function for it."""
    nm, h = np.array(next(iter(data["charts"]["spectrogram"]["curves"].values())), float).T
    return sensitivity(nm, h * decades - (lamp(nm, kelvin) if lamp else 0.0))


def delta_100(data, tool):
    return placed(data, tool, "delta-100", same(data, drawn(data, "tone_d76")), spectrogram(data, tool.lamp))


def delta_400(data, tool):
    """One curve, ID-11 for 8 minutes at 24 °C.  Its density above fog is scaled to the average gradient that each developer reaches at 20 °C."""
    ((x, d),) = drawn(data, "tone_d76").values()

    def gradient(chart, t):
        return float(np.interp(t, *np.array(data["charts"][f"gradient_{chart}"]["curves"]["gradient"]).T))
    families = {}
    for v, chart in zip(data["developments"], ("d76", "ddx", "microphen", "perceptol"), strict=True):
        families[v["developer"]] = {f"{t:g}": (x, d[0] + (d - d[0]) * gradient(chart, t) / gradient("warm", 8)) for t in sorted({5.0, float(v["minutes"]), 14.0, 19.0})}
    return placed(data, tool, "delta-400", families, spectrogram(data, tool.lamp), data["exposure_index"])


def ortho_plus(data, tool):
    d76 = drawn(data, "tone_d76")
    families = {"D-76": d76, PQ: drawn(data, "tone_pq"), PHENISOL: drawn(data, "tone_phenisol")}
    for v in data["developments"]:
        if v["developer"] not in families:
            families[v["developer"]] = {f"{v['minutes']:g}": d76["8"], f"{data['strong'][v['developer']]:g}": d76["10"]}
    return placed(data, tool, "ortho-plus", families, spectrogram(data, tool.lamp))


def fp4_original(data, tool):
    d76 = drawn(data, "tone_d76")
    families = {"D-76": d76} | {v["developer"]: {f"{v['minutes']:g}": d76["6.5"], f"{data['strong'][v['developer']]:g}": d76["10"]} for v in data["developments"][1:]}
    return placed(data, tool, "fp4-original", families, data["charts"]["log_sensitivity"], data["exposure_index"])


def toed(name: str, chart: str, seen, base: float | None = None, extra: float = 0.0, scale: float = 1.0):
    """A film whose drawn curves start on the rise."""
    def load(data, tool):
        curves = {t: rising([[a * scale, b + extra] for a, b in p]) for t, p in data["charts"][chart]["curves"].items()}
        family = {t: (np.round(x, 4), d) for t, (x, d) in curves.items()}
        return placed(data, tool, name, same(data, family), seen(data, tool), base=base)
    return load


def air_200(data, tool):
    """Foma Air 200 has one curve, ISO 7829 for 8 minutes, and charts of speed, gamma and fog against time."""
    ch = data["charts"]

    def at(chart, t):
        return float(np.interp(t, *np.array(next(iter(ch[chart]["curves"].values()))).T))
    ((_, points),) = ch["tone_iso"]["curves"].items()
    x, d = rising(points, floor=0.0)  # above base and fog: it starts below the base density, and on the rise
    d = d - d[0]
    charts, devs = {"log_sensitivity": spectrogram(data, tool.lamp, tool.SPECTROGRAM_DECADES), "mtf": ch["mtf"]}, []
    for v, key in zip(data["developments"], ("iso", "dk50"), strict=True):
        family = {}
        for t in (5, 8, 11, 14) if key == "dk50" else (5, 8, 11):
            y = at(f"fog_{key}", t) + (d - d[0]) * at(f"gamma_{key}", t) / at("gamma_iso", 8)
            # the speed of aerial film: 1.5 ÷ the exposure in lux·s that gives 0.3 above fog
            s = math.log10(1.5 / at(f"speed_{key}", t)) - float(np.interp(y[0] + 0.3, y, x))
            family[str(t)] = [[round(float(a) + s, 4), round(float(b), 4)] for a, b in zip(x, y, strict=True)]
        charts[f"tone_{key}"] = {"curves": family}
        devs.append(v | {"chart": f"tone_{key}"})
    return data | {"charts": charts, "developments": devs, "base": 0.09}


def maco(name: str, seen):
    """Maco's curves are steeper than the contrast of 0.65 that its developing times are for, and name no developer: their density above fog is scaled to 0.65."""
    def load(data, tool):
        ((t, (x, d)),) = drawn(data, "tone_d76").items()
        family = {t: (x, d[0] + (d - d[0]) * GAMMA / steepest(x, d))}
        return placed(data, tool, name, same(data, family), seen(data, tool))
    return load


def ir_820c(data, tool):
    """The chart's height is in points, 0.0078 log10 each: with the lamp divided out a No. 89B filter then costs the sheet's 4 stops."""
    out = spectrogram(data, tool.lamp, 0.0078)
    pts = out["curves"]["0.3 above fog"]
    return {"curves": {"0.3 above fog": pts + [[pts[-1][0] + 20, pts[-1][1] - 1.0], [pts[-1][0] + 40, pts[-1][1] - 2.5]]}}


def po_100c(data, tool):
    pts = data["charts"]["log_sensitivity"]["curves"]["0.3 above fog"]
    return {"curves": {"0.3 above fog": pts + [[640.0, pts[-1][1] - 2.0]]}}  # the chart ends before the film does


def reversal(data, tool):
    import make_film_stocks as fs
    return data | {"charts": data["charts"] | {"log_sensitivity": spectrogram(data, fs.lamp, fs.SPECTROGRAM_DECADES)}}


def as_printed(data, tool):
    return data["charts"]["log_sensitivity"]


LOAD = {
    "delta-100": delta_100, "delta-400": delta_400, "ortho-plus": ortho_plus, "fp4-original": fp4_original,
    "foma-ortho-400": toed("foma-ortho-400", "tone_microphen", lambda d, t: spectrogram(d, t.lamp, t.SPECTROGRAM_DECADES), base=0.05),
    "foma-retropan-320": toed("foma-retropan-320", "tone_retro", lambda d, t: spectrogram(d, t.lamp, t.SPECTROGRAM_DECADES)),
    "fomapan-r-100": reversal, "foma-air-200": air_200,
    "agfaortho-25": lambda d, t: placed(d, t, "agfaortho-25", {"Refinal": drawn(d, "tone")}, as_printed(d, t)),
    "bergger-pancro-400": lambda d, t: placed(d, t, "bergger-pancro-400", same(d, drawn(d, "tone_d76")), as_printed(d, t)),
    "maco-ir-820c": maco("maco-ir-820c", ir_820c), "maco-cube-400c": maco("maco-cube-400c", as_printed), "maco-po-100c": maco("maco-po-100c", po_100c),
    # a gridline is 0.5 log10: the sheet's contrast of 0.65 then comes out as 0.68
    "adox-hr-50": toed("adox-hr-50", "tone_fx39", lambda d, t: spectrogram(d), base=0.1, scale=0.5),
    # densities are above base and fog, taken as 0.2.  The spectrum's scale has no numbers: 1.7 decades make it fit that of APX 100
    "adox-silvermax": toed("adox-silvermax", "tone_silvermax", lambda d, t: spectrogram(d, None, 1.7), base=0.14, extra=0.2),
}

PET = {"material": "polyester (PET)"}
SLOW = {"geometry": ((0.55, 4.0), (0.32, 2.0), (0.25, 1.0)),
        "start": {"log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.02, 0.006, 0.0008], "max_density": 3.0}}
MEDIUM = {"geometry": ((0.75, 5.0), (0.38, 2.0), (0.3, 1.0)),
          "start": {"log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 120.0, 120.0], "quantum_efficiency": [0.02, 0.006, 0.0006], "max_density": 2.8}}
FAST = {"geometry": ((0.95, 5.0), (0.45, 2.0), (0.37, 1.0))}
INFRARED = {"geometry": ((1.45, 20.0), (0.5, 6.0), (0.3, 1.5)), "toe_weight": 10.0,
            "start": {"log_sigma": [0.7, 0.8, 0.6], "per_um2": [50.0, 300.0, 200.0], "quantum_efficiency": [0.6, 0.02, 0.0004], "max_density": 2.6}}
ORTHO, RED = {"label": "Orthochromatic emulsion"}, {"label": "Extended red emulsion"}


def film(name: str, title: str, iso: float, kind: dict, *more: dict, most: float | None = None) -> dict:
    out = {"id": f"{name}-style", "name": f"{title} style", "box_iso": iso} | kind
    for m in more:
        out |= m
    if most:
        out["start"] = (out.get("start") or {"log_sigma": [0.6, 0.6, 0.6], "per_um2": [21.6, 65.5, 59.6], "quantum_efficiency": [0.0178, 0.00752, 0.000423]}) | {"max_density": most}
    return out


BW = {
    "delta-100": film("delta-100", "Delta 100", 100, {"geometry": ((0.7, 14.0), (0.32, 3.0), (0.25, 1.0)), "start": {
        "log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.012, 0.004, 0.0005], "max_density": 3.0}}),
    "delta-400": film("delta-400", "Delta 400", 400, {"start": {
        "log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 150.0, 150.0], "quantum_efficiency": [0.06, 0.015, 0.001], "max_density": 3.0}}),
    "ortho-plus": film("ortho-plus", "Ortho Plus", 80, SLOW, ORTHO, {"toe_weight": 3.0}, most=2.6),
    "fp4-original": film("fp4-original", "FP4 (original)", 125, MEDIUM),
    "foma-ortho-400": film("foma-ortho-400", "Foma Ortho 400", 400, FAST, ORTHO, {"toe_weight": 4.0}, most=3.2),
    "foma-retropan-320": film("foma-retropan-320", "Foma Retropan 320 Soft", 320, FAST),
    "foma-air-200": film("foma-air-200", "Foma Air 200", 200, FAST, {"base_um": 100, "base": PET}, most=4.0),
    "agfaortho-25": film("agfaortho-25", "Agfaortho 25", 25, SLOW, ORTHO, most=3.6),
    "bergger-pancro-400": film("bergger-pancro-400", "Bergger Pancro 400", 400, FAST, most=2.6),
    "maco-ir-820c": film("maco-ir-820c", "Maco IR 820c", 100, INFRARED, {"lens_filter": "89B", "label": "Infrared-sensitive emulsion", "toe_weight": 3.0}, most=1.5),
    "maco-cube-400c": film("maco-cube-400c", "Maco Cube 400c", 400, FAST, RED),
    "maco-po-100c": film("maco-po-100c", "Maco PO 100c", 100, MEDIUM, ORTHO),
    "adox-hr-50": film("adox-hr-50", "ADOX HR-50", 50, MEDIUM, RED, {"base_um": 100, "base": PET}),
    "adox-silvermax": film("adox-silvermax", "ADOX Silvermax", 100, MEDIUM, most=2.0),
}
INSTANT = {"fomapan-r-100": {"id": "fomapan-r-100-style", "name": "Fomapan R 100 style", "box_iso": 100, "rms": 13.0, "colour": False, "mtf_from": "fomapan-r-100", "process": "bw-reversal"}}

# Frieser's K (µm) for the sheets without an MTF chart, from the nearest film that has one
SCATTER = {"delta-100": 6, "delta-400": 14, "ortho-plus": 8.5, "fp4-original": 11, "foma-ortho-400": 14, "foma-retropan-320": 14, "bergger-pancro-400": 14,
           "maco-ir-820c": 14, "maco-cube-400c": 14, "maco-po-100c": 11, "adox-hr-50": 8.5, "adox-silvermax": 11}

# The model has three kinds of grain, and can't follow every bend of these curves
OFF = {
    "delta-100": {"tone": 0.017}, "delta-400": {"tone": 0.017}, "agfaortho-25": {"tone": 0.016}, "maco-po-100c": {"tone": 0.014},
    "foma-retropan-320": {"tone": 0.017},  # in the toe, which is assumed
    "adox-hr-50": {"tone": 0.017, "iso": 0.09},
    "ortho-plus": {"tone": 0.02, "iso": 0.1},  # a toe sharper than the model's
    "bergger-pancro-400": {"tone": 0.019},  # a wave in the sheet's curve, and a shoulder
    "foma-ortho-400": {"tone": 0.025},  # where the assumed toe meets the curve
    "adox-silvermax": {"tone": 0.03, "iso": 0.09},  # a kink in the sheet's curve between D 1.8 and 2.0
    "foma-air-200": {"tone": 0.043, "iso": 0.11},  # at the last point, D 4.2; 0.02 below that
    "maco-ir-820c": {"tone": 0.052, "iso": 0.14},  # a long toe and an early shoulder, as with Rollei Infrared
}
