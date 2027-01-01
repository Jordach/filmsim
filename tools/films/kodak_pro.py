"""Kodak's professional colour negative films, before the Portras and Ektar that are still made."""

from __future__ import annotations

import json

import numpy as np


def sheets(t) -> dict:
    def sheet(film: str, source: str, page, tone, sens, dyes, mtf=None, *, log_h=(-4, 1), nm=(250, 750), sens_y=(0, 4), dye_x=(400, 700), dye_y=(0, 2.5), notes=""):
        """Each chart is (frame, curves), or (page, frame, curves) if it isn't on the page of the others."""

        def place(c):
            return dict(zip(("page", "frame", "curves"), c if len(c) == 3 else (page, *c), strict=True))

        at = np.round(np.arange(-4.9, 1.31, 0.1), 3)
        charts = {
            "tone": t.STATUS_M | ({"x": log_h, "at": at} | place(tone) if isinstance(tone, tuple) else tone | {"at": at}),
            "log_sensitivity": t.LAYERS | {"x": nm, "y": sens_y} | place(sens),
            "dyes": t.DYES | {"x": dye_x, "y": dye_y, "at": np.arange(400, min(dye_x[1], 720) + 1, 5)} | place(dyes),
        }
        if mtf:
            charts["mtf"] = t.COLOUR_MTF | place(mtf)
        return {"film": f"Kodak {film}", "source": f"Kodak publication {source}", "process": "C-41"} | ({"notes": notes} if notes else {}) | {"charts": charts}

    def pieces(page, frame, x, y, curves):
        """A chart that is cut into short pieces: their ends, moved onto the line (in points on the page)."""
        x0, top, x1, bottom = frame
        z = 400 / 72
        clip = (x0 - 5, top - 5, x1 + 5, bottom + 5, 400)
        px = {c: (0, [(round((a - clip[0]) * z, 1), round((b - clip[1]) * z, 1)) for a, b in pts]) for c, pts in curves.items()}
        return {"page": page, "clip": clip, "dark": True, "grid": 0, "snap": (4, 9), "images": px,
                "x_ticks": tuple(((a - clip[0]) * z, v) for a, v in zip((x0, x1), x, strict=True)), "y_ticks": tuple(((b - clip[1]) * z, v) for b, v in zip((bottom, top), y, strict=True))}

    first, second = "E-190, October 2006", "E-4040, September 2006"
    out = {
        # The first Portras (1998 to 2006)
        "portra-160nc": sheet("Professional Portra 160NC", first, 8, ((74.6, 92.4, 259.1, 276.9), {1: "B", 0: "G", 2: "R"}), ((74.7, 335.3, 275.2, 486.8), {4: "B", 3: "G", 5: "R"}),
                              ((350.8, 91.9, 535.1, 276.2), {7: "midscale", 6: "d_min"}), ((348.5, 351.3, 551.0, 504.1), {8: "B", 9: "G", 10: "R"})),
        "portra-160vc": sheet("Professional Portra 160VC", first, 9, ((86.6, 76.4, 271.1, 260.9), {1: "B", 0: "G", 2: "R"}), ((86.7, 319.3, 287.2, 470.8), {4: "B", 3: "G", 5: "R"}),
                              ((362.8, 76.1, 547.1, 260.5), {7: "midscale", 6: "d_min"}), ((360.9, 318.3, 563.3, 471.1), {10: "B", 9: "G", 8: "R"})),
        "portra-400nc": sheet("Professional Portra 400NC", first, 10, ((74.6, 76.4, 259.1, 260.9), {1: "B", 0: "G", 2: "R"}), ((74.7, 319.3, 275.2, 470.8), {4: "B", 3: "G", 5: "R"}),
                              ((350.8, 76.2, 535.1, 260.5), {7: "midscale", 6: "d_min"}), ((348.5, 335.6, 551.0, 488.4), {8: "B", 9: "G", 10: "R"})),
        "portra-400vc": sheet("Professional Portra 400VC", first, 11, ((86.6, 76.4, 271.1, 260.9), {1: "B", 0: "G", 2: "R"}), ((86.7, 319.3, 287.2, 470.8), {4: "B", 3: "G", 5: "R"}),
                              ((362.8, 76.8, 547.1, 261.1), {6: "midscale", 7: "d_min"}), ((360.9, 336.2, 563.4, 489.0), {10: "B", 8: "G", 9: "R"})),
        # Their second generation
        "portra-160nc-2006": sheet("Professional Portra 160NC, 2006", second, 8, pieces(8, (81.6, 91.5, 266.5, 275.9), (-4, 1), (0, 4), {
            "B": [(113.4, 236.3), (120.8, 235.7), (128.2, 235.4), (135.6, 233.9), (143.0, 230.3), (157.8, 219.2), (165.2, 213.4), (172.6, 207.7), (180.0, 201.8), (194.8, 190.2), (202.2, 184.3), (209.6, 178.4),
                  (217.0, 172.5), (224.4, 166.6), (231.8, 160.7), (239.1, 154.8), (246.6, 148.8), (254.0, 142.8), (261.3, 136.8)],
            "G": [(113.4, 246.2), (120.8, 246.0), (128.2, 245.7), (135.6, 245.2), (143.0, 243.4), (150.4, 239.8), (157.8, 234.8), (165.2, 229.6), (172.6, 224.5), (180.0, 219.4), (187.4, 214.2), (194.8, 209.1),
                  (202.2, 204.1), (209.6, 199.0), (217.0, 193.9), (224.4, 188.9), (231.8, 183.8), (239.1, 178.8), (246.6, 173.7), (254.0, 168.7), (261.3, 163.8)],
            "R": [(113.4, 265.8), (120.8, 265.6), (128.2, 265.3), (135.6, 264.9), (143.0, 263.4), (150.4, 260.0), (157.8, 255.2), (165.2, 250.6), (172.6, 245.8), (180.0, 241.0), (187.4, 236.2), (194.8, 231.2),
                  (202.2, 226.2), (209.6, 221.1), (217.0, 216.0), (224.4, 210.8), (231.8, 205.6), (239.1, 200.3), (246.6, 195.0), (254.0, 189.8), (261.3, 184.4)]}),
            ((74.2, 341.0, 274.8, 492.3), {(24, 25): "B", (26, 27): "G", (28, 29, 30): "R"}), ((357.7, 91.0, 541.9, 275.1), {34: "midscale", 35: "d_min"}),
            ((348.8, 337.9, 551.4, 502.2), {42: "B", 36: "G", (37, 38): "R"})),
        "portra-160vc-2006": sheet("Professional Portra 160VC, 2006", second, 9, ((95.2, 75.3, 279.6, 259.9), {0: "B", 1: "G", 2: "R"}), ((86.2, 325.0, 286.8, 476.3), {(4, 5): "B", (6, 7): "G", (8, 9, 10): "R"}),
                                   ((369.5, 75.0, 553.9, 259.3), {14: "midscale", 15: "d_min"}), ((360.8, 320.6, 563.3, 487.5), {20: "B", 16: "G", (17, 18): "R"})),
        "portra-400nc-2006": sheet("Professional Portra 400NC, 2006", second, 10, ((81.7, 74.1, 266.1, 258.6), {0: "B", 1: "G", 2: "R"}), ((74.2, 324.8, 274.6, 476.2), {(3, 4): "B", (5, 6): "G", (7, 8, 9): "R"}),
                                   ((357.6, 73.4, 541.9, 258.4), {12: "midscale", 13: "d_min"}), ((348.8, 322.9, 551.3, 487.9), {14: "B", (15, 16): "G", 17: "R"})),
        "portra-400vc-2006": sheet("Professional Portra 400VC, 2006", second, 11, ((94.7, 75.3, 279.2, 259.9), {0: "B", 1: "G", 2: "R"}), ((86.2, 324.8, 286.6, 476.2), {(3, 4): "B", (5, 6): "G", (7, 8, 9): "R"}),
                                   ((369.6, 75.4, 553.9, 259.7), {12: "midscale", 13: "d_min"}), ((360.8, 321.9, 563.3, 485.5), {14: "B", (15, 16): "G", 17: "R"})),
        "portra-800-2006": sheet("Professional Portra 800, 2006", first, 13, pieces(12, (82.4, 70.5, 266.6, 255.0), (-4, 1), (0, 4), {
            "B": [(91.9, 209.4), (99.3, 209.0), (106.7, 208.5), (114.0, 207.2), (121.4, 204.6), (128.8, 200.5), (136.1, 195.5), (143.5, 189.6), (150.9, 183.7), (158.3, 178.2), (165.6, 172.8), (173.0, 166.8), (180.4, 161.2), (187.7, 154.7), (195.1, 148.7), (202.5, 142.3), (209.8, 136.4), (217.2, 130.7), (224.6, 125.6), (232.0, 120.3), (239.3, 114.6)],
            "G": [(91.9, 225.5), (99.3, 225.3), (106.7, 224.9), (114.0, 223.9), (121.4, 221.3), (128.8, 217.1), (136.1, 211.5), (143.5, 206.1), (150.9, 201.1), (158.3, 196.0), (165.6, 190.6), (173.0, 185.5), (180.4, 180.9), (187.7, 176.3), (195.1, 171.5), (202.5, 167.1), (209.8, 162.3), (217.2, 157.3), (224.6, 152.8), (232.0, 148.4), (239.3, 144.1)],
            "R": [(91.9, 245.6), (99.3, 245.3), (106.7, 244.7), (114.0, 243.5), (121.4, 240.9), (128.8, 237.1), (136.1, 232.6), (143.5, 227.4), (150.9, 222.3), (158.3, 217.1), (165.6, 211.8), (173.0, 206.5), (180.4, 202.0), (187.7, 197.4), (195.1, 192.3), (202.5, 187.3), (209.8, 182.3), (217.2, 177.0), (224.6, 171.9), (232.0, 167.2), (239.3, 162.2)]}),
            ((88.3, 84.8, 288.7, 235.9), {0: "B", 1: "G", 2: "R"}), ((375.1, 83.9, 559.5, 268.3), {8: "midscale", 7: "d_min"}), ((226.0, 399.9, 428.5, 552.9), {9: "B", (10, 11): "G", 12: "R"}),
            notes="E-4040 of September 2006 has the same charts."),
        "vericolor-iii": sheet("Vericolor III Professional", "E-26, April 1997", 4, ((75.3, 72.0, 259.8, 257.3), {2: "B", 0: "G", 1: "R"}), ((356.6, 75.0, 549.9, 211.7), {4: "B", 5: "G", 6: "R"}),
                               ((358.0, 374.6, 542.3, 558.9), {7: "midscale", (8, 9): "d_min"}), ((71.5, 373.2, 276.5, 543.9), {3: "all"}), log_h=(-3, 1), sens_y=(-2, 2),
                               notes="The sensitivities are for 1.0 above D-min, where the other sheets have 0.2, and for exposures of 1.4 seconds. One MTF curve, measured through a visual filter, stands for the whole film."),
        "ultra-color-100uc": sheet("Professional Ultra Color 100UC", "E-4035, May 2007", 6, pieces(6, (83.0, 104.0, 267.5, 288.5), (-4, 1), (0, 4), {
            "B": [(114.8, 242.1), (129.6, 242.1), (136.9, 241.3), (144.3, 239.0), (151.7, 235.1), (159.1, 230.0), (166.5, 224.2), (173.8, 218.2), (181.2, 212.2), (188.6, 206.2), (195.9, 200.3), (210.8, 188.4), (218.1, 182.3),
                  (225.5, 176.2), (232.9, 170.4), (240.2, 164.8), (247.6, 160.0), (255.0, 155.4), (262.4, 151.1)],
            "G": [(114.8, 255.5), (129.6, 255.5), (136.9, 254.8), (144.3, 252.7), (151.7, 249.3), (159.1, 244.8), (166.5, 239.7), (173.8, 234.4), (181.2, 229.2), (188.6, 223.8), (195.9, 218.6), (203.4, 213.4), (210.8, 208.0),
                  (218.1, 202.7), (232.9, 192.1), (240.2, 187.3), (247.6, 183.0), (255.0, 179.2), (262.4, 175.4)],
            "R": [(114.8, 274.3), (129.6, 274.2), (136.9, 273.6), (144.3, 271.6), (151.7, 268.3), (159.1, 264.0), (166.5, 259.1), (173.8, 253.9), (188.6, 243.7), (195.9, 238.6), (203.4, 233.6), (210.8, 228.7), (218.1, 223.7),
                  (225.5, 218.7), (232.9, 213.7), (240.2, 209.1), (247.6, 205.0), (255.0, 201.2), (262.4, 197.7)]}),
            ((74.4, 351.2, 275.0, 502.6), {(29, 30): "B", (31, 32): "G", (33, 34): "R"}), ((359.6, 102.7, 543.9, 287.1), {38: "midscale", 37: "d_min"}), ((347.9, 356.7, 550.3, 509.7), {40: "B", 41: "G", (42, 43): "R"}),
            nm=(350, 750), sens_y=(-1, 3), dye_y=(0, 3)),
        "ultra-color-400uc": sheet("Professional Ultra Color 400UC", "E-4035, May 2007", 7, ((94.4, 82.6, 278.9, 267.2), {0: "B", 1: "G", 2: "R"}), ((84.5, 326.3, 285.0, 477.7), {(3, 4): "B", (5, 6): "G", (7, 8): "R"}),
                                   ((371.2, 315.9, 555.3, 500.4), {16: "midscale", 15: "d_min"}), (8, (73.1, 99.3, 275.7, 252.3), {9: "B", 10: "G", (11, 12): "R"}), nm=(350, 750), dye_y=(0, 3)),
        "pro-image-100": sheet("Pro Image 100 / Profoto 100", "E-2E and E-4L, July 1997", 3, ((102.9, 76.7, 287.2, 261.1), {2: "B", 0: "G", 1: "R"}), ((362.7, 76.3, 563.1, 227.8), {4: "B", 5: "G", 3: "R"}),
                               ((225.1, 331.0, 409.3, 515.3), {7: "midscale", 6: "d_min"}), log_h=(-3, 1), notes="The sheet has no MTF chart."),
        "pro-100t": sheet("Pro 100T (PRT)", "E-29, April 1999", 4, ((74.6, 127.4, 259.1, 311.9), {92: "B", 93: "G", 94: "R"}), ((74.1, 372.9, 274.7, 524.4), {(95, 97, 101): "B", (98, 99): "G", 100: "R"}),
                          ((354.9, 105.4, 539.2, 289.7), {(107, 109, 106, 105): "midscale", (103, 104, 102): "d_min"}), log_h=(-3, 1), notes="The sheet has no MTF chart. "),
        "supra-100": sheet("Professional Supra 100", "E-2519, May 2003", 7, ((93.3, 80.6, 277.7, 265.1), {2: "B", 1: "G", 0: "R"}), ((367.3, 79.8, 567.7, 231.1), {3: "B", 4: "G", 5: "R"}),
                           ((233.9, 357.1, 418.2, 541.4), {7: "midscale", 6: "d_min"}), log_h=(-4, 2), notes="The sheet has no MTF chart."),
        "supra-400": sheet("Professional Supra 400", "E-2519, May 2003", 8, ((78.0, 77.6, 266.2, 264.7), {2: "B", 1: "G", 0: "R"}), ((349.7, 79.2, 550.1, 230.5), {6: "B", 7: "G", 8: "R"}),
                           ((356.7, 329.6, 541.0, 513.7), {10: "midscale", 9: "d_min"}), log_h=(-5, 1), dye_y=(0, 3), notes="The sheet has no MTF chart."),
        "supra-800": sheet("Professional Supra 800", "E-2519, May 2003", 9, ((91.2, 78.4, 278.2, 264.8), {2: "B", 1: "G", 0: "R"}), (10, (73.7, 115.2, 274.1, 266.5), {94: "B", 93: "G", 92: "R"}),
                           (10, (79.4, 365.7, 264.9, 554.5), {96: "midscale", 95: "d_min"}), log_h=(-5, 1), dye_y=(0, 3.5), notes="The sheet has no MTF chart."),
        "supra-200": sheet("Professional Supra 200 / Royal Supra 200", "E-4029, May 2003", 7, ((95.2, 76.8, 279.5, 261.3), {1: "B", 2: "G", 0: "R"}), ((366.6, 87.6, 567.1, 238.9), {4: "B", 5: "G", 3: "R"}),
                               ((234.0, 354.7, 418.2, 538.9), {7: "midscale", 6: "d_min"}), nm=(350, 750), dye_x=(350, 750), dye_y=(0, 3), notes="The sheet has no MTF chart."),
        "ektapress-pj100": sheet("Professional Ektapress PJ100", "E-116, April 2003", 5, ((85.8, 146.6, 270.3, 331.1), {1: "B", 2: "G", 0: "R"}), ((360.2, 147.8, 560.7, 299.3), {(3, 4): "B", 6: "G", 5: "R"}),
                                 ((227.9, 410.6, 412.2, 594.9), {(11, 9, 10): "midscale", (8, 7): "d_min"}), log_h=(-3, 2), notes="The sheet has no MTF chart."),
        "ektapress-pj400": sheet("Professional Ektapress PJ400", "E-116, April 2003", 6, ((73.2, 147.0, 257.7, 331.5), {1: "B", 0: "G", 2: "R"}), (7, (86.7, 66.8, 287.2, 218.3), {1: "B", 2: "G", 0: "R"}),
                                 (7, (362.8, 57.4, 547.1, 241.7), {4: "midscale", 3: "d_min"}), notes="The sheet has no MTF chart."),
        "ektapress-pj800": sheet("Professional Ektapress PJ800", "E-116, April 2003", 7, ((87.4, 453.6, 271.9, 638.1), {6: "B", 5: "G", 7: "R"}), (8, (362.7, 56.3, 563.2, 207.8), {4: "B", 3: "G", 5: "R"}),
                                 (8, (224.8, 336.8, 409.1, 521.1), {6: "midscale", 7: "d_min"}), notes="The sheet has no MTF chart."),
    }
    return out


def borrowed_dyes(data: dict, tool) -> dict:
    """E-4040 draws the dyes of its NC and VC films on a wavelength scale that can't be right: the masks end at 640 nm and the magenta dye peaks at 590, where every other Kodak sheet has
    590 and 550, and its D-min doesn't give the tone chart's.  Portra 400's (E-4050, 2016) stand in: its tone chart is 400NC's."""
    other = json.loads((tool.DATA / "portra-400.json").read_text(encoding="utf-8"))["charts"]["dyes"]
    return data | {"charts": data["charts"] | {"dyes": other | {"curves": tool.with_d_min(other["curves"], tool.tone(data)[1][0])}}}


def lower_density(data: dict, tool) -> dict:
    """Vericolor III's sensitivities, from 1.0 above D-min to the 0.2 of the other sheets: each layer's as much higher as its tone curve says."""
    x, d = tool.tone(data)
    sens = data["charts"]["log_sensitivity"]
    up = {c: float(np.subtract(*(np.interp(d[0, i] + above, d[:, i], x) for above in (1.0, 0.2)))) for i, c in enumerate(tool.RGB)}
    return data | {"charts": data["charts"] | {"log_sensitivity": sens | {"curves": {c: [[a, round(b + up[c], 4)] for a, b in pts] for c, pts in sens["curves"].items()}}}}


LOAD = dict.fromkeys(("portra-160nc-2006", "portra-160vc-2006", "portra-400nc-2006", "portra-400vc-2006"), borrowed_dyes) | {"vericolor-iii": lower_density}


def film(name: str, iso: float, sheet: str, year: int, id: str = "", **more) -> dict:
    return {"id": (id or name.lower().replace(" (", "-").replace(")", "").replace(" ", "-")) + "-style", "name": f"{name} style", "box_iso": iso, "sheet": sheet, "year": year} | more


# The same charts as another film's, or none of its own: Supra 400 of 2003 and Royal Supra 400 (400UC's, and Royal Gold 400's), Royal Supra 800 (Supra 800's),
# Profoto 100 (Pro Image 100's), Portra 100T (its sheet E-2468 shows Portra 160VC's charts, a daylight film's)
COLOUR = {
    "portra-160nc": film("Portra 160NC", 160, "E-190", 2006),
    "portra-160vc": film("Portra 160VC", 160, "E-190", 2006),
    "portra-400nc": film("Portra 400NC", 400, "E-190", 2006),
    "portra-400vc": film("Portra 400VC", 400, "E-190", 2006),
    "portra-800-2006": film("Portra 800 (2006)", 800, "E-190", 2006),
    "portra-160nc-2006": film("Portra 160NC (2006)", 160, "E-4040", 2006),
    "portra-160vc-2006": film("Portra 160VC (2006)", 160, "E-4040", 2006),
    "portra-400nc-2006": film("Portra 400NC (2006)", 400, "E-4040", 2006),
    "portra-400vc-2006": film("Portra 400VC (2006)", 400, "E-4040", 2006),
    "vericolor-iii": film("Vericolor III", 160, "E-26", 1997),
    "ultra-color-100uc": film("Ultra Color 100UC", 100, "E-4035", 2007),
    "ultra-color-400uc": film("Ultra Color 400UC / Supra 400 (2003)", 400, "E-4035", 2007, id="ultra-color-400uc"),
    "pro-image-100": film("Pro Image 100 / Profoto 100", 100, "E-2E", 1997, id="kodak-pro-image-100", mtf_from="ultra-color-100uc"),
    "pro-100t": film("Pro 100T", 100, "E-29", 1999, id="kodak-pro-100t", mtf_from="portra-160nc", balance="tungsten"),
    "supra-100": film("Supra 100", 100, "E-2519", 2003, mtf_from="ultra-color-100uc"),
    "supra-200": film("Supra 200 / Royal Supra 200", 200, "E-4029", 2003, id="supra-200", mtf_from="ultra-color-100uc"),
    "supra-400": film("Supra 400", 400, "E-2519", 2003, mtf_from="ultra-color-400uc"),
    "supra-800": film("Supra 800 / Royal Supra 800", 800, "E-2519", 2003, id="supra-800", mtf_from="portra-800-2006"),
    "ektapress-pj100": film("Ektapress PJ100", 100, "E-116", 2003, mtf_from="ultra-color-100uc"),
    "ektapress-pj400": film("Ektapress PJ400", 400, "E-116", 2003, mtf_from="ultra-color-400uc"),
    "ektapress-pj800": film("Ektapress PJ800", 800, "E-116", 2003, mtf_from="portra-800-2006"),
}

DAYLIGHT_FILTER = {"pro-100t": [1.02, -1.25]}


def pgi(*index: int) -> dict:
    """For 35 mm, in prints of 4 × 6, 8 × 10 and 16 × 20 inches."""
    return dict(zip((4.4, 8.8, 17.8), index, strict=False))


PGI = {
    "portra-160nc": pgi(36, 58, 87), "portra-160vc": pgi(40, 62, 91), "portra-400nc": pgi(44, 66, 96), "portra-400vc": pgi(48, 70, 99), "portra-800-2006": pgi(48, 70, 99),
    "portra-160nc-2006": pgi(32, 54, 83), "portra-160vc-2006": pgi(34, 56, 85), "portra-400nc-2006": pgi(40, 62, 92), "portra-400vc-2006": pgi(42, 64, 93),
    "vericolor-iii": pgi(39, 61, 91), "ultra-color-100uc": pgi(31, 53, 83), "ultra-color-400uc": pgi(40, 62, 92), "pro-image-100": pgi(43, 65, 94),
    "pro-100t": pgi(35, 58),  # no 35 mm film: the same magnifications of 120 film
    "supra-100": pgi(27, 49, 78), "supra-200": pgi(32, 54, 84), "supra-400": pgi(36, 58, 87), "supra-800": pgi(50, 72, 101),
    "ektapress-pj100": pgi(28, 50, 79), "ektapress-pj400": pgi(41, 62, 92), "ektapress-pj800": pgi(53, 75, 104),
}

# d_min: the sheet's tone chart and dye chart differ by this much; sensitivity: so do its tone chart and sensitivity chart
OFF = {"vericolor-iii": {"d_min": 0.1}, "supra-400": {"d_min": 0.145}, "supra-800": {"d_min": 0.115}, "ektapress-pj100": {"sensitivity": 0.37}}
