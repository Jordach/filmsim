"""Kodak's colour negative films for amateurs, the APS films, and Aerocolor IV."""

from __future__ import annotations

import json

import numpy as np

AT = np.round(np.arange(-4.0, 1.71, 0.1), 3)
NO_MTF = "The sheet has no MTF chart. "


def sheets(t) -> dict:
    def film(name, source, tone, sens, dyes, mtf=None, notes=""):
        """Each chart: page, frame, axes, and which line is which."""
        charts = {"tone": t.STATUS_M | {"y": (0, 4), "at": AT} | tone, "log_sensitivity": t.LAYERS | {"y": (0, 4)} | sens}
        if dyes:
            charts["dyes"] = t.DYES | dyes
        if mtf:
            charts["mtf"] = t.COLOUR_MTF | mtf
        return {"film": f"Kodak {name}", "source": f"Kodak publication {source}", "process": t.C41, "notes": ("" if mtf else NO_MTF) + notes, "charts": charts}

    def chart(page, frame, curves, x=None, y=None, **more):
        return {"page": page, "frame": frame, "curves": curves} | ({"x": x} if x else {}) | ({"y": y} if y else {}) | more

    def decades(first, last, lo, hi):
        """The log H axis of charts whose frame doesn't begin or end at a whole number."""
        return {"x_ticks": t.ticks(first, last, values=(lo, hi))}

    wide = np.arange(400, 721, 5)
    return {
        "ultramax-400": film("Ultra Max 400", "E-7023, revised February 2016",
            chart(4, (81.1, 112.7, 265.9, 297.4), {25: "B", 26: "G", 27: "R"}),
            chart(4, (76.6, 371.0, 277.6, 522.6), {28: "B", 29: "G", 30: "R"}),
            chart(4, (357.2, 113.0, 541.5, 297.2), {33: "d_min", 34: "midscale"})),
        "royal-gold-25": film("Royal Gold 25", "E-40, December 1996",
            chart(3, (92.9, 73.1, 277.4, 257.6), {0: "B", 1: "G", 2: "R"}, x=(-2, 2)),
            chart(3, (359.7, 74.6, 560.2, 226.1), {(7, 6): "B", 5: "G", (3, 4): "R"}, y=(-2, 2)),
            chart(3, (216.0, 320.9, 400.3, 505.3), {(10, 12): "midscale", (9, 8, 11): "d_min"})),
        "gold-100": film("Gold 100", "E-7022, February 2007",
            chart(4, (81.7, 83.4, 266.2, 267.9), {0: "B", 1: "G", 2: "R"}, x=(-3, 1)),
            chart(4, (350.9, 54.4, 551.4, 205.9), {tuple(range(7, 34, 2)): "B", (*range(35, 42, 2), *range(43, 76, 2)): "G", (*range(77, 92, 2), *range(93, 134, 2)): "R"}),
            chart(4, (357.1, 297.8, 541.4, 482.1), {(134, 135): "midscale", (136, 137): "d_min"}),
            notes="The sheet has one sensitivity chart and one dye chart for Gold 100 and 200. "),
        "royal-gold-100": film("Royal Gold 100", "E-41, February 1998",
            chart(3, (93.7, 71.8, 278.2, 256.3), {0: "B", 2: "G", 1: "R"}, x=(-3, 1)),
            chart(3, (361.4, 71.8, 562.0, 223.3), {3: "B", 5: "G", 4: "R"}),
            chart(3, (234.1, 325.0, 418.4, 509.3), {(7, 6): "midscale", (9, 8): "d_min"})),
        "royal-gold-200": film("Royal Gold 200", "E-42, February 1998",
            chart(3, (85.8, 71.0, 287.0, 255.5), {2: "B", 0: "G", 1: "R"}, **decades(102.5, 287.0, -3, 1)),
            chart(3, (362.3, 71.0, 562.8, 222.5), {4: "B", 5: "G", 3: "R"}),
            chart(3, (228.9, 316.2, 413.3, 500.5), {6: "midscale", 7: "d_min"})),
        "royal-gold-400-1998": film("Royal Gold 400", "E-43, February 1998",
            chart(4, (72.9, 67.9, 274.1, 252.4), {2: "B", 1: "G", 0: "R"}, **decades(89.6, 274.1, -3, 1)),
            chart(4, (349.8, 66.2, 550.4, 217.7), {4: "B", 3: "G", 5: "R"}),
            chart(4, (212.8, 305.8, 397.1, 490.1), {7: "midscale", 6: "d_min"})),
        "royal-gold-400-2000": film("Royal Gold 400", "E-2509, January 2000",
            chart(4, (74.7, 82.4, 275.8, 266.9), {2: "B", 1: "G", 0: "R"}, **decades(91.3, 275.8, -3, 1)),
            chart(4, (352.1, 94.0, 552.6, 245.5), {3: "B", 4: "G", 5: "R"}),
            chart(4, (212.0, 350.4, 396.4, 534.7), {7: "midscale", 6: "d_min"}, x=(350, 750), y=(0, 3), at=wide)),
        "royal-gold-1000": film("Royal Gold 1000", "E-44, February 1998",
            chart(4, (80.2, 75.0, 264.7, 259.5), {0: "B", 1: "G", 2: "R"}, x=(-4, 0)),
            chart(4, (350.9, 77.8, 551.4, 229.3), {(8, 7, 9): "B", (6, 4, 5): "G", 3: "R"}, y=(-1, 3)),
            chart(4, (216.1, 337.6, 400.5, 521.9), {(10, 11): "midscale", (12, 13): "d_min"})),
        "royal-gold-200-2002": film("Royal Gold 200 / RB", "E-7006, March 2002, revised May 2003",
            chart(3, (369.8, 82.5, 554.2, 267.0), {1: "B", 2: "G", 0: "R"}),
            chart(3, (361.7, 344.2, 562.1, 495.5), {4: "B", 5: "G", 3: "R"}, x=(350, 750)),
            chart(4, (82.4, 110.8, 266.6, 294.9), {67: "midscale", 68: "d_min"}, x=(350, 750), y=(0, 3), at=wide)),
        "ultramax-800": film("Ultra Max 800", "E-7024, December 2007",
            chart(3, (369.0, 150.0, 553.4, 334.5), {tuple(range(0, 15)): "B", tuple(range(15, 27)): "G", tuple(range(27, 42)): "R"}),
            chart(3, (362.2, 388.9, 562.7, 540.4), {tuple(range(42, 72)): "B", tuple(range(72, 115)): "G", tuple(range(115, 158)): "R"}),
            chart(4, (80.3, 102.0, 264.7, 286.3), {9: "midscale", 8: "d_min"})),
        "hd-400": film("High Definition 400", "E-7013, January 2003",
            chart(5, (95.2, 84.6, 279.7, 269.1), {0: "B", 1: "G", 2: "R"}),
            chart(5, (369.4, 92.2, 570.0, 243.8), {4: "B", (5, 6, 7): "G", (8, 9): "R"}, x=(350, 750)),
            chart(5, (236.3, 378.9, 420.7, 563.3), {tuple(range(48, 90)): "midscale", tuple(range(12, 48)): "d_min"}, x=(360, 760), y=(0, 3), at=wide)),
        "hd-200": film("High Definition 200", "E-7017, July 2003",
            chart(5, (93.8, 82.5, 278.2, 267.0), {1: "B", 2: "G", 0: "R"}),
            chart(5, (367.3, 85.0, 567.7, 236.3), {4: "B", 5: "G", 3: "R"}, x=(350, 750)),
            chart(5, (234.6, 357.2, 418.8, 541.4), {6: "midscale", 7: "d_min"}, x=(350, 750), y=(0, 3), at=wide)),
        "elite-color-200": film("Professional Elite Color 200", "E-4039, July 2006",
            chart(7, (96.7, 103.0, 281.1, 287.5), {tuple(range(0, 10)): "B", tuple(range(10, 24)): "G", tuple(range(24, 37)): "R"}),
            chart(7, (89.7, 350.6, 289.7, 502.1), {tuple(range(37, 66)): "B", tuple(range(66, 105)): "G", tuple(range(105, 146)): "R"}, x=(350, 750), y=(-1, 3)),
            chart(7, (377.2, 90.6, 561.5, 275.0), {150: "midscale", tuple(range(151, 182)): "d_min"}, y=(0, 3)),
            chart(7, (366.4, 343.8, 568.9, 496.8), {tuple(range(204, 215)): "B", tuple(range(193, 204)): "G", tuple(range(182, 193)): "R"})),
        "elite-color-400": film("Professional Elite Color 400", "E-4039, July 2006",
            chart(8, (82.6, 87.4, 267.1, 271.9), {tuple(range(22, 34)): "B", tuple(range(11, 22)): "G", tuple(range(0, 11)): "R"}),
            chart(8, (74.7, 329.1, 275.2, 480.5), {tuple(range(34, 60)): "B", tuple(range(60, 100)): "G", tuple(range(100, 142)): "R"}, x=(350, 750), y=(-1, 3)),
            chart(8, (359.6, 287.5, 543.9, 471.8), {199: "midscale", 200: "d_min"}, y=(0, 3)),
            chart(8, (348.8, 523.6, 551.3, 676.6), {tuple(range(201, 211)): "B", tuple(range(211, 222)): "G", tuple(range(222, 233)): "R"})),
        "bright-sun": film("Bright Sun (GA)", "E-2328, July 2003",
            chart(3, (362.6, 249.4, 563.3, 433.9), {0: "B", 1: "G", 2: "R"}, **decades(362.6, 547.1, -3, 1)),
            chart(3, (362.7, 504.4, 563.2, 655.8), {4: "B", 5: "G", 3: "R"}),
            chart(4, (74.8, 111.4, 259.1, 295.7), {68: "midscale", 67: "d_min"})),
        "bright-sun-flash": film("Bright Sun & Flash (GB)", "E-2329, July 2003",
            chart(3, (362.6, 242.4, 563.3, 439.0), {0: "B", 2: "G", 1: "R"}, **decades(378.8, 563.3, -3, 1)),
            chart(3, (362.7, 495.7, 563.2, 657.7), {4: "B", 3: "G", 5: "R"}),
            chart(4, (74.8, 105.7, 259.1, 301.7), {68: "midscale", 67: "d_min"})),
        "max-400": film("MAX Versatility", "E-2330, June 2001",
            chart(3, (362.7, 84.4, 547.2, 268.9), {0: "B", 1: "G", 2: "R"}, x=(-4, 2)),
            chart(3, (362.7, 339.3, 563.2, 490.8), {5: "B", 4: "G", 3: "R"}),
            chart(4, (74.8, 111.4, 259.2, 295.7), {67: "midscale", 68: "d_min"}, x=(400, 750), at=wide)),
        "max-800": film("MAX Versatility Plus", "E-2452, June 2001",
            chart(5, (73.7, 78.6, 258.2, 269.6), {2: "B", 1: "G", 0: "R"}),
            chart(5, (350.4, 82.5, 551.0, 234.0), {5: "B", 4: "G", 3: "R"}),
            chart(5, (212.0, 419.3, 396.4, 603.7), {7: "midscale", 6: "d_min"}, x=(250, 750), y=(0, 3.5), at=wide)),
        "advantix-100-1998": film("Advantix 100 (APS)", "E-46, February 1998",
            chart(5, (86.6, 75.4, 270.9, 259.9), {0: "B", 1: "G", 2: "R"}, x=(-3, 1)),
            chart(5, (362.7, 73.0, 563.1, 224.5), {5: "B", 4: "G", 3: "R"}),
            chart(5, (224.9, 326.8, 409.0, 511.1), {(9, 8, 10, 6): "midscale", (11, 7): "d_min"})),
        "advantix-200-1998": film("Advantix 200 (APS)", "E-46, February 1998",
            chart(6, (74.6, 75.4, 258.9, 259.9), {2: "B", 1: "G", 0: "R"}, x=(-3, 1)),
            chart(6, (350.7, 73.0, 551.1, 224.5), {(7, 5, 6): "B", 3: "G", 4: "R"}),
            chart(6, (212.9, 326.0, 397.0, 510.3), {(12, 10, 11): "midscale", (8, 9): "d_min"})),
        "advantix-400-1998": film("Advantix 400 (APS)", "E-46, February 1998",
            chart(7, (86.6, 75.4, 270.9, 259.9), {0: "B", 1: "G", 2: "R"}, x=(-3, 1)),
            chart(7, (362.7, 73.0, 563.1, 224.5), {(3, 5, 4): "B", (6, 7): "G", 8: "R"}),
            chart(7, (224.9, 326.0, 409.0, 510.3), {(11, 12): "midscale", (10, 9): "d_min"})),
        "advantix-100": film("Advantix 100 (APS)", "E-7003, February 2002",
            chart(6, (81.3, 96.6, 265.7, 281.0), {2: "B", 1: "G", 0: "R"}, x=(-3, 2)),
            chart(6, (73.7, 358.2, 274.1, 509.5), {3: "B", 4: "G", 5: "R"}, y=(-1, 3)),
            chart(6, (358.1, 62.1, 542.2, 246.3), {7: "midscale", 6: "d_min"}, x=(300, 800), y=(0, 3.5), at=wide)),
        "advantix-200": film("Advantix Bright Sun & Flash / High Definition 200 (APS)", "E-7003, February 2002",
            chart(6, (357.8, 468.5, 542.2, 653.0), {8: "B", 9: "G", 10: "R"}),
            chart(7, (85.7, 67.2, 286.1, 218.5), {1: "B", 0: "G", 2: "R"}),
            chart(7, (94.1, 318.0, 278.3, 502.3), {3: "midscale", 4: "d_min"}, x=(300, 800), y=(0, 3.5), at=wide)),
        "advantix-400": film("Advantix Versatility (APS)", "E-7003, February 2002",
            chart(7, (370.4, 91.6, 554.7, 276.6), {5: "B", 6: "G", 7: "R"}),
            chart(7, (361.7, 333.2, 562.1, 484.5), {8: "B", 9: "G", 10: "R"}), None, notes="Nor a dye chart. "),
        "aerocolor-iv": film("Aerocolor IV 2460", "AS-2652, October 2009",
            chart(6, (81.5, 336.9, 266.0, 521.3), {14: "B", 12: "G", 13: "R"}),
            chart(5, (362.6, 304.3, 563.4, 455.8), {5: "B", 4: "G", 3: "R"}),
            chart(6, (83.0, 84.2, 267.5, 268.2), {10: "midscale", 9: "d_min"}, x=(400, 750), at=np.arange(400, 751, 5)),
            chart(5, (359.5, 77.6, 562.0, 230.7), {0: "B", 1: "G", 2: "R"}, at=np.log10([3, *np.arange(5, 31, 5), *range(40, 101, 10)])))
        | {"granularity": {"rms_x1000": {"R": 8.5, "G": 8.5, "B": 8.5}, "net_density": 1.0, "aperture_um": 48}},
    }


# Traced, but not films of their own, because their charts are another film's (tone curves above D-min within 0.02 D):
# - Royal Gold 200 of 2002 and Elite Color 200 are High Definition 200; High Definition 400 and Elite Color 400 are the Royal Gold 400 of 2003;
#   Ultra Max 800 is Portra 800; Gold 100's curves are Gold 200's, 0.05 log H faster, and the two share their other charts;
# - the Advantix films of 2002 are High Definition 200 (100 and 200) and Royal Gold 400 (400, whose sheet has no dye chart)


def film(name: str, iso: float, sheet: str, year: int, mtf_from: str | None, **more) -> dict:
    return {"id": name.lower().replace(" ", "-").replace("(", "").replace(")", "") + "-style", "name": f"{name} style", "box_iso": iso, "sheet": sheet,
            "year": year, "mtf_from": mtf_from, "maker": "Kodak"} | more


APS = {"base_um": 90, "material": "polyethylene naphthalate (PEN)"}  # not on Kodak's sheet: as for the Nexias

COLOUR = {
    "hd-200": film("High Definition 200", 200, "E-7017 (2003)", 2003, None) | {"name": "High Definition 200 / Elite Color 200 style"},  # first: others take its light scatter
    "ultramax-400": film("UltraMax 400", 400, "E-7023 (2016)", 2016, "portra-400"),
    "royal-gold-25": film("Royal Gold 25", 25, "E-40 (1996)", 1996, "ektar-100") | {"name": "Royal Gold 25 / Ektar 25 style"},
    # Sold as an ISO 100 film for cameras.  Kodak gives only an aerial speed
    "aerocolor-iv": film("Aerocolor IV", 100, "AS-2652 (2009)", 2009, None, base_um=100, material="polyester (ESTAR)", layers_um=20) | {"name": "Aerocolor IV / SantaColor style"},
    "royal-gold-1000": film("Royal Gold 1000", 1000, "E-44 (1998)", 1998, "portra-800"),
    "royal-gold-100": film("Royal Gold 100", 100, "E-41 (1998)", 1998, "hd-200"),
    "royal-gold-200": film("Royal Gold 200 (1998)", 200, "E-42 (1998)", 1998, "hd-200"),
    "royal-gold-400-1998": film("Royal Gold 400 (1998)", 400, "E-43 (1998)", 1998, "portra-400"),
    "royal-gold-400-2000": film("Royal Gold 400 (2000)", 400, "E-2509 (2000)", 2000, "portra-400"),
    "bright-sun": film("Bright Sun 100", 100, "E-2328 (2003)", 2003, "hd-200"),
    "bright-sun-flash": film("Bright Sun & Flash 200", 200, "E-2329 (2003)", 2003, "hd-200") | {"id": "bright-sun-flash-200-style"},
    "max-400": film("MAX Versatility 400", 400, "E-2330 (2001)", 2001, "portra-400"),
    "max-800": film("MAX Versatility Plus 800", 800, "E-2452 (2001)", 2001, "portra-800"),
    "advantix-100-1998": film("Advantix 100", 100, "E-46 (1998)", 1998, "hd-200", **APS) | {"name": "Advantix 100 style (APS)"},
    "advantix-200-1998": film("Advantix 200", 200, "E-46 (1998)", 1998, "hd-200", **APS) | {"name": "Advantix 200 style (APS)"},
    "advantix-400-1998": film("Advantix 400", 400, "E-46 (1998)", 1998, "portra-400", **APS) | {"name": "Advantix 400 style (APS)"},
}

EKTAR_100 = {8.8: 38, 17.8: 66}
PGI = {
    "hd-200": {4.4: 32, 8.8: 54, 17.8: 84},  # the two larger ones are on Elite Color 200's sheet
    "ultramax-400": {4.4: 46},
    "royal-gold-25": EKTAR_100,  # its own is "less than 25", and so would be Ektar 100's
    "royal-gold-1000": {4.4: 57}, "royal-gold-100": {4.4: 28}, "royal-gold-200": {4.4: 41}, "royal-gold-400-1998": {4.4: 41}, "royal-gold-400-2000": {4.4: 39},
    "bright-sun": {4.4: 45}, "bright-sun-flash": {4.4: 47}, "max-400": {4.4: 48}, "max-800": {4.4: 48},
    "advantix-100-1998": {4.4: 28}, "advantix-200-1998": {4.4: 41}, "advantix-400-1998": {4.4: 41},  # the Royal Golds', made with "the technology of Advantix films"
}


def elites_mtf(data: dict, tool) -> dict:
    """High Definition 200 with the MTF chart of Elite Color 200, which is the same film by all of its other charts."""
    other = json.loads((tool.DATA / "elite-color-200.json").read_text(encoding="utf-8"))["charts"]
    data["charts"]["mtf"] = other["mtf"]
    return data


def aerocolor(data: dict, tool) -> dict:
    """Three dyes for a sheet that shows only their sum, and an MTF that starts from 100%.

    The film has no masks, so its dyes keep their unwanted absorption.  They are Ektar 100's, with the absorption that its masks cancel in
    Ektar itself: of Kodak's films here their sum comes nearest to this sheet's neutral (0.02 D rms).  What is left goes to all three in the
    same proportion, so that together they give the sheet's spectrum.
    """
    ch, grid = data["charts"], tool.GRID
    preset = json.loads((tool.ROOT / "presets/stocks/ektar-100-style.json").read_text(encoding="utf-8"))
    dyes = np.array([next(lay for lay in preset["layers"] if lay["id"] == tool.LAYERS[c])["dye"]["spectral_density"]["values"] for c in "BGR"])
    d_min, mid = (tool.on_grid(ch["dyes"]["curves"][k]) for k in ("d_min", "midscale"))
    seen = (grid >= 400) & (grid <= 750)
    q, *_ = np.linalg.lstsq(dyes[:, seen].T, (mid - d_min)[seen], rcond=None)
    right = np.interp(grid, grid[seen], ((mid - d_min) / (q @ dyes))[seen])
    dyes = dyes * right
    dyes /= dyes.max(axis=1, keepdims=True)

    def listed(v):
        return [[int(a), round(float(b), 4)] for a, b in zip(grid, v, strict=True)]

    ch["dyes"]["curves"] = {"d_min": listed(d_min), "midscale": listed(mid - d_min)} | {d: listed(v) for d, v in zip("YMC", dyes, strict=True)}
    ch["mtf"]["curves"] = {c: [[f, round(100 * y / pts[0][1], 2)] for f, y in pts] for c, pts in ch["mtf"]["curves"].items()}
    return data | {"unmasked": True}


LOAD = {"hd-200": elites_mtf, "aerocolor-iv": aerocolor}

# Where the two charts of a sheet differ about D-min, by as much as this
OFF = {
    "ultramax-400": {"d_min": 0.115}, "royal-gold-1000": {"d_min": 0.1}, "royal-gold-400-2000": {"d_min": 0.145}, "max-400": {"d_min": 0.1}, "max-800": {"d_min": 0.12},
    "advantix-400-1998": {"d_min": 0.085},
}
