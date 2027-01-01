"""Fujifilm's motion picture negative films: Eterna, Reala 500D and the Super-F series."""

from __future__ import annotations

import json
import math

import numpy as np

STOP = math.log10(2)
NOTES = ("The sensitivities are for 0.40 above D-min, in arbitrary three-colour densities, and only their relation to each other is used. "
         "One curve of the response to a square-wave chart stands for the whole film; make_colour_stocks.py gets the sine-wave MTF from it. ")


def sheets(t) -> dict:
    def tone(page, x_ticks, y_ticks, curves, stops, light):
        at = np.round(np.arange(-2.1, 2.0, 0.1), 3) if stops else t.LOG_H
        kind = f"log H against a normal exposure ({light}; camera stops × 0.301)" if stops else f"log H (lux·s, {light})"
        return {"kind": f"{kind} → Status M density", "page": page, "x_ticks": x_ticks, "y_ticks": y_ticks, "at": at, "curves": dict(zip(curves, "BGR", strict=True))}

    def cine(film, ref, rms, page, light, tone_x, dye, sens, ctf, curves, density=1.1, notes=""):
        """One film.  ``tone_x``: the chart's left and right edge and their values (two gridlines and "stops" if it counts camera stops), its top and bottom.
        ``dye``: 400 to 700 nm; densities 2 and 0.  ``sens``: 400 to 700 nm in steps of 50; 2 and 1.  ``ctf``: 2, 5, 10, 20, 30, 40 and 50 cycles/mm; responses 1 and 0.1.
        ``curves``: tone B G R; mid-scale, D-min; sensitivities B G R (C); square-wave response."""
        xs, values, (top, bottom), *stops = tone_x
        return {
            "film": film, "source": f"Fujifilm brochure {ref}", "process": "ECN-2",
            "granularity": {"rms_x1000": rms, "net_density": 1.0, "aperture_um": 48}, "notes": NOTES + notes,
            "charts": {
                "tone": tone(page, t.ticks(*xs, values=np.array(values) * (STOP if stops else 1)), t.ticks(bottom, top, values=(0, 3)), curves[0], bool(stops), light),
                "log_sensitivity": {"kind": "nm → relative log10 1/(erg/cm²), for 0.40 above D-min", "page": page, "at": np.arange(380, 721, 5),
                                    "x_ticks": t.ticks(*sens[0], values=range(400, 701, 50)), "y_ticks": t.ticks(*sens[1], values=(2, 1)), "curves": dict(zip(curves[2], "BGRC", strict=False))},
                "dyes": t.FUJI_DYES | {"page": page, "x_ticks": t.ticks(*dye[0], values=(400, 500, 600, 700)), "y_ticks": t.ticks(*dye[1], values=(2, 0)),
                                       "curves": {curves[1][0]: "midscale", curves[1][1]: "d_min"}},
                "mtf": {"kind": f"cycles/mm → response to a square wave (%), at a density of {density}", "page": page, "log": True,
                        "at": np.log10([2.0, 2.5, 3, 4, 5, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50]), "x_ticks": t.ticks(*ctf[0], values=(2, 5, 10, 20, 30, 40, 50), log=True),
                        "y_ticks": t.ticks(*ctf[1], values=(100, 10), log=True), "curves": {curves[3]: "all"}},
            },
        }

    def manual(film, page, light, curves):
        """Only tone curves, from the small manual."""
        return {
            "film": film, "source": "Fujifilm Motion Picture Film Manual KB-0707E, 2007", "process": "ECN-2",
            "notes": "The manual has only tone curves and no granularity. The sheet that goes round as this film's has the charts of the older Super-F film of the same speed. ",
            "charts": {"tone": tone(page, t.ticks(330.5, 479.4, values=(-6 * STOP, 6 * STOP)), t.ticks(241.6, 116.8, values=(0, 3)), curves, True, light)},
        }

    def super_f(film, ref, rms, light, dx, dy, curves, log_h=(-3.5, 1.0), **more):
        """Most of the Super-F brochures: the same drawing, moved by ``dx`` and ``dy``."""
        return cine(film, ref, rms, 1, light, ((350.9 + dx, 606.7 + dx), log_h, (99.7 + dy, 269.7 + dy)),
                    ((97.3 + dx, 158.0 + dx, 219.3 + dx, 280.5 + dx), (99.5 + dy, 338.5 + dy)),
                    (tuple(x + dx for x in (390.8, 424.3, 456.9, 490.5, 523.1, 556.7, 589.3)), (458.0 + dy, 500.8 + dy)),
                    (tuple(x + dx for x in (127.9, 165.6, 196.3, 224.0, 241.6, 254.3, 264.5)), (421.0 + dy, 522.0 + dy)), curves, **more)

    def super_f_2000(film, ref, rms, curves):
        """The two last ones have another grid in the lower charts."""
        out = super_f(film, ref, rms, "3200 K", 0.1, -0.1, curves)
        out["charts"]["log_sensitivity"] |= {"x_ticks": t.ticks(387.7, 421.7, 455.1, 489.7, 523.7, 558.7, 592.7, values=range(400, 701, 50)), "y_ticks": t.ticks(457.9, 501.2, values=(2, 1))}
        out["charts"]["mtf"] |= {"x_ticks": t.ticks(127.8, 166.8, 196.2, 225.1, 242.4, 254.8, 265.2, values=(2, 5, 10, 20, 30, 40, 50), log=True),
                                 "y_ticks": t.ticks(421.5, 522.7, values=(100, 10), log=True)}
        return out

    return {
        "eterna-500t": cine("Fujicolor Eterna 500 (8573)", "KB-501E, January 2005", 3.5, 3, "3200 K", ((346.8, 526.7), (-6, 6), (103.1, 254.0), "stops"),
                            ((70.6, 126.9, 183.3, 239.7), (103.1, 321.5)), ((343.4, 374.5, 405.6, 436.8, 467.9, 499.0, 530.1), (450.0, 489.1)),
                            ((96.6, 130.0, 155.2, 180.0, 194.8, 205.5, 214.4), (415.8, 502.6)), ((1518, 1519, 1520), (1730, 1731), (1481, 1482, 1483), 1075)),
        "eterna-400t": cine("Fujicolor Eterna 400 (8583)", "KB-000E, 2005", 3.7, 1, "3200 K", ((416.8, 596.7), (-6, 6), (147.1, 298.0), "stops"),
                            ((140.6, 196.9, 253.3, 309.7), (147.1, 365.5)), ((413.4, 444.5, 475.6, 506.8, 537.9, 569.0, 600.1), (494.0, 533.1)),
                            ((166.6, 200.0, 225.2, 250.0, 264.8, 275.5, 284.4), (459.8, 546.6)), ((1923, 1924, 1925), (1926, 1927), (1929, 1930, 1931), 1928)),
        "eterna-vivid-160t": cine("Fujicolor Eterna Vivid 160 (8543)", "KB-0701E, 2007", 3.5, 1, "3200 K", ((345.7, 525.9), (-6, 6), (103.4, 254.4), "stops"),
                                  ((69.6, 125.0, 182.3, 238.6), (103.5, 321.9)), ((343.4, 374.3, 404.6, 435.2, 466.1, 497.0, 527.9), (450.5, 489.1)),
                                  ((95.1, 128.2, 154.4, 179.1, 194.0, 205.0, 213.7), (415.4, 503.2)), ((12, 13, 14), (1, 0), (4, 3, 2), 11)),
        "eterna-250t": manual("Fujicolor Eterna 250 (8553)", 10, "3200 K", (2, 1, 0)),
        "eterna-250d": manual("Fujicolor Eterna 250D (8563)", 18, "5400 K", (2, 1, 0)),
        "reala-500d": cine("Fujicolor Reala 500D (8592)", "KB-111E, December 2001", 4.0, 3, "5400 K", ((305.3, 559.8), (-3.5, 1.0), (59.1, 229.6)),
                           ((51.7, 114.1, 175.3, 235.9), (59.1, 298.8)), ((342.3, 375.9, 411.1, 444.4, 478.8, 512.9, 546.9), (418.0, 461.5)),
                           ((83.4, 120.8, 153.7, 180.6, 197.9, 211.1, 221.7), (380.7, 481.9)), ((1434, 1435, 1436), (1479, 1480), (1518, 1519, 1520, 1521), 1517), density=0.9),
        "super-f-64d": super_f("Fujicolor F-64D (8522)", "KB-912E, 1999", 2.5, "5400 K", 43.1, 2.9, ((120, 121, 122), (118, 119), (124, 125, 126), 123)),
        "super-f-125t": super_f("Fujicolor F-125 (8532)", "KB-913E, 1999", 3.0, "3200 K", 0.1, -0.1, ((116, 117, 118), (114, 115), (120, 121, 122), 119)),
        "super-f-250t": super_f("Fujicolor F-250 (8552)", "KB-914E, 1999", 3.5, "3200 K", 0.0, 2.9, ((121, 122, 123), (118, 119), (115, 116, 117), 120)),
        "super-f-250d": super_f("Fujicolor F-250D (8562)", "KB-915E, 1999", 3.5, "5400 K", 0.0, 0.0, ((123, 124, 125), (120, 121), (117, 118, 119), 122)),
        "super-f-400t": super_f_2000("Fujicolor F-400 (8582)", "KB-001E, 2000", 3.7, ((122, 123, 124), (120, 121), (126, 127, 128), 125)),
        "super-f-500t": super_f_2000("Fujicolor F-500 (8572)", "KB-813E, 2000", 4.0, ((123, 124, 125), (126, 127), (17, 18, 19), 21)),
    }


CYCLES = (2.5, 5, 10, 15, 20, 25, 30, 40, 50)


def sine_wave(data: dict, tool) -> dict:
    """The response to a square-wave chart → the MTF, by Coltman's series.  Beyond the chart the response goes on falling as it does over its last third."""
    f, c = tool.mtf_curve(data, "all")
    f, c = np.r_[1e-3, f], np.log(np.r_[c[0], c] / 100)
    slope = min((c[-1] - np.interp(f[-1] / 1.5, f, c)) / (f[-1] / 3), -0.01)

    def response(x):
        return np.exp(np.where(x <= f[-1], np.interp(np.log(x), np.log(f), c), c[-1] + slope * (x - f[-1])))

    def factor(n: int) -> int:
        """Of the term at n times the frequency, before ÷ n: 0 if a prime is in n twice, otherwise −1 for every prime, and −1 for n = 3, 7, 11 …"""
        sign, m, p = (1 if n % 4 == 1 else -1), n, 3
        while m > 1:
            if m % p == 0:
                m, sign = m // p, -sign
                if m % p == 0:
                    return 0
            p += 2
        return sign

    def mtf(x: float) -> float:
        return math.pi / 4 * sum(factor(n) * float(response(n * x)) / n for n in range(1, int(400 / x) + 2, 2))

    data["charts"]["mtf"] = {"axes": "cycles/mm → response (%)", "curves": {"all": [[x, round(100 * mtf(x), 2)] for x in CYCLES if x <= 1.15 * f[-1]]}}
    return data


def borrowed(colours: str, light: str):
    """Tone curves alone: the dyes are another film's, with the masks that give this film's D-min; sensitivities and MTF are those of a third."""
    def make(data: dict, tool) -> dict:
        def charts(name):
            return json.loads((tool.DATA / f"{name}.json").read_text(encoding="utf-8"))["charts"]

        dyes = charts(colours)["dyes"]
        data["charts"] |= {"log_sensitivity": charts(light)["log_sensitivity"], "mtf": charts(light)["mtf"],
                           "dyes": dyes | {"curves": tool.with_d_min(dyes["curves"], tool.tone(data)[1][0])}}
        return sine_wave(data, tool)

    return make


def film(name: str, iso: float, sheet: str, year: int, **more) -> dict:
    return {"id": f"{name.lower().replace(' ', '-')}-style", "name": f"{name} style", "box_iso": iso, "sheet": sheet, "year": year, "maker": "Fujifilm", "base_um": 122,
            "process": "ecn2-standard", "balance": "tungsten" if name.endswith("T") else "daylight", "at_box_speed": True} | more


COLOUR = {
    "eterna-500t": film("Eterna 500T", 500, "KB-501E", 2005),
    "eterna-400t": film("Eterna 400T", 400, "KB-000E", 2005),
    "eterna-vivid-160t": film("Eterna Vivid 160T", 160, "KB-0701E", 2007),
    "eterna-250t": film("Eterna 250T", 250, "KB-0707E", 2007, assumed_rms=3.5),
    "eterna-250d": film("Eterna 250D", 250, "KB-0707E", 2007, assumed_rms=3.5),
    "reala-500d": film("Reala 500D", 500, "KB-111E", 2001),
    "super-f-64d": film("Super-F 64D", 64, "KB-912E", 1999),
    "super-f-125t": film("Super-F 125T", 125, "KB-913E", 1999),
    "super-f-250t": film("Super-F 250T", 250, "KB-914E", 1999),
    "super-f-250d": film("Super-F 250D", 250, "KB-915E", 1999),
    "super-f-400t": film("Super-F 400T", 400, "KB-001E", 2000),
    "super-f-500t": film("Super-F 500T", 500, "KB-813E", 2000),
}

LOAD = dict.fromkeys(COLOUR, sine_wave) | {"eterna-250t": borrowed("eterna-500t", "super-f-250t"), "eterna-250d": borrowed("eterna-500t", "super-f-250d")}

# Found as for the older films: by rendering a mid-grey in daylight
DAYLIGHT_FILTER = {
    "eterna-500t": [0.85, -1.29], "eterna-400t": [0.85, -1.28], "eterna-vivid-160t": [0.8, -1.27], "eterna-250t": [0.89, -1.31],
    "super-f-125t": [0.9, -1.33], "super-f-250t": [0.89, -1.31], "super-f-400t": [0.86, -1.33], "super-f-500t": [0.86, -1.36],
}

# The dye charts of these two show a D-min that is higher than the tone chart's, by nearly the same in all three colours (0.03 to 0.09, and 0.06 to 0.11)
# edge_most: the sheets' curves are flat, so the developer's exhaustion makes more edge effect than they show, most in blue.  iso and tone: what the fit leaves
OFF = {"super-f-64d": {"edge_most": 0.24}, "super-f-125t": {"edge_most": 0.25}, "super-f-250t": {"edge_most": 0.22, "tone": 0.04}, "super-f-400t": {"edge_most": 0.19},
       "super-f-500t": {"edge_most": 0.19}, "eterna-250t": {"iso": 0.09}, "eterna-500t": {"d_min_even": 1}, "eterna-400t": {"d_min_even": 1, "d_min": 0.12}}
