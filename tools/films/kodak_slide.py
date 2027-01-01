"""Kodak's slide films.

Kodak drew all these charts from one template, so their frames have the same size and only the corners differ.
"""

from __future__ import annotations

import numpy as np

NEUTRAL = "The dyes are shown in the amounts that together look neutral. "
MTF_AXES = (202.5 / 72.5, 153 / 66.9)  # where the chart ends, in decades: by its lines, as the numbers at its ends (600 and 200) are a little off
ONE_MTF = "One MTF curve stands for the whole film. "


def sheets(t) -> dict:
    def film(name, source, rms, tone, sens, dye, mtf, *, log_h=(-3, 1), sens_y=(-2, 2), dye_top=1.5, dye_size=(184.3, 184.3), mtf_axes=MTF_AXES, process="E-6", notes="", light="daylight"):
        """``tone``, ``sens``, ``dye``, ``mtf``: page, left and top of the chart's frame, and the numbers of its lines."""
        def box(chart, width, height):
            page, left, top, curves = chart
            return {"page": page, "frame": (left, top, round(left + width, 1), round(top + height, 1)), "curves": curves}

        return {
            "film": f"Kodak {name}", "source": f"Kodak publication {source}", "process": process, **({} if light == "daylight" else {"light_k": 3200}),
            "granularity": {"rms_x1000": rms, "gross_density": 1.0, "aperture_um": 48},
            "notes": NEUTRAL + (ONE_MTF if "all" in mtf[3].values() else "") + notes,
            "charts": {
                "tone": t.A_TONE | box(tone, 184.5, 184.5) | {"kind": f"log H (lux·s, {light}) → Status A density", "x": log_h, "y": (0, 4),
                                                              "at": np.round(np.arange(log_h[0], log_h[1] + 0.01, 0.05), 3)},
                "log_sensitivity": t.SENS | box(sens, 200.5, 151.5) | {"y": sens_y, "at": np.arange(380, 721, 5)},
                "dyes": t.KODAK_SLIDE_DYES | box(dye, *dye_size) | {"x": (400, 700), "y": (0, dye_top)},
                "mtf": t.MTF | box(mtf, 202.5, 153.0) | {"x": (0, mtf_axes[0]), "y": (0, mtf_axes[1])},
            },
        }

    def run(a, b):
        return tuple(range(a, b + 1))

    return {
        "ektachrome-e100vs": film(
            "Ektachrome E100VS", "E-163, September 2005", 11, (5, 86.7, 127.8, {1: "B", 0: "G", 2: "R"}), (5, 362.7, 92.2, {9: "B", 8: "G", 7: "R"}),
            (5, 86.8, 385.8, {6: "neutral", 4: "Y", 5: "M", 3: "C"}), (5, 362.7, 359.1, {10: "B", 11: "G", 12: "R"}), dye_top=2),
        "ektachrome-p1600": film(
            "Ektachrome P1600 (EPH)", "E-147, May 2007", 34, (5, 86.6, 128.9, {0: "B", 1: "G", 2: "R"}), (5, 362.3, 56.3, {4: "B", 5: "G", 6: "R"}),
            (5, 362.8, 301.4, {10: "neutral", 7: "Y", 9: "M", 8: "C"}), (5, 85.0, 367.9, {3: "all"}), process="E-6P, push 2", notes="All charts are for a push of 2 stops. "),
        "ektachrome-e200": film(
            "Ektachrome E200", "E-28, September 2005", 12, (5, 86.6, 111.4, {2: "B", 3: "G", 1: "R"}), (5, 362.7, 111.9, {79: "B", 80: "G", 78: "R"}),
            (5, 362.8, 359.0, {82: "neutral", 84: "Y", 83: "M", 81: "C"}), (5, 86.6, 365.3, {4: "B", run(5, 76): "G", 77: "R"})),
        "ektachrome-64": film(
            "Ektachrome 64 (EPR)", "E-8, September 2005", 11, (5, 86.6, 128.9, {2: "B", 1: "G", 0: "R"}), (5, 362.7, 135.9, {6: "B", 5: "G", 4: "R"}),
            (5, 359.0, 391.8, {10: "neutral", 9: "Y", 8: "M", 7: "C"}), (5, 86.6, 384.8, {3: "all"})),
        "ektachrome-e100g": film(
            "Ektachrome E100G", "E-4024, September 2005", 8, (5, 97.0, 135.6, {4: "B", (2, 3): "G", 1: "R"}), (5, 367.8, 140.9, {62: "B", 60: "G", (64, 65): "R"}),
            (5, 365.5, 400.7, {(76, 77): "neutral", (70, 71): "Y", (72, 73): "M", (74, 75): "C"}), (6, 70.2, 101.9, {67: "B", (68, 69): "G", 70: "R"}), dye_top=1.4, dye_size=(200.5, 151.5), mtf_axes=(np.log10(600), np.log10(200))),
        "ektachrome-e100gx": film(
            "Ektachrome E100GX", "E-4024, September 2005", 8, (5, 95.8, 389.2, {run(41, 58): "B", run(24, 40): "G", run(5, 23): "R"}), (5, 367.8, 140.9, {62: "B", 60: "G", (64, 65): "R"}),
            (5, 365.5, 400.7, {(76, 77): "neutral", (70, 71): "Y", (72, 73): "M", (74, 75): "C"}), (6, 70.2, 101.9, {67: "B", (68, 69): "G", 70: "R"}), dye_top=1.4, dye_size=(200.5, 151.5), mtf_axes=(np.log10(600), np.log10(200))),
        "ektachrome-320t": film(
            "Ektachrome 320T (EPJ)", "E-145, May 2007", 19, (3, 362.6, 124.9, {2: "B", 1: "G", 0: "R"}), (4, 74.7, 80.0, {69: "B", 68: "G", 67: "R"}),
            (4, 74.8, 314.4, {73: "neutral", 72: "Y", 71: "M", 70: "C"}), (3, 362.6, 368.8, {3: "all"}), light="3200 K"),
        "ektachrome-100": film(
            "Ektachrome 100 (EPN)", "E-27, July 2007", 11, (5, 86.6, 124.9, {1: "B", 2: "G", 0: "R"}), (5, 368.3, 122.6, {8: "B", 9: "G", 7: "R"}),
            (5, 86.8, 361.9, {5: "neutral", 4: "Y", 6: "M", 3: "C"}), (5, 368.2, 365.6, {10: "all"}), sens_y=(-1, 3), dye_top=2),
        "ektachrome-100-plus": film(
            "Ektachrome 100 Plus (EPP)", "E-113, July 2007", 11, (5, 86.6, 145.9, {1: "B", 0: "G", 2: "R"}), (5, 362.7, 133.2, {5: "B", 4: "G", 6: "R"}),
            (5, 362.8, 373.6, {9: "neutral", 8: "Y", 10: "M", 7: "C"}), (5, 86.6, 397.8, {3: "all"})),
        "ektachrome-160t": film(
            "Ektachrome 160T (EPT)", "E-144, May 2007", 13, (4, 350.6, 128.9, {1: "B", 0: "G", 2: "R"}), (5, 86.7, 56.3, {2: "B", 1: "G", 0: "R"}),
            (5, 88.1, 299.6, {3: "neutral", 4: "Y", 5: "M", 6: "C"}), (4, 350.6, 380.8, {3: "all"}), light="3200 K"),
        "ektachrome-400x": film(
            "Ektachrome 400X (EPL)", "E-161, September 2005", 19, (5, 86.6, 128.9, {0: "B", (2, "0/103-110"): "G", 1: "R"}), (5, 362.7, 126.9, {6: "B", 5: "G", 4: "R"}),
            (5, 362.8, 376.0, {9: "neutral", 8: "Y", 10: "M", 7: "C"}), (5, 86.6, 384.8, {3: "all"}), log_h=(-4, 2), dye_top=1.4),
        "elite-chrome-400": film(
            "Elite Chrome 400", "E-149, January 1998", 19, (3, 363.4, 106.3, {1: "B", 2: "G", 0: "R"}), (4, 80.0, 61.1, {1: "B", 2: "G", (0, 3): "R"}),
            (4, 74.7, 314.7, {5: "neutral", 6: "Y", 4: "M", 7: "C"}), (3, 362.6, 368.1, {4: "B", 3: "G", 5: "R"}), log_h=(-4, 0)),
        "ektachrome-e100s": film(
            "Ektachrome E100S", "E-164, June 2003", 10, (5, 88.5, 137.8, {0: "B", 1: "G", 2: "R"}), (6, 74.7, 102.8, {92: "B", 93: "G", 94: "R"}),
            (6, 74.8, 346.3, {95: "neutral", 98: "Y", 96: "M", 97: "C"}), (5, 227.8, 450.4, {7: "B", 8: "G", 6: "R"})),
        "ektachrome-e100sw": film(
            "Ektachrome E100SW", "E-164, June 2003", 10, (5, 368.2, 135.1, {4: "B", 3: "G", 5: "R"}), (6, 74.7, 102.8, {92: "B", 93: "G", 94: "R"}),
            (6, 74.8, 346.3, {95: "neutral", 98: "Y", 96: "M", 97: "C"}), (5, 227.8, 450.4, {7: "B", 8: "G", 6: "R"})),
        "elite-chrome-160t": film(
            "Elite Chrome 160T", "E-154, January 1998", 13, (3, 364.0, 334.9, {1: "B", 2: "G", 0: "R"}), (4, 73.1, 305.2, {2: "B", 1: "G", 3: "R"}),
            (4, 352.2, 55.3, {6: "neutral", 5: "Y", 7: "M", 4: "C"}), (4, 73.9, 65.8, {0: "all"}), light="3200 K"),
    }


# Compared and left out, because their charts are those of another film: Elite Chrome 200 (E-148E) = E200, Elite Chrome Extra Color 100 (E-126E) = E100VS,
# Elite Chrome 100 (E-7014E) = E100G moved by 0.15 log H, Ektachrome 64T EPY (E-130) = the cine film 7280, Kodachrome 25, 64 and 200 of 1998 (E-88) = E-55


def slide(stem, name, iso, sheet, **more):
    return {"id": f"{stem}-style", "name": f"{name} style", "box_iso": iso, "sheet": sheet, "maker": "Kodak", **more}


REVERSAL = {
    "ektachrome-e100vs": slide("ektachrome-e100vs", "Ektachrome E100VS / Elite Chrome Extra Color 100", 100, "E-163 (2005)"),
    "ektachrome-p1600": slide("ektachrome-p1600", "Ektachrome P1600", 1600, "E-147 (2007)", grain=1.5, hits=10),
    "ektachrome-e200": slide("ektachrome-e200", "Ektachrome E200 / Elite Chrome 200", 200, "E-28 (2005)"),
    "ektachrome-64": slide("ektachrome-64-epr", "Ektachrome 64 EPR", 64, "E-8 (2005)"),
    "ektachrome-e100g": slide("ektachrome-e100g", "Ektachrome E100G / Elite Chrome 100", 100, "E-4024 (2005)"),
    "ektachrome-e100gx": slide("ektachrome-e100gx", "Ektachrome E100GX", 100, "E-4024 (2005)"),
    "ektachrome-320t": slide("ektachrome-320t", "Ektachrome 320T", 320, "E-145 (2007)", balance="tungsten"),
    "ektachrome-100": slide("ektachrome-100-epn", "Ektachrome 100 EPN", 100, "E-27 (2007)"),
    "ektachrome-100-plus": slide("ektachrome-100-plus", "Ektachrome 100 Plus EPP", 100, "E-113 (2007)"),
    "ektachrome-160t": slide("ektachrome-160t", "Ektachrome 160T", 160, "E-144 (2007)", balance="tungsten"),
    "ektachrome-400x": slide("ektachrome-400x", "Ektachrome 400X", 400, "E-161 (2005)"),
    "elite-chrome-400": slide("elite-chrome-400", "Elite Chrome 400", 400, "E-149 (1998)"),
    "ektachrome-e100s": slide("ektachrome-e100s", "Ektachrome E100S", 100, "E-164 (2003)"),
    "ektachrome-e100sw": slide("ektachrome-e100sw", "Ektachrome E100SW", 100, "E-164 (2003)"),
    "elite-chrome-160t": slide("elite-chrome-160t", "Elite Chrome 160T", 160, "E-154 (1998)", balance="tungsten"),
}

LOG_H_SHIFT = {"Kodak Ektachrome 160T (EPT)": 0.20}  # its chart would make it ISO 254 instead of 160

# So that a grey card in daylight comes out neutral through the whole simulation, as T64's does
DAYLIGHT_FILTER = {"ektachrome-320t": [1.14, -1.58], "ektachrome-160t": [1.11, -1.75], "elite-chrome-160t": [0.66, -1.64]}

# speed: the sheets' own curves give about 310, 320 and 1250.  edge: the developer's exhaustion alone makes a little more edge effect than these curves, which show none.
# d_max: P1600's chart is for a push of two stops, which lowers the maximum density
OFF = {"ektachrome-400x": {"speed": 0.23, "edge": 0.055}, "elite-chrome-400": {"speed": 0.2, "edge": 0.055}, "ektachrome-p1600": {"speed": 0.23, "d_max": 2.2, "tone": 0.085}}
