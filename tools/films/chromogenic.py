"""B&W films whose image is dye, for C-41: Kodak's and Ilford's.  Made by ``make_chromogenic_stocks.py``."""

from __future__ import annotations

import numpy as np


def sheets(t) -> dict:
    def px(points, x0, y0, k):
        return [(round((x - x0) * k, 2), round((y - y0) * k, 2)) for x, y in points]

    tone = px([(80, 549), (170, 548), (236, 541), (285, 527), (330, 503), (380, 466), (422, 431), (470, 397), (518, 366), (565, 339), (611, 318), (660, 299),
               (704, 282), (755, 267), (801, 255), (840, 248), (878, 246)], 18.33, 18.33, 0.2909)
    strip = px([(62, 443), (100, 379), (135, 322), (160, 291), (177, 276), (210, 260), (260, 247), (304, 240), (350, 239), (390, 243), (431, 251), (465, 247),
                (500, 234), (558, 211), (590, 202), (618, 200), (645, 204), (670, 213), (700, 219), (725, 216), (750, 211), (764, 219), (775, 248), (790, 308),
                (812, 400), (828, 443)], 17.4, 36.2, 0.4526)
    return {
        "t400cn": {
            "film": "Kodak Professional T400 CN", "source": "Kodak publication F-2350", "process": "C-41",
            "granularity": {"rms_x1000": 9, "net_density": 1.0, "aperture_um": 48},
            "charts": {
                "tone": t.TONE | {"page": 6, "frame": (74.6, 224.4, 259.1, 408.9), "x": (-3.434, 0.568), "y": (0, 4), "at": np.round(np.arange(-3.4, 0.551, 0.05), 3),
                                  "curves": {0: "R", 1: "B", 2: "G"}},
                "log_sensitivity": t.SENS | {"page": 6, "frame": (74.7, 469.4, 275.2, 620.8), "x": (250, 750), "y": (0, 4), "at": np.arange(400, 651, 5),
                                             "curves": {3: "film"}},
                "dyes": t.DYES | {"page": 6, "frame": (350.8, 57.4, 535.1, 241.7), "x": (400, 700), "y": (0, 2.5), "at": np.arange(400, 701, 5),
                                  "curves": {4: "d_min", 5: "midscale"}},
            },
        },
        "bw400cn": {
            "film": "Kodak Professional BW400CN", "source": "Kodak publication F-4036, January 2004", "process": "C-41",
            "charts": {
                "tone": t.TONE | {"page": 5, "frame": (369.7, 82.2, 554.1, 266.7), "x": (-4, 1), "y": (0, 4), "at": np.round(np.arange(-3.45, 0.561, 0.05), 3),
                                  "curves": {0: "B", 1: "G", (2, 3): "R"}},
                "log_sensitivity": t.SENS | {"page": 5, "frame": (363.0, 344.5, 563.5, 495.6), "x": (250, 750), "y": (0, 4), "at": np.arange(390, 651, 5),
                                             "curves": {tuple(range(4, 30)): "film"}},
                "dyes": t.DYES | {"page": 6, "frame": (82.4, 110.5, 267.0, 294.8), "x": (400, 700), "y": (0, 2.5), "at": np.arange(400, 701, 5),
                                  "curves": {67: "midscale", 68: "d_min"}},
                "mtf": t.MTF | {"page": 6, "frame": (72.9, 375.7, 275.4, 528.8), "curves": {71: "G", 70: "B", (72, 73): "R"}},
            },
        },
        "xp2-super": {
            "film": "Ilford XP2 Super", "source": "Harman datasheet, November 2018", "process": "C-41",
            "charts": {
                "tone": {"kind": "relative log H → diffuse density", "page": 3, "at": np.round(np.arange(0.25, 4.41, 0.05), 3), "grid": 0, "snap": (2, 4), "dark": True,
                         "x_ticks": t.ticks(63.3, 117.6, 172.4, 227.7, values=(1, 2, 3, 4)), "y_ticks": t.ticks(60.8, 114.7, 168.8, values=(2, 1, 0)),
                         "images": {"film": (0, tone)}},
                "log_sensitivity": {"kind": "nm → log10 sensitivity to 2856 K light", "page": 2, "at": np.arange(360, 656, 5), "grid": 0, "snap": (3, 5), "dark": True,
                                    "x_ticks": t.ticks(72.2, 129.7, 187.2, 244.7, 301.7, 359.6, values=(400, 450, 500, 550, 600, 650)),
                                    "y_ticks": t.ticks(72.3, 128.9, values=(1.0, 0.5)), "images": {"film": (0, strip)}},
            },
        },
    }
