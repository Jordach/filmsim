"""Papers for prints, colour and B&W.  Only their sheets: ``make_paper_stocks.py`` makes the presets."""

from __future__ import annotations

import numpy as np



def kodak(t, film, source, tone, sens, dyes, process="RA-4", notes="") -> dict:
    """One of Kodak's colour papers.  ``tone``, ``sens``, ``dyes``: what differs from sheet to sheet (page, frame, scales, curves)."""
    return {
        "film": f"Kodak {film}", "source": f"Kodak publication {source}", "process": process, **({"notes": notes} if notes else {}),
        "charts": {
            "tone": {"kind": "log H (lux·s) → Status A reflection density", "x": (-3, 0), "y": (0, 3), "at": t.PAPER_LOG_H} | tone,
            "log_sensitivity": t.SENS | {"y": (-2, 2), "at": np.arange(380, 746, 5)} | sens,
            "dyes": {"kind": "nm → spectral density of each dye", "x": (400, 700), "y": (0, 2.5), "at": np.arange(400, 701, 5)} | dyes,
        },
    }


def kodak_sheets(t) -> dict:
    long = {"at": np.round(np.arange(-3.0, 1.01, 0.05), 3)}
    endura = {  # one chart for both of E-4021's papers
        "sens": {"page": 10, "frame": (74.1, 369.2, 274.6, 520.7), "curves": {98: "B", (96, 97): "G", 95: "R"}},
        "dyes": {"page": 10, "frame": (74.8, 105.7, 259.1, 301.0), "x": (350, 700), "curves": {92: "Y", 93: "M", 94: "C"}},
        "notes": "One chart of sensitivities and one of dyes for Portra Endura and Supra Endura. ",
    }
    iii = "The sensitivity and dye charts are the same in the sheets of Portra III, Supra III, Ultra III and Color Metallic. "
    relative = "The tone chart's exposures are relative: its axis says lux-seconds, but runs from 0 to 4. "
    return {
        "ultra-endura": kodak(
            t, "Professional Ultra Endura Paper", "E-4020, July 2003",
            {"page": 7, "frame": (97.8, 84.0, 283.0, 267.9), "curves": {0: "R", (1, 2): "G", 3: "B"}},
            {"page": 7, "frame": (362.7, 53.0, 563.2, 204.5), "curves": {(16, 17): "B", (18, 19): "G", (20, 21): "R"}},
            {"page": 7, "frame": (95.8, 339.6, 279.5, 523.1), "x": (350, 700), "curves": {(5, 6): "Y", tuple(range(7, 15)): "M", 15: "C"}}),
        "portra-endura": kodak(
            t, "Professional Portra Endura Paper", "E-4021, October 2003",
            {"page": 9, "frame": (362.6, 172.4, 547.1, 356.9), "curves": {2: "R", 0: "G", 1: "B"}}, **endura),
        "supra-endura": kodak(
            t, "Professional Supra Endura Paper", "E-4021, October 2003",
            {"page": 9, "frame": (362.6, 425.4, 547.1, 609.9), "curves": {4: "R", 5: "G", 3: "B"}}, **endura),
        "endura-metallic": kodak(
            t, "Professional Endura Metallic Paper", "E-4028, June 2003",
            long | {"page": 7, "frame": (369.8, 256.1, 554.2, 440.6), "x": (-3, 1), "y": (0, 4), "curves": {1: "R", 0: "G", 2: "B"}},
            {"page": 8, "frame": (74.5, 109.7, 275.1, 261.2), "curves": {tuple(range(155, 179)): "B", tuple(range(127, 155)): "G", tuple(range(92, 127)): "R"}},
            {"page": 7, "frame": (368.7, 492.7, 553.0, 676.8), "curves": {4: "Y", 5: "M", 3: "C"}}),
        "portra-iii": kodak(
            t, "Professional Portra III Paper", "E-140, July 2002",
            {"page": 5, "frame": (86.7, 57.5, 271.2, 242.0), "curves": {0: "R", 2: "G", 1: "B"}},
            {"page": 5, "frame": (362.8, 57.1, 563.3, 208.6), "curves": {(5, 6): "B", 4: "G", 3: "R"}},
            {"page": 5, "frame": (224.9, 304.3, 409.2, 488.7), "curves": {7: "Y", 8: "M", 9: "C"}}, notes=iii),
        "supra-iii": kodak(
            t, "Professional Supra III Paper", "E-141, July 2002",
            {"page": 6, "frame": (86.7, 79.5, 271.2, 264.0), "curves": {2: "R", 0: "G", 1: "B"}},
            {"page": 6, "frame": (224.7, 335.1, 425.3, 486.6), "curves": {(8, 9): "B", 7: "G", 6: "R"}},
            {"page": 6, "frame": (362.9, 57.5, 547.2, 241.8), "curves": {3: "Y", 4: "M", 5: "C"}}, notes=iii),
        "ultra-iii": kodak(
            t, "Professional Ultra III Paper", "E-142, January 2003",
            long | {"page": 6, "frame": (67.2, 73.3, 251.7, 257.8), "x": (-3, 1), "y": (0, 4), "curves": {2: "R", 1: "G", 0: "B"}},
            {"page": 6, "frame": (212.7, 342.5, 413.2, 494.0), "curves": {(8, 9): "B", 7: "G", 6: "R"}},
            {"page": 6, "frame": (350.8, 72.3, 535.1, 256.7), "curves": {3: "Y", 4: "M", 5: "C"}}, notes=iii),
        "color-metallic": kodak(
            t, "Professional Color Metallic Paper", "E-4005, April 2003",
            long | {"page": 5, "frame": (362.6, 197.3, 547.1, 381.8), "x": (-3, 1), "y": (0, 4), "curves": {0: "R", 2: "G", 1: "B"}},
            {"page": 6, "frame": (74.7, 111.3, 275.2, 262.8), "curves": {(94, 95): "B", 93: "G", 92: "R"}},
            {"page": 5, "frame": (362.8, 453.3, 547.1, 637.7), "curves": {3: "Y", 4: "M", 5: "C"}}, notes=iii),
        "royal-vii": kodak(
            t, "Ektacolor Royal VII Paper", "E-23, July 2003",
            {"page": 5, "frame": (86.6, 76.7, 270.9, 261.2), "x": (0, 4), "y": (0, 4), "at": np.round(np.arange(0, 4.01, 0.05), 3), "curves": {4: "R", 2: "G", 3: "B"}},
            {"page": 5, "frame": (224.7, 330.5, 425.1, 482.0), "curves": {9: "B", 8: "G", 10: "R"}},
            {"page": 5, "frame": (362.9, 76.9, 547.0, 261.3), "y": (0, 1.4), "curves": {6: "Y", 7: "M", 5: "C"}}, notes=relative),
        "edge-7": kodak(
            t, "Ektacolor Edge 7 Paper", "E-19, July 2003",
            {"page": 5, "frame": (86.6, 76.7, 270.9, 261.2), "x": (0, 4), "y": (0, 4), "at": np.round(np.arange(0, 4.01, 0.05), 3), "curves": {0: "R", 2: "G", 1: "B"}},
            {"page": 5, "frame": (224.7, 330.5, 425.1, 482.0), "curves": {9: "B", 10: "G", 8: "R"}},
            {"page": 5, "frame": (362.9, 76.9, 547.0, 261.3), "y": (0, 1.4), "curves": {6: "Y", 5: "M", 7: "C"}}, notes=relative),
        "royal-generations": kodak(
            t, "Royal Generations Paper", "E-7009, September 2002",
            long | {"page": 5, "frame": (86.9, 86.3, 262.1, 261.9), "x": (-4, 1), "y": (0, 4), "curves": {6: "R", (4, 5): "G", (2, 3): "B"}},
            {"page": 5, "frame": (227.9, 381.5, 428.4, 533.0), "curves": {18: "B", 19: "G", 20: "R"}},
            {"page": 5, "frame": (373.6, 83.8, 557.8, 263.8), "y": (0, 1.4), "curves": {(9, 10): "Y", (16, 17): "M", (14, 15): "C"}}),
        "edge-generations": kodak(
            t, "Edge Generations Paper", "E-7010, September 2002",
            long | {"page": 5, "frame": (92.3, 84.5, 279.5, 266.8), "x": (-4, 1), "y": (0, 4), "curves": {0: "R", 5: "G", 4: "B"}},
            {"page": 5, "frame": (227.9, 350.7, 428.4, 502.2), "curves": {11: "B", 12: "G", 13: "R"}},
            {"page": 5, "frame": (370.4, 81.6, 554.6, 266.1), "y": (0, 1.4), "curves": {(7, 6): "M", 8: "C", (9, 10): "Y"}}),
        "digital-iii": kodak(
            t, "Professional Digital III Color Paper", "E-2446, May 2003",
            {"page": 4, "frame": (74.6, 127.4, 259.1, 311.9), "x": (-4, 2), "curves": {24: "R", 25: "G", 23: "B"}},
            {"page": 4, "frame": (357.1, 104.3, 557.6, 255.8), "curves": {29: "B", 30: "G", 31: "R"}},
            {"page": 4, "frame": (74.8, 373.4, 259.1, 557.7), "x": (250, 750), "curves": {26: "Y", 28: "M", 27: "C"}},
            notes="The tone curves are for an exposure of 1000 nanoseconds. "),
        "digital-2976": kodak(
            t, "Professional Digital Paper, Type 2976", "E-118, April 1997",
            {"page": 3, "frame": (86.7, 75.4, 287.2, 259.9), "x": (-4, -4 + 200.5 / 46.12), "y": (0, 4), "curves": {2: "R", 0: "G", 1: "B"}},
            {"page": 3, "frame": (224.7, 329.9, 425.1, 481.4), "curves": {7: "B", 8: "G", 6: "R"}},
            {"page": 3, "frame": (364.5, 53.4, 561.2, 237.7), "x": (380, 700), "curves": {3: "Y", 4: "M", 5: "C"}},
            notes="The tone curves are for lasers of 477, 543 and 690 nm and 1 microsecond, each with its own exposures. "),
        "radiance-iii": kodak(
            t, "Ektachrome Radiance III Copy Paper", "E-2410, February 2003",
            {"page": 3, "frame": (362.6, 79.5, 547.1, 264.0), "x": (0, 4), "y": (0, 4), "at": np.round(np.arange(0, 4.01, 0.05), 3), "curves": {0: "R", 2: "G", 1: "B"}},
            {"page": 4, "frame": (74.7, 56.3, 275.2, 207.8), "y": (-3, 1), "curves": {1: "B", 0: "G", 2: "R"}},
            {"page": 3, "frame": (362.8, 325.5, 547.1, 509.9), "curves": {3: "Y", 5: "M", 4: "C"}}, process="R-3", notes=relative),
        "radiance-iii-hc": kodak(
            t, "Ektachrome Radiance III HC Copy Paper", "E-2411, February 2003",
            {"page": 4, "frame": (73.6, 79.3, 258.1, 263.8), "x": (0, 4), "y": (0, 4), "at": np.round(np.arange(0, 4.01, 0.05), 3), "curves": {2: "R", 0: "G", 1: "B"}},
            {"page": 4, "frame": (211.9, 355.7, 412.4, 507.2), "curves": {7: "B", 8: "G", 6: "R"}},
            {"page": 4, "frame": (350.8, 78.5, 535.1, 262.9), "curves": {4: "Y", 5: "M", 3: "C"}}, process="R-3", notes=relative),
    }


def from_below(points, shift, height, scale=1.0) -> tuple:
    """The sheet stores its charts upside down: points read there → pixels of the page as it is rendered.  ``scale``: of the picture they were read from."""
    return tuple((round(x / scale + shift, 1), round(height - y / scale, 1)) for x, y in points)


def ilfochrome(t) -> dict:
    def chart(kind, clip, shift, height, x, y, at, scale, curves):
        return {"kind": kind, "page": clip[0], "grid": 0, "clip": clip[1:], "snap": (4, 9), "dark": True, "at": at,
                "x_ticks": tuple((round(p / scale + shift, 1), v) for p, v in x), "y_ticks": tuple((round(height - p / scale, 1), v) for p, v in y),
                "images": {k: (0, from_below(v, shift, height, scale)) for k, v in curves.items()}}

    return {"ilfochrome": {
        "film": "Ilford Ilfochrome Micrographic, Type P", "source": "Ilford, Ilfochrome Micrographic technical information, undated", "process": "P-5",
        "speed_asa_3200k": [0.4, 0.8], "granularity": {"rms_x1000": 9},
        "notes": "A film on a clear base. Exposures are relative. The sensitivities were measured with light source A and its energy isn't taken out. "
                 "Where the tone curves of two layers run into one line, which is which is a guess; they are then less than 0.04 apart. ",
        "charts": {
            "tone": chart("relative log H (tungsten) → Status A density", (14, 101, 462, 377, 726, 300), 0.8, 1096.8,
                          ((155.5, 0), (465.6, 1), (781.6, 2), (1093.6, 3)), ((118.4, 0), (436.8, 1), (752, 2), (1065.6, 3)), np.round(np.arange(0.05, 3.0, 0.05), 3), 1.0, {
                "R": ((160, 724), (250, 724), (310, 723), (350, 718), (400, 707), (450, 689), (500, 661), (550, 614), (600, 545), (650, 468), (700, 393), (720, 363), (740, 333), (760, 306),
                      (780, 276), (800, 247), (820, 220), (840, 200), (860, 184), (880, 170), (900, 159), (920, 151), (940, 146), (960, 144), (1050, 137), (1090, 137)),
                "G": ((160, 822), (250, 816), (350, 802), (380, 795), (400, 789), (420, 780), (440, 771), (460, 760), (480, 747), (500, 731), (520, 709), (540, 687), (560, 659), (580, 628),
                      (600, 596), (620, 562), (650, 506), (700, 422), (740, 353), (760, 323), (780, 289), (800, 255), (820, 223), (840, 192), (860, 173), (880, 158), (900, 145), (920, 137),
                      (940, 132), (960, 130), (1090, 131)),
                "B": ((160, 838), (250, 830), (350, 817), (380, 809), (400, 803), (420, 795), (440, 783), (460, 767), (480, 750), (500, 731), (520, 709), (540, 684), (560, 653), (580, 620),
                      (600, 588), (620, 554), (650, 500), (700, 418), (740, 345), (760, 308), (780, 270), (800, 236), (820, 206), (840, 181), (860, 161), (880, 144), (900, 134), (920, 130),
                      (960, 129), (1090, 129))}),
            "log_sensitivity": chart("nm → relative log10 sensitivity to light source A", (15, 88, 178, 401, 397, 300), 2.9, 911.7,
                                     ((178, 400), (595, 500), (1014, 600), (1432, 700)), ((127, 0), (370, 1), (610, 2), (851, 3)), np.arange(400, 681, 5), 1.2, {
                "B": ((181, 408), (200, 452), (240, 521), (300, 574), (340, 592), (362, 596), (390, 592), (420, 574), (440, 544), (480, 447), (540, 310), (600, 180), (620, 152), (645, 130)),
                "G": ((439, 130), (480, 185), (520, 270), (540, 330), (553, 385), (575, 470), (600, 540), (620, 572), (640, 584), (660, 586), (685, 590), (700, 600), (720, 630), (750, 695),
                      (780, 745), (797, 778), (806, 786), (815, 780), (825, 722), (840, 600), (860, 440), (880, 280), (890, 225), (905, 178), (920, 145), (932, 130)),
                "R": ((937, 130), (980, 190), (1020, 258), (1045, 303), (1060, 317), (1085, 325), (1110, 333), (1140, 365), (1170, 420), (1200, 510), (1214, 577), (1225, 592), (1240, 588),
                      (1267, 545), (1280, 430), (1290, 300), (1300, 205), (1310, 175), (1325, 145), (1346, 125))}),
            "dyes": chart("nm → spectral density of each dye, at a peak of 1", (15, 87, 532, 399, 757, 300), 0.8, 937.3,
                          ((170, 400), (588, 500), (1006, 600), (1424, 700)), ((127, 0), (547, 0.5), (965, 1)), np.arange(400, 721, 5), 1.2, {
                "Y": ((178, 815), (200, 880), (220, 925), (240, 944), (275, 954), (310, 945), (340, 915), (365, 840), (420, 700), (480, 580), (515, 490), (535, 420), (553, 360), (575, 300),
                      (600, 255), (640, 205), (680, 172), (720, 150), (780, 134), (850, 129), (925, 124)),
                "M": ((175, 365), (200, 325), (240, 296), (300, 280), (340, 283), (420, 320), (480, 373), (540, 450), (600, 545), (660, 660), (695, 740), (720, 785), (745, 820), (800, 862),
                      (840, 900), (870, 940), (890, 956), (905, 945), (920, 880), (940, 785), (960, 680), (985, 530), (1000, 425), (1020, 320), (1040, 260), (1070, 205), (1110, 167),
                      (1140, 153), (1200, 135), (1268, 122)),
                "C": ((175, 220), (240, 195), (300, 180), (380, 172), (440, 176), (480, 183), (540, 202), (615, 235), (680, 270), (740, 310), (790, 355), (840, 425), (900, 533), (930, 585),
                      (970, 635), (1020, 705), (1060, 785), (1090, 860), (1120, 925), (1150, 955), (1170, 950), (1200, 885), (1230, 825), (1258, 804), (1280, 820), (1320, 880), (1345, 920),
                      (1362, 930), (1380, 920), (1410, 840), (1440, 700), (1460, 570), (1480, 480), (1500, 400), (1514, 358))}),
        }}}


def sheets(t) -> dict:
    return kodak_sheets(t) | ilfochrome(t)
