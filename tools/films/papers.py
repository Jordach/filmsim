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


MULTIGRADE_DEV = "Multigrade developer 1+9, {} min, 20 °C"
SPECTROGRAM = "The spectrogram's height has no scale: a decade is taken to be as high as 98 nm are wide, as in Ilford's film sheets. "


def ilford_bw(t) -> dict:
    def tone(page, frame, curves, start, end, x=(0, 4.5)):
        return {"kind": "relative log H → reflection density", "page": page, "frame": frame, "x": x, "y": (0, 2.5), "at": np.round(np.arange(start, end, 0.05), 3), "curves": curves}

    def wedge(page, nm400, nm500, bottom, at, curves, kelvin=2850):
        decade = 0.98 * (nm500 - nm400)
        return {"kind": f"nm → relative log10 sensitivity to {kelvin} K light", "page": page, "at": np.arange(*at, 5), "x_ticks": ((nm400, 400), (nm500, 500)),
                "y_ticks": ((bottom, 0), (bottom - decade, 1)), **curves}

    def pixels(k, **names):
        """Points read off the picture: column → height of each curve's middle."""
        return {"images": {n: (k, tuple(v)) for n, v in names.items()}}

    toe = ((30, 355), (150, 354.5), (215, 354.5))
    hard = ((30, 355), (200, 355), (279, 355))
    top = ((455, 85.5), (479, 84.5), (515, 84), (551, 83.5))
    return {
        "multigrade-fb-classic": {
            "film": "Ilford Multigrade FB Classic", "source": "Harman technology, Multigrade FB Classic technical information, October 2013", "process": MULTIGRADE_DEV.format(2),
            "iso_range": {"00": 170, "0": 140, "1": 110, "2": 95, "3": 80, "4": 60, "5": 50, "none": 95},
            "iso_speed": {"00": 230, "0": 230, "1": 230, "2": 230, "3": 230, "4": 210, "5": 210, "none": 500},
            "notes": SPECTROGRAM,
            "charts": {"tone": tone(2, (345.7, 120.4, 526.7, 212.2), {1: "00", 4: "0", 7: "1", 10: "2", 11: "3"}, 0.1, 2.46, (0, 2.5)),
                       "tone_hard": tone(2, (345.5, 283.6, 526.6, 375.4), {12: "4", 13: "5"}, 0.1, 2.46, (0, 2.5)),
                       "spectrogram": wedge(1, 379.5, 424.1, 319.7, (360, 551), {"curves": {(1, 2, 3, 4, 5, 6): "unnamed"}}, 2856)}},
        "multigrade-warmtone": {
            "film": "Ilford Multigrade RC Warmtone", "source": "Ilford fact sheet Multigrade RC Warmtone, December 2001", "process": MULTIGRADE_DEV.format(1),
            "iso_range": {"00": 190, "0": 160, "1": 130, "2": 110, "3": 90, "4": 70, "5": 50, "none": 110},
            "iso_speed": {"00": 125, "0": 125, "1": 125, "2": 125, "3": 125, "4": 64, "5": 64, "none": 250},
            "notes": "The sheet Multigrade FB Warmtone of July 2018 has nearly the same curves, and the same picture of them as the RC sheet of October 2020. " + SPECTROGRAM,
            "charts": {"tone": tone(2, (327.0, 89.6, 511.2, 191.6), {13: "00", 14: "0", 15: "1", 16: "2", 17: "3"}, 1.35, 4.11),
                       "tone_hard": tone(2, (327.2, 233.6, 511.3, 335.6), {43: "4", 44: "5"}, 1.7, 4.01),
                       "spectrogram": wedge(1, 353.2, 405.9, 345.4, (380, 551), {"curves": {31: "unnamed"}})}},
        "multigrade-cooltone": {
            "film": "Ilford Multigrade RC Cooltone", "source": "Ilford fact sheet Multigrade RC Cooltone, December 2001", "process": MULTIGRADE_DEV.format(2),
            "iso_range": {"00": 180, "0": 160, "1": 120, "2": 100, "3": 80, "4": 60, "5": 50, "none": 100},
            "iso_speed": {"00": 200, "0": 200, "1": 200, "2": 200, "3": 200, "4": 100, "5": 100, "none": 500},
            "notes": SPECTROGRAM,
            "charts": {"tone": tone(2, (328.2, 89.6, 512.4, 191.7), {16: "00", 24: "0", 15: "1", 14: "2", 13: "3"}, 1.4, 4.11),
                       "tone_hard": tone(2, (328.2, 234.5, 512.4, 336.5), {41: "4", 40: "5"}, 1.6, 4.06),
                       "spectrogram": wedge(1, 353.5, 406.2, 346.2, (380, 561), {"curves": {31: "unnamed"}})}},
        "multigrade-rc-deluxe": {
            "film": "Ilford Multigrade RC Deluxe (2020)", "source": "Harman technology, Multigrade RC Deluxe and Portfolio technical information, March 2020", "process": MULTIGRADE_DEV.format(1),
            "iso_range": {"00": 160, "0": 130, "1": 110, "2": 90, "3": 70, "4": 60, "5": 50, "none": 90},
            "iso_speed": {"00": 240, "0": 240, "1": 240, "2": 240, "3": 240, "4": 220, "5": 220, "none": 500},
            "notes": "The sheet of October 2020 has the same curves, for RC Portfolio too. In the toe the curves run together: their order is taken from where they part. " + SPECTROGRAM,
            "charts": {
                "tone": {"kind": "relative log H → reflection density", "page": 3, "grid": 2, "snap": (2, 4), "dark": True, "at": np.round(np.arange(1.2, 4.03, 0.05), 3),
                         "x_ticks": ((28.9, 0), (544.5, 4)), "y_ticks": ((363.2, 0), (96.3, 2)), **pixels(2,
                    **{"00": (*toe, (239, 350), (251, 341), (263, 329), (275, 314), (287, 299), (299, 285.5), (311, 271), (323, 256.5), (335, 242.5), (347, 228.5), (359, 213.5), (371, 198.5), (383, 183.5), (395, 167),
                              (407, 151.5), (419, 136.5), (431, 123), (443, 112), (455, 102.5), (467, 96), (479, 90), (491, 87), (515, 84), (551, 83.5)),
                       "0": (*toe, (239, 351), (251, 343), (263, 331.5), (275, 317), (287, 302), (299, 286), (311, 269), (323, 252.5), (335, 236.5), (347, 219), (359, 200), (371, 178.5), (383, 157), (395, 136),
                             (407, 117.5), (419, 103), (431, 94.5), (443, 89.5), (455, 87.5), (467, 86), (491, 85), (515, 84), (551, 83.5)),
                       "1": (*toe, (239, 352), (251, 345), (263, 334), (275, 320), (287, 305), (299, 286.5), (311, 267), (323, 246.5), (335, 223.5), (347, 196), (359, 164), (371, 133), (383, 109.5), (395, 96),
                             (407, 90.5), (419, 87.5), (431, 86.5), *top),
                       "2": (*toe, (239, 353), (251, 350), (263, 340.5), (275, 326), (287, 310), (299, 288), (311, 263), (323, 237), (335, 202.5), (347, 161), (359, 124.5), (371, 102.5), (383, 94), (395, 89.5),
                             (407, 88), (431, 86), *top),
                       "3": (*toe, (239, 354), (251, 352), (263, 346), (275, 333), (287, 314), (299, 289), (311, 255.5), (323, 213.5), (335, 165), (347, 124.5), (359, 101), (371, 91.5), (383, 88.5), (395, 87),
                             (407, 86), *top)})},
                "tone_hard": {"kind": "relative log H → reflection density", "page": 3, "grid": 3, "snap": (2, 4), "dark": True, "at": np.round(np.arange(1.7, 4.03, 0.05), 3),
                              "x_ticks": ((28.9, 0), (544.5, 4)), "y_ticks": ((363.2, 0), (96.3, 2)), **pixels(3,
                    **{"4": (*hard, (287, 354.5), (295, 350), (303, 342.5), (311, 329.5), (319, 309.5), (327, 282), (335, 248.5), (343, 210.5), (351, 171.5), (359, 138.5), (367, 116.5), (375, 102), (383, 94.5),
                             (391, 91), (399, 89), (407, 87.5), (431, 86.5), *top),
                       "5": (*hard, (287, 355), (295, 354), (303, 352), (311, 345), (319, 330), (327, 305), (335, 271.5), (343, 233), (351, 191), (359, 151.5), (367, 122.5), (375, 106), (383, 96.5), (391, 92),
                             (399, 89.5), (407, 88), (431, 86.5), *top)})},
                "spectrogram": wedge(2, 73.1, 201.9, 199, (380, 551), {"grid": 0, "snap": (3, 5), "dark": True, **pixels(0, unnamed=tuple(
                    (round(x / 1.0403, 1), round(y / 1.0403, 1)) for x, y in ((43, 205), (60, 177), (75, 161), (90, 156), (110, 155), (130, 159), (152, 163.5), (170, 158), (190, 142), (222, 134), (236, 112),
                                                                              (243, 109), (251, 115), (262, 146), (270, 182), (277, 206))))})}},
        "galerie": {
            "film": "Ilford Ilfobrom Galerie FB, glossy", "source": "Harman technology, Ilfobrom Galerie FB technical information", "process": "PQ Universal or Multigrade developer 1+9, 2 min, 20 °C",
            "iso_range": {"1": 130, "2": 110, "3": 90, "4": 70}, "iso_speed": {"none": 400},
            "notes": "The curves are named after the paper's grade. The matt paper has the same grades 1 to 3 at a lower black of 1.4. " + SPECTROGRAM,
            "charts": {"tone": tone(2, (326.5, 93.1, 516.9, 198.7), {21: "1", 19: "2", 18: "3", 1: "4"}, 1.5, 3.76),
                       "spectrogram": wedge(1, 352.1, 400.4, 612.4, (360, 496), {"curves": {0: "unnamed"}})}},
        "harman-direct-positive": {
            "film": "Harman Direct Positive Paper", "source": "Harman technology, Direct Positive Paper FB technical information, June 2015", "process": "paper developer", "iso": [1, 3],
            "notes": "A paper for the camera, which gives a positive. Exposures are relative. The chart of sensitivity is taken to be a spectrogram to light of 2850 K, as in Ilford's paper sheets. " + SPECTROGRAM,
            "charts": {"tone": {"kind": "relative log H → reflection density", "page": 1, "frame": (70.1, 579.7, 227.2, 677.3), "x": (0, 4), "y": (0, 3), "at": np.round(np.arange(0.0, 3.11, 0.05), 3), "curves": {0: "print"}},
                       "spectrogram": wedge(1, 361.8, 422.4, 672.4, (370, 651), {"curves": {tuple(range(7, 36)): "unnamed"}})}},
    }


def foma_bw(t) -> dict:
    """Foma's papers; the spectrogram's whole height is taken as 1, as in Foma's film leaflets."""
    def tone(bottom, two, x0, x1, curves, at, page):
        return {"kind": "relative log H → reflection density", "page": page, "x_ticks": (x0, x1), "y_ticks": (bottom, two), "at": np.round(np.arange(*at, 0.05), 3), "curves": curves}

    return {
        "fomatone-mg": {
            "film": "Fomatone MG Classic", "source": "Foma, Fomatone MG Classic leaflet, April 2025", "process": "paper developer", "iso_range": {"0": 120, "1": 105, "2": 90, "3": 75, "4": 65},
            "notes": "The curves are named after the grade: extra soft to hard. The sheet doesn't say which filters made them. Exposures are relative. ",
            "charts": {"tone": tone((467.7, 0), (337.4, 2), (108.5, 1), (239.7, 2.5), {
                                   (182, 184, 185, 187): "0", (66, 67, 68, 70): "1", (62, 61, 60, 59, 58, 57): "2", (71, 72, 74): "3", (190, 192, 193, 194, 195): "4"}, (0.8, 2.66), 2),
                       "spectrogram": {"kind": "nm → relative height (log scale)", "page": 2, "at": np.arange(400, 571, 5), "x_ticks": ((73.7, 400), (181.5, 600)), "y_ticks": ((258.6, 0), (203.5, 1)),
                                       "curves": {(17, 18, 20, 21, 22, 24, 25, 28, 29, 30, 31, 32): "unnamed"}}}},
        "fomaspeed-n": {
            "film": "Fomaspeed N 412", "source": "Foma, Fomaspeed 412 leaflet, July 2002", "process": "Fomatol LQN 1+7, 60 to 90 s, 20 °C", "iso_range": {"N": 80}, "iso_speed": {"none": 400},
            "notes": "One grade, normal. Exposures are relative. ",
            "charts": {"tone": tone((561.3, 0), (449.6, 2), (75.4, 0), (198.4, 1.5), {(20, 21, 22, 23): "N"}, (-0.05, 1.46), 1),
                       "spectrogram": {"kind": "nm → relative height (log scale)", "page": 1, "at": np.arange(360, 521, 5), "x_ticks": ((80.1, 400), (188.9, 600)), "y_ticks": ((386.2, 0), (331.5, 1)),
                                       "curves": {(53, 54, 55, 56): "unnamed"}}}},
    }


def cinema(t) -> dict:
    """Films that a cinema's print is made on: made as papers are, but clear."""
    at = {"at": np.round(np.arange(-1.0, 2.61, 0.05), 3)}
    return {
        "kodak-2383": kodak(
            t, "Vision Color Print Film 2383 / 3383", "H-1-2383t", at | {"page": 5, "frame": (96.4, 82.5, 280.8, 267.1), "x": (-3, 3), "y": (0, 6), "curves": {1: "R", 2: "G", 4: "B"}},
            {"page": 6, "frame": (74.8, 67.5, 275.2, 219.0), "y": (-3, 1), "curves": {6: "B", 4: "G", 1: "R"}},
            {"page": 6, "frame": (357.7, 61.7, 541.9, 246.1), "x": (250, 750), "y": (0, 1.4), "curves": {13: "Y", (11, 12): "M", 10: "C"}}, process="ECP-2D"),
        "kodak-2393": kodak(
            t, "Vision Premier Color Print Film 2393", "H-1-2393t", at | {"page": 5, "frame": (185.6, 109.4, 369.9, 293.9), "x": (-1, 3), "y": (0, 6), "curves": {1: "R", 0: "G", 2: "B"}},
            {"page": 5, "frame": (185.6, 422.4, 385.9, 573.8), "y": (-3, 1), "curves": {3: "B", 5: "G", 4: "R"}},
            {"page": 5, "frame": (452.7, 461.4, 636.9, 645.7), "x": (350, 750), "y": (0, 1.4), "curves": {13: "Y", 15: "M", 14: "C"}}, process="ECP-2B"),
    }


def sheets(t) -> dict:
    return kodak_sheets(t) | cinema(t) | ilfochrome(t) | ilford_bw(t) | foma_bw(t)
