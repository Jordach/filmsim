"""Konica's films: Centuria Super, VX, Impresa and Professional negatives, the Chrome slides, and Infrared 750.

Nearly all of the sheets share one layout.  None has a date of its own, and all exposures are taken as relative for the negatives.
"""

from __future__ import annotations

import numpy as np

NM = (400, 500, 600, 700)
C41_NOTES = ("The sensitivity chart gives no scale in lux·s, only the size of a factor of 10. One MTF curve, measured through a visual filter, stands for the whole film. "
             "The process on the charts is CNK-4, which is Konica's name for C-41. ")
SLIDE_NOTES = ("The sensitivity chart gives no scale in lux·s, only the size of a factor of 10. One MTF curve, measured through a visual filter, stands for the whole film. "
               "The dye chart shows each dye on its own, at a peak of 1. The process on the charts is CRK-2, which is Konica's name for E-6. ")
FREQ, RESPONSE = (1, 5, 10, 50, 100), (100, 50, 10, 5)
RMS = {"net_density": 1.0, "aperture_um": 48}


def sheet(film: str, charts: dict, rms: float | None = None, notes: str = "", source: str = "technical data sheet", slide: bool = False) -> dict:
    return {
        "film": f"Konica {film}", "source": f"Konica, {source}", "process": "CRK-2 (E-6)" if slide else "CNK-4 (C-41)",
        **({"granularity": {"rms_x1000": rms} | RMS} if rms else {}), "notes": notes + (SLIDE_NOTES if slide else C41_NOTES), "charts": charts,
    }


def kinds(slide: bool = False) -> dict:
    """What the charts show, and where they are read."""
    return {
        "tone": {"kind": f"log H (lux·s, daylight) → Status {'A' if slide else 'M'} density"},
        "log_sensitivity": {"kind": f"nm → relative log10 1/energy, for a density of 1.0{'' if slide else ' above D-min'}", "at": np.arange(380, 721, 5)},
        "dyes": {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(400, 711, 5)} if slide else {"kind": "nm → diffuse spectral density", "at": np.arange(400, 721, 5)},
        "mtf": {"kind": "cycles/mm → response (%)", "at": np.log10([2.4, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80]), "log": True},
    }


def negative(t, film: str, rms: float | None, tone: tuple, sens: tuple, dye: tuple, mtf: tuple | None, log_h: float = -3.0, top: float = 2.0, notes: str = "", source: str = "technical data sheet") -> dict:
    """A sheet with vector charts.

    ``tone``: page, its first and last vertical line (``log_h`` and 3.5 more), the lines at densities 3 and 0.5, numbers of B, G and R.
    ``sens``: page, the lines at 400 and 600 nm, those a factor of 10 apart (upper first), B, G, R.
    ``dye``: page, the lines at 400 and 700 nm, those at ``top`` and 0, midscale and D-min.  ``mtf``: page, the lines at FREQ and RESPONSE, the curve.
    """
    k = kinds()

    def chart(what: str, page: int, x: tuple, y: tuple, curves: dict) -> dict:
        return k[what] | {"page": page, "x_ticks": x, "y_ticks": y, "curves": curves}

    page, x, y, *n = tone
    charts = {"tone": chart("tone", page, t.ticks(*x, values=(log_h, log_h + 3.5)), t.ticks(*y, values=(3, 0.5)), dict(zip(n, "BGR", strict=True))) | {"at": np.round(np.arange(log_h - 0.5, log_h + 4.01, 0.05), 3)}}
    page, x, y, *n = sens
    charts["log_sensitivity"] = chart("log_sensitivity", page, t.ticks(*x, values=(400, 600)), t.ticks(*y, values=(1, 0)), dict(zip(n, "BGR", strict=True)))
    page, x, y, *n = dye
    charts["dyes"] = chart("dyes", page, t.ticks(*x, values=(400, 700)), t.ticks(*y, values=(top, 0)), dict(zip(n, ("midscale", "d_min"), strict=True)))
    if mtf:
        page, x, y, n = mtf
        charts["mtf"] = chart("mtf", page, t.ticks(*x, values=FREQ, log=True), t.ticks(*y, values=RESPONSE, log=True), {n: "all"})
    return sheet(film, charts, rms, notes, source)


def chrome(t, film: str, tone: tuple, sens: tuple, dye: tuple, mtf: tuple, notes: str = "") -> dict:
    """A slide film.  Where the curves for G and R lie on B's, the sheet draws only B's: see ``whole``."""
    k = kinds(True)
    x, y, curves = tone
    sx, sy, *s = sens
    dx, dy, *d = dye
    mx, my, m = mtf
    return sheet(film, {
        "tone": k["tone"] | {"page": 2, "at": np.round(np.arange(-3.1, 1.01, 0.05), 3), "x_ticks": t.ticks(*x, values=(-3, 0.5)), "y_ticks": t.ticks(*y, values=(3, 0.5)), "curves": curves},
        "log_sensitivity": k["log_sensitivity"] | {"page": 2, "x_ticks": t.ticks(*sx, values=(400, 600)), "y_ticks": t.ticks(*sy, values=(2, 1, 0)), "curves": dict(zip(s, "BGR", strict=True))},
        "dyes": k["dyes"] | {"page": 3, "x_ticks": t.ticks(*dx, values=(400, 700)), "y_ticks": t.ticks(*dy, values=(1.0, 0.2)), "curves": dict(zip(d, "YMC", strict=True))},
        "mtf": k["mtf"] | {"page": 3, "x_ticks": t.ticks(*mx, values=(3, 5, 10, 20, 50), log=True), "y_ticks": t.ticks(*my, values=(100, 50, 20, 10, 5, 3), log=True), "curves": {m: "all"}},
    }, 11, notes, slide=True)


def scan(t, film: str, rms: float | None, clips: tuple, tone: tuple, sens: tuple, dye: tuple, mtf: tuple, snap: tuple, notes: str = "", source: str = "technical data sheet") -> dict:
    """A sheet whose charts are bitmaps.  ``clips``: the two parts of the pages; then (x ticks, y ticks, curves) as in ``trace_images``."""
    return sheet(film, {
        what: kinds()[what] | ({"at": np.round(np.arange(-3.5, 1.01, 0.05), 3)} if what == "tone" else {"at": np.log10([2.6, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 105])} if what == "mtf" else {})
        | {"page": page, "grid": 0, "dark": True, "snap": snap, "clip": clip, "x_ticks": x, "y_ticks": y, "images": {c: (0, pts) for c, pts in curves.items()}}
        for what, (page, clip), (x, y, curves) in (("tone", (2, clips[0]), tone), ("log_sensitivity", (2, clips[0]), sens), ("dyes", (3, clips[1]), dye), ("mtf", (3, clips[1]), mtf))
    }, rms, notes, source)


def impresa(t) -> dict:
    return scan(t, "Impresa 50 Professional", None, ((115, 621, 492, 788, 384), (107, 86, 503, 319, 384)),
                (t.ticks(1119.5, 1311.5, 1503.5, 1693.5, 1885.5, values=(-3, -2, -1, 0, 1)), t.ticks(111.5, 305, 498.5, 689, values=(3, 2, 1, 0)), {
                    "B": [(1200, 560), (1240, 559), (1280, 556), (1312, 549), (1340, 538), (1370, 518), (1407, 490), (1455, 455), (1503, 421), (1550, 384), (1600, 345), (1650, 310), (1693, 277), (1740, 245), (1790, 215), (1840, 191), (1883, 172)],
                    "G": [(1200, 583), (1260, 581), (1312, 577), (1350, 567), (1407, 540), (1455, 514), (1503, 485), (1550, 456), (1600, 425), (1650, 395), (1693, 369), (1740, 342), (1790, 315), (1840, 288), (1883, 264)],
                    "R": [(1200, 652), (1260, 652), (1312, 648), (1360, 640), (1407, 627), (1450, 607), (1503, 576), (1550, 551), (1600, 524), (1650, 497), (1693, 475), (1740, 452), (1790, 429), (1840, 409), (1883, 395)]}),
                (t.ticks(180.5, 442, 703.5, 965, values=NM), t.ticks(279.5, 543, values=(1, 0)), {
                    "B": [(135, 520), (150, 452), (165, 385), (181, 326), (195, 279), (208, 250), (225, 232), (255, 204), (285, 183), (308, 176), (328, 184), (340, 207), (350, 278), (362, 340), (374, 405), (385, 480), (396, 545), (406, 600), (417, 645), (442, 693), (471, 741)],
                    "G": [(313, 671), (345, 643), (375, 605), (400, 569), (420, 540), (442, 500), (470, 448), (500, 385), (525, 325), (541, 280), (555, 236), (565, 216), (576, 209), (588, 217), (596, 238), (601, 280), (610, 350), (618, 410), (626, 480), (637, 543), (650, 600), (668, 660), (692, 728)],
                    "R": [(490, 727), (510, 707), (530, 675), (555, 630), (580, 580), (600, 540), (625, 482), (650, 415), (675, 345), (700, 280), (713, 250), (727, 229), (745, 222), (765, 220), (783, 228), (800, 252), (812, 280), (820, 345), (830, 420), (840, 490), (848, 543), (856, 590), (867, 635), (879, 678)]}),
                (t.ticks(98.5, 372.5, 648, 923.5, values=NM), t.ticks(39, 315.5, 592.5, 868.5, 1141.5, values=(2, 1.5, 1, 0.5, 0)), {
                    "midscale": [(99, 397), (108, 418), (118, 426), (135, 416), (155, 375), (182, 315), (200, 289), (228, 276), (252, 286), (272, 312), (300, 378), (325, 450), (350, 508), (372, 538), (395, 548), (430, 542), (480, 522), (523, 513), (550, 522), (570, 545), (590, 592), (610, 660), (630, 745), (648, 793), (668, 826), (698, 839), (735, 829), (780, 799), (840, 748), (880, 725), (925, 716), (957, 721)],
                    "d_min": [(99, 668), (112, 718), (126, 748), (146, 758), (165, 752), (184, 746), (215, 751), (290, 783), (340, 810), (376, 822), (402, 818), (440, 824), (480, 838), (515, 852), (535, 847), (556, 843), (575, 852), (590, 872), (610, 915), (630, 970), (650, 1010), (675, 1034), (715, 1044), (770, 1037), (840, 1022), (925, 1012), (958, 1016)]}),
                (t.ticks(1167.5, 1458, 1579, 1870.5, 1992, values=FREQ, log=True), t.ticks(237, 358.5, 654.5, 774, values=RESPONSE, log=True), {
                    "all": [(1358, 221), (1400, 213), (1458, 205), (1520, 201), (1579, 204), (1640, 211), (1690, 223), (1725, 237), (1775, 261), (1820, 287), (1870, 321), (1915, 358), (1950, 393), (1978, 430)]}),
                (8, 8), "No granularity on the sheet. ", "technical data sheet TDSN-501")


def vx_200(t) -> dict:
    return scan(t, "Color VX 200", 4, ((114, 607, 493, 781, 384), (114, 171, 516, 407, 384)),
                (t.ticks(1126, 1992, values=(-3.5, 1)), t.ticks(31.5, 713.5, values=(3.5, 0)), {
                    "B": [(1160, 551), (1222, 549), (1270, 541), (1318, 523), (1365, 498), (1413, 463), (1460, 428), (1510, 390), (1560, 352), (1608, 314), (1655, 276), (1703, 240), (1750, 207), (1800, 177), (1840, 158), (1876, 142)],
                    "G": [(1160, 600), (1222, 597), (1270, 591), (1318, 578), (1365, 558), (1413, 528), (1460, 497), (1510, 464), (1560, 432), (1608, 401), (1655, 370), (1703, 342), (1750, 314), (1800, 288), (1840, 270), (1876, 254)],
                    "R": [(1160, 672), (1240, 671), (1285, 666), (1325, 655), (1370, 638), (1413, 612), (1460, 583), (1510, 556), (1560, 527), (1608, 500), (1655, 474), (1703, 447), (1750, 421), (1800, 397), (1840, 382), (1880, 369)]}),
                (t.ticks(178, 440, 702, 967, values=NM), t.ticks(295.5, 560, values=(1, 0)), {
                    "B": [(206, 238), (225, 220), (245, 210), (270, 206), (308, 212), (342, 206), (360, 213), (375, 235), (390, 296), (403, 365), (418, 425), (433, 475), (445, 520), (460, 565), (474, 608)],
                    "G": [(391, 584), (410, 535), (433, 475), (460, 412), (490, 348), (518, 296), (545, 253), (565, 228), (583, 218), (598, 228), (612, 260), (625, 300), (640, 375), (651, 435), (660, 495), (668, 560), (675, 624)],
                    "R": [(599, 603), (615, 555), (635, 495), (651, 435), (670, 365), (697, 295), (715, 262), (740, 240), (765, 224), (788, 219), (810, 225), (828, 242), (842, 270), (855, 315), (870, 370), (882, 425), (891, 478)]}),
                (t.ticks(110, 388, 667, 945, values=NM), t.ticks(39.5, 319, 601, 882, 1161, values=(2, 1.5, 1, 0.5, 0)), {
                    "midscale": [(110, 328), (118, 355), (130, 366), (145, 350), (165, 290), (185, 224), (205, 182), (225, 153), (249, 143), (272, 155), (292, 190), (312, 240), (333, 320), (350, 380), (370, 440), (390, 483), (412, 496), (440, 480), (475, 448), (510, 422), (545, 411), (570, 425), (588, 460), (607, 510), (632, 601), (645, 665), (660, 720), (668, 741), (680, 767), (700, 788), (725, 794), (755, 785), (800, 751), (850, 710), (890, 682), (928, 673), (965, 683), (995, 704), (1028, 743)],
                    "d_min": [(111, 612), (120, 650), (132, 688), (150, 702), (170, 696), (190, 685), (215, 681), (245, 686), (275, 707), (310, 745), (345, 785), (389, 828), (415, 836), (465, 837), (500, 850), (525, 855), (560, 846), (585, 857), (607, 881), (625, 915), (645, 965), (665, 1015), (690, 1042), (715, 1056), (750, 1062), (820, 1056), (890, 1053), (950, 1056), (1028, 1070)]}),
                (t.ticks(1199, 1494, 1615, 1911, 2032, values=FREQ, log=True), t.ticks(240, 361, 661, 784, values=RESPONSE, log=True), {
                    "all": [(1452, 230), (1494, 215), (1540, 204), (1590, 198), (1640, 200), (1690, 211), (1740, 232), (1760, 243), (1800, 270), (1850, 314), (1897, 361), (1925, 398), (1960, 452), (2000, 523), (2033, 588), (2046, 616)]}),
                (8, 9), source="technical data sheet TDSN-202E")


def vx_400(t) -> dict:
    return scan(t, "Color VX 400", 4, ((203, 635, 565, 786, 432), (220, 210, 570, 409, 432)),
                (t.ticks(1296, 1503, 1710, 1917, 2125, values=(-3, -2, -1, 0, 1)), t.ticks(132, 339, 547, 757, values=(3, 2, 1, 0)), {
                    "B": [(1203, 583), (1250, 579), (1296, 570), (1345, 551), (1399, 524), (1440, 496), (1503, 449), (1555, 407), (1605, 369), (1660, 327), (1710, 287), (1760, 249), (1812, 211), (1865, 175), (1917, 142), (1960, 117), (2011, 96)],
                    "G": [(1203, 612), (1250, 609), (1296, 606), (1340, 597), (1399, 571), (1450, 543), (1503, 511), (1555, 479), (1605, 449), (1660, 415), (1710, 384), (1760, 353), (1812, 322), (1865, 291), (1917, 260), (1965, 234), (2015, 210)],
                    "R": [(1203, 713), (1250, 711), (1300, 704), (1350, 690), (1399, 667), (1440, 648), (1503, 612), (1555, 580), (1605, 550), (1660, 516), (1710, 486), (1760, 454), (1812, 422), (1865, 390), (1917, 358), (1965, 329), (2015, 302)]}),
                (t.ticks(170, 452, 736, 1017.5, values=NM), t.ticks(312, 595, values=(1, 0)), {
                    "B": [(173, 388), (183, 345), (193, 310), (205, 280), (222, 264), (250, 258), (290, 261), (328, 271), (350, 266), (372, 262), (385, 280), (400, 313), (415, 355), (432, 415), (446, 475), (455, 525), (465, 575), (472, 620), (479, 667)],
                    "G": [(427, 600), (440, 550), (455, 495), (475, 445), (500, 395), (525, 350), (550, 314), (575, 288), (604, 274), (625, 290), (640, 314), (655, 355), (668, 410), (680, 475), (690, 530), (697, 590), (704, 662)],
                    "R": [(664, 620), (672, 580), (683, 520), (695, 460), (710, 405), (735, 355), (760, 320), (785, 295), (810, 283), (832, 279), (855, 285), (875, 300), (890, 325), (900, 370), (910, 430), (916, 480), (923, 516)]}),
                (t.ticks(38.5, 320, 602, 884, values=NM), t.ticks(25, 310, 592, 878, 1160, values=(2, 1.5, 1, 0.5, 0)), {
                    "midscale": [(40, 313), (48, 345), (60, 361), (72, 352), (85, 322), (105, 270), (130, 220), (155, 195), (180, 187), (200, 197), (220, 230), (250, 312), (270, 375), (295, 437), (320, 470), (337, 475), (365, 470), (400, 453), (430, 432), (454, 424), (475, 433), (492, 453), (510, 502), (527, 550), (541, 600), (560, 680), (580, 755), (602, 808), (620, 833), (640, 839), (660, 833), (700, 795), (750, 732), (800, 680), (840, 650), (875, 644), (905, 650), (940, 683), (968, 723)],
                    "d_min": [(40, 517), (47, 580), (57, 630), (70, 650), (82, 654), (105, 643), (130, 633), (155, 631), (185, 638), (215, 657), (250, 688), (285, 719), (315, 737), (345, 736), (370, 734), (400, 743), (430, 754), (460, 759), (490, 755), (510, 767), (535, 796), (555, 845), (575, 915), (590, 958), (605, 993), (625, 1018), (650, 1034), (690, 1038), (740, 1035), (800, 1029), (870, 1025), (920, 1029), (968, 1041)]}),
                (t.ticks(1145, 1443, 1569, 1866, 1992, values=FREQ, log=True), t.ticks(229, 355, 656, 779, values=RESPONSE, log=True), {
                    "all": [(1314, 206), (1370, 200), (1443, 193), (1530, 193), (1569, 198), (1620, 209), (1660, 223), (1700, 243), (1745, 270), (1800, 308), (1840, 337), (1866, 360), (1893, 385)]}),
                (8, 8))


INFRARED_ROW = 0.5  # log10 per row of the sensitivity chart, which has no numbers: assumed, so that the chart is 2 decades high, as for Foma's


def infrared(t) -> dict:
    clip = {"page": 3, "grid": 0, "dark": True, "snap": (3, 5), "clip": (198, 248, 544, 498, 412.8)}
    tone = {"kind": "relative log H (daylight through a Kenko R-1 filter) → density", "at": np.round(np.arange(-2.2, 0.41, 0.05), 3)} | clip
    return {
        "film": "Konica Infrared 750", "source": "Konica, technical data sheet TDSB-701",
        "developments": [t.dev("D-76", "tone_d76", 6, "Konicadol DP, which the sheet calls equivalent to D-76, 20 °C"),
                         t.dev("DK-20", "tone_dk20", 7, "Konicadol Fine, which the sheet calls equivalent to DK-20, 20 °C"),
                         t.dev("Microphen", "tone_microphen", 6, "Konicadol Super, which the sheet calls equivalent to Ilford ID-68, 20 °C")],
        "notes": "The sensitivity chart was made with daylight and has no numbers on its vertical axis: heights are in rows of its grid. No granularity and no MTF. ",
        "charts": {
            "tone_d76": tone | {"x_ticks": t.ticks(260, 445, 628.5, 809.7, values=(-3, -2, -1, 0)), "y_ticks": t.ticks(623.5, 438.5, 256, 71, values=(0, 1, 2, 3)), "images": {
                "12": (0, [(405, 577), (445, 571), (490, 560), (520, 547), (551, 520), (566, 500), (579, 480), (591.5, 460), (614, 420), (634, 380), (654, 340), (674.5, 300), (689, 270), (710, 230), (727, 200), (752.5, 160), (767, 140), (802.5, 100), (825, 80), (850, 64), (873, 54)]),
                "10": (0, [(405, 578.5), (445, 573.5), (490, 564), (520, 553.5), (541, 540), (561.5, 520), (576, 500), (590, 480), (603, 460), (626.5, 420), (647.5, 380), (668.5, 340), (689.5, 300), (705.5, 270), (727, 230), (745, 200), (770, 160), (784, 140), (816.5, 100), (841, 80), (873, 65)]),
                "8": (0, [(405, 580.5), (445, 576), (490, 568), (520, 559.5), (552.5, 540), (573.5, 520), (589.5, 500), (604, 480), (617.5, 460), (642, 420), (665, 380), (688, 340), (709, 300), (726, 270), (748, 230), (766, 200), (794, 160), (809.5, 140), (828.5, 120), (850, 100), (873, 84)]),
                "6": (0, [(405, 582.5), (445, 579), (490, 572.5), (520, 565), (550, 552), (567, 540), (587, 520), (602.5, 500), (617, 480), (631, 460), (658, 420), (683.5, 380), (707.5, 340), (732.5, 300), (751.5, 270), (779.5, 230), (802.5, 200), (819, 180), (839.5, 160), (866.5, 140), (873, 136)]),
                "4": (0, [(405, 586), (445, 585.5), (490, 581), (530, 571), (565, 555), (600, 527), (629, 500), (680, 438), (740, 365), (780, 320), (809, 290), (845, 256), (876, 234)])}},
            "tone_microphen": tone | {"snap": (1.5, 5), "x_ticks": t.ticks(1270, 1453.5, 1636, 1818.5, values=(-3, -2, -1, 0)), "y_ticks": t.ticks(622, 437.5, 255.8, 70.5, values=(0, 1, 2, 3)), "images": {
                "12": (0, [(1456, 571), (1480, 568), (1500, 561), (1520, 549), (1535, 538), (1553, 520), (1568.5, 500), (1588.5, 470), (1600.5, 450), (1623.5, 410), (1640.5, 380), (1664.5, 340), (1690.5, 300), (1711, 270), (1740.5, 230), (1764, 200), (1796.5, 160), (1815.5, 140), (1834.5, 120), (1857.5, 100), (1888, 82)]),
                "10": (0, [(1456, 573.5), (1480, 570.5), (1500, 564), (1520, 554), (1540, 540), (1560, 520), (1576, 500), (1596.5, 470), (1609, 450), (1632.5, 410), (1649.5, 380), (1673.5, 340), (1700, 300), (1721.5, 270), (1751, 230), (1775, 200), (1807.5, 160), (1826, 140), (1847.5, 120), (1873, 100), (1888, 91)]),
                "8": (0, [(1456, 576), (1480, 574), (1500, 567.5), (1520, 560), (1548.5, 540), (1570.5, 520), (1589, 500), (1614, 470), (1629.5, 450), (1658, 410), (1677.5, 380), (1703.5, 340), (1731, 300), (1752, 270), (1782, 230), (1805, 200), (1823.5, 180), (1842.5, 160), (1864.5, 140), (1888, 123.5)]),
                "6": (0, [(1456, 578.5), (1480, 577), (1500, 572.5), (1535, 560), (1566, 540), (1589, 520), (1609, 500), (1636, 470), (1653, 450), (1684.5, 410), (1705.5, 380), (1734.5, 340), (1765, 300), (1790.5, 270), (1828.5, 230), (1867.5, 200), (1888, 189.5)]),
                "4": (0, [(1454, 581.5), (1490, 581), (1530, 574), (1570, 560), (1600, 545), (1636, 519), (1680, 480), (1725, 437), (1770, 390), (1819, 339), (1855, 304), (1892, 279)])}},
            "tone_dk20": tone | {"x_ticks": t.ticks(267, 453.5, 634.5, 817, values=(-3, -2, -1, 0)), "y_ticks": t.ticks(1345, 1161.5, 980, 794, values=(0, 1, 2, 3)), "images": {
                "12": (0, [(454, 1299), (490, 1291), (530, 1276), (565, 1250), (600, 1205), (636, 1148), (680, 1070), (735, 984), (775, 930), (817, 882), (850, 857), (879, 843)]),
                "10": (0, [(454, 1300), (490, 1294), (530, 1281), (570, 1255), (605, 1215), (640, 1163), (690, 1085), (761, 984), (790, 948), (817, 917), (850, 884), (880, 867)]),
                "8": (0, [(454, 1302), (490, 1297), (530, 1287), (570, 1265), (605, 1233), (636, 1196), (662, 1161), (710, 1097), (760, 1036), (817, 970), (850, 937), (881, 914)]),
                "6": (0, [(454, 1304), (490, 1301), (530, 1294), (570, 1276), (605, 1251), (636, 1222), (690, 1162), (750, 1095), (817, 1029), (850, 1001), (886, 976)]),
                "4": (0, [(454, 1307), (490, 1306), (540, 1300), (580, 1289), (610, 1274), (636, 1258), (690, 1221), (765, 1161), (817, 1116), (881, 1058)])}},
            "spectrogram": {"kind": "nm → rows of the chart's grid, logarithmic (daylight)", "page": 1, "grid": 0, "dark": True, "snap": (4, 6), "clip": (130, 462, 530, 540, 288), "at": np.arange(380, 806, 5),
                            "x_ticks": t.ticks(27, 91.5, 412.5, 731.5, 1054.5, 1373.5, values=(380, 400, 500, 600, 700, 800)), "y_ticks": t.ticks(248, 191, 135.5, 79, 21, values=(0, 1, 2, 3, 4)), "images": {
                                "blue": (0, [(28, 205), (50, 185), (91, 157), (130, 139), (175, 123), (220, 115), (260, 119), (300, 130), (350, 156), (400, 196), (430, 224), (453, 247)]),
                                "infrared": (0, [(917, 247), (955, 212), (990, 181), (1030, 155), (1060, 140), (1100, 123), (1150, 104), (1195, 99), (1240, 106), (1280, 124), (1310, 148), (1345, 188), (1370, 222), (1388, 247)])}},
        },
    }


def sheets(t) -> dict:
    return {
        "konica-centuria-super-100": negative(t, "Color Centuria Super 100", 4, (2, (420.99, 542.23), (587.53, 674.15), 5, 6, 7), (2, (233.29, 327.77), (617.11, 664.51), 2, 3, 4),
                                              (3, (226.16, 367.66), (252.55, 402.88), 1, 2), (3, (410.4, 460.38, 481.37, 530.74, 552.03), (248.58, 269.6, 319.45, 340.23), 0)),
        "konica-centuria-super-200": negative(t, "Color Centuria Super 200", 4, (2, (423.23, 544.46), (588.35, 674.96), 5, 6, 7), (2, (234.95, 329.43), (618.14, 665.55), 2, 3, 4),
                                              (3, (224.61, 366.11), (252.27, 402.6), 1, 2), (3, (408.51, 458.48, 479.48, 528.85, 550.13), (248.61, 269.62, 319.47, 340.26), 0)),
        "konica-centuria-super-400": negative(t, "Color Centuria Super 400", 4, (2, (421.48, 542.81), (672.02, 758.68), 2039, 2040, 2041), (2, (233.89, 328.37), (701.9, 749.14), 1786, 1787, 1788),
                                              (3, (226.84, 368.32), (252.73, 405.72), 1822, 1823), (3, (411.8, 461.81, 482.83, 532.24, 553.54), (248.8, 269.83, 319.72, 340.53), 1648)),
        "konica-centuria-super-800": negative(t, "Color Centuria Super 800", 5, (2, (423.47, 544.69), (651.29, 737.9), 12, 13, 14), (2, (235.99, 330.47), (681.14, 728.38), 9, 10, 11),
                                              (3, (226.12, 367.6), (252.4, 405.39), 1, 2), (3, (410.55, 460.52, 481.52, 530.88, 552.17), (248.51, 269.53, 319.37, 340.16), 0)),
        "konica-centuria-super-1600": negative(t, "Color Centuria Super 1600", 6, (3, (421.84, 543.08), (656.22, 742.84), 12, 13, 14), (3, (233.74, 328.23), (685.42, 732.83), 9, 10, 11),
                                               (2, (226.11, 367.61), (253.69, 404.02), 1, 2), (2, (410.43, 460.4, 481.39, 530.76, 552.05), (250.48, 271.5, 321.35, 342.13), 0), log_h=-4.0),
        "konica-vx-100": negative(t, "Color VX 100 (improved)", 4, (2, (419.43, 540.65), (596.72, 683.32), 5, 6, 7), (2, (231.64, 326.12), (626.53, 673.77), 2, 3, 4),
                                  (3, (216.28, 357.76), (252.71, 405.7), 1, 2), (3, (400.7, 450.68, 471.67, 521.03, 542.32), (248.23, 269.25, 319.09, 339.87), 0)),
        "konica-vx-200": vx_200(t),
        "konica-vx-400": vx_400(t),
        "konica-vx-super-100": negative(t, "Color VX Super 100", 4, (2, (329.6, 450.84), (773.6, 860.22), 16, 17, 18), (2, (141.76, 236.24), (803.22, 850.63), 11, 12, 13),
                                        (3, (128.14, 269.64), (439.7, 590.03), 19, 20), (3, (312.63, 362.6, 383.6, 432.97, 454.26), (436.14, 457.15, 507.0, 527.79), 8)),
        "konica-vx-super-200": negative(t, "Color VX Super 200", 4, (2, (329.79, 451.03), (773.54, 860.15), 16, 17, 18), (2, (142.09, 236.58), (803.16, 850.56), 10, 11, 12),
                                        (3, (127.99, 269.48), (439.8, 590.13), 19, 20), (3, (312.23, 362.2, 383.19, 432.56, 453.85), (436.15, 457.17, 507.02, 527.8), 13)),
        "konica-vx-super-400": negative(t, "Color VX Super 400", 4, (2, (331.71, 453.05), (859.27, 945.94), 23, 24, 25), (2, (144.09, 238.57), (889.18, 936.41), 18, 19, 20),
                                        (3, (129.68, 271.16), (439.06, 592.05), 26, 27), (3, (314.39, 364.4, 385.42, 434.82, 456.13), (435.21, 456.24, 506.13, 526.93), 15)),
        "konica-impresa-50": impresa(t),
        "konica-professional-160": negative(t, "Minolta Professional 160", None, (4, (152.39, 321.91), (923.97, 1045.08), 284, 285, 286), (4, (397.37, 510.74), (955.95, 1012.64), 448, 449, 450),
                                            (4, (380.25, 550.04), (1120.88, 1347.63), 186, 187), None, notes="No granularity and no MTF in the leaflet. ", source="leaflet AB3, July 2004"),
        "konica-chrome-r-100": chrome(t, "Chrome R-100", ((417.9, 539.15), (636.0, 722.6), {6: "B", 7: "G 1", 8: "G 2", 10: "R 1", 9: "R 2"}),
                                      ((230.44, 324.78), (638.29, 685.54, 732.83), 2, 3, 4), ((219.13, 360.83), (251.41, 327.35), 2, 3, 4),
                                      ((430.37, 447.71, 471.7, 495.26, 526.35), (226.16, 249.93, 281.03, 304.59, 328.58, 345.92), 0)),
        "konica-chrome-centuria-100": chrome(t, "Chrome Centuria 100", ((416.8, 537.7), (643.5, 729.7), {6: "B", 7: "G 1", 8: "G 2", 10: "R 1", 9: "R 2"}),
                                             ((229.93, 324.06), (637.53, 684.68, 731.86), 2, 3, 4), ((234.74, 376.45), (254.28, 330.21), 2, 3, 4),
                                             ((445.91, 463.25, 487.24, 510.8, 541.89), (229.02, 252.8, 283.9, 307.46, 331.45, 348.78), 0)),
        "konica-chrome-centuria-200": chrome(t, "Chrome Centuria 200", ((421.7, 542.95), (642.5, 728.9), {1: "B", 2: "G 1", 3: "G 2", 5: "R 1", 4: "R 2"}),
                                             ((234.4, 328.74), (655.24, 702.39, 749.68), 8, 9, 10), ((236.79, 378.5), (254.09, 330.03), 1, 2, 3),
                                             ((447.74, 465.08, 489.07, 512.63, 543.73), (229.11, 252.89, 283.98, 307.54, 331.53, 348.87), 0)),
        "konica-infrared-750": infrared(t),
    }


def whole(data: dict, tool) -> dict:
    """The slides' tone curves for G and R: the pieces that the sheet draws, and B's where it draws none because they coincide."""
    ch = data["charts"]["tone"]
    x, b = tool.curve(ch["curves"]["B"])
    out = {"B": ch["curves"]["B"]}
    for c in "GR":
        known = np.array(sorted(map(tuple, (ch["curves"][f"{c} 1"] + ch["curves"][f"{c} 2"]))))
        inside = np.abs(x[:, None] - known[:, 0]).min(axis=1) < 0.03
        off = np.interp(x, known[:, 0], known[:, 1] - np.interp(known[:, 0], x, b))
        ends = [np.array(ch["curves"][f"{c} {k}"])[:, 0] for k in (1, 2)]
        between = (x > ends[0][-1]) & (x < ends[1][0]) | (x > ends[1][-1])
        out[c] = [[round(float(a), 3), round(float(v), 4)] for a, v in zip(x, b + np.where(inside | ~between, off, 0.0), strict=True)]
    return data | {"charts": data["charts"] | {"tone": ch | {"curves": out}}}


INFRARED_ISO, INFRARED_RMS = 32, 8.0  # the sheet's speed without a filter; the granularity is assumed, as for Pan F Plus


def infrared_750(data: dict, tool) -> dict:
    """Relative exposures → absolute ones, by the one ISO speed of the sheet; the spectrogram without its daylight, and with a fall on both sides of the gap in the green."""
    ch, first = data["charts"], data["developments"][0]
    rising = {k: {t: [[a, float(b)] for a, b in zip(tool.curve(p)[0].tolist(), np.maximum.accumulate(tool.curve(p)[1]), strict=True)] for t, p in v["curves"].items()} for k, v in ch.items() if k.startswith("tone")}
    shift = np.log10(0.8 / INFRARED_ISO) - tool.speed_point(*tool.at_time(rising[first["chart"]], first["minutes"]))[0]
    charts = {k: {"curves": {t: tool.moved(p, float(shift)) for t, p in v.items()}} for k, v in rising.items()}
    (bx, by), (ix, iy) = (tool.curve(ch["spectrogram"]["curves"][k]) for k in ("blue", "infrared"))
    nm = np.arange(380.0, 821.0, 5.0)

    def falls(x, y, at, end):  # goes on as steeply as it ends
        i, j = (-1, -4) if end else (0, 3)
        return y[i] + (y[j] - y[i]) / (x[j] - x[i]) * (at - x[i])

    rows = np.where(nm <= bx[-1], np.interp(nm, bx, by), np.where(nm >= ix[-1], falls(ix, iy, nm, True), np.where(nm >= ix[0], np.interp(nm, ix, iy), np.maximum(falls(bx, by, nm, True), falls(ix, iy, nm, False)))))
    g = tool.spectral_grid()
    day = np.interp(nm, g.wavelengths, tool.colour.daylight(5503.0, g))  # flat beyond the grid
    log_s = INFRARED_ROW * rows - np.log10(day / day.max())
    charts["log_sensitivity"] = {"curves": {"0.3 above fog": [[float(a), round(float(b), 4)] for a, b in zip(nm, log_s, strict=True)]}}
    return data | {"charts": charts, "granularity": {"rms_x1000": INFRARED_RMS}}


# Konica's MTF curves of its negative films are at 110 to 120% already at 2.4 cycles/mm, which the tool's estimate takes for a much larger edge effect under a
# strong blur.  This is the least that explains the curve from 7 cycles/mm on.
EDGE = {"impresa-50": 0.34, "centuria-super-100": 0.5, "centuria-super-200": 0.45, "centuria-super-400": 0.32, "centuria-super-800": 0.32, "centuria-super-1600": 0.3,
        "vx-100": 0.57, "vx-200": 0.37, "vx-400": 0.32, "vx-super-100": 0.5, "vx-super-200": 0.45, "vx-super-400": 0.32}


def with_edge(value: float):
    return lambda data, tool: data | {"edge_effect": value}


LOAD = {"konica-infrared-750": infrared_750} | {f"konica-{n}": with_edge(v) for n, v in EDGE.items()} | dict.fromkeys(("konica-chrome-r-100", "konica-chrome-centuria-100", "konica-chrome-centuria-200"), whole)


def colour(name: str, iso: float, sheet: str = "data sheet", year: int = 2002, **more) -> dict:
    return {"id": "konica-" + name.lower().replace(" ", "-") + "-style", "name": f"Konica {name} style", "box_iso": iso, "sheet": sheet, "maker": "Konica", "year": year, "at_box_speed": True} | more


COLOUR = {
    "konica-impresa-50": colour("Impresa 50", 50, "TDSN-501", 1995, assumed_rms=3),
    "konica-centuria-super-100": colour("Centuria Super 100", 100),
    "konica-centuria-super-200": colour("Centuria Super 200", 200),
    "konica-centuria-super-400": colour("Centuria Super 400", 400),
    "konica-centuria-super-800": colour("Centuria Super 800", 800),
    "konica-centuria-super-1600": colour("Centuria Super 1600", 1600),
    "konica-vx-100": colour("VX 100", 100),
    "konica-vx-200": colour("VX 200", 200, "TDSN-202E"),
    "konica-vx-400": colour("VX 400", 400),
    "konica-vx-super-100": colour("VX Super 100", 100),
    "konica-vx-super-200": colour("VX Super 200", 200),
    "konica-vx-super-400": colour("VX Super 400", 400),
    "konica-professional-160": colour("Professional 160", 160, "AB3 (2004)", 2004, mtf_from="konica-centuria-super-100", assumed_rms=4),
}

REVERSAL = {
    "konica-chrome-r-100": {"id": "konica-chrome-r-100-style", "name": "Konica Chrome R-100 style", "box_iso": 100, "sheet": "data sheet", "maker": "Konica"},
    "konica-chrome-centuria-100": {"id": "konica-chrome-centuria-100-style", "name": "Konica Chrome Centuria 100 style", "box_iso": 100, "sheet": "data sheet", "maker": "Konica"},
    "konica-chrome-centuria-200": {"id": "konica-chrome-centuria-200-style", "name": "Konica Chrome Centuria 200 style", "box_iso": 200, "sheet": "data sheet", "maker": "Konica"},
}

BW = {
    "konica-infrared-750": {"id": "konica-infrared-750-style", "name": "Konica Infrared 750 style", "box_iso": 32, "lens_filter": "25",
                            "geometry": ((0.55, 4.0), (0.32, 2.0), (0.25, 1.0)),
                            "start": {"log_sigma": [0.5, 0.5, 0.5], "per_um2": [45.0, 120.0, 120.0], "quantum_efficiency": [0.01, 0.003, 0.0004], "max_density": 3.2}},
}
SCATTER = {"konica-infrared-750": 8.5}  # as Pan F Plus
DEVELOPERS = {"dk20-standard": ("DK-20", 0.15)}
# d_min and sensitivity: the charts of one sheet disagree by this much.  tone: what the fit leaves
OFF = {"konica-infrared-750": {"pixels": 1}, "konica-impresa-50": {"sensitivity": 0.38, "tone": 0.035}, "konica-centuria-super-100": {"d_min": 0.1, "rms": 0.1}, "konica-centuria-super-1600": {"d_min": 0.1},
       "konica-vx-100": {"d_min": 0.13}, "konica-vx-super-100": {"d_min": 0.13}, "konica-vx-super-200": {"d_min": 0.12}, "konica-vx-400": {"tone": 0.045}}
