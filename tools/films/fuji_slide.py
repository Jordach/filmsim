"""Fujifilm's slide, B&W and instant films from the older data sheets, and Polaroid's 779."""

from __future__ import annotations

import numpy as np

# Where its curves lie on top of each other, a sheet draws only one of them: the red one, or blue's along with green's
JOINS = {
    "sensia-400": {"G": ("G", "G end", "R"), "B": ("B", "B end", "G", "R")},
    "fujichrome-64t-ii": {"G": ("G", "R"), "B": ("B", "G", "R")},
}


def px(points, scale: float = 1.0, left: float = 0.0, top: float = 0.0) -> tuple:
    """Points read off an enlarged part of a bitmap → its own pixels."""
    return tuple((round(x / scale + left, 1), round(y / scale + top, 1)) for x, y in points)


def sheets(t) -> dict:
    nm = (400, 500, 600, 700)
    slide_tone = {"at": np.round(np.arange(-3.95, 1.3, 0.05), 3)}
    dye_at = {"kind": "nm → spectral density of each dye, at a peak of 1", "at": np.arange(390, 711, 5)}

    def dyes(page: int, image: int, x: tuple, y: tuple, k: float = 1.0) -> dict:
        """The dye chart that is on several sheets as a bitmap: the points are those of Sensia 200's, moved and scaled by the two axes."""
        lines = {
            "Y": ((128, 414), (152, 350), (180, 262), (205, 185), (230, 137), (262, 118), (290, 137), (315, 190), (345, 290), (377, 400), (403, 470), (430, 528), (462, 571), (500, 593), (560, 601), (640, 603), (780, 603), (850, 609), (936, 613)),
            "M": ((128, 542), (165, 535), (200, 523), (235, 512), (274, 518), (305, 505), (340, 462), (377, 395), (410, 310), (440, 220), (470, 150), (504, 119), (535, 135), (565, 190), (595, 280), (618, 368), (645, 435), (680, 505), (720, 548), (780, 579), (840, 597), (936, 606)),
            "C": ((128, 479), (152, 498), (200, 519), (260, 540), (320, 558), (385, 566), (430, 560), (480, 540), (530, 492), (575, 430), (618, 368), (645, 313), (680, 240), (720, 168), (755, 130), (788, 117), (820, 130), (855, 170), (892, 234), (937, 328)),
        }
        ox, oy = (152, 402.5, 644.5, 891.5), (618.5, 371, 117.5)
        put = {c: tuple((round(float(np.interp(a, ox, x) if ox[0] <= a <= ox[-1] else x[0] + (a - ox[0]) * (x[-1] - x[0]) / (ox[-1] - ox[0])), 1),
                         round(float(np.interp(b, oy[::-1], y[::-1])), 1)) for a, b in p) for c, p in lines.items()}
        return t.FUJI_DYES | dye_at | {"page": page, "grid": image, "snap": (6 * k, 7 * k), "x_ticks": t.ticks(*x, values=nm), "y_ticks": t.ticks(*y, values=(0, 0.5, 1)),
                                       "images": {c: (image, p) for c, p in put.items()}}

    def bulletin(film, source, rms, page, tone, layers, mtf, dye, notes="", above="net_density"):
        """One of the slide films whose tone, sensitivity and MTF charts are vectors, laid out as in ``t.fuji``."""
        frame, x, y, curves = tone
        return {
            "film": film, "source": source, "process": "E-6 / CR-56", "granularity": {"rms_x1000": rms, above: 1.0, "aperture_um": 48},
            "notes": t.SLIDE_NOTES + notes,
            "charts": {
                "tone": t.A_TONE | slide_tone | {"page": page, "frame": frame, "x": x, "y": y, "curves": curves},
                "log_sensitivity": t.FUJI_SENS | {"page": page, "x_ticks": t.ticks(*layers[0], values=nm), "y_ticks": t.ticks(*layers[1], values=(0, 1)),
                                                  "curves": dict(zip(layers[2], "BGR", strict=True))},
                "dyes": dye,
                "mtf": t.FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70]), "page": page, "x_ticks": t.ticks(*mtf[0], values=t.MTF_X, log=True),
                                     "y_ticks": t.ticks(*mtf[1], values=t.MTF_Y, log=True), "curves": {mtf[2]: "all"}},
            },
        }

    c100, tone100 = (0.6, 100, 350), (1.5, 1650, 550)
    scan = {"page": 5, "grid": 0, "dark": True}

    def at(points, how):  # FP-100C: read off parts of the scan
        return px(points, *how)

    def x100(*u):
        return tuple(round(a / 0.6 + 100, 1) for a in u)

    def y100(*v):
        return tuple(round(a / 0.6 + 350, 1) for a in v)

    def xt(*u):
        return tuple(round(a / 1.5 + 1650, 1) for a in u)

    def yt(*v):
        return tuple(round(a / 1.5 + 550, 1) for a in v)

    def bw(points):  # FP-3000B and FP-100B
        return px(points, 0.55, 100, 400)

    def b(*u, off):
        return tuple(round(a / 0.55 + off, 1) for a in u)

    def one(film, source, process, resolution, tone, sens, notes):
        """FP-3000B or FP-100B: a tone and a sensitivity chart in one scan."""
        return {
            "film": film, "source": source, "process": process, "resolution_lp_mm": resolution,
            "notes": "The scan has no granularity and no MTF. " + notes,
            "charts": {
                "tone": {"kind": "log H (lux·s) → density of the print", "at": np.round(np.arange(-4.5, 0.6, 0.05), 3), "page": 4, "grid": 0, "dark": True, "snap": (8, 10),
                         "x_ticks": t.ticks(*b(*tone[0], off=100), values=tone[1]), "y_ticks": t.ticks(*b(*tone[2], off=400), values=tone[3]), "images": {"print": (0, bw(tone[4]))}},
                "log_sensitivity": {"kind": "nm → relative log10 sensitivity", "at": np.arange(380, 676, 5), "page": 4, "grid": 0, "dark": True, "snap": (8, 10),
                                    "x_ticks": t.ticks(*b(*sens[0], off=100), values=nm), "y_ticks": t.ticks(*b(*sens[1], off=400), values=(0, 1)), "images": {"print": (0, bw(sens[2]))}},
            },
        }

    def ss(low, high):  # Neopan SS: the lower part of a curve, and what runs along the labels
        return px(low, 4, 280, 180) + px(high, 5, 640, 50)

    k, m = 3366 / 2044, 3066 / 2130
    return {
        "provia-400f": bulletin(
            "Fujichrome Provia 400F Professional [RHP III]", "Fujifilm data sheet AF3-066E (EIGI-03.1)", 13, 6,
            ((78.6, 123.5, 284.3, 302.5), (-4, 0), (0, 3.5), {20: "R", (22, "20/3-3"): "G", (21, "20/3-3"): "B"}),
            ((344.8, 405.3, 466.1, 527.0), (241.6, 182.3), (13, 14, 15)),
            ((87.9, 142.2, 165.9, 188.5, 219.6, 241.5, 264.2), (406.8, 421.0, 433.5, 444.8, 462.2, 475.5, 499.8, 511.9, 523.0, 540.6, 554.3), 16),
            t.FUJI_DYES | dye_at | {"page": 6, "x_ticks": t.ticks(348.9, 408.8, 466.1, 525.7, values=nm), "y_ticks": t.ticks(555.0, 495.5, 434.3, values=(0, 0.5, 1)),
                                    "curves": {17: "Y", 18: "M", 19: "C"}},
            "Where the green and blue tone curves run into the red one, only the red one is drawn. "),
        "sensia-200": bulletin(
            "Fujichrome Sensia 200 [RM]", "Fujifilm data sheet AF3-080E", 13, 5,
            ((92.5, 106.9, 296.4, 285.2), (-3.5, 0.5), (0, 3.5), {4: "R", 5: "G", 6: "B"}),
            ((355.1, 416.4, 476.5, 537.3), (225.0, 165.7), (193, 194, 195)),
            ((105.1, 159.5, 183.2, 205.7, 236.8, 258.7, 281.4), (395.4, 409.6, 422.1, 433.4, 450.8, 464.2, 488.5, 500.6, 511.7, 529.2, 543.0), 413),
            dyes(5, 0, (152, 402.5, 644.5, 891.5), (618.5, 371, 117.5))),
        "sensia-400": bulletin(
            "Fujichrome Sensia 400 [RH]", "Fujifilm data sheet AF3-081E", 13, 5,
            ((94.2, 110.6, 298.4, 289.3), (-4, 0), (0, 3.5), {146: "R", 149: "G", 147: "G end", 148: "B", 150: "B end"}),
            ((359.1, 420.5, 480.5, 541.3), (228.4, 169.1), (341, 342, 343)),
            ((104.0, 158.3, 182.1, 204.6, 235.7, 257.6, 280.3), (394.6, 408.9, 421.4, 432.7, 450.1, 463.4, 487.8, 499.8, 511.0, 528.5, 542.2), 4),
            dyes(5, 0, (152, 402.5, 644.5, 891.5), (618.5, 371, 117.5)),
            "Where the green and blue tone curves run into the red one, only the red one is drawn. Trebi 400's sheet (in Japanese) has the same curves. "),
        "trebi-100c": {
            "film": "Fujichrome Trebi 100C", "source": "Fujifilm data sheet 163Ai099A (in Japanese)", "process": "CR-56 / E-6",
            "granularity": {"rms_x1000": 8, "net_density": 1.0, "aperture_um": 48},
            "notes": t.SLIDE_NOTES + "Where the green and blue tone curves run into the red one, only the red one is drawn. ",
            "charts": {
                "tone": t.A_TONE | slide_tone | {"page": 5, "x_ticks": t.ticks(86.2, 108.6, 130.8, 153.3, 175.8, 197.8, 220.3, 243.3, 265.3, 287.4, values=np.arange(-3.5, 1.1, 0.5)),
                                                 "y_ticks": t.ticks(293.2, 271.6, 248.9, 226.9, 204.6, 182.4, 159.6, 137.6, 114.9, values=np.arange(0, 4.1, 0.5)),
                                                 "curves": {4: "R", (6, "4/3-4"): "G", (5, "4/3-4"): "B"}},
                "log_sensitivity": t.FUJI_SENS | {"page": 5, "grid": 0, "snap": (22, 24), "x_ticks": t.ticks(*(v * k for v in (127, 725.5, 1323.5, 1923.5)), values=nm),
                                                  "y_ticks": t.ticks(*(v * k for v in (1538, 938, 335)), values=(-1, 0, 1)), "images": {
                    "B": (0, px(((60, 1455), (75, 1300), (98, 1050), (127, 785), (158, 510), (190, 418), (255, 367), (320, 360), (370, 337), (415, 297), (458, 284), (505, 310), (560, 435), (615, 700), (672, 1012), (710, 1230), (733, 1335)), 1 / k)),
                    "G": (0, px(((580, 1302), (610, 1215), (672, 1012), (727, 855), (790, 710), (865, 573), (945, 465), (980, 445), (1020, 452), (1075, 484), (1130, 480), (1180, 452), (1215, 500), (1245, 640), (1275, 905), (1297, 1150), (1310, 1307)), 1 / k)),
                    "R": (0, px(((1153, 1267), (1212, 1140), (1275, 905), (1323, 745), (1385, 675), (1450, 575), (1500, 460), (1550, 350), (1573, 331), (1600, 350), (1640, 460), (1680, 735), (1705, 937), (1730, 1180), (1751, 1292)), 1 / k))}},
                "dyes": dyes(5, 2, (221.5, 1223.5, 2188.5, 3175), (2497, 1507, 490), 3.8),
                "mtf": t.FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60]), "page": 5, "grid": 1, "snap": (16, 24),
                                     "x_ticks": t.ticks(*(v * m for v in (15, 658, 925, 1209, 1557, 1828, 2112)), values=t.MTF_X, log=True),
                                     "y_ticks": t.ticks(*(v * m for v in (15, 188, 324, 463, 652, 824, 1099, 1234, 1373, 1562, 1723)), values=t.MTF_Y, log=True), "images": {
                    "all": (1, px(((15, 129), (300, 128), (658, 128), (800, 130), (925, 137), (1050, 158), (1140, 185), (1209, 216), (1290, 265), (1360, 318), (1420, 390), (1480, 470), (1557, 587), (1600, 655), (1632, 718)), 1 / m))}},
            },
        },
        "fujichrome-64t-ii": {
            "film": "Fujichrome 64T Type II Professional [RTP II]", "source": "Fujifilm data sheet AF3-024E (EIGI-01.11)", "process": "E-6 / CR-56",
            "granularity": {"rms_x1000": 10, "net_density": 1.0, "aperture_um": 48},
            "notes": t.SLIDE_NOTES + "The tone and MTF charts are for tungsten light. Where the green and blue tone curves run into another one, only that one is drawn. ",
            "charts": {
                "tone": t.A_TONE | {"kind": "log H (lux·s, tungsten light) → Status A density", "page": 6, "grid": 0, "snap": (5, 7),
                                    "x_ticks": t.ticks(119.5, 304, 489, 673.5, 858.5, values=(-3, -2, -1, 0, 1)), "y_ticks": t.ticks(743, 652, 560, 468, 376.5, 284, 192, 101, 9, values=np.arange(0, 4.1, 0.5)), "images": {
                    "R": (3, ((213, 169), (256, 169), (291, 177), (326, 194), (356, 222), (388, 267), (416, 325), (451, 400), (491, 477), (531, 550), (571, 609), (611, 657), (646, 685), (681, 704), (721, 717), (771, 724), (821, 724))),
                    "G": (2, ((213, 125), (240, 125), (270, 129), (295, 139), (325, 165), (350, 199), (375, 242), (394, 279))),
                    "B": (1, ((213, 131), (241, 131), (271, 135), (298, 144)))}},
                "log_sensitivity": t.FUJI_SENS | {"page": 6, "grid": 4, "snap": (5, 7), "x_ticks": t.ticks(165, 413.5, 663.5, 913, values=nm), "y_ticks": t.ticks(637, 389.5, 140, values=(-1, 0, 1)), "images": {
                    "B": (5, ((113, 216), (123, 180), (136, 150), (159, 133), (191, 145), (241, 154), (276, 148), (301, 139), (312, 152), (326, 240), (356, 410), (386, 525), (429, 656))),
                    "G": (6, ((355, 635), (383, 603), (410, 548), (440, 495), (465, 463), (487, 436), (508, 385), (525, 334), (540, 314), (553, 330), (570, 356), (598, 354), (612, 378), (624, 458), (633, 558), (640, 613))),
                    "R": (7, ((601, 675), (619, 611), (636, 543), (656, 501), (681, 484), (706, 451), (736, 401), (756, 365), (771, 357), (783, 370), (796, 433), (811, 538), (826, 675)))}},
                "dyes": t.FUJI_DYES | dye_at | {"page": 6, "x_ticks": t.ticks(346.9, 406.9, 464.2, 523.7, values=nm), "y_ticks": t.ticks(570.3, 509.8, 450.5, values=(0, 0.5, 1)),
                                                "curves": {13: "Y", 14: "M", 15: "C"}},
                "mtf": t.FUJI_MTF | {"at": np.log10([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100]), "page": 6, "grid": 8, "snap": (5, 7), "x_ticks": t.ticks(100, 333, 428, 523, 651, 748.5, 838, values=t.MTF_X, log=True),
                                     "y_ticks": t.ticks(26, 84.5, 133, 180, 250, 306, 404, 453.5, 501, 572, 631, values=t.MTF_Y, log=True), "images": {
                    "all": (8, ((100, 82), (200, 75), (333, 69), (428, 69), (480, 76), (523, 86), (565, 105), (604, 135), (651, 192), (700, 262), (747, 345)))}},
            },
        },
        "fp-100c": {
            "film": "Fujifilm FP-100C (also FP-100C Silk, FP-100C45)", "source": "Fujifilm product information bulletin AF3-129E (EIGI-02.7)", "process": "90 s at 25 °C", "resolution_lp_mm": 15,
            "notes": "A scan. It has no granularity, no MTF and no name for its densitometry. The dye chart shows each dye on its own, in reflection, and has no numbers on its vertical axis. "
                     "Where the three tone curves lie on top of each other, they are read as one. ",
            "charts": {
                "tone": {"kind": "log H (lux·s, daylight) → density of the print", "at": np.round(np.arange(-2.6, 0.11, 0.05), 3), "snap": (3, 7), "x_ticks": t.ticks(*xt(113, 352.5, 597, 836.5, 1073, 1311, 1548, 1781), values=np.arange(-3, 0.6, 0.5)),
                         "y_ticks": t.ticks(*yt(1279, 1043, 803.5, 564, 326, 89), values=np.arange(0, 2.6, 0.5)), "images": {
                    "R": (0, at(((298, 259), (380, 261), (440, 264), (500, 280), (550, 306), (597, 343), (650, 393), (700, 460), (750, 541), (790, 613), (836, 704), (890, 803), (940, 888), (980, 951), (1030, 1022), (1073, 1073), (1130, 1127), (1190, 1170), (1250, 1200), (1311, 1217), (1400, 1222), (1480, 1223), (1548, 1221), (1604, 1219)), tone100)),
                    "G": (0, at(((298, 222), (400, 222), (450, 227), (510, 248), (560, 282), (597, 314), (650, 365), (700, 434), (750, 517), (790, 590), (836, 684), (890, 793), (935, 882), (980, 951), (1030, 1022), (1073, 1074), (1130, 1129), (1190, 1174), (1250, 1206), (1311, 1222), (1400, 1229), (1548, 1229), (1604, 1227)), tone100)),
                    "B": (0, at(((298, 230), (380, 236), (450, 247), (510, 268), (560, 299), (597, 327), (650, 375), (700, 446), (750, 528), (790, 600), (836, 692), (890, 797), (935, 884), (980, 951), (1030, 1022), (1073, 1075), (1130, 1133), (1190, 1182), (1250, 1213), (1311, 1227), (1400, 1235), (1548, 1235), (1604, 1234)), tone100))}} | scan,
                "log_sensitivity": {"kind": "nm → relative log10 1/energy", "at": np.arange(390, 671, 5), "snap": (6, 8), "x_ticks": t.ticks(*x100(181, 374, 563, 754.5), values=nm), "y_ticks": t.ticks(*y100(442, 253), values=(0, 1)), "images": {
                    "B": (0, at(((166, 412), (181, 386), (197, 374), (208, 379), (218, 390), (240, 398), (266, 402), (285, 395), (298, 375), (311, 345), (319, 341), (328, 349), (340, 378), (350, 412), (360, 460), (372, 530), (380, 575), (388, 601)), c100)),
                    "G": (0, at(((362, 586), (385, 550), (405, 510), (430, 466), (445, 420), (460, 375), (471, 352), (481, 346), (493, 352), (502, 367), (510, 410), (522, 490), (532, 560), (540, 598)), c100)),
                    "R": (0, at(((490, 579), (505, 563), (525, 543), (545, 510), (563, 481), (583, 442), (598, 422), (612, 393), (627, 363), (642, 350), (652, 342), (659, 349), (668, 400), (678, 470), (687, 545), (694, 598)), c100))}} | scan,
                "dyes": {"kind": "nm → spectral reflection density of each dye, relative", "at": np.arange(385, 726, 5), "snap": (7, 9), "x_ticks": t.ticks(358, 680, 998.5, 1318, values=nm), "y_ticks": t.ticks(2581, 1924, values=(0, 1)), "images": {
                    "Y": (0, px(((147, 570), (165, 537), (185, 490), (208, 436), (240, 355), (270, 285), (300, 228), (320, 203), (350, 183), (392, 173), (425, 181), (450, 203), (475, 245), (500, 295), (520, 343), (530, 375), (545, 437), (565, 525), (585, 605), (605, 677), (630, 743), (655, 783), (690, 807), (735, 820), (785, 824), (850, 821), (920, 815), (990, 810), (1045, 808), (1120, 820), (1200, 829), (1260, 829)), 1, 150, 1750)),
                    "M": (0, px(((147, 711), (175, 727), (208, 741), (235, 746), (270, 740), (320, 720), (365, 697), (400, 674), (430, 637), (470, 580), (512, 517), (530, 471), (545, 433), (575, 368), (605, 307), (640, 245), (670, 215), (710, 202), (730, 208), (755, 243), (780, 298), (797, 350), (812, 435), (825, 503), (848, 598), (870, 670), (895, 725), (920, 755), (960, 778), (1010, 797), (1060, 809), (1120, 820), (1200, 829), (1260, 829)), 1, 150, 1750)),
                    "C": (0, px(((147, 715), (175, 729), (208, 742), (250, 759), (300, 773), (360, 784), (420, 790), (470, 792), (530, 788), (590, 780), (620, 768), (655, 742), (700, 697), (745, 636), (793, 570), (825, 504), (848, 463), (885, 403), (920, 350), (950, 297), (980, 245), (1003, 213), (1013, 209), (1022, 215), (1040, 275), (1070, 385), (1100, 495), (1125, 585), (1142, 643), (1168, 708), (1190, 753), (1210, 780), (1240, 800), (1260, 808)), 1, 150, 1750))}} | scan,
            },
        },
        "fp-3000b": one(
            "Fujifilm FP-3000B Super Speedy", "Fujifilm data sheet AF3-814E (EIGI-94.3)", "15 s at 25 °C", 20,
            ((154.5, 230, 310, 387.5, 467, 546, 623.5, 705), np.arange(-4.5, -0.9, 0.5), (544.5, 466.5, 388, 306.5, 230.5, 152), np.arange(0, 2.6, 0.5),
             ((230, 258), (275, 261), (310, 269), (335, 282), (358, 302), (372, 322), (387, 350), (410, 392), (430, 421), (450, 447), (467, 467), (495, 493), (520, 509), (546, 520), (575, 527), (610, 528.5), (657, 528.5))),
            ((974, 1157.5, 1341, 1521), (519.5, 338),
             ((932, 443), (937, 440), (947, 441), (958, 436), (975, 433), (990, 436), (1010, 449), (1035, 456), (1056, 459), (1065, 453), (1075, 452), (1083, 461), (1088, 483), (1100, 511), (1118, 533), (1140, 546), (1157, 541), (1175, 521), (1195, 497), (1215, 483),
              (1240, 472), (1260, 454), (1280, 444), (1300, 439), (1320, 426), (1341, 412), (1358, 398), (1372, 383), (1382, 379), (1393, 387), (1400, 412), (1408, 445), (1416, 520), (1423, 590), (1428, 635))), ""),
        "fp-100b": one(
            "Fujifilm FP-100B Super", "Fujifilm data sheet AF3-788E (EIGI-93.11)", "30 s at 25 °C", 25,
            ((153, 230.5, 308.5, 388, 466, 544, 623, 702), np.arange(-3, 0.6, 0.5), (657, 580, 502, 425, 347.5, 265), np.arange(0, 2.6, 0.5),
             ((230, 363), (255, 366), (280, 371), (300, 379), (320, 392), (340, 412), (360, 438), (388, 476), (410, 508), (435, 543), (466, 580), (490, 605), (515, 625), (544, 639), (575, 644), (600, 646), (623, 647), (652, 646))),
            ((982, 1158, 1334, 1510), (417, 198),
             ((984, 114), (1005, 132), (1030, 163), (1053, 197), (1075, 236), (1100, 275), (1122, 305), (1137, 322), (1150, 330), (1162, 327), (1170, 316), (1185, 291), (1205, 268), (1230, 248), (1260, 233), (1285, 221), (1305, 208), (1320, 196), (1336, 183), (1356, 175),
              (1375, 180), (1388, 194), (1396, 218), (1402, 255), (1408, 320), (1415, 400), (1423, 470), (1432, 520), (1445, 565), (1462, 607))), "The chart of sensitivities starts at 400 nm. "),
        "polaroid-779": {
            "film": "Polaroid T-779 (also T-339 AutoFilm)", "source": "Polaroid film data sheet, T-779 and T-339", "process": "self-timing, 21 °C", "resolution_lp_mm": [7, 10],
            "notes": t.INSTANT_NOTES + "It has no sensitivity chart and no MTF chart either. ",
            "charts": {"tone": t.INSTANT_TONE | {"page": 2, "frame": (257.8, 219.2, 532.1, 499.0), "legend": (429, 233, 519, 306), "strokes": {"R": t.RED, "G": t.GREEN, "B": t.BLUE}}},
        },
        "neopan-ss": {
            "film": "Fujifilm Neopan SS, 135", "source": "Fujifilm data sheet AF3-411E (EIGI-99.3)", "notes": "The sheet has no granularity and no MTF. Its spectral chart is a spectrogram made with 5400 K light. ",
            "developments": [t.dev("Microfine", "tone_microfine", 9.5, "small tank, 20 °C")],
            "charts": {
                "tone_microfine": t.TONE | {"at": np.round(np.arange(-2.85, 0.26, 0.05), 3), "page": 3, "grid": 2, "snap": (3, 6), "x_ticks": t.ticks(273, 355.5, 438.3, 520.8, 603, 687, 769.6, 853.4, values=np.arange(-3, 0.6, 0.5)),
                                            "y_ticks": t.ticks(416, 333.8, 252.5, 170, 87.4, values=(0, 0.5, 1, 1.5, 2)), "images": {
                    "12": (2, ss(((50, 756), (150, 750), (220, 737), (300, 720), (380, 700), (450, 674), (530, 640), (632, 590), (750, 518), (860, 445), (963, 375), (1090, 290), (1200, 214), (1293, 153), (1430, 68)), ((110, 655), (235, 578), (350, 515), (480, 447), (600, 385), (740, 320), (880, 263)))),
                    "10": (2, ss(((50, 756), (150, 752), (220, 743), (300, 732), (380, 716), (450, 697), (530, 667), (632, 618), (750, 553), (860, 496), (963, 442), (1090, 366), (1220, 292), (1293, 252), (1430, 173)), ((110, 805), (235, 735), (350, 672), (480, 606), (600, 545), (740, 485), (885, 428)))),
                    "8": (2, ss(((50, 756), (150, 754), (220, 749), (300, 741), (380, 732), (450, 716), (530, 699), (632, 665), (750, 612), (860, 566), (963, 517), (1090, 455), (1220, 394), (1293, 360), (1430, 297)), ((110, 955), (235, 903), (350, 857), (480, 806), (600, 758), (740, 709), (905, 655)))),
                    "6": (2, ss(((50, 756), (150, 755), (220, 752), (300, 746), (380, 741), (450, 731), (530, 717), (632, 687), (750, 649), (860, 612), (963, 570), (1090, 517), (1220, 465), (1293, 437), (1430, 385)), ((110, 1085), (235, 1040), (350, 998), (480, 956), (600, 918), (740, 877), (895, 830)))),
                    "4": (2, ss(((50, 756), (150, 756), (220, 755), (300, 753), (380, 750), (450, 745), (530, 737), (632, 722), (750, 698), (860, 670), (963, 638), (1090, 600), (1220, 562), (1293, 541), (1430, 500)), ((110, 1243), (235, 1209), (350, 1177), (480, 1148), (600, 1121), (740, 1087), (905, 1050))))}},
                "spectrogram": {"kind": "nm → log10 sensitivity to 5400 K light", "at": np.arange(380, 656, 5), "page": 3, "grid": 0, "snap": (4, 6), "x_ticks": t.ticks(166, 389, 613.5, 838, values=nm), "y_ticks": t.ticks(447.5, 224.5, values=(0, 1)), "images": {
                    "daylight": (0, ((123, 287), (140, 273), (165, 267), (190, 266), (220, 270), (260, 281), (295, 297), (325, 320), (350, 355), (365, 385), (375, 394), (389, 389), (415, 365), (430, 359), (470, 359), (490, 350), (515, 328), (540, 300), (555, 295), (580, 293), (600, 282),
                                     (612, 287), (625, 302), (645, 309), (665, 308), (680, 325), (695, 350), (710, 375), (725, 408), (738, 450), (745, 496)))}},
            },
        },
        "minicopy-hr-ii": {
            "film": "Fujifilm Minicopy Film HR II", "source": "Fujifilm data sheet 053-Ai001A (in Japanese, 2001)", "lamp_k": 2850, "resolution_lp_mm": 850,
            "developments": [t.dev("Copinal", "tone_copinal", 5, "20 °C")],
            "notes": "The tone curves are for tungsten light, 1/2 s. The sensitivities are for processing in a machine (AP5). No granularity. ",
            "charts": {
                "tone_copinal": t.TONE | {"kind": "log H (lux·s, tungsten light) → density", "at": np.round(np.arange(-1.0, 0.66, 0.05), 3), "page": 2, "frame": (791.9, 296.2, 959.7, 464.0), "x": (-2, 1), "y": (0, 3), "curves": {4: "7", 5: "5", 6: "3"}},
                "log_sensitivity": {"kind": "nm → relative log10 sensitivity", "at": np.arange(385, 616, 5), "page": 2, "frame": (791.5, 99.7, 986.0, 246.7), "x": (300, 700), "y": (-1, 2), "curves": {0: "0.5 above fog", 1: "1.0 above fog"}},
                "mtf": t.MTF | {"at": np.log10([2.5, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 150, 170]), "page": 1, "x_ticks": t.ticks(191, 299.2, 409.5, values=(1, 10, 100), log=True), "y_ticks": t.ticks(423.3, 317.1, values=(10, 100), log=True), "curves": {382: "mtf"}},
            },
        },
    }


def joined(name: str):
    """Green and blue to their ends, where the sheet leaves them out because another curve covers them."""
    def load(data: dict, tool) -> dict:
        ch = {c: np.array(p, float) for c, p in data["charts"]["tone"]["curves"].items()}
        out = {"R": data["charts"]["tone"]["curves"]["R"]}
        for c, order in JOINS[name].items():
            out[c] = []
            for x in ch["R"][:, 0]:
                p = next((ch[o] for o in order if ch[o][0, 0] - 1e-6 <= x <= ch[o][-1, 0] + 1e-6), ch[c])
                out[c].append([round(float(x), 3), round(float(np.interp(x, *p.T)), 4)])
        data["charts"]["tone"]["curves"] = out
        return data
    return load


def t779(data: dict, tool) -> dict:
    """The sheet has no sensitivities: those of the 600, the film of the same speed and system."""
    data["charts"]["log_sensitivity"] = tool.load("polaroid-600")["charts"]["log_sensitivity"]
    return data


def neopan_ss(data: dict, tool) -> dict:
    """A granularity of 10 is assumed, as Kodak gives for Plus-X, and the light of the spectrogram is divided out."""
    return data | {"granularity": {"rms_x1000": 10.0}, "charts": data["charts"] | {"log_sensitivity": tool.unlit(data["charts"]["spectrogram"], 5400.0)}}


# red and blue (EV) that make a mid-grey in daylight neutral, found by rendering grey patches
DAYLIGHT_FILTER = {"fujichrome-64t-ii": [0.93, -1.30]}

LOAD = {name: joined(name) for name in JOINS} | {"polaroid-779": t779, "neopan-ss": neopan_ss}

REVERSAL = {
    "provia-400f": {"id": "provia-400f-style", "name": "Provia 400F style", "box_iso": 400, "sheet": "AF3-066E"},
    "sensia-200": {"id": "sensia-200-style", "name": "Sensia 200 style", "box_iso": 200, "sheet": "AF3-080E"},
    "sensia-400": {"id": "sensia-400-style", "name": "Sensia 400 / Trebi 400 style", "box_iso": 400, "sheet": "AF3-081E"},
    "fujichrome-64t-ii": {"id": "fujichrome-64t-ii-style", "name": "Fujichrome 64T Type II style", "box_iso": 64, "sheet": "AF3-024E", "balance": "tungsten"},
}

BW = {
    "neopan-ss": {"id": "neopan-ss-style", "name": "Neopan SS style", "box_iso": 100, "base_um": 127, "geometry": ((0.75, 5.0), (0.38, 2.0), (0.3, 1.0)),
                  "start": {"log_sigma": [0.5, 0.6, 0.6], "per_um2": [30.0, 120.0, 120.0], "quantum_efficiency": [0.02, 0.006, 0.0006], "max_density": 2.8}},
}
SCATTER = {"neopan-ss": 11}  # as FP4 Plus

# No MTF on these sheets: that of the Polaroid film of the same kind, moved to this film's resolution in line pairs/mm
INSTANT = {
    "fp-100c": {"id": "fp-100c-style", "name": "FP-100C style", "box_iso": 100, "rms": 8.0, "mtf_scale": 15 / 8.5},
    "fp-3000b": {"id": "fp-3000b-style", "name": "FP-3000B style", "box_iso": 3200, "rms": 12.0, "colour": False, "mtf_from": "polaroid-667", "mtf_scale": 20 / 17},
    "fp-100b": {"id": "fp-100b-style", "name": "FP-100B style", "box_iso": 100, "rms": 8.0, "colour": False, "mtf_from": "polaroid-664", "mtf_scale": 25 / 22.5},
    "polaroid-779": {"id": "polaroid-779-style", "name": "Polaroid 779 style", "box_iso": 640, "rms": 8.0},
}

# speed: by their own curves the films are ISO 500, 270, 500 and 50.  779: the sheet's red and green fall more abruptly from the shoulder than the model's
OFF = {"provia-400f": {"speed": 0.255}, "sensia-200": {"speed": 0.45}, "sensia-400": {"speed": 0.34}, "fujichrome-64t-ii": {"speed": 0.225}, "polaroid-779": {"tone": 0.066}}
