"""Colour films of 3M / Scotch, Harman and AgfaPhoto, and two of Agfa's special films."""

from __future__ import annotations

import json
import math

import numpy as np

AGFAPHOTO = "AgfaPhoto standard films, Technical Data Sheet AP-F, July 2007"


def sheets(t) -> dict:
    ticks, slide = t.ticks, "AP 44 (E-6)"
    wavelengths, wide = ticks(307.0, 396.8, values=(400, 700)), ticks(128.0, 298.1, values=(400, 700))
    plus = t.fuji("AgfaPhoto Vista plus 200", "", "C-41", None, 4, ((66.2, 142.2, 261.9, 315.3), (-4.025, 0.5), (0, 4), (32, 33, 34)),
                  ((345.6, 403.1, 460.0, 517.0), (256.3, 199.1), (215, 214, 213)),
                  ((346.3, 406.7, 467.1, 528.7), (562.3, 503.4, 443.9), (0, 1, 2), (554, 553)),
                  ((63.3, 118.9, 141.8, 164.1, 193.1, 216.5, 240.5), (414.6, 428.4, 440.4, 451.3, 469.1, 483.0, 505.7, 519.1, 530.3, 548.3, 562.4), 417))
    plus |= {"source": "AgfaPhoto product information Vista plus 200, 2011"}
    del plus["granularity"]
    return {
        "agfaphoto-ct-precisa-100": t.agfa_colour(
            "AgfaPhoto CT precisa 100", AGFAPHOTO, slide, 10.0, 6, (wavelengths, ticks(275.4, 185.6, values=(-1, 2)), {50: "B", 51: "G", 52: "R"}),
            (wavelengths, ticks(417.7, 357.8, values=(0, 1.5)), {54: "Y", 55: "M", 56: "C", 53: "neutral"}),
            (ticks(289.3, 409.0, values=(2, 100), log=True), ticks(583.0, 502.0, values=(10, 150), log=True), {57: "all"}),
            (ticks(293.1, 411.6, values=(-4, 1)), ticks(759.2, 664.5, values=(0, 4)), {60: "R", 58: "G", 59: "B"})),
        "agfachrome-crd": t.agfa_colour(
            "Agfachrome CRD Duplicating Film", "Agfa Technical Data F-89-E6, 6th edition, July 2002", slide, 10.0, 3,
            (wide, ticks(210.4, 153.7, values=(0, 1)), {2: "B", 1: "G", 0: "R"}), (wide, ticks(489.6, 376.2, values=(0, 1)), {5: "Y", 4: "M", 3: "C", 6: "neutral"}),
            (ticks(114.3, 312.7, values=(2, 100), log=True), ticks(722.2, 584.7, values=(10, 150), log=True), {7: "all"}),
            (ticks(390.8, 504.1, values=(-2, 0)), ticks(621.3, 451.2, values=(0, 3)), {3: "R", 0: "G", 1: "B"})),
        "agfaphoto-vista-plus-200": plus,
    }
