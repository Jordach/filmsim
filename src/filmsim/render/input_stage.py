"""The part of a render that happens before the film, shared by all renderers.

Lens correction → crop and scale → denoise → tone and colour.  The exposure
offset is left to the caller.  The ``before`` image gets the exposure offset
and nothing else: no white-balance choice, highlight reconstruction, lens
correction, denoise or tone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..io.raw import linear_to_srgb
from ..schema.models import Input
from ..sim import lens
from ..sim.denoise import denoise
from ..sim.tone import apply_tone
from .imageops import resize
from .interface import CancelToken, LinearImage, Rect


@dataclass
class FilmInput:
    lin: np.ndarray  # linear, without the exposure offset
    clipped: np.ndarray
    before: np.ndarray | None  # display sRGB
    before_clipped: np.ndarray
    notes: list[str] = field(default_factory=list)


def _crop(a: np.ndarray, roi: Rect | None) -> np.ndarray:
    return a if roi is None else a[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]


def film_input(inp: Input, image: LinearImage, roi: Rect | None, scale: float, cancel: CancelToken, with_before: bool = True) -> FilmInput:
    k = image.resize_factor(scale)
    before = None
    if with_before:
        plain = image.data if image.reference is None else image.reference
        before = linear_to_srgb(resize(_crop(plain, roi), k) * 2.0**inp.exposure_offset_ev)
    before_clipped = resize(_crop(image.clipped, roi), k)
    cancel.check()
    lin, clip, note = lens.correct(image.data, image.clipped, inp.lens, image.lens_profile)
    cancel.check()
    lin, clip = resize(_crop(lin, roi), k), resize(_crop(clip, roi), k)
    lin = denoise(lin, inp.noise.denoise_strength)
    lin = apply_tone(lin, inp.tone, inp.exposure_offset_ev)
    cancel.check()
    return FilmInput(lin, clip, before, before_clipped, [note] if note else [])
