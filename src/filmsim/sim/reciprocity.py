"""Reciprocity failure: film loses speed in long and in very short exposures.

A stock carries its maker's table, [seconds, stops lost], for the time the film is really
exposed.  Between the points the loss is linear in log time.  Before the first point it stays
as it is there.  After the last one it goes on as steeply as between the last two, unless the
table ends without a loss: then nothing is known, and a note says so.  A maker who asks for a
filter as well says that the layers differ: the layer that the filter holds back lost less.

The loss is taken off the exposure that each layer received, after the light has spread.  It
doesn't correct itself: like in a camera, a longer exposure (the exposure offset) does.

TODO(physics): real film loses more in the shadows than in the highlights, which raises contrast.
The tables have one number for all tones, so contrast stays as it is.
"""

from __future__ import annotations

import math

import numpy as np

from ..schema.models import Development, Session, Stock
from .develop import exposure_scale

LONGEST = 100_000.0  # s, as for the typed time


def stops_lost(points: list[tuple[float, float]], seconds: float) -> float:
    if not points:
        return 0.0
    x, y = np.log2(np.array(sorted(points), float)[:, 0]), np.array(sorted(points), float)[:, 1]
    t = math.log2(seconds)
    if t > x[-1] and len(x) > 1 and y[-1] > 0:
        return float(y[-1] + max((y[-1] - y[-2]) / (x[-1] - x[-2]), 0.0) * (t - x[-1]))
    return float(np.interp(t, x, y))


def film_time(session: Session, stock: Stock, dev: Development, camera_s: float | None, camera_iso: float | None) -> float | None:
    """How long the film is exposed at the camera's aperture, if that follows the exposure offset.

    The film needs more time than the camera if it is slower, and every stop of exposure offset
    doubles it.  Time and ISO typed as metadata go before the image's own.  None: it doesn't
    follow, or the camera's time or ISO is unknown.
    """
    camera_s, camera_iso = session.metadata.exposure_time_s or camera_s, session.metadata.iso or camera_iso
    if not session.input.offset_changes_film_time or not camera_s or not camera_iso:
        return None
    return min(camera_s * camera_iso / stock.box_iso * exposure_scale(dev) * 2.0**session.input.exposure_offset_ev, LONGEST)


def apply(phis: list[list[np.ndarray]], ids: list[str], stock: Stock, seconds: float | None) -> tuple[list[list[np.ndarray]], str]:
    """(the exposure that counts, a note).  ``ids``: the emulsion layers, as in ``phis``."""
    if seconds is None:
        return phis, ""
    rec = stock.reciprocity
    if not rec.points:
        return phis, "no reciprocity data for this film"
    lost = {i: stops_lost(rec.layers.get(i) or rec.points, seconds) for i in ids}
    last = max(rec.points)
    note = ("reciprocity " + ", ".join(f"{i} −{v:.2f} EV" for i, v in lost.items())) if any(v > 0.005 for v in lost.values()) else ""
    if seconds > last[0] and last[1] <= 0:
        note = f"no reciprocity data for this film beyond {last[0]:g} s"
    out = []
    for i, layer in zip(ids, phis, strict=True):
        done: dict[int, np.ndarray] = {}  # populations that share an exposure keep sharing it
        k = np.float32(2.0 ** -lost[i])
        out.append([done.setdefault(id(p), p * k) for p in layer] if lost[i] else layer)
    return out, note
