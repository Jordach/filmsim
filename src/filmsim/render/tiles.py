"""Splitting a frame into tiles: the threads work on them side by side, and a full-size render fits in memory.

Exposure and light spread (halation, MTF) are worked out for the whole frame:
halation has a faint tail that reaches across a tile, and cutting it off would
show as a seam in deep shadows.  Everything after that only looks at close
neighbours.  Those steps run on tiles that overlap by at least as far as the step
looks, and only the part inside the overlap is kept.  Grain is addressed by its place on the
film, so it carries on across tiles.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

from ..schema.models import Scan, Stock
from ..sim import optics
from ..sim.dye import MIN_CLOUD_PX
from ..sim.pipeline import FilmModel

TILE_PX = 256  # side of the part that is kept.  Small: every thread works on one, and big arrays are slow to allocate side by side
WHOLE_PX = 400_000  # smaller frames are done in one piece
GRAIN_TILE_PX = 1536  # the same for Monte Carlo grain, which takes its tiles one by one and shares each out itself
GRAIN_WHOLE_PX = 6_000_000
BLUR_REACH = 3.0  # σ, where ``gaussian_blur`` is cut off
WIDE_BLUR_MARGIN = 0.25  # σ: a wide blur works on blocks of σ/16 pixels


@dataclass(frozen=True)
class Tile:
    outer: tuple[slice, slice]  # rows and columns that the step gets, in the frame
    inner: tuple[slice, slice]  # rows and columns that are kept, in the frame
    keep: tuple[slice, slice]  # the same, within ``outer``
    only: bool = False  # the frame is one tile

    @property
    def origin(self) -> tuple[int, int]:
        """x, y of ``outer`` in the frame."""
        return self.outer[1].start, self.outer[0].start


def tiles(h: int, w: int, margin: int, monte_carlo: bool = False) -> Iterator[Tile]:
    if h * w <= (GRAIN_WHOLE_PX if monte_carlo else WHOLE_PX):
        full = (slice(0, h), slice(0, w))
        yield Tile(full, full, full, only=True)
        return
    side = max(GRAIN_TILE_PX if monte_carlo else TILE_PX, 2 * margin)  # with wide margins, small tiles are mostly margin
    for y in range(0, h, side):
        for x in range(0, w, side):
            y1, x1 = min(y + side, h), min(x + side, w)
            oy, ox = max(y - margin, 0), max(x - margin, 0)
            yield Tile((slice(oy, min(y1 + margin, h)), slice(ox, min(x1 + margin, w))), (slice(y, y1), slice(x, x1)),
                       (slice(y - oy, y1 - oy), slice(x - ox, x1 - ox)))


def blur_margin(sigma_px: float) -> int:
    return 0 if sigma_px <= 0 else math.ceil((BLUR_REACH + WIDE_BLUR_MARGIN) * sigma_px) + 1


def develop_margin(fm: FilmModel, px_um: float) -> int:
    """How far development looks: inhibitors spread, and dye clouds reach into their neighbours."""
    m = max((blur_margin(s.spread_um / px_um) for s in fm.inhibition), default=0)
    clouds = [max(lay.cloud, lay.reach_span[1]) / px_um for lay in fm.layers if lay.is_dye and max(lay.cloud, lay.reach_span[1]) / px_um >= MIN_CLOUD_PX / 2]
    grains = max((lay.clump.radius for lay in fm.layers if lay.clump is not None), default=0.0) * 2.0 + 10.0
    return m + max(math.ceil(2.0 * max(clouds, default=0.0)) + 1, math.ceil(grains / px_um) + 1)


def spread_margin(stock: Stock, px_um: float) -> int:
    return min(math.ceil(optics._reach_um(stock) / px_um), optics.MAX_PAD_PX)


def scan_margin(sc: Scan, scale: float) -> int:
    return blur_margin(sc.blur_px * scale) + (blur_margin(sc.sharpen.radius_px * scale) if sc.sharpen.amount > 0 else 0)

