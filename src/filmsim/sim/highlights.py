"""Clipped-highlight reconstruction, before the film sees the image.

Works in the space the sensor clipped in (camera RGB for RAWs), where each
channel has a known clipping level.  In a clipped pixel:

* the **colour** (channel ratios) is filled in smoothly from the unclipped
  pixels around the area;
* the **brightness** comes from the channels that did not clip, divided by
  those ratios.  Where every channel clipped, ``inpaint`` stays at the lowest
  brightness that explains the clipping.  ``extend`` also continues the
  brightness slope measured at the edge of the area inwards, levelling off at
  ``MAX_EXTEND_EV``.

Unclipped channels are never changed, and nothing gets darker.
``extend`` invents brightness: it is a plausible guess, not data.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

CLIP_FRACTION = 0.98  # of a channel's clipping level
COLOUR_RING_PX = 16
SLOPE_RING_PX = 6
MAX_EXTEND_EV = 2.0


def _half(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    a = np.pad(a, [(0, h % 2), (0, w % 2)] + [(0, 0)] * (a.ndim - 2))
    return a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]


def _double(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear 2× upsampling to (h, w), pixel centres aligned."""
    for axis, n in ((0, h), (1, w)):
        x = np.clip((np.arange(n) - 0.5) / 2.0, 0, a.shape[axis] - 1)
        i = np.floor(x).astype(int)
        t = (x - i).astype(np.float32).reshape([-1 if k == axis else 1 for k in range(a.ndim)])
        a = np.take(a, i, axis) * (1 - t) + np.take(a, np.minimum(i + 1, a.shape[axis] - 1), axis) * t
    return a


def fill(v: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Smoothly fill H×W×C values where ``weight`` is 0 (pull-push pyramid)."""
    w = weight.astype(np.float32)[..., None]

    def go(vw: np.ndarray, w: np.ndarray) -> np.ndarray:
        val = vw / np.maximum(w, 1e-9)
        h, wd = w.shape[:2]
        if max(h, wd) <= 1:
            return val
        cw = _half(w)
        k = 1.0 / np.maximum(cw, 1.0)
        a = np.minimum(w, 1.0)
        return val * a + _double(go(_half(vw) * k, cw * k), h, wd) * (1.0 - a)

    return go(v.astype(np.float32) * w, w)


@njit(cache=True)
def distance(inside: np.ndarray) -> np.ndarray:
    """Approximate Euclidean distance (px) from each True pixel to the nearest False one."""
    h, w = inside.shape
    big = np.float32(1e6)
    dg = np.float32(math.sqrt(2.0))
    one = np.float32(1.0)
    d = np.empty((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            v = big if inside[y, x] else np.float32(0)
            if v > 0:
                if x > 0:
                    v = min(v, d[y, x - 1] + one)
                if y > 0:
                    v = min(v, d[y - 1, x] + one)
                    if x > 0:
                        v = min(v, d[y - 1, x - 1] + dg)
                    if x < w - 1:
                        v = min(v, d[y - 1, x + 1] + dg)
            d[y, x] = v
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            v = d[y, x]
            if v > 0:
                if x < w - 1:
                    v = min(v, d[y, x + 1] + one)
                if y < h - 1:
                    v = min(v, d[y + 1, x] + one)
                    if x < w - 1:
                        v = min(v, d[y + 1, x + 1] + dg)
                    if x > 0:
                        v = min(v, d[y + 1, x - 1] + dg)
            d[y, x] = v
    return d


def reconstruct(rgb: np.ndarray, levels, mode: str) -> np.ndarray:
    """``rgb`` linear H×W×3; ``levels``: the value each channel clips at."""
    if mode == "none":
        return rgb
    sat = rgb >= CLIP_FRACTION * np.asarray(levels, np.float32)
    clipped = sat.any(axis=-1)
    if not clipped.any() or clipped.all():
        return rgb
    outside = distance(~clipped)
    # skip the pixels touching the area: they average clipped and unclipped photosites
    ring = (outside > 1.5) & (outside <= COLOUR_RING_PX)
    mean = np.maximum(rgb.mean(axis=-1), 1e-6)
    # weight by brightness: the light around the area, not the branches in front of it
    colour = fill(np.maximum(rgb, 0.0) / mean[..., None], ring * np.minimum(mean, 1.0) ** 4)
    colour = np.maximum(colour, 0.02)
    solid = sat.all(axis=-1)
    # brightness by each channel: the unclipped ones measure it, the clipped ones
    # only bound it from below (applied per channel at the end)
    by_channel = rgb / colour
    n = np.maximum((~sat).sum(axis=-1), 1)
    level = np.where(solid, by_channel.max(axis=-1), (by_channel * ~sat).sum(axis=-1) / n)
    if mode == "extend" and solid.any():
        edge = distance(~solid)
        log_l = np.log2(np.maximum(np.where(clipped, level, mean), 1e-6)).astype(np.float32)
        ly, lx = np.gradient(log_l)
        ey, ex = np.gradient(edge)
        slope = np.maximum(-(ly * ey + lx * ex), 0.0)  # rise towards the area, stops per px
        # the first ring's differences would straddle the clipped plateau
        near = (edge > 1.5) & (edge <= SLOPE_RING_PX + 1.5)
        if near.any():
            g = fill(slope[..., None], near)[..., 0]
            rise = MAX_EXTEND_EV * (1.0 - np.exp(-g * distance(solid) / MAX_EXTEND_EV))
            level = np.where(solid, level * 2.0**rise, level)
    out = np.where(sat, np.maximum(colour * level[..., None], rgb), rgb)
    return out.astype(np.float32)
