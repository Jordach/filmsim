"""Small image operations shared by the renderers (numpy + Pillow)."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from PIL import Image

from .. import parallel

MAX_DIRECT_SIGMA = 48.0  # px; wider blurs work on a reduced image


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of an H×W or H×W×C image, σ in pixels, edges repeated, cut off at 3σ."""
    if sigma <= 0.05:
        return img
    if img.ndim == 3:
        return np.stack([gaussian_blur(img[..., c], sigma) for c in range(img.shape[2])], axis=-1)
    src = np.ascontiguousarray(img, dtype=np.float32)
    if sigma > MAX_DIRECT_SIGMA:
        return _wide_blur(src, sigma)
    return _direct_blur(src, sigma)


def _direct_blur(src: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma + 0.5))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    tmp, out = np.empty_like(src), np.empty_like(src)
    _blur_columns(src, k, tmp)
    _blur_rows(tmp, k, out)
    return out


def _wide_blur(src: np.ndarray, sigma: float) -> np.ndarray:
    """Average blocks of s × s pixels, blur those, and interpolate back.

    With s = σ/16 the blocks are far finer than the blur.  Averaging and linear
    interpolation add s²/12 + s²/6 to its variance, which is taken off first.
    """
    s = int(sigma // 16)
    pad = math.ceil(3 * sigma / s) + 1  # blocks beyond the edge, so that it is repeated pixel by pixel as in a direct blur
    small = _block_mean(src, s, pad)
    small = _direct_blur(small, math.sqrt(sigma * sigma - s * s / 4.0) / s)
    out = np.empty_like(src)
    _enlarge(small, s, pad, out)
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _blur_columns(src, k, out):
    h, w = src.shape
    r = len(k) // 2
    for y in prange(h):
        acc = np.zeros(w, np.float32)
        for i in range(len(k)):
            row = src[min(max(y + i - r, 0), h - 1)]
            kv = k[i]
            for x in range(w):
                acc[x] += kv * row[x]
        out[y] = acc


@njit(cache=True, parallel=True, fastmath=True)
def _blur_rows(src, k, out):
    h, w = src.shape
    r = len(k) // 2
    for y in prange(h):
        line = np.empty(w + 2 * r, np.float32)
        line[:r] = src[y, 0]
        line[r : r + w] = src[y]
        line[r + w :] = src[y, w - 1]
        acc = np.zeros(w, np.float32)
        for i in range(len(k)):
            kv = k[i]
            for x in range(w):
                acc[x] += kv * line[x + i]
        out[y] = acc


@njit(cache=True, parallel=True)
def _block_mean(src, s, pad):
    h, w = src.shape
    bh, bw = (h + s - 1) // s + 2 * pad, (w + s - 1) // s + 2 * pad
    out = np.empty((bh, bw), np.float32)
    for i in prange(bh):
        for j in range(bw):
            t = 0.0
            for y in range((i - pad) * s, (i - pad + 1) * s):
                for x in range((j - pad) * s, (j - pad + 1) * s):
                    t += src[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]
            out[i, j] = t / (s * s)
    return out


@njit(cache=True, parallel=True)
def _enlarge(small, s, pad, out):
    h, w = out.shape
    for y in prange(h):
        fy = (y + 0.5) / s - 0.5 + pad
        i = int(fy)
        a = fy - i
        for x in range(w):
            fx = (x + 0.5) / s - 0.5 + pad
            j = int(fx)
            b = fx - j
            out[y, x] = (1 - a) * ((1 - b) * small[i, j] + b * small[i, j + 1]) + a * ((1 - b) * small[i + 1, j] + b * small[i + 1, j + 1])


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if img.ndim == 2:
        if img.dtype == bool:
            return np.asarray(Image.fromarray(img.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
        return np.asarray(Image.fromarray(img.astype(np.float32)).resize((nw, nh), Image.BOX))
    out = np.empty((nh, nw, img.shape[2]), np.float32)

    def channel(c):
        out[..., c] = np.asarray(Image.fromarray(np.ascontiguousarray(img[..., c], dtype=np.float32)).resize((nw, nh), Image.BOX))

    parallel.each(channel, range(img.shape[2]))
    return out


__all__ = ["gaussian_blur", "resize"]
