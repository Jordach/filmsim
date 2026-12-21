"""Sensor-noise reduction before the film sees the image (§3.7).

The grain simulation re-samples photon shot noise at the film's scale, so the
sensor's own noise would be counted twice.  ``denoise_strength`` blends from
the RAW as captured (0) to fully denoised (1).

Method: a self-guided filter (He et al., "Guided Image Filtering", 2010) on
the square root of the linear signal.  The square root roughly stabilises
shot-noise variance.  Luminance guides all channels, which keeps edges.  The
regularisation follows a noise estimate taken from the image (median absolute
deviation of a Laplacian).
"""

from __future__ import annotations

import numpy as np


def _box(img: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)² window, edges handled by reflection."""
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad, mode="reflect").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, [(1, 0), (1, 0)] + [(0, 0)] * (img.ndim - 2))
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k)).astype(np.float32)


def noise_sigma(v: np.ndarray) -> float:
    """Robust σ of white noise in a 2-D image (MAD of a 3×3 Laplacian)."""
    if min(v.shape[:2]) < 3:
        return 0.0
    lap = v[1:-1, 1:-1] * 4 - v[:-2, 1:-1] - v[2:, 1:-1] - v[1:-1, :-2] - v[1:-1, 2:]
    return float(np.median(np.abs(lap - np.median(lap))) * 1.4826 / np.sqrt(20.0))


def denoise(lin: np.ndarray, strength: float, radius: int = 2) -> np.ndarray:
    if strength <= 0 or min(lin.shape[:2]) < 2 * radius + 2:
        return lin
    sq = np.sqrt(np.maximum(lin, 0.0)).astype(np.float32)
    guide = sq.mean(axis=-1)
    sigma = noise_sigma(guide)
    if sigma <= 0:
        return lin
    eps = (2.0 * sigma) ** 2
    mean_i = _box(guide, radius)
    var_i = _box(guide * guide, radius) - mean_i * mean_i
    out = np.empty_like(sq)
    for c in range(sq.shape[-1]):
        p = sq[..., c]
        mean_p = _box(p, radius)
        cov = _box(guide * p, radius) - mean_i * mean_p
        a = cov / (var_i + eps)
        b = mean_p - a * mean_i
        out[..., c] = _box(a, radius) * guide + _box(b, radius)
    filtered = np.maximum(out, 0.0) ** 2
    return (lin * (1.0 - strength) + filtered * strength).astype(np.float32)
