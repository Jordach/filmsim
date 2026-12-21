"""Small image operations shared by the renderers (numpy + Pillow)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    r = max(1, int(3 * sigma + 0.5))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None)] * img.ndim
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if img.ndim == 2:
        if img.dtype == bool:
            return np.asarray(Image.fromarray(img.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
        return np.asarray(Image.fromarray(img.astype(np.float32)).resize((nw, nh), Image.BOX))
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(img[..., c], dtype=np.float32)).resize((nw, nh), Image.BOX)) for c in range(img.shape[2])]
    return np.stack(chans, axis=-1)


__all__ = ["gaussian_blur", "resize"]
