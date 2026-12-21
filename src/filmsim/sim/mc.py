"""Monte Carlo Boolean-model grain renderer (Newson et al. 2017 style), numba.

Grains are generated procedurally per (population, cell) from the hashed RNG,
never stored.  Film coordinates are in µm, so the same seed puts the same
grain at the same place on the film at any render scale or ROI.

Per tile of output pixels:

1. For every cell within reach of the tile, draw Poisson(n·cell²) grains with
   uniform positions and log-normal diameters.
2. Read the exposure φ at the grain centre (bilinear) and develop the grain
   with probability ``f + (1 − f)·P(k, qe·a·φ)``, complemented for reversal.
3. Rasterise each developed grain as an opaque disc of area c(x)·a onto a
   sub-pixel grid (spacing ``sub_um``, a fraction of the smallest grain
   radius), then box-average to pixels, which acts as the scanner aperture.
   Pixel transmittance is the uncovered fraction.

CPU-parallel (``prange`` over tiles).  The kernel is written as plain loops so
that it can move to numba.cuda or Warp later (Phase 5).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numba import njit, prange

from .grain import SIZE_TAIL_SIGMAS, develop_probability, lognormal_mu
from .rng import key, normal, poisson, uniform

MAX_SUBSAMPLES_PER_PX = 16384


@njit(cache=True, inline="always")
def _bilinear(img, fy, fx):
    h, w = img.shape
    fy = min(max(fy, 0.0), h - 1.0)
    fx = min(max(fx, 0.0), w - 1.0)
    y0 = int(fy)
    x0 = int(fx)
    y1 = min(y0 + 1, h - 1)
    x1 = min(x0 + 1, w - 1)
    ty = fy - y0
    tx = fx - x0
    a = img[y0, x0] * (1 - tx) + img[y0, x1] * tx
    b = img[y1, x0] * (1 - tx) + img[y1, x1] * tx
    return a * (1 - ty) + b * ty


@njit(cache=True, parallel=True)
def _render_tiles(
    phi, cover, n, mu, sg, dcap, qe, kdev, fog, reversal,
    px_um, ox_um, oy_um, seed, layer, ss, tile_px, cell_um, rmax_um,
    tile_lo, tile_hi, out,
):
    P = phi.shape[0]
    H, W = cover.shape
    ntx = (W + tile_px - 1) // tile_px
    sub = px_um / ss
    for t in prange(tile_lo, tile_hi):
        ty = t // ntx
        tx = t - ty * ntx
        py0 = ty * tile_px
        px0 = tx * tile_px
        th = min(tile_px, H - py0)
        tw = min(tile_px, W - px0)
        if th <= 0 or tw <= 0:
            continue
        bh = th * ss
        bw = tw * ss
        buf = np.zeros((bh, bw), np.uint8)
        fx0 = ox_um + px0 * px_um
        fy0 = oy_um + py0 * px_um
        fx1 = fx0 + tw * px_um
        fy1 = fy0 + th * px_um
        cx_lo = int(math.floor((fx0 - rmax_um) / cell_um))
        cx_hi = int(math.floor((fx1 + rmax_um) / cell_um))
        cy_lo = int(math.floor((fy0 - rmax_um) / cell_um))
        cy_hi = int(math.floor((fy1 + rmax_um) / cell_um))
        for p in range(P):
            lam_cell = n[p] * cell_um * cell_um
            if lam_cell <= 0.0:
                continue
            for cy in range(cy_lo, cy_hi + 1):
                for cx in range(cx_lo, cx_hi + 1):
                    k = key(seed, layer * 64 + p, cx, cy)
                    cnt = poisson(lam_cell, k, 0)
                    for i in range(cnt):
                        base = 8 * (i + 1)
                        gx = (cx + uniform(k, base)) * cell_um
                        gy = (cy + uniform(k, base + 1)) * cell_um
                        d = math.exp(mu[p] + sg[p] * normal(k, base // 2 + 1))
                        if d > dcap[p]:
                            d = dcap[p]
                        # exposure at the grain centre (pixel centres at (i + 0.5)·px)
                        ix = (gx - ox_um) / px_um - 0.5
                        iy = (gy - oy_um) / px_um - 0.5
                        ph = _bilinear(phi[p], iy, ix)
                        a = 0.785398163397 * d * d
                        pd = fog[p] + (1.0 - fog[p]) * develop_probability(kdev[p], qe[p] * a * ph)
                        dev = uniform(k, base + 4) < pd
                        if reversal:
                            dev = not dev
                        if not dev:
                            continue
                        c = _bilinear(cover, iy, ix)
                        if c <= 0.0:
                            continue
                        r = 0.5 * d * math.sqrt(c)
                        if gx + r < fx0 or gx - r > fx1 or gy + r < fy0 or gy - r > fy1:
                            continue
                        r2 = r * r
                        jy0 = max(0, int(math.ceil((gy - r - fy0) / sub - 0.5)))
                        jy1 = min(bh - 1, int(math.floor((gy + r - fy0) / sub - 0.5)))
                        jx0 = max(0, int(math.ceil((gx - r - fx0) / sub - 0.5)))
                        jx1 = min(bw - 1, int(math.floor((gx + r - fx0) / sub - 0.5)))
                        for jy in range(jy0, jy1 + 1):
                            dy = fy0 + (jy + 0.5) * sub - gy
                            dy2 = dy * dy
                            if dy2 > r2:
                                continue
                            for jx in range(jx0, jx1 + 1):
                                dx = fx0 + (jx + 0.5) * sub - gx
                                if dx * dx + dy2 <= r2:
                                    buf[jy, jx] = 1
        inv = 1.0 / (ss * ss)
        for yy in range(th):
            for xx in range(tw):
                s = 0
                for a2 in range(ss):
                    row = yy * ss + a2
                    for b2 in range(ss):
                        s += buf[row, xx * ss + b2]
                out[py0 + yy, px0 + xx] = 1.0 - s * inv


def plan(px_um: float, min_radius_um: float, w: int, h: int, quality: float = 1.0) -> tuple[int, int, float]:
    """(subsamples per pixel side, tile size in px, sub-sample spacing in µm).

    Sub-samples are spaced at about 0.7 × the smallest mean developed radius
    (÷ quality).  That is fine enough that area quantisation adds only a few
    percent to the grain variance.
    """
    target = max(0.05, 0.7 * min_radius_um / max(quality, 1e-3))
    ss = max(1, math.ceil(px_um / target))
    ss = min(ss, int(math.isqrt(MAX_SUBSAMPLES_PER_PX)))
    tile = max(1, min(64, 1024 // ss))
    return ss, tile, px_um / ss


def render_layer(
    layer_model,
    phis: list[np.ndarray],
    cover: np.ndarray,
    px_um: float,
    origin_um: tuple[float, float],
    seed: int,
    layer_index: int,
    check: Callable[[], None] | None = None,
    quality: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Monte Carlo transmittance of one layer.  Returns (T, info)."""
    pops = layer_model.pops
    h, w = cover.shape
    out = np.ones((h, w), np.float32)
    if not pops:
        return out, {}
    phi = np.ascontiguousarray(np.stack([np.asarray(p, np.float32) for p in phis]))
    cover = np.ascontiguousarray(cover, dtype=np.float32)
    n = np.array([p.per_um2 for p in pops], np.float64)
    sg = np.array([p.log_sigma for p in pops], np.float64)
    mu = np.array([lognormal_mu(p.mean_d, p.log_sigma) for p in pops], np.float64)
    dcap = np.exp(mu + SIZE_TAIL_SIGMAS * sg)
    qe = np.array([p.qe for p in pops], np.float64)
    kdev = np.array([p.k for p in pops], np.float64)
    fog = np.array([p.fog for p in pops], np.float64)
    cmax = float(cover.max()) if cover.size else 0.0
    cmed = float(np.median(cover)) if cover.size else 0.0
    rmax = 0.5 * float(dcap.max()) * math.sqrt(max(cmax, 1e-6))
    rmin = 0.5 * float(min(p.mean_d for p in pops)) * math.sqrt(max(cmed, 1e-6))
    ss, tile, sub = plan(px_um, rmin, w, h, quality)
    under = sub > 1.5 * rmin
    cell = max(1.0, 2.0 * rmax)
    ntiles = ((h + tile - 1) // tile) * ((w + tile - 1) // tile)
    ntx = (w + tile - 1) // tile
    step = max(1, ntx * 2)  # two tile rows per call, so cancellation stays responsive
    for lo in range(0, ntiles, step):
        if check is not None:
            check()
        _render_tiles(
            phi, cover, n, mu, sg, dcap, qe, kdev, fog, bool(layer_model.reversal),
            float(px_um), float(origin_um[0]), float(origin_um[1]), int(seed), int(layer_index),
            int(ss), int(tile), float(cell), float(rmax), lo, min(ntiles, lo + step), out,
        )
    return out, {"subsamples": ss, "sub_um": sub, "tile_px": tile, "cell_um": cell, "under_resolved": under}
