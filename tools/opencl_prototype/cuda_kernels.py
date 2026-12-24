"""CUDA kernels of the Monte Carlo grain renderer.  Import through ``gpu``: needs numba-cuda and a GPU.

The same grains as ``mc``: cells, counts and random numbers come from the same functions, in double
precision.  Only a grain's size, exposure and disc are worked out in single precision, which
graphics cards are fast at.
"""

from __future__ import annotations

import math

import numpy as np
from numba import cuda

from filmsim.sim.rng import _GOLDEN, key, mix64, poisson, uniform

F = np.float32
ONE, HALF, ZERO = F(1.0), F(0.5), F(0.0)
TWO_PI, QUARTER_PI = F(2.0 * math.pi), F(0.25 * math.pi)
INV_LN10 = F(1.0 / math.log(10.0))
FIXED = F(1 << 22)  # dye is added up in whole steps of 2⁻²², so the order of adding can't matter
CLUMP_STREAM = 900_000  # as in ``mc``
OFFSPRING_STREAM = 1_000_000
OFFSPRING_STRIDE = 1 << 22
GRAINS = 64  # per thread, so that enough threads have work


@cuda.jit(device=True)
def _uniform(fast, k, i):
    """``rng.uniform`` in single precision.  ``fast``: from the first 23 bits of the same number, without any double precision,
    which is what takes most of the time on gaming cards.  A few grains at the edge of developing then change."""
    if fast:
        return (F(np.uint32(mix64(k + np.uint64(i + 1) * _GOLDEN) >> np.uint64(41))) + HALF) * F(1.0 / 8388608.0)
    return F(uniform(k, i))


@cuda.jit(device=True)
def _bilinear(img, p, fy, fx):
    h, w = img.shape[1], img.shape[2]
    fy = min(max(fy, ZERO), F(h - 1))
    fx = min(max(fx, ZERO), F(w - 1))
    y0, x0 = int(fy), int(fx)
    y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
    ty, tx = fy - F(y0), fx - F(x0)
    a = img[p, y0, x0] * (ONE - tx) + img[p, y0, x1] * tx
    b = img[p, y1, x0] * (ONE - tx) + img[p, y1, x1] * tx
    return a * (ONE - ty) + b * ty


@cuda.jit(device=True)
def _develops(table, p, lam, lo, per_unit):
    """P(k, λ) from a table over ln λ."""
    if lam <= ZERO:
        return ZERO
    x = (math.log(lam) - lo) * per_unit
    if x < ZERO:
        return ZERO
    last = table.shape[1] - 1
    if x >= F(last):
        return ONE
    j = int(x)
    f = x - F(j)
    return table[p, j] * (ONE - f) + table[p, j + 1] * f


@cuda.jit(device=True)
def _grain(buf, k, base, gx, gy, p, phi, cover, act, pops, table, tab_lo, tab_per, rate, fast, cloud, px, by, bx, sub, bh, bw):
    """Develop one grain at gx, gy (µm from the block's corner) and add its disc to the sub-samples."""
    i = base // 2 + 1
    u1, u2 = _uniform(fast, k, 2 * i), _uniform(fast, k, 2 * i + 1)
    z = math.sqrt(F(-2.0) * math.log(u1)) * math.cos(TWO_PI * u2)
    d = min(math.exp(pops[p, 0] + pops[p, 1] * z), pops[p, 2])
    ix = gx / px + F(bx) - HALF
    iy = gy / px + F(by) - HALF
    fog = pops[p, 4]
    pd = fog + (ONE - fog) * _develops(table, p, pops[p, 3] * QUARTER_PI * d * d * _bilinear(phi, p, iy, ix), tab_lo, tab_per)
    u = _uniform(fast, k, base + 4)
    if rate:  # 1: keep what the first developer leaves (reversal), 2: what it develops
        if (u < ONE - max(ONE - pd, ZERO) ** _bilinear(act, 0, iy, ix)) == (rate == 1):
            return
    elif u >= pd:
        return
    c = _bilinear(cover, 0, iy, ix)
    if c <= ZERO:
        return
    t = pops[p, 5] if pops[p, 5] > ZERO else d
    r = HALF * d * math.sqrt(c * t)
    add = np.uint32(1)
    if cloud >= ZERO:
        grain2 = r * r
        r2c = cloud * cloud + grain2
        add = np.uint32(grain2 / r2c * INV_LN10 * FIXED + HALF)
        r = math.sqrt(r2c)
    r2 = r * r
    for jy in range(max(0, int(math.ceil((gy - r) / sub - HALF))), min(bh - 1, int(math.floor((gy + r) / sub - HALF))) + 1):
        dy = (F(jy) + HALF) * sub - gy
        if dy * dy > r2:
            continue
        half = math.sqrt(r2 - dy * dy)
        jx0 = max(0, int(math.ceil((gx - half) / sub - HALF)))
        jx1 = min(bw - 1, int(math.floor((gx + half) / sub - HALF)))
        if jx0 <= jx1:  # only the ends of the row: ``rows`` adds them up
            cuda.atomic.add(buf, jy * bw + jx0, add)
            if jx1 + 1 < bw:
                cuda.atomic.sub(buf, jy * bw + jx1 + 1, add)


@cuda.jit(cache=True)
def count(out, lam_cell, cx_lo, cy_lo, ncx, seed, stream):
    """Grains (or clumps) in each cell."""
    n = cuda.grid(1)
    if n < out.shape[0]:
        out[n] = poisson(lam_cell, key(seed, stream, cx_lo + n % ncx, cy_lo + n // ncx), 0)


@cuda.jit(cache=True)
def scattered(buf, first, last, counts, slots, p, cx_lo, cy_lo, ncx, cell, fx0, fy0, seed, stream,
              phi, cover, act, pops, table, tab_lo, tab_per, rate, fast, cloud, px, by, bx, sub, bh, bw):
    """Grains at random places: one thread for every GRAINS of a cell."""
    t = first + cuda.grid(1)
    if t >= last:
        return
    n, part = t // slots, t % slots
    if part * GRAINS >= counts[n]:
        return
    cx, cy = cx_lo + n % ncx, cy_lo + n // ncx
    k = key(seed, stream, cx, cy)
    x0, y0, side = F(cx * cell - fx0), F(cy * cell - fy0), F(cell)
    for i in range(part * GRAINS, min((part + 1) * GRAINS, counts[n])):
        base = 8 * (i + 1)
        _grain(buf, k, base, x0 + _uniform(fast, k, base) * side, y0 + _uniform(fast, k, base + 1) * side,
               p, phi, cover, act, pops, table, tab_lo, tab_per, rate, fast, cloud, px, by, bx, sub, bh, bw)


@cuda.jit(cache=True)
def clumped(buf, first, last, counts, slots, p, mu, parts, cx_lo, cy_lo, ncx, cell, radius, reach, fx0, fy0, fx1, fy1, seed, layer,
            phi, cover, act, pops, table, tab_lo, tab_per, rate, fast, cloud, px, by, bx, sub, bh, bw):
    """Grains of one population in clumps: ``parts`` threads per clump."""
    t = first + cuda.grid(1)
    if t >= last:
        return
    n, c, part = t // slots, (t % slots) // parts, (t % slots) % parts
    if c >= counts[n]:
        return
    qx, qy = cx_lo + n % ncx, cy_lo + n // ncx
    kp = key(seed, CLUMP_STREAM + layer, qx, qy)
    cx = (qx + uniform(kp, 2 * c + 2)) * cell
    cy = (qy + uniform(kp, 2 * c + 3)) * cell
    if cx + reach < fx0 or cx - reach > fx1 or cy + reach < fy0 or cy - reach > fy1:
        return
    kk = key(seed, OFFSPRING_STREAM + layer * 64 + p, qx, qy)
    x0, y0 = F(cx - fx0), F(cy - fy0)
    off = (c + 1) * OFFSPRING_STRIDE
    total = poisson(mu, kk, off)
    end = total if part == parts - 1 else min((part + 1) * GRAINS, total)  # the last one takes a rare excess
    for i in range(part * GRAINS, end):
        base = off + 8 * (i + 1)
        rr = F(radius) * math.sqrt(_uniform(fast, kk, base))
        ang = TWO_PI * _uniform(fast, kk, base + 1)
        _grain(buf, kk, base, x0 + rr * math.cos(ang), y0 + rr * math.sin(ang),
               p, phi, cover, act, pops, table, tab_lo, tab_per, rate, fast, cloud, px, by, bx, sub, bh, bw)


@cuda.jit(cache=True)
def rows(buf, bh, tw, ss, dye, tpow, part):
    """One thread per row of sub-samples: adds up the ends of the discs, and gives each pixel's share.

    Leaves ``buf`` empty for the next block.
    """
    n = cuda.grid(1)
    if n >= bh:
        return
    at = n * tw * ss
    v = np.uint32(0)
    for x in range(tw):
        s = ZERO
        for _ in range(ss):
            v = np.uint32(v + buf[at])
            buf[at] = np.uint32(0)
            at += 1
            s += F(v) / FIXED if dye else tpow[min(int(v), 255)]
        part[n * tw + x] = s


@cuda.jit(cache=True)
def average(part, th, tw, ss, out):
    """One thread per pixel: the mean of its rows of sub-samples."""
    n = cuda.grid(1)
    if n >= th * tw:
        return
    y, x = n // tw, n % tw
    s = 0.0
    for a in range(ss):
        s += part[(y * ss + a) * tw + x]
    out[n] = s / (ss * ss)


@cuda.jit(cache=True)
def clear(buf):
    n = cuda.grid(1)
    if n < buf.shape[0]:
        buf[n] = 0
