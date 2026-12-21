"""Counter-based hashed RNG (§3.1, §3.11).

Grains are never stored.  Every random number is a pure function of
``(seed, stream…, index)``, so the same seed gives the same grain at the same
film position, whatever the ROI, tile order or thread count.  The mixer is
SplitMix64's finaliser.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_OFFSET = 1 << 40  # keeps negative cell coordinates distinct after the uint64 cast


@njit(cache=True, inline="always")
def mix64(z):
    z = np.uint64(z)
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def key(a, b, c, d):
    """Combine four integers (may be negative) into one 64-bit key."""
    h = mix64(np.uint64(a + _OFFSET) * _GOLDEN)
    h = mix64(h ^ (np.uint64(b + _OFFSET) * _GOLDEN))
    h = mix64(h ^ (np.uint64(c + _OFFSET) * _GOLDEN))
    return mix64(h ^ (np.uint64(d + _OFFSET) * _GOLDEN))


@njit(cache=True, inline="always")
def uniform(k, i):
    """Uniform in (0, 1) from key ``k`` and counter ``i``."""
    h = mix64(k + np.uint64(i + 1) * _GOLDEN)
    return (np.float64(h >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)


@njit(cache=True, inline="always")
def normal(k, i):
    """Standard normal (Box–Muller) from counters ``2i`` and ``2i+1``."""
    u1 = uniform(k, 2 * i)
    u2 = uniform(k, 2 * i + 1)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit(cache=True)
def poisson(lam, k, i):
    """Poisson(lam) by inversion of one uniform (normal approximation above 400)."""
    if lam <= 0.0:
        return 0
    if lam > 400.0:
        v = lam + math.sqrt(lam) * normal(k, i)
        return max(0, int(v + 0.5))
    u = uniform(k, i)
    p = math.exp(-lam)
    c = p
    n = 0
    while u > c and n < 10000:
        n += 1
        p *= lam / n
        c += p
    return n


@njit(cache=True, parallel=True)
def _normal_field(h, w, x0, y0, seed, stream, out):
    for y in prange(h):
        for x in range(w):
            k = key(seed, stream, x0 + x, y0 + y)
            out[y, x] = normal(k, 0)


def normal_field(h: int, w: int, x0: int, y0: int, seed: int, stream: int) -> np.ndarray:
    """Standard-normal field addressed by absolute pixel coordinates."""
    out = np.empty((h, w), np.float32)
    _normal_field(h, w, int(x0), int(y0), int(seed), int(stream), out)
    return out
