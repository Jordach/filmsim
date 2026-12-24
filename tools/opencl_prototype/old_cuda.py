"""The app's former ``sim/gpu.py``, with numba-cuda: kept to compare with.  Not part of the app.

Optional: ``pip install filmsim[gpu]``.  The picture is the CPU's to within rounding, so which
of them made it is not stored with the image.  It can be switched off in the preferences; the
environment variable ``FILMSIM_GPU`` (0 or 1) goes before those.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import threading
from functools import cache

import numpy as np

from filmsim.settings import performance
from filmsim.sim.grain import develop_probability_v

LOG = logging.getLogger(__name__)
SUBSAMPLES = 1 << 27  # per block: 4 bytes each on the card
WRITES_PER_LAUNCH = 5e9  # at most: well under Windows' limit of 2 s
THREADS = 128
TABLE_LN = (-20.0, 8.0)  # ln λ
TABLE_SIZE = 8192

FAST = False
_lock = threading.Lock()  # one block at a time: a preview can cut in on an export
_buf = None
_loading = threading.Lock()


def _load():
    """(kernels, cuda, "") or (None, None, why not)."""
    with _loading:
        return _load_once()


@cache
def _load_once():
    if importlib.util.find_spec("numba_cuda") is None:
        return None, None, 'The package numba-cuda isn\'t installed: pip install -e ".[gpu]"'
    old_name = not hasattr(np, "row_stack")
    if old_name:  # numba-cuda 0.30 still looks for a name that NumPy 2.5 dropped
        np.row_stack = np.vstack
    try:
        from numba import cuda

        if not cuda.is_available():
            return None, None, "No usable NVIDIA card or driver found."
        import cuda_kernels as gpu_kernels
        from numba.cuda.core import config

        config.DISABLE_PERFORMANCE_WARNINGS = 1  # it warns about small launches, which small pictures need
        out = cuda.device_array(1, np.uint32)
        gpu_kernels.clear[1, 1](out)  # loads the rest of numba-cuda, and shows that kernels run
        cuda.synchronize()
        return gpu_kernels, cuda, ""
    except Exception as e:  # noqa: BLE001 - whatever is wrong with the driver or package, the CPU still works
        LOG.info("GPU not used: %s", e)
        return None, None, f"{type(e).__name__}: {e}"
    finally:
        if old_name:
            del np.row_stack


def forced() -> bool | None:
    """What the environment says, if anything."""
    env = os.environ.get("FILMSIM_GPU", "")
    return env != "0" if env else None


def wanted() -> bool:
    f = forced()
    return performance().gpu if f is None else f


def fast() -> bool:
    """Quicker random numbers, which change a few grains."""
    return FAST


def available() -> bool:
    return wanted() and _load()[0] is not None


def status() -> tuple[bool, str]:
    """(can it be used, the card's name or why not), whether it is wanted or not."""
    _, cuda, why = _load()
    if cuda is None:
        return False, why
    name = cuda.get_current_device().name
    return True, f"{name.decode() if isinstance(name, bytes) else name}, ready"


def release() -> None:
    """Give the card's memory back, unless a render is using it."""
    global _buf
    if _lock.acquire(blocking=False):
        _buf = None
        _lock.release()


def device_errors() -> tuple[type[Exception], ...]:
    """What a failing card or driver raises."""
    from numba.cuda.cudadrv.driver import CudaAPIError
    from numba.cuda.cudadrv.error import CudaSupportError

    return CudaAPIError, CudaSupportError, MemoryError


@cache
def _develop_table(k: tuple[float, ...]) -> np.ndarray:
    lam = np.exp(np.linspace(*TABLE_LN, TABLE_SIZE))
    return np.stack([develop_probability_v(np.float64(v), lam) for v in k]).astype(np.float32)


def _blocks(threads: int) -> int:
    return (threads + THREADS - 1) // THREADS


def render_layer(phi, cover, act, n, mu, sg, dcap, qe, kdev, fog, thick, rate, px_um, origin_um, seed, layer, ss,
                 cell_um, rmax_um, rtyp_um, clump, tpow, cloud, window, out, check=None, grown=None) -> None:
    """As ``mc._render_tiles``, for the rows and columns in ``window``.  ``clump``: (λp, R, cell, grains per clump) or None."""
    global _buf
    kern, cuda, why = _load()
    if kern is None:
        raise RuntimeError(why)
    f = np.float32
    sub = px_um / ss
    side = max(1, min(1024, int(math.isqrt(SUBSAMPLES)) // ss))
    pops = cuda.to_device(np.stack([mu, sg, dcap, qe, fog, thick], axis=1).astype(f))
    table = cuda.to_device(_develop_table(tuple(float(v) for v in kdev)))
    per = (TABLE_SIZE - 1) / (TABLE_LN[1] - TABLE_LN[0])

    def field(a):
        plain = np.empty((1, *a.shape) if a.ndim == 2 else a.shape, f)  # numba-cuda counts ``a[None]`` element by element
        plain[...] = a
        return cuda.to_device(plain)

    fields = [field(a) for a in (phi, cover, act)]
    powers = cuda.to_device(np.asarray(tpow, f))
    writes = 10.0 + 4.0 * rtyp_um / 2.0 / sub  # per grain, roughly: two for each row of its disc
    step = max(THREADS, int(WRITES_PER_LAUNCH / writes / kern.GRAINS))

    def launch(kernel, total, *args):
        for first in range(0, total, step):
            last = min(total, first + step)
            kernel[_blocks(last - first), THREADS](_buf, first, last, *args)
            cuda.synchronize()
            if check is not None:
                check()

    def counted(total, *args):
        """Grains or clumps per cell, and the most in any."""
        c = cuda.device_array(total, np.int32)
        kern.count[_blocks(total), THREADS](c, *args)
        return c, int(c.copy_to_host().max())

    rows, cols = window
    for y in range(rows.start, rows.stop, side):
        for x in range(cols.start, cols.stop, side):
            th, tw = min(side, rows.stop - y), min(side, cols.stop - x)
            bh, bw = th * ss, tw * ss
            fx0, fy0 = origin_um[0] + x * px_um, origin_um[1] + y * px_um
            fx1, fy1 = fx0 + tw * px_um, fy0 + th * px_um
            tail = (*fields, pops, table, f(TABLE_LN[0]), f(per), int(rate), int(fast()), f(cloud), f(px_um), y, x, f(sub), bh, bw)
            with _lock:
                try:
                    if _buf is None or _buf.shape[0] < bh * bw:
                        _buf = None
                        _buf = cuda.device_array(max(bh * bw, min(side * ss, 4096) ** 2), np.uint32)
                        kern.clear[_blocks(_buf.shape[0]), THREADS](_buf)

                    def cells(size, reach, box=(fx0, fy0, fx1, fy1)):
                        lo = [math.floor((v - reach) / size) for v in box[:2]]
                        hi = [math.floor((v + reach) / size) for v in box[2:]]
                        return lo[0], lo[1], hi[0] - lo[0] + 1, hi[1] - lo[1] + 1

                    for p in range(len(n)):
                        if n[p] > 0.0:
                            cx, cy, nx, ny = cells(cell_um, rmax_um)
                            stream = layer * 64 + p
                            c, most = counted(nx * ny, float(n[p] * cell_um * cell_um), cx, cy, nx, seed, stream)
                            slots = -(-most // kern.GRAINS)
                            launch(kern.scattered, nx * ny * slots, c, max(slots, 1), p, cx, cy, nx, cell_um, fx0, fy0, seed, stream, *tail)
                        if clump is not None and clump[3][p] > 0.0:
                            lp, radius, ccell, each = clump
                            reach, mu = radius + rmax_um, float(each[p])
                            cx, cy, nx, ny = cells(ccell, reach)
                            c, most = counted(nx * ny, float(lp * ccell * ccell), cx, cy, nx, seed, kern.CLUMP_STREAM + layer)
                            parts = math.ceil((mu + 4.0 * math.sqrt(mu) + 4.0) / kern.GRAINS)
                            launch(kern.clumped, nx * ny * most * parts, c, max(most * parts, 1), p, mu, parts, cx, cy, nx, ccell, radius, reach,
                                   fx0, fy0, fx1, fy1, seed, layer, *tail)
                    part = cuda.device_array(bh * tw, np.float32)
                    kern.rows[_blocks(bh), THREADS](_buf, bh, tw, ss, cloud >= 0.0, powers, part)
                    res = cuda.device_array(th * tw, np.float64)
                    kern.average[_blocks(th * tw), THREADS](part, th, tw, ss, res)
                    out[y : y + th, x : x + tw] = res.copy_to_host().reshape(th, tw)
                except BaseException:
                    _buf = None  # left half drawn
                    raise
            if grown is not None:
                grown(th * tw / ((rows.stop - rows.start) * (cols.stop - cols.start)))
