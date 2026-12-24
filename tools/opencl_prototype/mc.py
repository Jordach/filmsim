"""Monte Carlo grain through OpenCL: a stand-in for ``filmsim.sim.gpu.render_layer`` with the same arguments.

A prototype for the viability report, not part of the app.  ``Card(device).render_layer`` can be put in its place.
"""

from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path

import numpy as np
import pyopencl as cl
from numba import njit, prange

from filmsim.sim.gpu import SUBSAMPLES, TABLE_LN, TABLE_SIZE, WRITES_PER_LAUNCH, _develop_table
from filmsim.sim.rng import key, poisson

F, I, L, D = np.float32, np.int32, np.int64, np.float64  # noqa: E741
BLOCK = np.dtype([(n, F) for n in ("tab_lo", "tab_per", "cloud", "px", "sub")]
                 + [(n, I) for n in ("rate", "by", "bx", "bh", "bw", "h", "w", "ah", "aw", "tab")])
CLUMP_STREAM = 900_000
EXACT, BITS23, BITS32 = range(3)


@njit(cache=True, parallel=True)
def _count(lam, cx, cy, nx, seed, stream, out):
    for n in prange(out.size):
        out[n] = poisson(lam, key(seed, stream, cx + n % nx, cy + n // nx), 0)


def device(vendor: str) -> cl.Device:
    for p in cl.get_platforms():
        for d in p.get_devices():
            if vendor.lower() in (p.name + d.name).lower():
                return d
    raise LookupError(f"no OpenCL device called {vendor}")


class Card:
    def __init__(self, dev: cl.Device, uniform: int = EXACT, options: str = "", group: int = 128, grains: int = 64, single: bool = False) -> None:
        self.single = single  # no double precision on the card
        self.dev, self.uniform, self.options, self.group, self.grains = dev, uniform, options, group, grains
        self.ctx = cl.Context([dev])
        self.queue = cl.CommandQueue(self.ctx)
        self.buf, self.size = None, 0

    @cached_property
    def kernels(self) -> dict[str, cl.Kernel]:
        src = Path(__file__).with_name("mc.cl").read_text()
        prg = cl.Program(self.ctx, src).build(f"-DUNIFORM={self.uniform} -DGRAINS={self.grains} {'-DSINGLE' * self.single} {self.options}")
        return {k.function_name: k for k in prg.all_kernels()}

    def run(self, name: str, threads: int, *args) -> None:
        g = self.group
        self.kernels[name](self.queue, (-(-threads // g) * g,), (g,), *args)

    def to_device(self, a: np.ndarray) -> cl.Buffer:
        return cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def empty(self, bytes_: int) -> cl.Buffer:
        return cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, max(bytes_, 4))

    def render_layer(self, phi, cover, act, n, mu, sg, dcap, qe, kdev, fog, thick, rate, px_um, origin_um, seed, layer, ss,
                     cell_um, rmax_um, rtyp_um, clump, tpow, cloud, window, out, check=None, grown=None) -> None:
        sub = px_um / ss
        side = max(1, min(1024, int(math.isqrt(SUBSAMPLES)) // ss))
        pops = [self.to_device(row) for row in np.stack([mu, sg, dcap, qe, fog, thick], axis=1).astype(F)]
        tables = [self.to_device(row) for row in _develop_table(tuple(float(v) for v in kdev))]
        fields = [self.to_device(np.asarray(p, F)) for p in phi]
        cover_b, act_b = self.to_device(np.asarray(cover, F)), self.to_device(np.asarray(act, F))
        powers = self.to_device(np.asarray(tpow, F))
        writes = 10.0 + 4.0 * rtyp_um / 2.0 / sub
        step = max(self.group, int(WRITES_PER_LAUNCH / writes / self.grains))
        b = np.zeros(1, BLOCK)
        b["tab_lo"], b["tab_per"], b["tab"] = TABLE_LN[0], (TABLE_SIZE - 1) / (TABLE_LN[1] - TABLE_LN[0]), TABLE_SIZE
        b["cloud"], b["px"], b["sub"], b["rate"] = cloud, px_um, sub, rate
        (b["h"], b["w"]), (b["ah"], b["aw"]) = cover.shape, act.shape

        def launch(name, total, *args):
            for first in range(0, total, step):
                last = min(total, first + step)
                self.run(name, last - first, self.buf, L(first), L(last), *args)
                self.queue.finish()
                if check is not None:
                    check()

        def counted(total, lam, cx, cy, nx, stream):
            if self.single:
                host = np.empty(total, I)
                _count(lam, cx, cy, nx, seed, stream, host)
                return self.to_device(host), int(host.max())
            c = self.empty(4 * total)
            self.run("count", total, c, I(total), D(lam), L(cx), L(cy), I(nx), L(seed), L(stream))
            host = np.empty(total, I)
            cl.enqueue_copy(self.queue, host, c)
            return c, int(host.max())

        rows, cols = window
        for y in range(rows.start, rows.stop, side):
            for x in range(cols.start, cols.stop, side):
                th, tw = min(side, rows.stop - y), min(side, cols.stop - x)
                bh, bw = th * ss, tw * ss
                fx0, fy0 = origin_um[0] + x * px_um, origin_um[1] + y * px_um
                fx1, fy1 = fx0 + tw * px_um, fy0 + th * px_um
                b["by"], b["bx"], b["bh"], b["bw"] = y, x, bh, bw
                if self.size < bh * bw:
                    self.size = -(-max(bh * bw, min(side * ss, 4096) ** 2) // self.group) * self.group
                    self.buf = self.empty(4 * self.size)
                    self.run("clear", self.size, self.buf)

                def cells(size, reach, box=(fx0, fy0, fx1, fy1)):
                    lo = [math.floor((v - reach) / size) for v in box[:2]]
                    hi = [math.floor((v + reach) / size) for v in box[2:]]
                    return lo[0], lo[1], hi[0] - lo[0] + 1, hi[1] - lo[1] + 1

                for p in range(len(n)):
                    tail = fields[p], cover_b, act_b, pops[p], tables[p], b
                    if n[p] > 0.0:
                        cx, cy, nx, ny = cells(cell_um, rmax_um)
                        stream = layer * 64 + p
                        c, most = counted(nx * ny, n[p] * cell_um * cell_um, cx, cy, nx, stream)
                        slots = -(-most // self.grains)
                        where = (F(cell_um), F(cx * cell_um - fx0), F(cy * cell_um - fy0)) if self.single else (D(cell_um), D(fx0), D(fy0))
                        launch("scattered", nx * ny * slots, c, I(max(slots, 1)), L(cx), L(cy), I(nx), *where, L(seed), L(stream), *tail)
                    if clump is not None and clump[3][p] > 0.0:
                        lp, radius, ccell, each = clump
                        reach, m = radius + rmax_um, float(each[p])
                        cx, cy, nx, ny = cells(ccell, reach)
                        c, most = counted(nx * ny, lp * ccell * ccell, cx, cy, nx, CLUMP_STREAM + layer)
                        parts = math.ceil((m + 4.0 * math.sqrt(m) + 4.0) / self.grains)
                        launch("clumped", nx * ny * most * parts, c, I(max(most * parts, 1)), I(p), D(m), I(parts), L(cx), L(cy), I(nx), D(ccell), D(radius),
                               D(reach), D(fx0), D(fy0), D(fx1), D(fy1), L(seed), L(layer), *tail)
                part, res = self.empty(4 * bh * tw), self.empty(4 * th * tw)
                self.run("rows", bh, self.buf, I(bh), I(tw), I(ss), I(cloud >= 0.0), powers, part)
                self.run("average", th * tw, part, I(th), I(tw), I(ss), res)
                host = np.empty((th, tw), F)
                cl.enqueue_copy(self.queue, host, res)
                out[y : y + th, x : x + tw] = host
                if grown is not None:
                    grown(th * tw / ((rows.stop - rows.start) * (cols.stop - cols.start)))
