"""The analytic render of colour negative film through OpenCL, for the viability report.  Not part of the app.

It takes over what ``PhysicalRenderer.render`` has already worked out (film model, exposure, scanner set-up), so that only the
work per pixel is on the card.  Covers scans of three-dye negative film with halation, MTF, inhibitors, published curves, coupler limits and masks.
Left out, and refused: silver and reversal film, prints, infrared, clumps placed one by one, automatic balance, sharpening.
"""

from __future__ import annotations

import math
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import pyopencl as cl

from filmsim import fast
from filmsim.settings import spectral_grid
from filmsim.sim import colour, dye, grain, optics, upsample
from filmsim.sim.clump import explicit_needed
from filmsim.sim.emulsion import exposure_weights

F, I, L = np.float32, np.int32, np.int64  # noqa: E741
RW = cl.mem_flags.READ_WRITE


def f4(*v) -> np.ndarray:
    return np.array([*np.ravel(v), 0.0, 0.0, 0.0, 0.0][:4], F)


def radices(n: int) -> list[int]:
    out = []
    for r in (8, 4, 2, 5, 3):
        while n % r == 0:
            out.append(r)
            n //= r
    assert n == 1
    return out


class Analytic:
    def __init__(self, dev: cl.Device, options: str = "-cl-mad-enable -cl-no-signed-zeros") -> None:
        self.dev, self.options = dev, options
        self.ctx = cl.Context([dev])
        self.queue = cl.CommandQueue(self.ctx)
        self.stages: dict[str, float] = {}
        self.timed = False
        self.held = self.most = 0
        self.keep: dict = {}

    @cached_property
    def kernels(self) -> dict[str, cl.Kernel]:
        prg = cl.Program(self.ctx, Path(__file__).with_name("analytic.cl").read_text()).build(self.options)
        return {k.function_name: k for k in prg.all_kernels()}

    def run(self, name: str, size, *args) -> None:
        self.kernels[name](self.queue, size if isinstance(size, tuple) else (size,), None, *args)

    def table(self, a, dtype=F) -> cl.Buffer:
        """A small constant array."""
        return cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a, dtype))

    def field(self, n: int, zero: bool = False) -> cl.Buffer:
        b = cl.Buffer(self.ctx, RW, 4 * n)
        self.held += b.size
        self.most = max(self.most, self.held)
        if zero:
            cl.enqueue_fill_buffer(self.queue, b, F(0), 0, 4 * n)
        return b

    def free(self, *bufs) -> None:
        for b in bufs:
            self.held -= b.size
            b.release()

    def stage(self, name: str) -> None:
        if self.timed:
            self.queue.finish()
            now = time.perf_counter()
            self.stages[name] = self.stages.get(name, 0.0) + now - self.t
            self.t = now

    def read(self, b, shape, dtype=F) -> np.ndarray:
        out = np.empty(shape, dtype)
        cl.enqueue_copy(self.queue, out, b)
        return out

    # ------------------------------------------------------------ exposure and light spread

    def expose(self, lin, n, h_white, up, sens_or_weights, done) -> cl.Buffer:
        if isinstance(up, upsample.Faces):
            key = sens_or_weights.tobytes()
            if key not in done:
                done[key] = self.field(n)
                light = colour.illuminant_photons(spectral_grid()) * h_white * sens_or_weights
                self.run("expose_faces", n, lin, done[key], self.table(up.nodes), self.table(up.spectra @ light), I(len(up.nodes)))
            return done[key]
        w, t_blue, t_red = sens_or_weights
        tl = upsample.tails() if up is None else upsample.tails(spectral_grid(), up.basis)
        key = np.r_[w, t_blue, t_red].tobytes()
        if key not in done:
            done[key] = self.field(n)
            self.run("expose", n, lin, done[key], f4(w), np.array([t_blue, t_red], F), f4(tl.b_blue), f4(tl.b_red), F(h_white))
        return done[key]

    def weights(self, p, up, back: bool):
        if up is None:
            return (p.hal_weights, p.hal_tail_blue, p.hal_tail_red) if back else (p.weights, p.tail_blue, p.tail_red)
        if isinstance(up, upsample.Faces):
            return p.hal_sens if back else p.sens
        return exposure_weights(p.hal_sens if back else p.sens, spectral_grid(), up.basis)

    def fft(self, z, spare, nh, nw):
        """Forward transform in two dimensions: (result, the other buffer)."""
        for n, step, line, lines, down in ((nw, 1, nw, nh, 0), (nh, nw, 1, nw, 1)):
            tw = self.keep.get(n)
            if tw is None:
                a = -2.0 * math.pi * np.arange(n) / n
                tw = self.keep[n] = self.table(np.stack([np.cos(a), np.sin(a)], 1))
            length = 1
            for r in radices(n):
                self.run(f"pass{r}", (lines, n // r) if down else (n // r, lines), z, spare, tw, I(n), I(length), I(step), I(line), I(down))
                z, spare = spare, z
                length *= r
        return z, spare

    def spread(self, phis, backs, stock, px_um, h, w):
        """As ``optics.spread``.  ``phis``, ``backs``: per layer, per population, buffers; ``backs`` with their ratio ρ."""
        opt = stock.optics
        if not (opt.mtf or opt.halation):
            return phis
        pad = min(int(math.ceil(optics._reach_um(stock) / px_um)), optics.MAX_PAD_PX)
        nh, nw = optics._fast_size(h + 2 * pad), optics._fast_size(w + 2 * pad)
        f_max = 0.5 / px_um * math.sqrt(2.0)
        knee = min(f_max, 0.1)
        grid = np.r_[np.linspace(0.0, knee, 4000), np.linspace(knee, f_max, 1001)[1:]] if f_max > knee else np.linspace(0.0, f_max, 4000)
        above = 1000 / (f_max - knee) if f_max > knee else 0.0
        back, strength = optics.halation_kernel(stock, grid) if opt.halation else (np.zeros_like(grid), 0.0)
        z, spare = self.field(2 * nh * nw), self.field(2 * nh * nw)
        ems = [lay for lay in stock.layers if isinstance(lay, optics.EmulsionLayer)]
        out = []
        for li, lay in enumerate(ems):
            m = optics.mtf(stock, lay, grid) if opt.mtf else np.ones_like(grid)
            done, res = {}, []
            for ph, (ret, rho) in zip(phis[li], backs[li] if backs else [(p, 0.0) for p in phis[li]], strict=True):
                k = id(ph), id(ret)
                if k not in done:
                    norm = 1.0 + strength * rho
                    t = self.table(np.stack([m / norm, back * m / norm], 1))
                    self.run("pack", (nw, nh), ph, ret, z, I(h), I(w), I(pad))
                    z, spare = self.fft(z, spare, nh, nw)
                    self.run("transfer", (nw, nh), z, t, F(px_um), F(knee), F(3999 / knee), F(above), I(len(grid) - 1))
                    z, spare = self.fft(z, spare, nh, nw)
                    done[k] = self.field(h * w)
                    self.run("unpack", (w, h), z, done[k], I(pad), I(nw), F(1.0 / (nh * nw)))
                res.append(done[k])
            out.append(res)
        self.queue.finish()
        self.free(z, spare)
        return out

    # ------------------------------------------------------------ development

    def interp_table(self, xp, fp):
        xs, fs, slope = fast.table(xp, fp)
        return self.table(xs), self.table(fs), self.table(slope), I(len(xs))

    def covering(self, fm, phis, px_um, h, w):
        n = h * w
        per_unit = (grain.LUT_SIZE - 1) / (grain.LUT_LOG_PHI[1] - grain.LUT_LOG_PHI[0])
        self.at = f4(10.0 ** grain.LUT_LOG_PHI[0], math.log10(2.0) * per_unit, grain.LUT_LOG_PHI[0] * per_unit, grain.LUT_SIZE - 1 - 1e-3)
        self.luts = [[self.table(np.stack([t.m1, t.m2], 1)) for t in m.luts] for m in fm.layers]
        base, inhib = [], []
        for m, ph, luts in zip(fm.layers, phis, self.luts, strict=True):
            assert m.is_dye and not m.by_rate
            f = self.field(n, zero=True)
            for p, t in zip(ph, luts, strict=True):
                self.run("add_fraction", n, p, t, self.at, F(1.0 / m.capacity), f)
            base.append(f)
            inhib.append(self.field(n, zero=True))
        spread = {}
        for s in fm.inhibition:
            i, j = fm.index(s.source), fm.index(s.target)
            if i is None or j is None:
                continue
            key = i, s.runs_out_at, s.spread_um
            if key not in spread:
                a, sigma = self.field(n), s.spread_um / px_um
                self.run("released", n, base[i], F(s.runs_out_at or 0.0), a)
                assert sigma <= 48
                if sigma > 0.05:
                    r = max(1, int(3 * sigma + 0.5))
                    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=F) / sigma) ** 2)
                    k, b = self.table(k / k.sum()), self.field(n)
                    self.run("blur", (w, h), a, b, k, I(r), I(1))
                    self.run("blur", (w, h), b, a, k, I(r), I(0))
                    self.free(b)
                spread[key] = a
            self.run("add_scaled", n, inhib[j], spread[key], F(s.strength))
        for m, b, c in zip(fm.layers, base, inhib, strict=True):
            t = self.interp_table(m.match.fraction, m.match.factor) if m.match is not None else self.interp_table([0.0, 1.0], [1.0, 1.0])
            self.run("covering", n, b, c, F(m.local), *t)
        self.free(*base, *spread.values())
        return inhib

    def dye_layer(self, m, luts, phis, cover, px_um, h, w, origin, seed, stream) -> cl.Buffer:
        n = h * w
        assert m.clump is None or not explicit_needed(m.clump.radius, px_um)
        lam = self.field(2 * n, zero=True)
        for p, ph, t in zip(m.pops, phis, luts, strict=True):
            self.run("add_coverage", n, ph, cover, t, self.at, F(m.run_out(p, 1.0) if m.limited(p) else 0.0), lam)
        # the tables of LayerModel.picture_statistics
        lo, hi = m.reach_span
        rows = [m.reach, m.third, m.third_reach, (m.reach - lo) / max(hi - lo, 1e-9)]
        parts = [fast.table(m.third_lam, r) for r in rows]
        spans = [(float(r.min()), float(r.max())) for r in (m.reach, m.third_reach)]
        ap = np.array([[f(v, px_um) for v in np.linspace(*s, 9)] for f, s in zip((dye.cloud_aperture, grain.aperture_third), spans, strict=True)], F)
        area, cl_ = px_um * px_um, m.clump
        clump = cl_.f**2 / (cl_.lp * area) * dye.cloud_aperture(cl_.radius_eff, px_um) / grain.LN10**2 if cl_ is not None else 0.0
        per = [8.0 / max(s[1] - s[0], 1e-9) for s in spans]
        amount, var, third, share = (self.field(n) for _ in range(4))
        self.run("statistics", n, lam, cover, F(max(m.covering, 1e-12)), self.table(parts[0][0]), self.table(np.stack([p[1] for p in parts], 1)),
                 self.table(np.stack([p[2] for p in parts], 1)), I(len(parts[0][0])), f4(spans[0][0], per[0], spans[1][0], per[1]), self.table(ap.T), I(9),
                 f4(1.0 / area / grain.LN10**2, clump, 1.0 / px_um**4 / grain.LN10**3), amount, var, third, share)
        self.free(lam)
        spread = dye.cloud_kernels(m.cloud, px_um)[0]
        near, far = (dye.cloud_kernels(max(v, m.cloud), px_um)[1] for v in m.reach_span)
        rs, rn, r = (k.shape[0] // 2 for k in (spread, near, far))
        assert r <= dye.MAX_DIRECT_REACH
        d = r - rn
        both = float((near * far[d : d + 2 * rn + 1, d : d + 2 * rn + 1]).sum())
        white, out = self.field((h + 2 * r) * (w + 2 * r)), self.field(n)
        self.run("noise", (w + 2 * r, h + 2 * r), white, L(origin[0] - r), L(origin[1] - r), L(seed), L(stream))
        mixed = hi > 1.1 * lo
        self.run("dye_grain", (w, h), amount, var, third, share, white, self.table(spread), I(rs), self.table(far), I(r), self.table(near), I(rn if mixed else -1), F(both), out)
        self.free(amount, var, third, share, white)
        return out

    # ------------------------------------------------------------ the whole render

    def render(self, job: dict, screen: bool = False, timed: bool = False, stop_after: str = "") -> np.ndarray:
        """``job``: from ``compare_analytic.record``.  The scan as float RGB, or as Qt's 0xffRRGGBB (``screen``)."""
        fm, lin, h_white, up, px_um, stock = (job[k] for k in ("fm", "lin", "h_white", "up", "px_um", "lit"))
        h, w = lin.shape[:2]
        n = h * w
        self.stages, self.timed, self.t = {}, timed, time.perf_counter()
        self.held = self.most = 0
        x = self.field(3 * n)
        cl.enqueue_copy(self.queue, x, np.ascontiguousarray(lin, F))
        self.stage("to the card")
        done: dict = {}
        phis = [[self.expose(x, n, h_white, up, self.weights(p, up, False), done) for p in m.pops] for m in fm.layers]
        backs = [[(self.expose(x, n, h_white, up, self.weights(p, up, True), done), p.halation_ratio) for p in m.pops] for m in fm.layers] if stock.optics.halation else None
        self.stage("exposure")
        lit = self.spread(phis, backs, stock, px_um, h, w)
        if lit is not phis:
            self.free(*done.values())
        self.free(x)
        self.stage("light spread")
        if stop_after == "spread":
            return [[self.read(b, (h, w)) for b in lay] for lay in lit]
        covers = self.covering(fm, lit, px_um, h, w)
        self.stage("inhibitors")
        amounts = [self.dye_layer(m, t, ph, c, px_um, h, w, job["origin"], job["seed"], i)
                   for i, (m, t, ph, c) in enumerate(zip(fm.layers, self.luts, lit, covers, strict=True))]
        self.free(*{id(b): b for lay in lit for b in lay}.values(), *covers)
        self.stage("development and grain")
        if stop_after == "amounts":
            return [self.read(b, (h, w)) for b in amounts]
        q, tables, entries, per_unit, first, lit_ = job["light"]
        offset, slope, matrix, shift, black, shoulder = job["invert"]
        out = self.field(3 * n)
        self.run("scan", n, *amounts, *(self.table(t) for t in tables), np.array([*entries, 0], I), f4(per_unit), f4(first), self.table(lit_), I(lit_.shape[1]),
                 f4(offset), f4(slope), *(f4(r) for r in matrix), f4(shift), f4(black), F(shoulder), out)
        self.free(*amounts)
        self.stage("dyes and scan")
        if screen:
            s = self.field(n)
            self.run("to_screen", n, out, s)
            res = self.read(s, (h, w), np.uint32)
            self.free(s)
        else:
            res = self.read(out, (h, w, 3))
        self.free(out)
        self.stage("back from the card")
        return res
