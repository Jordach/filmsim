"""The analytic render of a RAW: OpenCL against the app.  ``python compare_analytic.py picture.RAF scale [film] [vendor …]``"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mc
import numpy as np
from analytic import Analytic

from filmsim import fast
from filmsim.io.raw import load_image, needs_full_size
from filmsim.presets.library import Library
from filmsim.presets.session import resolve_session
from filmsim.render import physical
from filmsim.render.interface import CancelToken
from filmsim.sim import dye, pipeline
from filmsim.sim.white_balance import WhiteBalance


def session(film: str):
    lib = Library()
    rs = resolve_session(lib, "session-example").resolved
    rs.stock = lib.resolve(film).model
    rs.session = rs.session.model_copy(update={"film": rs.session.film.model_copy(update={"stock": film})})
    return lib, rs


def picture(path: str, rs, scale: float):
    inp = rs.session.input
    return load_image(Path(path), WhiteBalance.of(inp), half_size=not needs_full_size(scale), highlights=inp.highlights.reconstruction, with_reference=False)


def record(lib, rs, img, scale: float) -> tuple[np.ndarray, float, dict]:
    """(the app's picture, seconds from exposure to scan, what the card needs to know)."""
    job: dict = {}
    real = physical.exposure, physical.spread, physical.PhysicalRenderer._develop, fast.invert, fast.levels

    def exposure(fm, lin, h_white, up, scene):
        job.update(fm=fm, lin=lin, h_white=h_white, up=up, t=time.perf_counter())
        return real[0](fm, lin, h_white, up, scene)

    def spread(phis, lit, px_um, check, ret):
        job.update(lit=lit, px_um=px_um)
        t = time.perf_counter()
        job["spread"] = real[1](phis, lit, px_um, check, ret)
        job["spread_s"] = time.perf_counter() - t
        return job["spread"]

    def develop(self, fm, phis, px_um, origin, seed, *a, **k):
        job.update(origin=origin, seed=seed)
        return real[2](self, fm, phis, px_um, origin, seed, *a, **k)

    def invert(t, *a):
        job["invert"] = a[:-1]
        return real[3](t, *a)

    def levels(lin, black, span, power, plain, out):
        job["plain"] = plain
        return real[4](lin, black, span, power, plain, out)

    physical.exposure, physical.spread, physical.PhysicalRenderer._develop, fast.invert, fast.levels = exposure, spread, develop, invert, levels
    try:
        img.developed = None
        out = physical.PhysicalRenderer(lib.curve_roots).render(rs, img, None, scale, CancelToken(), with_before=False).data
        seconds = time.perf_counter() - job["t"]
    finally:
        physical.exposure, physical.spread, physical.PhysicalRenderer._develop, fast.invert, fast.levels = real
    assert job["plain"] and rs.output.scan.blur_px == 0 and rs.output.scan.sharpen.amount == 0
    job["light"] = light_tables(job["fm"], job["px_um"])
    return out, seconds, job


def light_tables(fm, px_um):
    """What ``dye._multiply_three`` gets, with tables that reach far enough for any pixel."""
    got, real = [], dye._multiply_three

    def keep(q, ta, tb, tc, entries, per_unit, first, lit, out):
        got.append((None, (ta, tb, tc), entries, per_unit, first, lit))

    dye._multiply_three = keep
    try:
        pipeline._dye_channels(fm, [np.full((70, 70), 3.9 * m.spectra.max_density, np.float32) for m in fm.layers], px_um)
    finally:
        dye._multiply_three = real
    return got[0]


def main() -> None:
    path, scale = sys.argv[1], float(sys.argv[2])
    film = sys.argv[3] if len(sys.argv) > 3 else "portra-400-style"
    lib, rs = session(film)
    img = picture(path, rs, scale)
    record(lib, rs, img, scale)
    runs = [record(lib, rs, img, scale) for _ in range(2)]
    want, _, job = runs[-1]
    print(f"{film}, {want.shape[1]} × {want.shape[0]}, scale {scale}\n  app (CPU)      {min(r[1] for r in runs):.3f} s from exposure to scan, light spread {job['spread_s']:.3f}", flush=True)
    for vendor in sys.argv[4:] or ["NVIDIA"]:
        t = time.perf_counter()
        card = Analytic(mc.device(vendor))
        _ = card.kernels
        print(f"  {vendor}: kernels built in {time.perf_counter() - t:.2f} s", flush=True)
        blurred = card.render(job, stop_after="spread")
        for a, b in zip(blurred, job["spread"], strict=True):
            print(f"    light spread: largest difference {np.abs(a[0] - b[0]).max() / b[0].mean():.1e} of the mean, median {np.median(np.abs(a[0] - b[0]) / np.maximum(b[0], 1e-9)):.1e} of the value")
        del blurred
        got = card.render(job)
        d = np.abs(got - want)
        print(f"    picture: mean difference {d.mean():.2e}, 99.99% within {np.quantile(d[::3, ::3], 0.9999):.2e}, most {d.max():.2e}; memory on the card {card.most / 1e9:.2f} GB")
        whole = []
        for _ in range(5):
            t = time.perf_counter()
            card.render(job)
            whole.append(time.perf_counter() - t)
        t = time.perf_counter()
        card.render(job, screen=True)
        print(f"    {np.median(whole):.3f} s as float RGB (least {min(whole):.3f}), {time.perf_counter() - t:.3f} s as a screen picture")
        card.render(job, timed=True)
        print("    " + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in card.stages.items()))


if __name__ == "__main__":
    main()
