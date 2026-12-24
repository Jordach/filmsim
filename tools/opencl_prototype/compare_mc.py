"""Monte Carlo grain: OpenCL against the app's CUDA kernels and CPU loops.  ``python compare_mc.py [pixels per side] [vendor …]``"""

from __future__ import annotations

import os
import sys
import time

import mc as ocl
import numpy as np

from filmsim import settings
from filmsim.presets.library import Library
from filmsim.sim import gpu, mc
from filmsim.sim.pipeline import covering, neutral_phi, prepare, typical_covering

FILMS = [("generic-bw-pan-400", "bw-standard"), ("tri-x-400-style", "d76-standard"), ("portra-400-style", "c41-standard"),
         ("velvia-50-style", "e6-standard"), ("velvia-50-style", "c41-standard")]


ONLY = os.environ.get("ONLY", "")


def layer(lib, film, dev, px, hw):
    """First layer under a grey ramp of eight stops, as in ``tests/test_gpu.py``."""
    fm = prepare(lib.resolve(film).model, lib.resolve(dev).model)
    h = 8.0 / fm.stock.box_iso * 2.0 ** np.linspace(-4, 4, hw[1])
    phis = [neutral_phi(m, h) for m in fm.layers]
    cover = covering(fm, phis, 1.0, uniform=True)[0]

    def wide(v):
        return np.broadcast_to(np.asarray(v, np.float32), hw).copy()

    return (fm.layers[0], [wide(p) for p in phis[0]], wide(cover), px, (50.0, -30.0), 3, 0), {"typical": typical_covering(fm)[0]}


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    cards = {}
    for v in sys.argv[2:] or ["NVIDIA"]:
        for name, u in (("exact", ocl.EXACT), ("32 bits", ocl.BITS32), ("23 bits", ocl.BITS23)):
            t = time.perf_counter()
            c = cards[f"OpenCL {v} {name}"] = ocl.Card(ocl.device(v), u)
            _ = c.kernels
            print(f"{v} {name}: built in {time.perf_counter() - t:.2f} s")
        c = cards[f"OpenCL {v} no doubles"] = ocl.Card(ocl.device(v), ocl.BITS32, single=True)
        _ = c.kernels
    lib, cuda = Library(), gpu.render_layer
    os.environ["FILMSIM_GPU"] = "1"
    assert gpu.available(), gpu._load()[2]
    for film, dev in FILMS:
        if ONLY and ONLY not in film:
            continue
        args, kw = layer(lib, film, dev, 4.6, (n, n))
        ways = {}
        if n <= 256:
            os.environ["FILMSIM_GPU"] = "0"
            t = time.perf_counter()
            ways["CPU"] = mc.render_layer(*args, **kw)[0], time.perf_counter() - t
            os.environ["FILMSIM_GPU"] = "1"
        todo = {"CUDA exact": (cuda, False), "CUDA 23 bits": (cuda, True)} | {k: (c.render_layer, False) for k, c in cards.items()}
        for name, (fn, quick) in todo.items():
            settings._performance = None
            gpu.render_layer, was = fn, gpu.fast
            gpu.fast = lambda quick=quick: quick
            try:
                mc.render_layer(*args, **kw)
                t = time.perf_counter()
                ways[name] = mc.render_layer(*args, **kw)[0], time.perf_counter() - t
            finally:
                gpu.render_layer, gpu.fast = cuda, was
        ref = next(iter(ways.values()))[0]
        grain = (ref - ref.mean(axis=0)).std()
        print(f"\n{film}, {dev}, {n} × {n}; differences ÷ grain (standard deviation), against {next(iter(ways))}")
        for name, (a, s) in ways.items():
            d = np.abs(a - ref)
            print(f"  {name:28s} {s:7.2f} s   mean {d.mean() / grain:.5f}   rms {d.std() / grain:.5f}   most {d.max() / grain:.3f}   pixels over a tenth {(d > 0.1 * grain).mean():.5%}")


if __name__ == "__main__":
    main()
