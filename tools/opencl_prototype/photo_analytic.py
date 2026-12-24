"""The app on a RAW, with and without the graphics card: ``python photo_analytic.py picture.RAF scale film,development,output …``  Saves nothing."""

import os
import sys
import time

import numpy as np

from filmsim.io.raw import load_image, needs_full_size
from filmsim.presets.library import Library
from filmsim.presets.session import resolve_session
from filmsim.render.input_stage import film_input
from filmsim.render.interface import CancelToken
from filmsim.render.physical import PhysicalRenderer
from filmsim.sim import gpu
from filmsim.sim.white_balance import WhiteBalance

path, scale = sys.argv[1], float(sys.argv[2])
lib = Library()
base = resolve_session(lib, "session-example").resolved
inp = base.session.input
im = load_image(path, WhiteBalance.of(inp), half_size=not needs_full_size(scale), highlights=inp.highlights.reconstruction, with_reference=False)
t = time.perf_counter()
film_input(inp, im, None, scale, CancelToken())
print(f"input stage {time.perf_counter() - t:.2f} s (CPU, part of every full-size render, kept between previews)")
for job in sys.argv[3:]:
    film, dev, output = job.split(",")
    rs = resolve_session(lib, "session-example").resolved
    rs.stock, rs.development, rs.output = (lib.resolve(i).model for i in (film, dev, output))
    if rs.output.mode == "print":
        rs.paper_stock, rs.paper_development = (lib.resolve(i).model for i in (rs.output.print.paper_stock, rs.output.print.paper_development))
    got = {}
    for on in "10":
        os.environ["FILMSIM_GPU"] = on
        if on == "1":
            card = gpu.film()
            card.most = 0
        seconds = []
        for _ in range(4 if on == "1" else 2):
            im.developed = None
            t = time.perf_counter()
            out = PhysicalRenderer(lib.curve_roots).render(rs, im, None, scale, CancelToken())
            seconds.append(time.perf_counter() - t)
        got[on] = out.data
        t = time.perf_counter()
        PhysicalRenderer(lib.curve_roots).render(rs, im, None, scale, CancelToken())
        got[on + "s"] = min(seconds[1:]), time.perf_counter() - t
        assert ("(GPU)" in out.note) == (on == "1"), out.note
    d = np.abs(got["1"] - got["0"])
    print(f"{film} {output} {out.data.shape[1]} × {out.data.shape[0]}: CPU {got['0s'][0]:.2f} s, card {got['1s'][0]:.2f} s; again with the film kept {got['0s'][1]:.2f}, {got['1s'][1]:.2f}; "
          f"mean difference {d.mean():.1e}, 99.99% within {np.quantile(d[::5, ::5], 0.9999):.1e}, most {d.max():.1e}", flush=True)
