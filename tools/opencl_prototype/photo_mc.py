"""Monte Carlo grain on a real picture through the whole app.  ``python photo_mc.py picture.RAF way side [film dev]``, way: app, cuda, cuda-fast, opencl, opencl-32.
``side``: of the square cut from the middle of the full-size picture, 0 for all of it.  Saves nothing."""

import sys
import time

import mc as ocl
import numpy as np
import old_cuda as old
from compare_analytic import picture, session

from filmsim.render.interface import CancelToken, Rect
from filmsim.render.physical import PhysicalRenderer
from filmsim.sim import gpu

path, ways, side = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
lib, rs = session(sys.argv[4] if len(sys.argv) > 4 else "portra-400-style")
if len(sys.argv) > 5:
    rs.development = lib.resolve(sys.argv[5]).model
rs.session = rs.session.model_copy(update={"render": rs.session.render.model_copy(update={"grain": "monte_carlo"})})
img = picture(path, rs, 1.0)
h, w = img.full_hw
roi = Rect((w - side) // 2, (h - side) // 2, side, side) if side else None
app, first = gpu.render_layer, None
assert gpu.available()
for way in ways:
    old.FAST = way == "cuda-fast"
    if way.startswith("opencl"):
        card = ocl.Card(ocl.device("NVIDIA"), ocl.BITS32 if way == "opencl-32" else ocl.EXACT)
        gpu.render_layer = card.render_layer
    else:
        gpu.render_layer = app if way == "app" else old.render_layer
    PhysicalRenderer(lib.curve_roots).render(rs, img, Rect(w // 2, h // 2, 128, 128), 1.0, CancelToken(), with_before=False)
    t = time.perf_counter()
    out = PhysicalRenderer(lib.curve_roots).render(rs, img, roi, 1.0, CancelToken(), with_before=False).data
    t = time.perf_counter() - t
    first = out if first is None else first
    d = np.abs(out - first)
    print(f"{rs.stock.id} {out.shape[1]} × {out.shape[0]} {way:10s} {t:7.1f} s   mean {d.mean():.1e}, most {d.max():.3f}, values off by a hundredth {(d > 0.01).mean():.1e}", flush=True)
