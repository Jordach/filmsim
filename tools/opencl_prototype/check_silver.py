"""Can the grain of B&W film be worked out in single precision?  ``grain._silver_grain`` on the card against the CPU's double precision."""

import mc
import numpy as np
import pyopencl as cl

from filmsim.presets.library import Library
from filmsim.sim import pipeline

SRC = """
static inline float expm1_over(float x) { return expm1(x); }
__kernel void silver(__global const float *et, __global const float *rel, __global const float *third, __global const float *z, __global float *out) {
    size_t i = get_global_id(0);
    float v = rel[i], e = et[i];
    if (v <= 1e-12f) { out[i] = clamp(e, 0.0f, 1.0f); return; }
    float log_v = log1p(v), u = expm1(min(log_v / 0.3f, 50.0f));
    float theta = min(max(0.5f * third[i] / log_v, 0.02f * sqrt(v)), u + sqrt(u * u + u));
    float k = log_v / log1p(theta * theta / (1.0f + 2.0f * theta));
    float g = max(1.0f - 1.0f / (9.0f * k) + z[i] / (3.0f * sqrt(k)), 0.0f);
    out[i] = clamp(e * exp(k * (log1p(theta) - theta * g * g * g)), 0.0f, 1.0f);
}
"""

ctx = cl.Context([mc.device("NVIDIA")])
queue = cl.CommandQueue(ctx)
kernel = cl.Program(ctx, SRC).build().silver
lib, real = Library(), pipeline.silver_grain
for film, dev in (("tri-x-400-style", "d76-standard"), ("tmax-100-style", "tmax-standard"), ("hp5-plus-style", "d76-standard"), ("delta-3200-style", "ilfotec-ddx-standard")):
    fm = pipeline.prepare(lib.resolve(film).model, lib.resolve(dev).model)
    h = np.broadcast_to(8.0 / fm.stock.box_iso * 2.0 ** np.linspace(-10, 10, 2000), (300, 2000))
    phis = [[np.ascontiguousarray(p, np.float32) for p in pipeline.neutral_phi(m, h)] for m in fm.layers]
    for px in (4.6, 9.3):
        got = []

        def keep(et, rel, third, z, got=got):
            out = real(et, rel, third, z)
            bufs = [cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(np.broadcast_to(a, et.shape), np.float32)) for a in (et, rel, third, z)]
            res, single = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, 4 * et.size), np.empty(et.shape, np.float32)
            kernel(queue, (et.size,), None, *bufs, res)
            cl.enqueue_copy(queue, single, res)
            got.append((out, single))
            return out

        pipeline.silver_grain = keep
        pipeline.develop_layers(fm, phis, px, (0, 0), 1)
        for want, single in got:
            d = -np.log10(np.maximum(want, 1e-7)) + np.log10(np.maximum(single, 1e-7))
            print(f"{film:18s} {px} µm: transmittance {np.abs(single - want).max():.1e}, density {np.abs(d).max():.1e} at most over 20 stops; not a number: {int((~np.isfinite(single)).sum())}")
pipeline.silver_grain = real
