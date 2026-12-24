"""The analytic grain against Monte Carlo beyond mean and variance: skewness, and what neighbouring pixels share."""

import numpy as np
import pytest

from filmsim.presets.library import Library
from filmsim.sim import pipeline
from filmsim.sim.grain import aperture_third, boolean_skew, skewed


def _shape(t):
    d = -np.log10(np.maximum(t if t.ndim == 2 else t[..., 1], 1e-7)).astype(np.float64)
    x = (d - d.mean()) / d.std()
    return d.mean(), d.std(), (x**3).mean(), (x[:, 1:] * x[:, :-1]).mean()


@pytest.mark.parametrize(("stock", "dev"), [
    ("tri-x-400-style", "d76-standard"), ("tmax-100-style", "d76-standard"), ("portra-400-style", "c41-standard"), ("velvia-50-style", "e6-standard"),
])
@pytest.mark.parametrize("ev", [-3, 0])
def test_grain_has_the_shape_of_monte_carlo(stock, dev, ev):
    lib = Library()
    fm = pipeline.prepare(lib.resolve(stock).model, lib.resolve(dev).model, lib.curve_roots)
    n, h = 256, 8.0 / fm.stock.box_iso * 2.0**ev
    phis = [[np.full((n, n), h * p.neutral_weight, np.float32) for p in m.pops] for m in fm.layers]
    a, b = (_shape(pipeline.transmittance(fm, phis, 4.6, (0, 0), 1, mode)[0]) for mode in ("analytic_preview", "monte_carlo"))
    assert a[0] == pytest.approx(b[0], abs=0.004)
    assert a[1] == pytest.approx(b[1], rel=0.08)
    assert a[2] == pytest.approx(b[2], abs=0.35 if abs(b[2]) > 1 else 0.15)  # it was 0.6 to 1.3 too low for silver
    assert a[3] == pytest.approx(b[3], abs=0.07)


def test_skewed_keeps_mean_and_variance():
    z = np.random.default_rng(1).standard_normal(400_000).astype(np.float32)
    for g in (-1.0, 0.0, 0.5, 1.5):
        y = skewed(z, np.float32(g)).astype(np.float64)
        assert y.mean() == pytest.approx(0.0, abs=0.01)
        assert y.std() == pytest.approx(1.0, abs=0.02)
        assert (y**3).mean() == pytest.approx(g, abs=0.15)


def test_third_moment_limits():
    assert boolean_skew(0.0) == pytest.approx(1.0)
    assert boolean_skew(1.0, 0.0) == pytest.approx(1.0)  # dye-like: nothing hides anything
    assert aperture_third(0.001, 5.0) == 1.0
    big = 50.0  # a disc far larger than the pixel fills it or misses it
    assert aperture_third(big, 5.0) == pytest.approx((5.0**2 / (np.pi * big**2)) ** 2, rel=0.15)
