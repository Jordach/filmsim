"""The compiled loops give what NumPy gave."""

import numpy as np
import pytest
from numba import njit

from filmsim import fast
from filmsim.io.export import _codes
from filmsim.presets.library import Library
from filmsim.sim import dye, optics, rng
from filmsim.sim.pipeline import prepare


@njit
def _each(x, a, b):
    for i in range(x.size):
        a[i] = fast.log2(x[i])
        b[i] = fast.exp2(a[i])


def test_log2_exp2_and_srgb():
    x = np.geomspace(1e-7, 1e4, 200_001).astype(np.float32)
    a, b = np.empty_like(x), np.empty_like(x)
    _each(x, a, b)
    assert np.abs(a - np.log2(x.astype(float))).max() < 1e-5
    assert np.abs(b / x.astype(float) - 1).max() < 1e-5
    v = np.linspace(-0.1, 1.1, 100_001).astype(np.float32)
    out = np.empty_like(v)
    fast.srgb(v, out)
    c = np.clip(v.astype(float), 0, 1)
    assert np.abs(out - np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)).max() < 1e-5


def test_saved_numbers_are_rounded_and_bad_ones_cut():
    a = np.array([[[-1.0, 0.0, 0.5], [1.0, 7.0, np.nan]], [[np.inf, -np.inf, 0.9999], [0.002, 0.25, 1 / 255]]], np.float32)
    for kind, top in ((np.uint8, 255), (np.uint16, 65535)):
        want = np.clip(np.nan_to_num(a), 0, 1) * np.float32(top) + np.float32(0.5)
        assert np.array_equal(_codes(a, "sRGB", kind), want.astype(kind))


def test_screen_picture_has_the_same_numbers():
    pytest.importorskip("PySide6")
    from filmsim.gui.widgets.preview import to_qimage

    a = np.random.default_rng(0).uniform(-0.1, 1.1, (7, 5, 3)).astype(np.float32)
    img = to_qimage(a)
    want = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    assert [[img.pixelColor(x, y).getRgb()[:3] for x in range(5)] for y in range(7)] == [[tuple(int(v) for v in p) for p in row] for row in want]


@pytest.mark.parametrize("layers", [2, 3])
def test_light_through_tables_match_the_exponentials(layers):
    r = np.random.default_rng(1)
    k = 81
    spectra = [dye.DyeSpectra(r.uniform(0, 1, k), r.uniform(0, 0.3, k), 2.5) for _ in range(layers)]
    amounts = [r.uniform(0, 3, 5000).astype(np.float32) for _ in range(layers)]
    weights = r.uniform(0, 1, (3, k))
    whole = dye.light_through(amounts, spectra, np.zeros(k), weights)
    few = np.concatenate([dye.light_through([a[i : i + 1000] for a in amounts], spectra, np.zeros(k), weights) for i in range(0, 5000, 1000)])
    assert np.allclose(whole, few, atol=1e-4 * weights.sum(axis=1).max())


def test_halation_table_is_kept(monkeypatch):

    st = Library().resolve("portra-400-style").model
    f = np.linspace(0, 0.1, 500)
    a, h = optics.halation_kernel(st, f)
    monkeypatch.setattr(optics, "j0", None)  # would fail if it was worked out again
    b, _ = optics.halation_kernel(st.model_copy(deep=True), f.copy())
    assert np.array_equal(a, b) and a[0] == pytest.approx(h, rel=1e-6)


@njit
def _pattern(h, w, x0, y0, seed, stream):
    from_key = np.empty((h, w))
    for j in range(h):
        for i in range(w):
            from_key[j, i] = rng.normal(rng.key(seed, stream, x0 + i, y0 + j), 0)
    return from_key


def test_picture_versions_of_the_grain_functions():
    from filmsim.sim import grain, pipeline

    lib = Library()
    fm = pipeline.prepare(lib.resolve("tri-x-400-style").model, lib.resolve("d76-standard").model, lib.curve_roots)
    phi = np.geomspace(1e-5, 1e9, 9000)
    for lut in fm.layers[0].luts:
        for a, b in zip(lut(phi.astype(np.float32)), lut(phi), strict=True):
            assert np.allclose(a, b, rtol=2e-4, atol=1e-6 * b.max())
    x = np.geomspace(1e-8, 50, 9000)
    assert np.allclose(grain.coupler_supply(x.astype(np.float32)), grain.coupler_supply(x), rtol=3e-6)
    a = rng.normal_field(40, 300, -7, 123, 5, 2)
    b = _pattern(40, 300, -7, 123, 5, 2)
    assert np.abs(a - b).max() < 2e-4 and np.abs(a - b).mean() < 2e-6  # the pattern of a seed stays


@pytest.mark.parametrize("n", [2, 3, 64, 65, 71, 801])
def test_interp_is_numpys(n):
    rng = np.random.default_rng(n)
    xp, fp = np.cumsum(rng.uniform(0.01, 1.0, n)), rng.uniform(-1.0, 1.0, n)
    if n > 10:
        xp[5] = xp[4]  # a step
    x = np.r_[rng.uniform(xp[0] - 1, xp[-1] + 1, 5000 - n), xp].astype(np.float32).reshape(50, 100)
    got = fast.interp(x, xp.astype(np.float32), fp)
    assert got.dtype == np.float32 and np.allclose(got, np.interp(x, xp.astype(np.float32), fp), atol=2e-3 if n == 801 else 1e-4)
    assert np.array_equal(got[7:9, 3:20], fast.interp(x[7:9, 3:20], xp.astype(np.float32), fp))  # as part of a picture
    assert np.array_equal(fast.interp(x[0].astype(float), xp, fp), np.interp(x[0].astype(float), xp, fp))  # curves stay exact


def test_picture_coverage_is_the_exact_one():
    lib = Library()
    fm = prepare(lib.resolve("portra-400-style").model, lib.resolve("c41-standard").model)
    h = (8.0 / 400 * 2.0 ** np.linspace(-8, 8, 4000)).reshape(40, 100)
    for m in fm.layers:
        phis = [h * p.neutral_weight for p in m.pops]
        local = np.full(h.shape, m.local, np.float32)
        exact = m.coverage(phis, local)
        quick = m.coverage([p.astype(np.float32) for p in phis], local)
        for a, b in zip(quick, exact, strict=True):
            assert a.dtype == np.float32 and np.allclose(a, b, rtol=1e-4, atol=1e-6 * b.max())


@pytest.mark.parametrize("film,dev", [("portra-400-style", "c41-standard"), ("cinestill-800t-style", "c41-standard")])
def test_dye_statistics_in_one_pass(film, dev):
    """The same as the layer's own formulas, and the same for a part of the picture as for the whole."""
    lib = Library()
    fm = prepare(lib.resolve(film).model, lib.resolve(dev).model)
    g = np.random.default_rng(2)
    h = (8.0 / fm.stock.box_iso * 2.0 ** g.uniform(-6, 6, (90, 1100))).astype(np.float32)
    cut = (slice(7, 80), slice(33, 1050))
    for m in fm.layers:
        phis = [(h * p.neutral_weight).astype(np.float32) for p in m.pops]
        cover = (m.local * g.uniform(0.5, 1.0, h.shape)).astype(np.float32)
        lam, lam2 = m.coverage(phis, cover)
        var, third, share = m.picture_statistics(lam, lam2, cover, 6.0)
        exact = [a.reshape(-1).astype(np.float64) for a in (lam, lam2, cover)]  # one axis: double precision
        want = sum(m.amount_variance(exact[0], exact[1], 36.0)), m.third_moment(*exact, 6.0) / np.log(10.0) ** 3, m.far_share(exact[0])
        for a, b in zip((var, third, share), want, strict=True):
            assert np.allclose(a.reshape(-1), b, rtol=2e-3, atol=1e-4 * np.abs(b).max())
        part = m.coverage([p[cut] for p in phis], cover[cut])
        for a, b in zip((lam, lam2, var, third, share), (*part, *m.picture_statistics(*part, cover[cut], 6.0)), strict=True):
            assert np.array_equal(a[cut], b)
