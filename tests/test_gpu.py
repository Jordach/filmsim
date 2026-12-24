"""Monte Carlo grain on the GPU: the CPU's grains.  Skipped where there is no usable card."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from filmsim.presets.library import Library
from filmsim.render.interface import Cancelled
from filmsim.schema.models import Stock
from filmsim.sim import gpu, mc, rng
from filmsim.sim.pipeline import covering, neutral_phi, prepare, typical_covering

FILMS = [("generic-bw-pan-400", "bw-standard"), ("tri-x-400-style", "d76-standard"), ("portra-400-style", "c41-standard"),
         ("velvia-50-style", "e6-standard"), ("velvia-50-style", "c41-standard")]


@pytest.fixture(scope="module")
def lib():
    return Library()


@pytest.fixture
def on_gpu(monkeypatch):
    monkeypatch.setenv("FILMSIM_GPU", "1")
    if not gpu.available():
        pytest.skip(f"no GPU: {gpu._load()[1]}")


def layer(lib, film, dev, px=2.0, hw=(70, 90), **more):
    """Arguments of ``render_layer`` for the first layer, under a grey ramp of eight stops."""
    st = lib.resolve(film).model
    if more:
        st = Stock.model_validate(st.model_dump(mode="json", by_alias=True) | more)
    fm = prepare(st, lib.resolve(dev).model)
    h = 8.0 / st.box_iso * 2.0 ** np.linspace(-4, 4, hw[1])
    phis = [neutral_phi(m, h) for m in fm.layers]
    cover = covering(fm, phis, 1.0, uniform=True)[0]

    def wide(v):
        return np.broadcast_to(np.asarray(v, np.float32), hw).copy()

    return (fm.layers[0], [wide(p) for p in phis[0]], wide(cover), px, (50.0, -30.0), 3, 0), {"typical": typical_covering(fm)[0]}


def on_cpu(monkeypatch, args, kw):
    with monkeypatch.context() as m:
        m.setenv("FILMSIM_GPU", "0")
        out, info = mc.render_layer(*args, **kw)
    assert "gpu" not in info
    return out


@pytest.mark.parametrize("film,dev", FILMS)
def test_the_gpu_draws_the_cpus_grains(lib, on_gpu, monkeypatch, film, dev):
    args, kw = layer(lib, film, dev)
    got, info = mc.render_layer(*args, **kw)
    assert info["gpu"]
    want = on_cpu(monkeypatch, args, kw)
    grain = (want - want.mean(axis=0)).std()
    # single precision moves a few grains that are on the edge of developing
    assert np.abs(got - want).mean() < 0.01 * grain and np.abs(got - want).max() < grain
    assert np.array_equal(got, mc.render_layer(*args, **kw)[0])  # and the same ones every time


def test_the_card_keeps_the_reference_pixels_of_the_cpu():
    """What ``Card.draws_well`` compares with, so that a wrong driver is noticed."""
    for cloud, want in gpu.KNOWN.items():
        phi, cover, act, n, mu, sg, dcap, qe, k, fog, thick, rate, px, origin, seed, i, ss, cell, rmax, _, clump, tpow, cloud, _ = gpu.test_layer(cloud)
        out, stop = np.zeros(gpu.TEST_HW, np.float32), np.zeros(1, np.int64)
        mc._render_tiles(phi, cover, act, n, mu, sg, dcap, qe, k, fog, thick, rate, px, *origin, seed, i, ss, 64, cell, rmax, True, *clump, tpow, cloud,
                         np.zeros(1, np.int64), out, stop.ctypes.data, np.zeros(1, np.uint8))
        assert np.abs(out - np.array(want)).max() < 1e-4


def test_a_driver_that_draws_wrong_is_not_used(on_gpu, monkeypatch):
    card = gpu._load()[0]
    assert card.draws_well()
    monkeypatch.setattr(gpu, "KNOWN", {-1.0: [[0.5] * 4] * 3})
    assert not card.draws_well()


@pytest.mark.parametrize("mean", [0.3, 12.0, 150.0, 399.0])
def test_grains_per_clump_are_counted_as_on_the_cpu(mean):
    steps = gpu._poisson_steps(mean)
    for i in range(300):
        k = rng.key(1, 2, i, 3)
        h = int(rng.mix64(np.uint64((int(k) + 6 * int(rng._GOLDEN)) % 2**64))) >> 11
        assert np.searchsorted(steps, np.uint64(h), side="left") == rng.poisson(mean, np.uint64(k), 5)


def test_the_kernels_need_no_double_precision():
    text = (Path(gpu.__file__).with_name("grains.cl")).read_text(encoding="utf-8").split("*/", 1)[1]
    assert "double" not in text and "fp64" not in text


def test_grains_that_let_light_through(lib, on_gpu, monkeypatch):
    args, kw = layer(lib, "generic-bw-pan-400", "bw-standard")
    args[0].opacity, before = 0.7, args[0].opacity
    try:
        got = mc.render_layer(*args, **kw)[0]
        want = on_cpu(monkeypatch, args, kw)
    finally:
        args[0].opacity = before
    assert np.abs(got - want).mean() < 0.01 * (want - want.mean(axis=0)).std()


def test_blocks_and_windows_join_up(lib, on_gpu, monkeypatch):
    args, kw = layer(lib, "tri-x-400-style", "d76-standard")
    whole = mc.render_layer(*args, **kw)[0]
    monkeypatch.setattr(gpu, "SUBSAMPLES", 1 << 20)  # blocks of a few pixels
    monkeypatch.setattr(gpu, "LAUNCH_S", 1e-5)
    small = mc.render_layer(*args, **kw)[0]
    assert np.abs(small - whole).max() < 0.01
    part = mc.render_layer(*args, **kw, window=(slice(20, 50), slice(10, 40)))[0]
    assert np.abs(part[20:50, 10:40] - whole[20:50, 10:40]).max() < 0.01


def test_progress_adds_up_to_the_whole_layer(lib, on_gpu, monkeypatch):
    monkeypatch.setattr(gpu, "SUBSAMPLES", 1 << 20)
    args, kw = layer(lib, "portra-400-style", "c41-standard")
    for on in ("1", "0"):
        monkeypatch.setenv("FILMSIM_GPU", on)
        got = []
        mc.render_layer(*args, **kw, grown=got.append)
        assert len(got) > 1 and sum(got) == pytest.approx(1.0)


def test_threads_share_the_card(lib, on_gpu):
    jobs = [layer(lib, *f) for f in FILMS]
    alone = [mc.render_layer(*a, **k)[0] for a, k in jobs]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(lambda j: mc.render_layer(*j[0], **j[1])[0], jobs))
    assert all(np.array_equal(a, b) for a, b in zip(alone, together, strict=True))


def test_cancelling_leaves_nothing_behind(lib, on_gpu):
    args, kw = layer(lib, "generic-bw-pan-400", "bw-standard")
    want = mc.render_layer(*args, **kw)[0]

    def stop():
        raise Cancelled

    with pytest.raises(Cancelled):
        mc.render_layer(*args, **kw, check=stop)
    assert np.array_equal(mc.render_layer(*args, **kw)[0], want)


def test_a_failing_card_falls_back_to_the_cpu(lib, on_gpu, monkeypatch):
    args, kw = layer(lib, "generic-bw-pan-400", "bw-standard")

    def broken(*a, **k):
        raise MemoryError("out of memory")

    monkeypatch.setattr(gpu, "render_layer", broken)
    out, info = mc.render_layer(*args, **kw)
    assert "gpu" not in info and np.array_equal(out, on_cpu(monkeypatch, args, kw))


def test_without_a_card_nothing_changes(monkeypatch):
    monkeypatch.setenv("FILMSIM_GPU", "1")
    monkeypatch.setattr(gpu, "_load", lambda: (None, "no usable card"))
    assert not gpu.available()
