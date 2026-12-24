"""Work shared out over threads gives what one thread gives, only sooner."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import test_tiles
from filmsim import parallel
from filmsim.presets.library import Library
from filmsim.render import physical, tiles
from filmsim.render.interface import Cancelled, CancelToken, Rect
from filmsim.sim import dye
from filmsim.sim.pipeline import prepare
from test_tiles import picture, session


@pytest.fixture(scope="module")
def lib():
    return Library()


@pytest.fixture
def threads(monkeypatch):
    monkeypatch.setattr(parallel, "workers", lambda: 4)
    monkeypatch.setattr(parallel, "SMALL", 1)
    monkeypatch.setattr(tiles, "WHOLE_PX", 1)
    monkeypatch.setattr(tiles, "TILE_PX", 100)


def render(lib, rs, image=None, cancel=None, roi=None):
    return physical.PhysicalRenderer(lib.curve_roots).render(rs, image or picture(), roi, 1.0, cancel or CancelToken()).data


@pytest.mark.parametrize("stock,dev,output,optics", [
    ("portra-400-style", "c41-standard", "scan-neutral", True), ("provia-100f-style", "e6-standard", "scan-neutral", False),
    ("portra-400-style", "c41-standard", "print-ra4-neutral", False), ("tri-x-400-style", "d76-standard", "print-bw-multigrade", False),
])
def test_threads_give_the_same_picture(lib, monkeypatch, threads, stock, dev, output, optics):
    rs = session(lib, stock, dev, output, optics=optics)
    many = render(lib, rs)
    monkeypatch.setattr(parallel, "workers", lambda: 1)
    assert np.array_equal(many, render(lib, rs))


def test_work_is_really_shared(threads):
    seen, all_there = set(), threading.Barrier(4, timeout=10)

    def one(_):
        seen.add(threading.get_ident())
        all_there.wait()  # fails unless four run at once

    parallel.each(one, range(4))
    assert len(seen) == 4 and threading.get_ident() not in seen
    assert parallel.each(lambda i: parallel.each(lambda j: i * j, range(3)), range(6))[5] == [0, 5, 10]  # inside each other


def test_an_error_stops_the_rest_and_comes_out(threads):
    started = []

    def one(i):
        started.append(i)
        time.sleep(0.01)
        if i == 0:
            raise ValueError("first")

    with pytest.raises(ValueError, match="first"):
        parallel.each(one, range(400))
    n = len(started)
    time.sleep(0.05)
    assert len(started) == n < 400


def test_cancelling_a_threaded_render(lib, threads):
    class Late(CancelToken):
        left = 6

        def check(self):
            self.left -= 1
            if self.left <= 0:
                raise Cancelled

    rs = session(lib, "portra-400-style", "c41-standard", "scan-neutral")
    with pytest.raises(Cancelled):
        render(lib, rs, cancel=Late())


def test_fourier_transforms(threads):
    a = np.random.default_rng(1).random((90, 121), np.float32)
    spec = parallel.rfft2(a)
    assert np.array_equal(spec, np.fft.rfft2(a))
    assert np.allclose(parallel.irfft2(spec, 121), a, atol=1e-6)


@pytest.mark.parametrize("clouds", [True, False])
def test_dye_tables_match_the_direct_sum(lib, monkeypatch, clouds):
    fm = prepare(lib.resolve("portra-400-style").model, lib.resolve("c41-standard").model)
    layers = [m for m in fm.layers if m.is_dye]
    top = max(m.max_density for m in layers)
    q = [np.random.default_rng(i).uniform(0, 2.5 * top, 6000).astype(np.float32) for i in range(len(layers))]  # also beyond full development
    inside = [m.amount_in_cloud for m in layers] if clouds else None
    args = q, [m.spectra for m in layers], fm.fixed_density, inside
    table = dye.channel_transmittance(*args)
    monkeypatch.setattr(dye, "FEW", 10**9)
    assert np.allclose(table, dye.channel_transmittance(*args), rtol=1e-4, atol=1e-7)


def test_input_is_kept_until_it_changes(lib, monkeypatch):
    from filmsim.render import input_stage

    calls = []
    real = input_stage._film_input
    monkeypatch.setattr(input_stage, "_film_input", lambda *a: calls.append(1) or real(*a))
    img, rs = picture(), session(lib, "portra-400-style", "c41-standard", "scan-neutral")
    first = render(lib, rs, img)
    rs.session.render.seed += 1
    assert not np.array_equal(render(lib, rs, img), first) and len(calls) == 1
    rs.session.render.seed -= 1
    assert np.array_equal(render(lib, rs, img), first) and len(calls) == 1  # nothing wrote to it
    rs.session.input.exposure_offset_ev += 1.0
    brighter = render(lib, rs, img)
    assert len(calls) == 2 and brighter.mean() > first.mean()
    assert np.array_equal(brighter, render(lib, rs))  # a fresh image gives the same
    render(lib, rs, img, roi=Rect(0, 0, test_tiles.W // 2, test_tiles.H // 2))
    assert img.prepared[1].lin.shape[:2] == (test_tiles.H, test_tiles.W)
