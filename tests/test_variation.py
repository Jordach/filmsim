"""Random differences between rolls of film and between developments."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from filmsim.io.raw import chart_source
from filmsim.presets.library import Library
from filmsim.presets.session import resolve_session
from filmsim.render.interface import CancelToken
from filmsim.render.physical import PhysicalRenderer
from filmsim.sim import pipeline, variation
from filmsim.sim.pipeline import mean_density, prepare
from filmsim.sim.white_balance import WhiteBalance

LOG_H = np.linspace(-3.0, 0.5, 15)


@pytest.fixture(scope="module")
def lib():
    import os

    from conftest import REPO

    os.environ["FILMSIM_BUILTIN_PRESETS"] = str(REPO / "presets")
    return Library()


def model(lib, pid):
    return lib.resolve(pid).model


def test_draws_are_gaussian_repeatable_and_within_limits():
    x = np.array([variation.draw(s, "a") for s in range(4000)])
    assert x.min() >= 0 and x.max() <= 1
    assert abs(x.mean() - 0.5) < 0.01 and abs(x.std() - 1 / 6) < 0.01
    assert np.array_equal(x[:50], [variation.draw(s, "a") for s in range(50)])
    assert abs(np.corrcoef(x, [variation.draw(s, "b") for s in range(4000)])[0, 1]) < 0.05
    assert variation.draw(1234, "blue/thickness") == pytest.approx(0.5, abs=0.5)
    assert variation.change(7, "a", 0.0) == 0


def test_film_stays_within_two_percent_and_names_decide(lib):
    stock = model(lib, "portra-400-style")
    a = variation.vary_stock(stock, 5)
    assert a == variation.vary_stock(stock, 5) != variation.vary_stock(stock, 6)
    ratios = [n.thickness_um / o.thickness_um for n, o in zip(a.layers, stock.layers, strict=True) if o.thickness_um]
    ratios += [n.dye.max_density / o.dye.max_density for n, o in zip(a.layers, stock.layers, strict=True) if o.role == "emulsion"]
    assert all(0.98 <= r <= 1.02 for r in ratios) and len(set(ratios)) == len(ratios)
    fewer = stock.model_copy(update={"layers": stock.layers[1:]})  # the others keep their differences
    assert variation.vary_stock(fewer, 5).layers == a.layers[1:]
    assert [lay.sensitivity for lay in a.layers if lay.role == "emulsion"] == [lay.sensitivity for lay in stock.layers if lay.role == "emulsion"]


@pytest.mark.parametrize("sid, did, minutes, most", [
    ("portra-400-style", "c41-standard", 3.25, 29.25),  # 15% of the time is less than 30 s
    ("velvia-50-style", "e6-standard", 6.0, 30.0),
    ("tri-x-400-style", "d76-standard", 7.75, 30.0),
    ("polaroid-600-style", "instant-print", 0.5, 4.5),
])
def test_time_error(lib, sid, did, minutes, most):
    stock, dev = model(lib, sid), model(lib, did)
    assert variation.minutes(stock, dev) == pytest.approx(minutes, rel=0.2)
    limit = min(30.0, 0.15 * variation.minutes(stock, dev) * 60)
    assert limit == pytest.approx(most, rel=0.2)
    err = np.array([variation.time_error(stock, dev, s) for s in range(2000)])
    assert np.abs(err).max() <= limit and np.abs(err).max() > 0.8 * limit
    new = variation.vary_development(stock, dev, 3)
    assert variation.minutes(stock, new) * 60 == pytest.approx(variation.minutes(stock, dev) * 60 + err[3])


def test_no_development_has_no_errors(lib):
    dev = model(lib, "passthrough-development")
    assert variation.vary_development(model(lib, "portra-400-style"), dev, 3) is dev


def test_published_curves_do_not_cancel_the_film_variation(lib):
    stock, dev = model(lib, "tri-x-400-style"), model(lib, "d76-standard").model_copy(update={"match_published": True})
    new = variation.vary_stock(stock, 11)
    want, _ = mean_density(prepare(stock, dev), LOG_H)
    got, _ = mean_density(prepare(new, dev, (), stock), LOG_H)
    fitted_again, _ = mean_density(prepare(new, dev), LOG_H)
    assert np.abs(fitted_again - want).max() < 0.2 * np.abs(got - want).max()
    assert 0.003 < np.abs(got - want).max() < 0.15


def test_target_curves_do_not_cancel_the_film_variation(lib):
    d = copy.deepcopy(lib.resolve("generic-bw-pan-400").data)
    d["layers"][0]["response"] = {"mode": "target", "points": [[-3, 0.05], [-2, 0.4], [-1, 1.2], [0, 1.9]]}
    from filmsim.schema.models import Stock

    stock, dev = Stock.model_validate(d), model(lib, "bw-standard")
    new = variation.vary_stock(stock, 11)
    want, _ = mean_density(prepare(stock, dev), LOG_H)
    got, _ = mean_density(prepare(new, dev, (), stock), LOG_H)
    assert 0.003 < np.abs(got - want).max() < 0.15


def render(lib, stock="portra-400-style", dev="c41-standard", output="scan-neutral", film=None):
    e = copy.deepcopy(lib.get("session-example"))
    e.data["film"].update({"stock": stock, "development": dev, **(film or {})})
    e.data["output"] = output
    e.data["input"]["path"] = None
    rs = resolve_session(lib.view([e]), e.id).resolved
    img = chart_source(180, 270).develop(WhiteBalance.of(rs.session.input), "none")
    return PhysicalRenderer().render(rs, img, None, 1.0, CancelToken())


ON = {"stock_variation": {"on": True, "seed": 3}, "development_variation": {"on": True, "seed": 3}}
OFF = {k: {**v, "on": False} for k, v in ON.items()}


def test_off_changes_nothing_and_the_same_seed_gives_the_same_picture(lib):
    plain = render(lib).data
    assert np.array_equal(plain, render(lib, film=OFF).data)
    a = render(lib, film=ON)
    pipeline.clear_cache()
    assert np.array_equal(a.data, render(lib, film=ON).data)
    assert "film variation, seed 3" in a.note and "instead of 3:15" in a.note


@pytest.mark.parametrize("stock, dev, output", [
    ("portra-400-style", "c41-standard", "scan-neutral"), ("portra-400-style", "c41-standard", "print-ra4-neutral"),
    ("velvia-50-style", "e6-standard", "scan-neutral"), ("tri-x-400-style", "d76-standard", "scan-neutral"),
])
@pytest.mark.parametrize("which", list(ON))
def test_the_scanner_and_enlarger_do_not_take_it_out(lib, stock, dev, output, which):
    plain = render(lib, stock, dev, output).data
    means = [np.abs(render(lib, stock, dev, output, {which: {"on": True, "seed": s}}).data.mean((0, 1)) - plain.mean((0, 1))).max() for s in (1, 2, 3, 4)]
    assert 0.001 < max(means) < 0.12  # there, but small
