"""Development that follows published curves (D7)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import builtin
from filmsim.presets.library import Library
from filmsim.schema.models import Development, Stock
from filmsim.sim import published
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import mean_density, prepare


@pytest.fixture
def stock() -> Stock:
    return Library().resolve("tri-x-400-style").model


@pytest.fixture
def d76() -> Development:
    return Library().resolve("d76-standard").model


def at(dev: Development, minutes: float, **kw) -> Development:
    return dev.model_copy(update={"time_scale": minutes / 7.75, "match_published": True, **kw})


@pytest.mark.parametrize("i", range(4))
def test_follows_the_published_curves(stock, d76, i):
    c = stock.published_development[0].curves[i]
    x, want = np.array(c.points).T
    fine = np.linspace(x[0], x[-1], 400)
    dev = at(d76, c.minutes)
    d = mean_density(prepare(stock, dev), fine)[0] - stock.base.base_density
    assert np.abs(d - np.interp(fine, x, want)).max() < 0.003
    cal = calibrate(stock, dev)
    assert cal.d_min == pytest.approx(want[0] + stock.base.base_density, abs=0.002)
    assert cal.iso == pytest.approx(0.8 / 10 ** np.interp(want[0] + 0.1, want, x), rel=0.02)


def test_whole_curve_rises_and_grain_grows_with_time(stock, d76):
    x = np.linspace(-6, 3, 901)
    grain = []
    for m in (4, 6, 7.75, 9, 10, 12, 16):
        d = mean_density(prepare(stock, at(d76, m)), x)[0]
        assert (d - np.maximum.accumulate(d)).min() > -1e-3
        grain.append(calibrate(stock, at(d76, m)).rms_granularity)
    assert (np.diff(grain) > 0).all()


def test_no_jump_at_the_last_published_time(stock, d76):
    x = np.linspace(-4, 1, 60)
    a, b = (mean_density(prepare(stock, at(d76, m)), x)[0] for m in (11.99, 12.01))
    assert np.abs(a - b).max() < 0.01
    pub = stock.published_development[0]
    assert "general model" in published.describe(stock, at(d76, 12.01), pub)
    assert "general model" not in published.describe(stock, at(d76, 12.0), pub)


def test_curves_of_different_length_are_each_followed_to_their_end(stock, d76):
    pub = stock.published_development[0]
    cut = [c.model_copy(update={"points": c.points[: len(c.points) - 6 * (i == 1)]}) for i, c in enumerate(pub.curves)]
    film = stock.model_copy(update={"published_development": [pub.model_copy(update={"curves": cut})]})
    for c in cut:
        x, want = np.array(c.points).T
        d = mean_density(prepare(film, at(d76, c.minutes)), x)[0] - film.base.base_density
        assert np.abs(d - want).max() < 0.003
    x = np.linspace(-4, 1, 60)
    for m in (6, 8, 10):  # and no jump on either side of a published time
        a, b, c = (mean_density(prepare(film, at(d76, m + e)), x)[0] for e in (-0.005, 0, 0.005))
        assert max(np.abs(a - b).max(), np.abs(b - c).max()) < 0.01


def test_developer_values_do_not_move_the_measured_curve(stock, d76):
    x = np.linspace(-3, 0, 30)
    base = mean_density(prepare(stock, at(d76, 8)), x)[0]
    strong = d76.developer.model_copy(update={"solvent_action": 0.6, "exhaustion": 0.7})
    assert np.abs(mean_density(prepare(stock, at(d76, 8, developer=strong)), x)[0] - base).max() < 0.005
    assert (mean_density(prepare(stock, at(d76, 8, contrast_scale=1.2)), x)[0] > base).all()


def test_switched_off_or_without_data_nothing_changes(stock, d76):
    x = np.linspace(-4, 1, 40)
    off = d76.model_copy(update={"match_published": False, "time_scale": 1.3})
    old = stock.model_copy(update={"published_development": []})
    want = mean_density(prepare(old, off), x)[0]
    assert np.array_equal(mean_density(prepare(stock, off), x)[0], want)
    fm = prepare(old, off.model_copy(update={"match_published": True}))
    assert np.array_equal(mean_density(fm, x)[0], want)
    assert any("no published development curves" in n for n in fm.notes)


def test_reasons(stock, d76):
    def why(s=stock, name="D-76", **kw):
        return published.find(s, d76.model_copy(update={"developer": d76.developer.model_copy(update={"name": name}), **kw}))

    assert why(name=" d-76 ")[0] is stock.published_development[0]
    for name, text in (("HC-110", "in HC-110, so"), ("", "doesn't name its developer, so")):
        pub, note = why(name=name)
        assert pub is stock.published_development[0]
        assert text in note and "D-76 curves stand in. It has curves for D-76, T-MAX" in note
    assert "reversal" in why(reversal=True)[1]
    colour = Library().resolve("generic-colour-neg-400").model
    assert "no published" in why(s=colour)[1]
    assert "one emulsion layer" in why(s=colour.model_copy(update={"published_development": stock.published_development}))[1]


def test_any_developer_can_be_used_with_any_film(stock, d76):
    x = np.linspace(-4, 1, 40)
    other = d76.model_copy(update={"developer": d76.developer.model_copy(update={"name": "Caffenol"})})
    fm = prepare(stock, other)
    assert np.array_equal(mean_density(fm, x)[0], mean_density(prepare(stock, d76), x)[0])
    assert any("stand in" in n for n in fm.notes)
    lib = Library()
    for dev in ("d76-standard", "tmax-standard", "microphen-standard"):
        for film in ("fomapan-200-style", "tmax-400-style", "generic-bw-pan-400"):
            d = mean_density(prepare(lib.resolve(film).model, lib.resolve(dev).model), x)[0]
            assert d[-1] - d[0] > 1


def test_a_single_curve_is_enough(stock, d76):
    pub = stock.published_development[0]
    one = stock.model_copy(update={"published_development": [pub.model_copy(update={"curves": pub.curves[1:2]})]})
    x, want = np.array(pub.curves[1].points).T
    d = mean_density(prepare(one, at(d76, 8)), x)[0] - stock.base.base_density
    assert np.abs(d - want).max() < 0.003
    assert "published: 8 min" in published.describe(one, at(d76, 8), pub.model_copy(update={"curves": pub.curves[1:2]}))


def test_validation(make_lib):
    data = builtin("stocks/tri-x-400-style.json")
    pub = data["published_development"][0]
    pub["curves"][1]["minutes"] = pub["curves"][0]["minutes"]
    pub["curves"][2]["points"].reverse()
    data["published_development"].append(dict(pub, developer="d-76"))
    msgs = [i.message for i in make_lib(data).resolve(data["id"]).issues if i.severity == "error"]
    for part in ("same development time", "increasing in log H", "second set"):
        assert any(part in m for m in msgs)
