"""Constants and laws taken from measurements: daylight, reciprocity, development time, the base's reflection."""

import copy
import math

import numpy as np
import pytest

from filmsim.io.raw import LinearImage
from filmsim.presets.library import Library, new_entry
from filmsim.presets.session import resolve_session
from filmsim.render.interface import CancelToken
from filmsim.render.physical import PhysicalRenderer
from filmsim.sim import colour, optics, reciprocity
from filmsim.sim.develop import growth
from filmsim.sim.printing import condenser


@pytest.fixture(scope="module")
def lib():
    return Library()


def test_daylight_is_the_cies():
    wl = np.arange(380, 781, 5)
    at = lambda e, nm: 100 * e[list(wl).index(nm)]  # noqa: E731
    d65, d50 = colour.daylight(6504.0), colour.daylight(5003.0)
    assert [at(d65, n) for n in (380, 450, 560, 680)] == pytest.approx([49.98, 117.01, 100.0, 78.28], abs=0.1)
    assert [at(d50, n) for n in (380, 450, 560, 680)] == pytest.approx([24.49, 87.25, 100.0, 99.13], abs=0.1)
    x, y, z = (colour.cmf() * d65).sum(axis=1)
    assert (x / (x + y + z), y / (x + y + z)) == pytest.approx((0.3127, 0.3290), abs=3e-4)


def test_reciprocity_follows_the_tables(lib):
    tri_x = lib.resolve("tri-x-400-style").model.reciprocity.points
    assert [reciprocity.stops_lost(tri_x, t) for t in (1e-4, 0.01, 1, 10, 100)] == pytest.approx([0.5, 0, 1, 2, 3])
    hp5 = lib.resolve("hp5-plus-style").model.reciprocity.points
    for t in (0.5, 10.0, 200.0):  # Ilford: metered time^1.31
        assert reciprocity.stops_lost(hp5, t) == pytest.approx(max((1 - 1 / 1.31) * math.log2(t), 0), abs=0.01)
    assert reciprocity.stops_lost(tri_x, 4000) > reciprocity.stops_lost(tri_x, 1200)
    assert reciprocity.stops_lost([], 100) == 0


def test_reciprocity_in_a_picture(lib):
    renderer, im = PhysicalRenderer(lib.curve_roots), LinearImage(np.full((24, 24, 3), 0.18, np.float32), np.zeros((24, 24), bool))

    def render(stock, dev, seconds):
        d = copy.deepcopy(lib.get("session-example").data) | {"id": "t"}
        d["film"] |= {"stock": stock, "development": dev, "exposure_time_s": seconds}
        out = renderer.render(resolve_session(lib.view([new_entry(d)]), "t").resolved, im, None, 1.0, CancelToken())
        return out.data.mean(axis=(0, 1)), out.note

    usual, note = render("velvia-50-style", "e6-standard", None)
    assert "reciprocity" not in note
    assert np.array_equal(render("velvia-50-style", "e6-standard", 0.01)[0], usual)
    long, note = render("velvia-50-style", "e6-standard", 32.0)
    assert "reciprocity" in note and (long < usual).all()
    assert (long / usual)[1] > (long / usual)[[0, 2]].max()  # Fujifilm asks for a magenta filter
    assert "beyond 1 s" in render("portra-400-style", "c41-standard", 30.0)[1]
    assert "no reciprocity data" in render("generic-colour-neg-400", "c41-standard", 30.0)[1]


def test_growth_with_development_time():
    for forms in ("silver", "cyan", "magenta", "yellow", "paper"):
        t = np.linspace(0.4, 4, 200)
        g = np.array([growth(v, forms) for v in t])
        assert growth(1.0, forms) == 1.0 and (np.diff(g) > 0).all() and np.abs(np.diff(g, 2)).max() < 0.01  # no jumps


def test_pushed_portra_800_gains_the_contrast_of_its_sheet(lib):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import make_colour_stocks as cs

    from filmsim.sim.pipeline import prepare

    st, dev, x = lib.resolve("portra-800-style").model, lib.resolve("c41-standard").model, np.linspace(-4, 1, 501)

    def slopes(t):
        d = cs.film_status_m(prepare(st, dev.model_copy(update={"time_scale": t})), x)
        a = [np.interp(d[0, i] + 0.3, d[:, i], x) for i in range(3)]
        return np.array([np.interp(a[i] + 1.2, x, d[:, i]) - d[0, i] - 0.3 for i in range(3)])

    assert slopes(3.75 / 3.25) / slopes(1.0) == pytest.approx([1.21, 1.22, 1.18], abs=0.05)
    assert slopes(4.25 / 3.25) / slopes(1.0) == pytest.approx([1.31, 1.38, 1.29], abs=0.06)


def test_reflection_inside_the_base():
    r = optics.fresnel(np.array([0.0, math.asin(1 / 1.5) - 1e-6, 0.8]), 1.5)
    assert r[0] == pytest.approx(0.04) and r[1] > 0.95 and r[2] == 1.0
    th = (np.arange(20000) + 0.5) / 20000 * math.pi / 2
    total = (optics.fresnel(th, 1.5) * 2 * np.sin(th) * np.cos(th)).sum() * (th[1] - th[0])
    assert total == pytest.approx(0.596, abs=0.002)  # diffuse light at the back of an acetate base


def test_condenser_matches_kodaks_table(lib):
    fast = lib.resolve("tri-x-400-style").model
    d = np.array([0.11, 0.22, 0.55, 1.08, 1.89])
    q = -np.log10(condenser(10.0**-d, fast, 0.0)) / d
    assert q == pytest.approx([1.64, 1.49, 1.40, 1.37, 1.27], abs=0.06)  # Tuttle 1926
    assert np.array_equal(condenser(10.0**-d, fast, 1.0), 10.0**-d)


def test_film_time_follows_the_exposure_offset(lib):
    renderer = PhysicalRenderer(lib.curve_roots)

    def session(linked=True, ev=0.0, typed=None, **meta):
        d = copy.deepcopy(lib.get("session-example").data) | {"id": "t", "metadata": meta}
        d["film"] |= {"stock": "velvia-50-style", "development": "e6-standard", "exposure_time_s": typed}
        d["input"] |= {"offset_changes_film_time": linked, "exposure_offset_ev": ev}
        return resolve_session(lib.view([new_entry(d)]), "t").resolved

    def seconds(camera=(0.1, 6400), push=0.0, **kw):
        rs = session(**kw)
        return reciprocity.film_time(rs.session, rs.stock, rs.development.model_copy(update={"push_pull_stops": push}), *camera)

    assert seconds(linked=False) is None and seconds(camera=(0.1, None)) is None and seconds(camera=(None, 100)) is None
    assert seconds() == pytest.approx(12.8) and seconds(ev=2.0) == pytest.approx(51.2) and seconds(ev=-1.0) == pytest.approx(6.4)
    assert seconds(push=1.0) == pytest.approx(6.4)  # exposed as a film of ISO 100
    assert seconds(exposure_time_s=0.2, iso=800) == pytest.approx(3.2)  # typed, goes before the image's
    assert seconds(camera=(3600, 6400), ev=12.0) == reciprocity.LONGEST

    def render(camera, **kw):
        im = LinearImage(np.full((24, 24, 3), 0.18, np.float32), np.zeros((24, 24), bool), exposure_time_s=camera[0], iso=camera[1])
        out = renderer.render(session(**kw), im, None, 1.0, CancelToken())
        return out.data, out.note

    dark, note = render((0.1, 6400))
    assert "reciprocity" in note and np.array_equal(dark, render((None, None), linked=False, typed=12.8)[0])
    assert np.array_equal(dark, render((0.1, 6400), typed=1000.0)[0])  # what was typed waits
    assert (dark < render((0.1, 6400), linked=False)[0]).all()
    same, note = render((None, None), typed=12.8)
    assert "is unknown" in note and np.array_equal(same, dark)
