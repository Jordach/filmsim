"""Infrared film: the estimate from colour, filters on the lens, and the stocks."""

import copy
import json
import math

import numpy as np
import pytest

from filmsim.presets.library import Library
from filmsim.settings import spectral_grid
from filmsim.sim import infrared, upsample
from filmsim.sim.pipeline import InfraredScene, exposure, filter_gain, prepare

FILMS = {"aerochrome-style": "e6-standard", "hie-style": "d76-standard", "sfx-200-style": "d76-standard", "rollei-infrared-400-style": "g74c-standard"}
GREY, LEAF, SKY, SOIL = (0.18, 0.18, 0.18), (0.05, 0.09, 0.035), (0.12, 0.2, 0.45), (0.3, 0.2, 0.12)


def far(*colours, **kw):
    """Mean estimated reflectance beyond the grid."""
    g = spectral_grid()
    ir = np.ones(len(infrared.beyond(g)))
    t = infrared.tables(np.zeros(g.count), ir, g)[None]
    return infrared.estimate(np.array([colours], np.float32), t, radius=0, **kw)[0, 0] / infrared.photons(g).sum()


def model(stock, dev="d76-standard", **update):
    lib = Library()
    return prepare(lib.resolve(stock).model.model_copy(update=update), lib.resolve(dev).model, lib.curve_roots)


def test_what_infrared_does_to_common_things():
    grey, leaf, sky, soil = far(GREY, LEAF, SKY, SOIL)
    assert grey == pytest.approx(0.18, rel=1e-3)
    assert 0.35 < leaf < 0.6  # green plants are 0.3 to 0.7
    assert sky < 0.4 * SKY[0]
    assert soil > SOIL[0]
    assert far((0.0, 0.0, 0.0))[0] == 0.0


def test_foliage_is_a_setting_and_nothing_else_changes():
    a, b = far(LEAF, GREY, SKY, foliage=3.0), far(LEAF, GREY, SKY, foliage=7.0)
    assert b[0] > 1.5 * a[0]
    assert np.allclose(a[1:], b[1:])


def test_more_light_is_only_more_light():
    c = np.array(LEAF)
    assert far(2 * c, level=0.5)[0] == pytest.approx(2 * far(c)[0], rel=1e-4)


def test_noise_in_the_dark_is_not_foliage():
    rng = np.random.default_rng(1)
    c = np.maximum(rng.normal(0.0005, 0.0005, (200, 3)), 0.0)
    assert far(*c).max() < 0.02


@pytest.mark.parametrize("name", list(FILMS))
@pytest.mark.parametrize("method", ["smooth", "jakob_hanika"])
def test_grey_exposes_the_film_as_its_calibration_says(name, method):
    fm = model(name, FILMS[name])
    phis = exposure(fm, np.full((4, 4, 3), 0.18, np.float32), 1.0, upsample.choose(method)[0], InfraredScene())
    for m, layer in zip(fm.layers, phis, strict=True):
        for p, phi in zip(m.pops, layer, strict=True):
            assert float(phi.mean()) == pytest.approx(0.18 * p.neutral_weight, rel=2e-3)


def test_populations_keep_their_own_light():
    """Every field is separate or shared on purpose, never mixed up between layers."""
    fm = model("aerochrome-style", "e6-standard")
    lin = np.broadcast_to(np.float32(LEAF), (4, 4, 3)).copy()
    got = {m.id: float(phi[0].mean()) / m.pops[0].neutral_weight for m, phi in zip(fm.layers, exposure(fm, lin, 1.0), strict=True)}
    assert got["red"] > 2.0 * got["blue"]  # the infrared layer, which forms cyan, against the green-sensitive one
    assert got["red"] > 2.0 * got["green"]


@pytest.mark.parametrize("name", ["hie-style", "sfx-200-style", "rollei-infrared-400-style"])
def test_leaves_are_brighter_than_on_ordinary_film(name):
    def ratio(fm):
        lin = np.array([[LEAF, GREY]], np.float32).repeat(3, 0)
        a = exposure(fm, lin, 1.0, None, InfraredScene(radius=0))[0][0][1]
        return a[0] / a[1]

    assert ratio(model(name)) > 3 * ratio(model("tri-x-400-style", lens_filter="25"))


def test_filters_cost_what_the_makers_say():
    """Stops, against the sheets' filter factors."""
    def stops(name, a, b):
        return math.log2(filter_gain(model(name, lens_filter=b), model(name, lens_filter=a)))

    assert stops("sfx-200-style", "none", "89B") == pytest.approx(4.0, abs=0.3)
    assert stops("sfx-200-style", "none", "25") == pytest.approx(1.5, abs=0.3)
    assert stops("rollei-infrared-400-style", "none", "89B") == pytest.approx(6.2, abs=0.3)  # by Agfa's sensitivity chart; Rollei's sheet says 4
    assert stops("tri-x-400-style", "none", "25") == pytest.approx(3.0, abs=0.6)
    assert stops("hie-style", "25", "87") == pytest.approx(1.0, abs=0.7)
    assert stops("hie-style", "25", "87C") == pytest.approx(2.3, abs=0.7)


def test_only_infrared_films_use_the_estimate():
    fm = model("portra-400-style", "c41-standard")
    lin = np.array([[LEAF, SKY]], np.float32)
    assert not fm.sees_infrared
    for a, b in zip(exposure(fm, lin, 1.0), exposure(fm, lin, 1.0, None, InfraredScene(foliage=12.0)), strict=True):
        assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_infrared_stocks_are_experimental_and_say_what_is_estimated():
    lib = Library()
    for pid in FILMS:
        d = lib.get(pid).data
        assert d["group"] == "Experimental" and "infrared is estimated from colour" in d["notes"]


def test_the_checker_knows_where_infrared_starts():
    from filmsim.presets.library import new_entry

    lib = Library()
    d = copy.deepcopy(json.loads(json.dumps(lib.get("hie-style").data)))
    assert not [i for i in lib.resolve("hie-style").issues if i.severity == "error"]
    d["id"] = "wrong"
    d["layers"][0]["sensitivity"]["infrared"]["start_nm"] = 380
    lib.add(new_entry(d))
    assert any("infrared" in i.message for i in lib.resolve("wrong").issues)


def test_render_takes_the_filter_from_the_session():
    from filmsim.presets.library import new_entry
    from filmsim.presets.session import resolve_session
    from filmsim.render.interface import CancelToken, LinearImage
    from filmsim.render.physical import PhysicalRenderer

    lib = Library()
    out = {}
    for f in ("film", "none", "89B"):
        d = copy.deepcopy(lib.get("session-bw-example").data)
        d["id"] = "t-" + f.lower()
        d["film"] |= {"stock": "hie-style", "development": "d76-standard"}
        d["input"] = d.get("input", {}) | {"infrared": {"lens_filter": f}}
        lib.add(new_entry(d))
        im = LinearImage(np.full((32, 32, 3), 0.18, np.float32), np.zeros((32, 32), bool))
        out[f] = PhysicalRenderer().render(resolve_session(lib, d["id"]).resolved, im, None, 1.0, CancelToken())
    grey = [float(r.data.mean()) for r in out.values()]
    assert max(grey) - min(grey) < 0.03  # the exposure makes up for the filter
    assert "No. 25 filter" in out["film"].note and "stops for the filter" in out["89B"].note and "filter;" not in out["none"].note.split("stops")[0]


@pytest.mark.parametrize("name", ["hie", "aerochrome"])
def test_sensitivity_goes_on_past_the_grid_as_on_the_sheet(name):
    import sys
    from pathlib import Path

    tools = Path(__file__).parents[1] / "tools"
    sys.path.insert(0, str(tools))
    data = json.loads((tools / f"film_data/{name}.json").read_text(encoding="utf-8"))
    curves = data["charts"]["log_sensitivity"]["curves"]
    x, y = np.array(curves["R" if name == "aerochrome" else "0.3 above fog"]).T
    s = Library().resolve(f"{name}-style").model.layers[0].sensitivity
    nm = np.r_[700:781:5, 785:881:5]
    ours = np.r_[s.sensitised.values[64:81], s.infrared.values[:20]] * nm
    assert np.ptp(np.log10(ours) - np.interp(nm, x, y)) < 0.02


def test_pushing_aerochrome_gives_about_what_kodak_says():
    """EI 320 instead of 200 for one stop (TI2323, Ektachrome EIR)."""
    from filmsim.sim.calibrate import calibrate

    lib = Library()
    st, dev = lib.resolve("aerochrome-style").model, lib.resolve("e6-standard").model
    a, b = (calibrate(st, dev.model_copy(update={"time_scale": t}), lib.curve_roots).iso for t in (1.0, 8 / 6))
    assert math.log2(b / a) == pytest.approx(math.log2(320 / 200), abs=0.25)
