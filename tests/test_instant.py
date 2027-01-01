"""Polaroid films: the presets against the traced datasheets."""

import json
import math
import sys

import numpy as np
import pytest

from conftest import REPO
from filmsim.schema.models import Stock
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import mean_density, prepare

sys.path.insert(0, str(REPO / "tools"))
import films  # noqa: E402
import make_colour_stocks as cs  # noqa: E402
import make_film_stocks as fs  # noqa: E402
import make_instant_stocks as inst  # noqa: E402
from preset_groups import format_preset  # noqa: E402

DATA = {n: cs.load(n) for n in inst.FILMS}
FIT = {n: json.loads((cs.DATA / f"{n}.fit.json").read_text(encoding="utf-8")) for n in inst.FILMS}


@pytest.mark.parametrize("name", inst.FILMS)
def test_print_matches_its_datasheet(name):
    assert np.abs(inst.errors(name, DATA[name], FIT[name])).max() < films.off(name, "tone", 0.045)


@pytest.mark.parametrize("name", inst.FILMS)
def test_preset_file_is_up_to_date(name):
    path = cs.ROOT / "presets/stocks" / f"{inst.FILMS[name].id}.json"
    assert path.read_text(encoding="utf-8") == format_preset(inst.stock(name, DATA[name], FIT[name]))


def test_development_files_are_up_to_date():
    for pid, dev in inst.DEVELOPMENTS.items():
        assert (cs.ROOT / "presets/development" / f"{pid}.json").read_text(encoding="utf-8") == format_preset(dev)


@pytest.mark.parametrize("name", [n for n in inst.FILMS if inst.is_print(n)])
def test_mid_grey_has_the_assumed_density(name):
    x, d = inst.tone(name, DATA[name])
    assert np.interp(math.log10(8 / inst.FILMS[name].box_iso), x, d[:, d.shape[1] // 2]) == pytest.approx(fs.INSTANT_GREY, abs=0.02)


def test_the_600s_sharpness_reaches_its_resolution():
    """The chart ends at 3.1 cycles/mm; the engine's roll-off from there should leave a few per cent at the sheet's 7 to 10 line pairs/mm."""
    from filmsim.sim.optics import mtf

    st = Stock.model_validate(inst.stock("polaroid-600", DATA["polaroid-600"], FIT["polaroid-600"]))
    lo, hi = mtf(st, st.layers[0], np.array([0.010, 0.007]))
    assert 0.02 < lo < 0.06 < hi < 0.1


def test_print_and_negative_are_exposed_together():
    """At ISO 50, where the print is right, the negative of T-55 is thin: it is slower by the ISO criterion."""
    data = fs.load("polaroid-55-negative")
    fit = json.loads((cs.DATA / "polaroid-55-negative.fit.json").read_text(encoding="utf-8"))
    st = Stock.model_validate(fs.stock(fs.FILMS["polaroid-55-negative"], data, fit))
    dev = inst.Development.model_validate(inst.DEVELOPMENTS["instant-negative"])
    assert 15 < calibrate(st, dev).iso < 30
    d = mean_density(prepare(st, dev), np.array([-3.0, 0.0]))[0]
    assert d[1] > d[0] + 1  # a negative


def test_a_print_too_light_for_the_slide_standard_has_no_speed():
    st = Stock.model_validate(inst.stock("polaroid-600", DATA["polaroid-600"], FIT["polaroid-600"]))
    assert math.isnan(calibrate(st, inst.PRINT).iso)
