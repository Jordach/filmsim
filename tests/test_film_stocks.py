"""Stocks made from a datasheet: they must keep matching the traced data."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from conftest import REPO, builtin
from filmsim.presets.library import Library
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import mean_density, prepare

sys.path.insert(0, str(REPO / "tools"))
import make_film_stocks as stocks  # noqa: E402

DATA = json.loads((REPO / "tools/film_data/tri-x-400.json").read_text(encoding="utf-8"))
FAMILY = DATA["charts"]["d76_large_tank"]["curves"]


def test_traced_data_is_plausible():
    c = np.array([[d for _, d in FAMILY[t]] for t in ("6", "8", "10", "12")])
    assert (np.diff(c, axis=0) > 0).all() and (np.diff(c, axis=1) >= -1e-3).all()  # denser with time and light
    lo, hi = (dict(map(tuple, DATA["charts"]["log_sensitivity"]["curves"][k])) for k in ("0.3 above fog", "1.0 above fog"))
    x, d8 = stocks.curve(FAMILY["8"])
    a, b = np.interp([d8[0] + 0.3, d8[0] + 1.0], d8, x)
    # the two sensitivity curves are as far apart as the exposures on the tone curve
    assert np.mean([lo[k] - hi[k] for k in hi]) == pytest.approx(b - a, abs=0.12)


def test_tri_x_matches_its_datasheet():
    res = Library().resolve("tri-x-400-style")
    assert not res.issues
    fm = prepare(res.model, stocks.development())
    x, want = stocks.at_time(FAMILY, DATA["normal"]["minutes"])
    assert np.abs(mean_density(fm, x)[0] - want).max() < 0.01
    cal = calibrate(res.model, stocks.development())
    assert cal.iso == pytest.approx(400, rel=0.05)
    assert cal.rms_granularity * 1000 == pytest.approx(DATA["granularity"]["rms_x1000"], abs=0.5)


def test_sensitivity_is_converted_to_photons():
    s = np.array(stocks.photon_sensitivity([[380, 2.0], [500, 2.0], [600, 2.0], [700, 2.0]]))
    assert s[0] == 1 and s[(600 - 380) // 5] == pytest.approx(380 / 600, rel=1e-3)


def test_preset_file_is_up_to_date():
    fit = json.loads((REPO / "tools/film_data/tri-x-400.fit.json").read_text(encoding="utf-8"))
    assert builtin("stocks/tri-x-400-style.json") == json.loads(json.dumps(stocks.tri_x(DATA, fit)))
