"""B&W films whose image is dye, for C-41."""

import math
import sys

import numpy as np
import pytest

from conftest import REPO
from filmsim.presets.library import Library
from filmsim.schema.models import Scan
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import mean_density, prepare, reference_curve, scan_profile
from filmsim.sim.printing import Printer
from filmsim.sim.scan import scan

sys.path.insert(0, str(REPO / "tools"))
import make_chromogenic_stocks as cn  # noqa: E402
import make_colour_stocks as cs  # noqa: E402

each = pytest.mark.parametrize("name", list(cn.FILMS))


def film(name):
    res = Library().resolve(cn.FILMS[name][0])
    assert not res.issues
    return res.model


@each
def test_film_matches_its_datasheet(name):
    data, fm = cn.load(name), prepare(film(name), cs.development())
    got = cn.densities(fm, data["x"], data["visual"])
    assert np.abs(got - data["want"]).max() < 0.02
    assert cs.visual_rms(fm) * 1000 == pytest.approx(cn.FILMS[name][3], rel=0.05)


@each
def test_scan_of_greys_and_colours_is_neutral(name):
    fm = prepare(film(name), cs.development())
    ref = reference_curve(fm)
    log_h = np.linspace(-3.0, 0.0, 30)
    t = 10.0 ** -mean_density(fm, log_h)[0].astype(np.float32)[None]
    img, _ = scan(t, ref, Scan(), 1.0, profile=scan_profile(fm)[0])
    assert np.ptp(img, axis=2).max() < 1e-3
    assert (np.diff(img[0, :, 0]) > -1e-5).all()


@each
def test_mid_grey_prints_on_bw_and_colour_paper(name):
    lib, fm = Library(), prepare(film(name), cs.development())
    mid = math.log10(8.0 / fm.stock.box_iso)
    for paper, dev, output in (("multigrade-iv-rc-style", "bw-paper-standard", "print-bw-multigrade"), ("endura-premier-style", "ra4-standard", "print-ra4-neutral")):
        out = lib.resolve(output).model.print
        pm = prepare(lib.resolve(paper).model, lib.resolve(dev).model)
        p = Printer(pm, out.enlarger, out.viewing)
        p.set_up(fm, fm)
        grey = p.wedge(fm, np.array([mid]))[0]
        assert grey == pytest.approx(0.18, abs=0.01)
        assert np.diff(p.wedge(fm, mid + np.linspace(-1, 1, 9))[:, 1]).min() > 0


def test_calibration_sees_the_speed():
    for name in cn.FILMS:
        cal = calibrate(film(name), cs.development())
        assert 200 < cal.iso < 900
