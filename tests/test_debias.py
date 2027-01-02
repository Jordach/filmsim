"""The neutral films: what comes out of the scan is what came in, with grain."""

from __future__ import annotations

import numpy as np
import pytest

from filmsim.io.raw import linear_to_srgb
from filmsim.presets.library import Library
from filmsim.render.interface import CancelToken, LinearImage
from filmsim.render.physical import PhysicalRenderer, prints_from_scan
from filmsim.schema.models import MatrixProfile
from filmsim.sim import pipeline
from filmsim.sim.calibrate import calibrate
from filmsim.sim.optics import halation_strength
from filmsim.sim.pipeline import prepare
from filmsim.sim.positive import LUMA
from test_tiles import session

PAN, NEGATIVE, SLIDE = "generic-pan-debias-100", "generic-debias-100", "generic-debias-slide-100"
CINE, CHROME = "generic-debias-ecn2-100", "generic-debias-k14-100"
COLOUR = [(NEGATIVE, "c41-standard"), (CINE, "ecn2-standard"), (SLIDE, "e6-standard"), (CHROME, "k14-standard")]
SIDE = 48
# linear sRGB, below where the scan's shoulder starts: skin, sky, leaf, orange, blue, green, red, yellow, magenta, cyan
COLOURS = np.array([[0.4, 0.24, 0.18], [0.12, 0.2, 0.34], [0.1, 0.15, 0.06], [0.5, 0.2, 0.03], [0.04, 0.05, 0.3], [0.06, 0.29, 0.07], [0.43, 0.04, 0.05],
                    [0.55, 0.4, 0.03], [0.5, 0.1, 0.3], [0.02, 0.23, 0.36]], np.float32)


@pytest.fixture(scope="module")
def lib():
    return Library()


def patches(lib, film, dev, colours, method="jakob_hanika", um_per_px=20.0):
    """(input, output) as display values, the mean of each patch."""
    rs = session(lib, film, dev, "scan-neutral")
    rs.session.film.format.width_mm, rs.session.film.format.height_mm = len(colours) * SIDE * um_per_px / 1000, SIDE * um_per_px / 1000
    rs.session = rs.session.model_copy(update={"input": rs.session.input.model_copy(update={"spectral_upsampling": method})})
    img = np.concatenate([np.broadcast_to(c, (SIDE, SIDE, 3)) for c in np.asarray(colours, np.float32)], axis=1)
    out = PhysicalRenderer(lib.curve_roots).render(rs, LinearImage(img.copy(), np.zeros(img.shape[:2], bool)), None, 1.0, CancelToken()).data
    got = out.reshape(SIDE, len(colours), SIDE, 3)[12:-12, :, 12:-12].mean(axis=(0, 2))
    return linear_to_srgb(np.asarray(colours, np.float32)), got


def test_the_colour_films_list_their_developer(lib):
    for film, dev in COLOUR:
        assert lib.resolve(film).model.developers == [dev]


@pytest.mark.parametrize("film,like", [(CINE, NEGATIVE), (CHROME, SLIDE)])
def test_remjet_is_the_only_difference(lib, film, like):
    a, b = lib.resolve(film).model, lib.resolve(like).model
    assert a.base.antihalation.type == "remjet"
    assert a.base.model_copy(update={"antihalation": b.base.antihalation}) == b.base
    assert (a.layers, a.couplers, a.scan_profile, a.box_iso) == (b.layers, b.couplers, b.scan_profile, b.box_iso)
    assert 0 < halation_strength(a) < 0.1 * halation_strength(b)


@pytest.mark.parametrize("method", ["jakob_hanika", "smits"])
@pytest.mark.parametrize("film,dev", COLOUR)
def test_colours_come_back(lib, film, dev, method):
    want, got = patches(lib, film, dev, COLOURS, method)
    assert np.abs(got - want).mean() < 0.015 and np.abs(got - want).max() < 0.06


@pytest.mark.parametrize("film,dev", [*COLOUR, (PAN, "d76-standard")])
def test_greys_come_back(lib, film, dev):
    want, got = patches(lib, film, dev, np.repeat(0.18 * 2.0 ** np.arange(-5, 1.7)[:, None], 3, axis=1))
    assert np.abs(got - want).max() < 0.03
    assert np.ptp(got, axis=1).max() < 0.01


def test_every_bw_developer_gives_the_luminance(lib):
    devs = lib.resolve(PAN).model.developers
    all_bw = [e.id for e in lib.entries.values() if e.type == "development" and e.data.get("group") == "B&W film" and not lib.resolve(e.id).model.reversal]
    assert set(devs) == set(all_bw)
    for dev in devs:
        want, got = patches(lib, PAN, dev, COLOURS)
        np.testing.assert_allclose(got, linear_to_srgb((COLOURS @ LUMA.astype(np.float32))[:, None]).repeat(3, 1), atol=0.015)


@pytest.mark.parametrize("film,dev,rms", [(PAN, "d76-standard", 7.5), (NEGATIVE, "c41-standard", 5.0), (CINE, "ecn2-standard", 5.0),
                                          (SLIDE, "e6-standard", 8.0), (CHROME, "k14-standard", 8.0)])
def test_grain_is_that_of_a_film_of_iso_100(lib, film, dev, rms):
    assert calibrate(lib.resolve(film).model, lib.resolve(dev).model).rms_granularity * 1000 == pytest.approx(rms, rel=0.03)


def test_matrix_on_light(lib):
    """On densities by default, as before; on light it is the scan's business and not the log profile's."""
    assert MatrixProfile().acts_on == "density"
    fm = prepare(lib.resolve(NEGATIVE).model, lib.resolve("c41-standard").model)
    m = pipeline.light_profile(fm)
    np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=2e-4)
    assert pipeline.scan_profile(fm) == (None, "")
    portra = prepare(lib.resolve("portra-400-style").model, lib.resolve("c41-standard").model)
    assert pipeline.light_profile(portra) is None


@pytest.mark.parametrize("film,dev", COLOUR)
def test_a_print_goes_through_the_scan(lib, film, dev):
    """The enlarger has no matrix to separate the layers with, so ``auto`` prints from a scan; ``film`` still means the film."""
    rs = session(lib, film, dev, "print-ra4-neutral")
    assert prints_from_scan(rs)
    rs.output.print.source = "film"
    assert not prints_from_scan(rs)
    assert not prints_from_scan(session(lib, "portra-400-style", "c41-standard", "print-ra4-neutral"))
