"""The analytic render on the graphics card gives the CPU's picture.  Skipped where there is no usable card."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import glowing
from filmsim.presets.library import Library
from filmsim.presets.session import resolve_session
from filmsim.render import physical
from filmsim.render.interface import Cancelled, CancelToken, LinearImage
from filmsim.sim import gpu

HW = (300, 420)


@pytest.fixture(scope="module")
def lib():
    return Library()


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setenv("FILMSIM_GPU", "1")
    film = gpu.film()
    if film is None:
        pytest.skip(f"no GPU: {gpu.status()[1]}")
    film.proven = False
    return film


def picture(hw=HW) -> LinearImage:
    """Coloured patches and a grey ramp of twelve stops."""
    h, w = hw
    y, x = np.mgrid[:h, :w]
    light = 0.18 * 2.0 ** (12.0 * x / w - 7.0)
    rng = np.random.default_rng(5)
    colours = np.where(rng.random((5, 7, 1)) < 0.3, 1.0, rng.uniform(0.05, 1.6, (5, 7, 3)))
    lin = light[..., None] * colours[y * 5 // h, x * 7 // w]
    return LinearImage(lin.astype(np.float32), np.zeros(hw, bool))


def session(lib, film, dev, output="scan-neutral", px_um=5.0, width=HW[1], **scan):
    """On a piece of film so small that a pixel is ``px_um`` wide."""
    rs = resolve_session(lib, "session-example").resolved
    film_size = rs.session.film.format.model_copy(update={"width_mm": width * px_um / 1000.0, "height_mm": 0.01})
    rs.session = rs.session.model_copy(update={"film": rs.session.film.model_copy(update={"format": film_size})})
    rs.stock, rs.development = lib.resolve(film).model, lib.resolve(dev).model
    out = lib.resolve(output).model
    rs.output = out
    if out.mode == "print":
        rs.paper_stock, rs.paper_development = (lib.resolve(i).model for i in (out.print.paper_stock, out.print.paper_development))
    if scan:
        rs.output = out.model_copy(update={"scan": out.scan.model_copy(update=scan)})
    return rs


def both(monkeypatch, lib, rs, im=None, scale=None):
    im = im or picture()
    out = []
    for on in "10":
        monkeypatch.setenv("FILMSIM_GPU", on)
        im.developed = None
        got = physical.PhysicalRenderer(lib.curve_roots).render(rs, im, None, scale or im.scale, CancelToken())
        assert ("(GPU)" in got.note) == (on == "1") or "paper only" in got.note, got.note
        out.append(got.data)
    monkeypatch.setenv("FILMSIM_GPU", "1")
    return out


def alike(got, want, mean=2e-4, most=0.02):
    d = np.abs(got - want)
    assert np.isfinite(got).all() and d.mean() < mean and np.quantile(d, 0.9999) < most, (d.mean(), np.quantile(d, 0.9999), d.max())


SCANS = [("portra-400-style", "c41-standard"), ("generic-colour-neg-400", "c41-standard"), ("vision3-500t-style", "ecn2-standard"), ("velvia-50-style", "e6-standard"),
         ("kodachrome-64-style", "k14-standard"), ("velvia-50-style", "c41-cross-process"), ("tri-x-400-style", "d76-standard"), ("generic-bw-pan-400", "bw-standard"),
         ("hp5-plus-style", "ilfotec-ddx-standard"), ("tri-x-reversal-style", "bw-reversal"), ("aerochrome-style", "e6-standard"), ("hie-style", "d76-standard"),
         ("tintype-plate", "collodion-iron"), ("autochrome-style", "bw-reversal"), ("experimental-redscale-gold", "c41-standard"), ("lomochrome-purple-style", "c41-standard"),
         ("experimental-ektachrome-bw", "e6-standard"), ("experimental-kodachrome-bw", "k14-bw"), ("experimental-ektachrome-black-layer", "e6-standard"),
         ("experimental-two-colour-slide", "e6-standard"), ("experimental-three-strip", "e6-standard"), ("experimental-portra-giant-grain", "c41-standard"),
         ("generic-debias-100", "c41-standard"), ("generic-debias-slide-100", "e6-standard"), ("generic-debias-ecn2-100", "ecn2-standard"), ("generic-debias-k14-100", "k14-standard"), ("generic-pan-debias-100", "d76-standard")]


@pytest.mark.parametrize("film,dev", SCANS)
@pytest.mark.parametrize("px_um", [1.0, 5.0, 60.0])
def test_scans(lib, card, monkeypatch, film, dev, px_um):
    alike(*both(monkeypatch, lib, session(lib, film, dev, px_um=px_um)))
    assert card.proven


PRINTS = [("portra-400-style", "c41-standard", "print-ra4-neutral"), ("tri-x-400-style", "d76-standard", "print-bw-multigrade"),
          ("velvia-50-style", "e6-standard", "print-ra4-neutral"), ("velvia-50-style", "e6-standard", "print-ra4-reversal"),
          ("passthrough", "passthrough-development", "print-ra4-neutral"), ("tri-x-400-style", "d76-standard", "print-cyanotype")]


@pytest.mark.parametrize("film,dev,output", PRINTS)
def test_prints(lib, card, monkeypatch, film, dev, output):
    alike(*both(monkeypatch, lib, session(lib, film, dev, output)), mean=4e-4)


def with_input(rs, **k):
    rs.session = rs.session.model_copy(update={"input": rs.session.input.model_copy(update=k)})
    return rs


@pytest.mark.parametrize("film,dev", [("portra-400-style", "c41-standard"), ("velvia-50-style", "e6-standard"), ("tri-x-400-style", "d76-standard")])
def test_every_scan_setting(lib, card, monkeypatch, film, dev):
    from filmsim.schema.models import Scan

    base = lib.resolve("scan-neutral").model.scan.model_dump(mode="json", by_alias=True)
    base |= {"auto_balance": True, "blur_px": 9.0, "sharpen": base["sharpen"] | {"amount": 0.6, "radius_px": 6.0}, "hold_mid_grey": True}
    base["channels"]["r"] |= {"black": 0.05, "white": 0.9, "gamma": 1.2}
    rs = session(lib, film, dev)
    rs.development = rs.development.model_copy(update={"time_scale": 1.3, "push_pull_stops": 1.0})
    rs.output = rs.output.model_copy(update={"scan": Scan.model_validate(base)})
    alike(*both(monkeypatch, lib, rs), mean=4e-4)


@pytest.mark.parametrize("method", ["smooth", "smits", "jakob_hanika"])
def test_spectral_methods_and_light_spread(lib, card, monkeypatch, method):
    rs = with_input(session(lib, "portra-400-style", "c41-standard"), spectral_upsampling=method)
    rs.stock = glowing(lib, "portra-400-style")
    alike(*both(monkeypatch, lib, rs))


@pytest.mark.parametrize("film,dev", [("generic-bw-pan-400", "bw-standard"), ("tri-x-400-style", "d76-standard"), ("portra-400-style", "c41-standard"), ("velvia-50-style", "e6-standard")])
@pytest.mark.parametrize("radius", [1.0, 6.0])
def test_clumps_small_and_placed_one_by_one(lib, card, monkeypatch, film, dev, radius):
    rs = session(lib, film, dev)
    data = rs.stock.model_dump(mode="json", by_alias=True)
    for lay in data["layers"]:
        if lay["role"] == "emulsion":
            lay["grain"]["clumping"] = {"fraction": 0.4, "radius_um": radius, "grains_per_clump": 40.0}
    rs.stock = type(rs.stock).model_validate(data)
    alike(*both(monkeypatch, lib, rs), mean=4e-4)


@pytest.mark.parametrize("film,dev,output", [("portra-400-style", "c41-standard", "scan-neutral"), ("tri-x-400-style", "d76-standard", "scan-neutral"),
                                             ("velvia-50-style", "e6-standard", "print-ra4-neutral"), ("portra-400-style", "c41-standard", "print-ra4-neutral")])
def test_a_small_card_works_in_strips(lib, card, monkeypatch, film, dev, output):
    rs = session(lib, film, dev, output, **({"auto_balance": True} if output.startswith("scan") else {}))
    im = picture()
    run = physical.PhysicalRenderer(lib.curve_roots).render
    whole = run(rs, im, None, im.scale, CancelToken()).data
    im.developed, sizes, real = None, [], card.strips
    monkeypatch.setattr(card, "budget", card.held + 4.0 * 25 * 420 * 100)
    monkeypatch.setattr(card, "strips", lambda hw, margin, per_px, one, wide=3: real(hw, margin, per_px, lambda o, i, k: (sizes.append(i), one(o, i, k)), wide))
    got = run(rs, im, None, im.scale, CancelToken())
    assert "(GPU)" in got.note and len(sizes) > 3
    assert isinstance(im.developed[1][0], np.ndarray)
    alike(got.data, whole, mean=2e-5, most=2e-3)


def test_a_region_and_monte_carlo(lib, card, monkeypatch):
    from filmsim.render.interface import Rect

    rs, im = session(lib, "portra-400-style", "c41-standard", width=160), picture((120, 160))
    out = []
    for on in "10":
        monkeypatch.setenv("FILMSIM_GPU", on)
        out.append(physical.PhysicalRenderer(lib.curve_roots).render(rs, im, Rect(30, 20, 90, 60), im.scale, CancelToken()).data)
    alike(*out)
    rs.session = rs.session.model_copy(update={"render": rs.session.render.model_copy(update={"grain": "monte_carlo"})})
    alike(*both(monkeypatch, lib, rs, im), mean=1e-3, most=0.2)


def test_the_developed_film_is_kept_on_the_card(lib, card, monkeypatch):
    rs, im = session(lib, "portra-400-style", "c41-standard"), picture()
    r = physical.PhysicalRenderer(lib.curve_roots)
    r.render(rs, im, None, im.scale, CancelToken())
    assert im.developed[1][0].film is card and card.held > 0
    monkeypatch.setattr(card, "develop", None)  # not needed again
    rs.output = rs.output.model_copy(update={"scan": rs.output.scan.model_copy(update={"auto_balance": True})})
    r.render(rs, im, None, im.scale, CancelToken())
    im.developed = None
    assert card.held == 0


@pytest.mark.parametrize("step", ["light", "develop", "scan"])
@pytest.mark.parametrize("grain", ["analytic_preview", "monte_carlo"])
def test_a_failing_card_leaves_the_picture_to_the_cpu(lib, card, monkeypatch, step, grain):
    rs, im = session(lib, "tri-x-400-style", "d76-standard", width=80), picture((60, 80))
    rs.session = rs.session.model_copy(update={"render": rs.session.render.model_copy(update={"grain": grain})})
    monkeypatch.setenv("FILMSIM_GPU", "0")
    want = physical.PhysicalRenderer(lib.curve_roots).render(rs, im, None, im.scale, CancelToken()).data
    monkeypatch.setenv("FILMSIM_GPU", "1")
    card.proven = True

    def fail(*a, **k):
        raise MemoryError("taken")

    monkeypatch.setattr(card, step, fail)
    got = physical.PhysicalRenderer(lib.curve_roots).render(rs, im, None, im.scale, CancelToken()).data
    alike(got, want, mean=2e-3, most=0.3)
    if grain == "analytic_preview":
        alike(got, want, mean=2e-5, most=1e-3)


def test_a_card_that_draws_wrong_only_does_monte_carlo(lib, card, monkeypatch):
    rs, im = session(lib, "tri-x-400-style", "d76-standard", width=80), picture((60, 80))
    real, owner = card.develop, gpu._load()[0]
    monkeypatch.setattr(card, "develop", lambda *a, **k: (real(*a, **k)[0] * 0.9, []))
    try:
        out = physical.PhysicalRenderer(lib.curve_roots).render(rs, im, None, im.scale, CancelToken())
        assert "(GPU)" not in out.note and gpu.film() is None and gpu.available()
    finally:
        owner.film, owner.no_film = card, False


def test_a_render_on_the_card_can_be_stopped(lib, card):
    class Stop(CancelToken):
        n = 0

        def check(self):
            self.n += 1
            if self.n == 12:
                self.cancel()
            super().check()

    card.proven = True
    rs, im = session(lib, "portra-400-style", "c41-standard"), picture()
    with pytest.raises(Cancelled):
        physical.PhysicalRenderer(lib.curve_roots).render(rs, im, None, im.scale, Stop())


def test_kernels_need_no_double_precision():
    from pathlib import Path

    text = Path(gpu.__file__).with_name("film.cl").read_text(encoding="utf-8")
    assert "double" not in text.replace("No double", "") and "cl_khr_fp64" not in text
