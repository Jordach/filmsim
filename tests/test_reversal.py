"""Reversal processing, the E-6 preset, the light-box view, and the slide films made from datasheets."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

from conftest import REPO
from filmsim.presets.library import Library
from filmsim.schema.models import Stock
from filmsim.settings import spectral_grid
from filmsim.sim import pipeline, positive
from filmsim.sim.calibrate import calibrate, channel_granularity, mc_granularity
from filmsim.sim.densitometry import status_a
from filmsim.sim.pipeline import mean_density, prepare, reference_curve

sys.path.insert(0, str(REPO / "tools"))
import films  # noqa: E402
import make_colour_stocks as cs  # noqa: E402
import make_reversal_stocks as rs  # noqa: E402
from preset_groups import labels  # noqa: E402

DATA = {name: cs.load(name) for name in rs.FILMS}
each = pytest.mark.parametrize("name", list(DATA))
# films whose published curve isn't quite at the speed on the box
OFF_SPEED = {"provia-400x": 0.3, "sensia-100": 0.3, "astia-100f": 0.18, "ektachrome-100d": 0.27} | {n: films.off(n, "speed", 0.2) for n in rs.FILMS if films.off(n, "speed", 0)}
NAME = {f.id: n for n, f in rs.FILMS.items()}
SLIDES = ["generic-colour-reversal-100", *(f.id for f in rs.FILMS.values())]


def model(pid):
    res = Library().resolve(pid)
    assert not res.issues
    return res.model


def process(pid):
    """The stock's own development."""
    return rs.development(next((n for n, f in rs.FILMS.items() if f.id == pid), "velvia-50"))


# ---------------------------------------------------------------- the process


@pytest.mark.parametrize("pid", SLIDES)
def test_reversal_gives_a_positive(pid):
    ref = reference_curve(prepare(model(pid), process(pid)))
    assert (np.diff(ref.density, axis=0) < 1e-3).all()  # never rises with exposure
    assert (ref.density[0] > films.collect("OFF").get(NAME.get(pid), {}).get("d_max", 2.5)).all() and (ref.density[-1] < 0.28).all()
    assert calibrate(model(pid), process(pid)).iso == pytest.approx(model(pid).box_iso, rel=OFF_SPEED.get(NAME.get(pid), 0.16))  # Astia's own curve gives 85


def test_pushing_follows_the_lab_times():
    # first developer 6 min; 8 min for one stop and 11½ min for two
    for f in rs.FILMS.values():
        if f.process != "e6-standard" or f.lens_filter:  # Kodak gives infrared film only 2/3 stop, see test_infrared.py
            continue
        st, dev = model(f.id), rs.development()
        cal = [calibrate(st, dev.model_copy(update={"time_scale": t})) for t in (1.0, 8 / 6, 11.5 / 6)]
        stops = [math.log2(c.iso / cal[0].iso) for c in cal]
        coarse = f.grain > 0.6  # the grains that need more photons follow the time a little less
        assert (0.5 if coarse else 0.6) < stops[1] < 1.2 and (1.1 if coarse else 1.4) < stops[2] < 2.2
        d_max = [c.channels["G"].d_max for c in cal]
        assert d_max[0] > d_max[1] and d_max[0] > d_max[2]


def test_colour_developer_runs_to_completion():
    # pushing a slide film can't take density from clear film, nor add any
    st, dev = model("velvia-50-style"), rs.development()
    a, b = (reference_curve(prepare(st, dev.model_copy(update={"time_scale": t}))).d_clear for t in (1.0, 2.0))
    assert np.allclose(a, b, atol=0.01)


@pytest.mark.parametrize("net", [0.4, 1.0, 2.2])
def test_monte_carlo_agrees_with_the_analytic_grain(net):
    fm = prepare(model("provia-100f-style"), rs.development())
    ref = reference_curve(fm)
    g = ref.density[:, 1]
    lh = float(np.interp(-(g.min() + net), -g, ref.log_h))
    sd, mean = mc_granularity(fm, lh, n_ap=24)
    assert np.allclose(mean, ref.at(lh), atol=0.02)
    assert np.allclose(sd, channel_granularity(fm, lh), rtol=0.15)


def test_a_falling_target_is_fitted_as_reversal():
    st = model("generic-colour-reversal-100").model_dump(mode="json", by_alias=True)
    pts = [[-3.0, 3.1], [-1.7, 2.1], [-1.0, 1.0], [-0.4, 0.3], [0.4, 0.04]]
    st["couplers"]["dir"] = []
    for lay in st["layers"]:
        if lay["role"] == "emulsion":
            lay["response"] = {"mode": "target", "points": pts}
    dev = rs.development().model_copy(deep=True)
    dev.developer.exhaustion = 0.0
    fm = prepare(Stock.model_validate(st), dev)
    x = np.array([p[0] for p in pts])
    for q in pipeline.mean_density(fm, x)[1]:
        assert np.allclose(q, [p[1] for p in pts], atol=0.2)


# ---------------------------------------------------------------- slide film in C-41


@each
def test_cross_processed_slide_is_the_slide_turned_around(name):
    st = model(rs.FILMS[name].id)
    c41 = Library().resolve("c41-cross-process").model
    neg, pos = prepare(st, c41), prepare(st, process(st.id))
    x = np.linspace(-5, 2, 71)
    for m, a, b in zip(neg.layers, pipeline.mean_density(neg, x)[1], pipeline.mean_density(pos, x)[1], strict=True):
        assert np.allclose(a + b, m.max_density, atol=0.03)  # E-6 and C-41 have the same exhaustion
        assert (np.diff(a) > (-3e-3 if name == "aerochrome" else -1e-3)).all()  # the couplers used to turn the highlights around
    grad = [c.avg_gradient for c in calibrate(st, c41).channels.values()]
    usual = [c.avg_gradient for c in calibrate(model("portra-400-style"), c41).channels.values()]
    assert min(grad) > (1.4 if name == "agfachrome-crd" else 1.9) * max(usual)  # a duplicating film is softer


def test_cross_processed_monte_carlo_agrees_with_the_analytic_grain():
    fm = prepare(model("velvia-50-style"), Library().resolve("c41-cross-process").model)
    ref = reference_curve(fm)
    for lh in (-1.4, -0.7):
        sd, mean = mc_granularity(fm, lh, n_ap=24)
        assert np.allclose(mean, ref.at(lh), atol=0.02)
        assert np.allclose(sd, channel_granularity(fm, lh), rtol=0.15)


def test_a_scanner_set_up_for_c41_shows_the_contrast():
    from filmsim.presets.session import resolve_session
    from filmsim.render.interface import CancelToken, LinearImage
    from filmsim.render.physical import PhysicalRenderer

    lib = Library()
    ses = resolve_session(lib, "session-example").resolved
    ses.output = lib.resolve("scan-neutral").model

    def greys(film, how, dev="c41-standard"):
        ses.stock, ses.development, ses.output.scan.set_up_for = model(film), lib.resolve(dev).model, how
        lin = np.repeat(0.18 * 2.0 ** np.array([-1.0, 0.0, 1.0], np.float32), 30)
        img = LinearImage(np.broadcast_to(lin[None, :, None], (40, 90, 3)).copy(), np.zeros((40, 90), bool))
        out = PhysicalRenderer(lib.curve_roots).render(ses, img, None, 1.0, CancelToken())
        return np.array([np.median(out.data[:, i * 30 + 5 : i * 30 + 25].reshape(-1, 3), axis=0) for i in range(3)])

    own, c41, auto = (greys("provia-100f-style", h) for h in ("film", "c41", "auto"))
    assert np.array_equal(c41, auto)
    assert np.allclose(c41[1], 0.4613, atol=0.05)  # the metered grey is neutral
    assert c41[2].mean() - c41[0].mean() > 1.5 * (own[2].mean() - own[0].mean())
    assert np.ptp(c41[0]) > 2 * np.ptp(own[0])  # and the colours drift away from it
    assert np.array_equal(greys("portra-400-style", "auto"), greys("portra-400-style", "film"))
    assert np.array_equal(greys("provia-100f-style", "auto", "e6-standard"), greys("provia-100f-style", "c41", "e6-standard"))


# ---------------------------------------------------------------- the light box


@pytest.mark.parametrize("pid", SLIDES[1:])
def test_overexposed_slides_stay_white(pid):
    # a wrong table just below clear film turned the brightest highlights green, cyan or yellow
    fm = prepare(model(pid), process(pid))
    ref = reference_curve(fm)
    view, _ = positive.view(fm, ref.d_clear)
    x = ref.log_h_mid + np.linspace(0.6, 3.0, 49)
    out = view((np.array([ref.at(v) for v in x]) - ref.d_clear).astype(np.float32))
    assert (np.diff(out, axis=0) > -0.01).all() and 0.95 < out[-1].min() <= out[-1].max() < 1.02
    assert view(np.full((1, 3), -0.1, np.float32)).max() < 1.5


def test_dye_tables_reach_below_zero():
    fm = prepare(model("provia-100f-style"), rs.development())
    q = np.random.default_rng(1).uniform(-2, 4, (5000, 3))
    whole = positive.scanner_density(fm, q)  # by table
    assert np.allclose(whole[:50], positive.scanner_density(fm, q[:50]), atol=1e-3)  # worked out


def test_light_box_shows_equal_status_a_as_grey():
    fm = prepare(model("provia-100f-style"), rs.development())
    ref = reference_curve(fm)
    view, note = positive.view(fm, ref.d_clear)
    assert note == ""
    clear = positive.dyes_for(lambda a: positive.scanner_density(fm, a), ref.d_clear[None])
    base = status_a(positive.film_spectrum(fm, clear))
    even = base + np.array([0.0, 0.5, 1.0, 2.0])[:, None]
    q = positive.dyes_for(lambda a: status_a(positive.film_spectrum(fm, a)), even)
    out = view((positive.scanner_density(fm, q) - ref.d_clear).astype(np.float32))
    assert np.allclose(out[0], 1.0, atol=0.01)  # clear film is white
    assert (out.max(axis=1) / out.min(axis=1) < 1.05).all()
    assert (np.diff(out[:, 1]) < 0).all()


@pytest.mark.parametrize("name", ["astia-100f", "velvia-100", "provia-100f"])
def test_deep_shadows_stay_dark_and_smooth_on_the_light_box(name):
    """Dense blacks lie outside sRGB; the correction for grey once blew up there and made red blotches."""
    from filmsim.sim.pipeline import layers_density
    from filmsim.sim.positive import view

    st = Stock.model_validate(json.loads((rs.ROOT / f"presets/stocks/{rs.FILMS[name].id}.json").read_text(encoding="utf-8")))
    fm = prepare(st, rs.development(name))
    d = layers_density(fm, mean_density(fm, np.linspace(-3.5, 2.0, 200))[1])
    lin = view(fm, d[-1])[0]((d - d[-1]).astype(np.float32))
    assert lin.min() > 0
    assert (np.diff(lin, axis=0) > -1e-4).all()  # more light never makes any channel darker
    assert np.ptp(lin[0]) < 1.5e-3


def test_kodachromes_own_neutral_is_grey_on_the_light_box():
    for name in ("kodachrome-25", "kodachrome-64", "kodachrome-200"):
        curves = DATA[name]["charts"]["dyes"]["curves"]
        parts = sum(cs.on_grid(curves[c]) for c in "YMC")
        inside = (cs.GRID >= 420) & (cs.GRID <= 700)
        assert np.abs(parts - cs.on_grid(curves["neutral"]))[inside].max() < 0.06  # the charts agree with each other
        st = model(rs.FILMS[name].id)
        r, g, b = st.scan_profile.neutral
        assert r > g > b
        fm = prepare(st, rs.development(name))
        ref = reference_curve(fm)
        view, note = positive.view(fm, ref.d_clear)
        assert note == ""
        clear = positive.dyes_for(lambda a, fm=fm: positive.scanner_density(fm, a), ref.d_clear[None])
        want = status_a(positive.film_spectrum(fm, clear)) + np.array([[r, g, b]])
        q = positive.dyes_for(lambda a, fm=fm: status_a(positive.film_spectrum(fm, a)), want)
        out = view((positive.scanner_density(fm, q) - ref.d_clear).astype(np.float32))[0]
        assert out.max() / out.min() < 1.05


def test_light_box_shows_each_dye_in_its_colour():
    fm = prepare(model("velvia-50-style"), rs.development())
    ref = reference_curve(fm)
    view, _ = positive.view(fm, ref.d_clear)
    clear = positive.dyes_for(lambda a: positive.scanner_density(fm, a), ref.d_clear[None])
    for i, m in enumerate(fm.layers):
        q = clear + 1.0 * (np.arange(3) == i)
        rgb = view((positive.scanner_density(fm, q) - ref.d_clear).astype(np.float32))[0]
        assert rgb.argmin() == {"cyan": 0, "magenta": 1, "yellow": 2}[m.dye]


def test_scan_profile_switch_and_cross_processing():
    from filmsim.presets.session import resolve_session
    from filmsim.render.interface import CancelToken, LinearImage
    from filmsim.render.physical import PhysicalRenderer

    lib = Library()
    ses = resolve_session(lib, "session-example").resolved
    ses.stock, ses.development = model("velvia-50-style"), rs.development()
    ramp = np.repeat(np.geomspace(0.01, 1.0, 90, dtype=np.float32)[None, :, None], 60, 0).repeat(3, 2)
    img = LinearImage(ramp, np.zeros((60, 90), bool))

    def render():
        out = PhysicalRenderer(lib.curve_roots).render(ses, img, None, 1.0, CancelToken())
        row = out.data.mean(axis=(0, 2))
        assert np.isfinite(out.data).all() and row[-10:].mean() > row[:10].mean()  # a positive either way
        return out

    seen = render()
    assert "SIMULATION" in seen.note and "reversal" not in seen.note
    ses.output.scan.film_profile = False
    assert np.abs(render().data - seen.data).max() > 0.01
    ses.development = lib.resolve("c41-standard").model
    assert "reversal stock developed as a negative" in render().note
    ses.stock, ses.development = model("portra-400-style"), rs.development()
    ses.output.scan.film_profile = True
    PhysicalRenderer(lib.curve_roots).render(ses, img, None, 1.0, CancelToken())


# ---------------------------------------------------------------- the stocks and their sheets


@each
def test_stock_matches_its_datasheet(name):
    st, fit = model(rs.FILMS[name].id), json.loads((cs.DATA / f"{name}.fit.json").read_text(encoding="utf-8"))
    assert st == Stock.model_validate(rs.stock(name, DATA[name], fit) | labels(rs.FILMS[name].id))  # the preset is what the tool makes
    fm = prepare(st, rs.development(name))
    x, want = rs.tone(DATA[name])
    got = rs.film_status_a(fm, x)
    assert np.abs(got - want).max() < {"ektachrome-e100": 0.075, "provia-400x": 0.055, "rsx-ii-200": 0.055, "aerochrome": 0.11}.get(name, films.off(name, "tone", 0.05))
    rms, gross = DATA[name]["granularity"]["rms_x1000"], "gross_density" in DATA[name]["granularity"]
    if isinstance(rms, dict):  # one for each of the red, green and blue readings
        assert {c: v * 1000 for c, v in rs.channel_rms(fm, gross).items()} == pytest.approx(rms, rel=0.05)
    else:
        assert rs.visual_rms(fm, gross) * 1000 == pytest.approx(rms, rel=0.05)


@each
def test_edge_effect_and_mtf_match_the_sheet(name):
    st = model(rs.FILMS[name].id)
    fm = prepare(st, rs.development(name))
    mid, target = math.log10(8.0 / st.box_iso), cs.edge_effect(DATA[name])
    for c, got in zip(cs.RGB, rs.edge_gain(fm, mid, np.array([1e4]))[0] - 1, strict=True):
        # Ektachrome's curves show none in some layers, but the developer's exhaustion makes a little by itself
        assert got == pytest.approx(target[c], abs=films.off(name, "edge", 0.05 if target[c] < 0.04 or name == "aerochrome" else 0.03))
    for i, c in enumerate(cs.RGB):
        lay = next(lay for lay in st.layers if lay.id == cs.LAYERS[c])
        f, light = np.array(lay.mtf.points).T
        whole = light * cs.disc_mtf(lay.dye.cloud_radius_um, f) * rs.edge_gain(fm, mid, f)[:, i]
        off = np.abs(whole - cs.mtf_curve(DATA[name], c)[1] / 100)
        # Provia's published curve starts above 100%, where the couplers can't have an effect yet
        assert off[f >= 10].max() < films.off(name, "mtf", 0.1) and off.max() < films.off(name, "mtf_start", 0.2)


@each
def test_layers_see_what_the_sheet_measured(name):
    from filmsim import spectral
    from filmsim.sim.emulsion import light_above

    st, g = model(rs.FILMS[name].id), spectral_grid()
    above = light_above(st.model_copy(update={"lens_filter": "none"}), g)
    for c in cs.RGB:
        lay = next(lay for lay in st.layers if lay.id == cs.LAYERS[c])
        s = spectral.sensitivity(lay.sensitivity.model_dump(by_alias=True), g) * above[lay.id] * g.wavelengths
        a, b = cs.curve(DATA[name]["charts"]["log_sensitivity"]["curves"][c])
        if lay.sensitivity.infrared is not None:
            continue  # see test_infrared.py
        near = (b > b.max() - 1.5) & (a >= g.start_nm)
        assert np.ptp(np.log10(np.interp(a[near], g.wavelengths, s)) - b[near]) < 0.06


def test_the_sheets_speeds_are_the_box_speeds():
    # also checks the Status A weights' use and the traced axes: ISO 2240 from the charts alone
    for name, film in rs.FILMS.items():
        x, d = rs.tone(DATA[name])
        g = d[:, 1] - d[-1, 1]
        pts = [np.interp(-v, -g, x) for v in (0.2, 2.0)]
        assert 10 / 10 ** np.mean(pts) == pytest.approx(film.box_iso, rel=OFF_SPEED.get(name, 0.2))


def test_mid_grey_and_contrast_on_the_light_box():
    steep = []
    for pid in ("velvia-50-style", "provia-100f-style"):
        fm = prepare(model(pid), rs.development())
        ref = reference_curve(fm)
        view, _ = positive.view(fm, ref.d_clear)
        grey = view((ref.at(ref.log_h_mid) - ref.d_clear)[None].astype(np.float32))[0]
        assert 0.06 < grey.mean() < 0.14  # about a stop under 18%, as on a real slide
        steep.append(calibrate(model(pid), rs.development()).channels["G"].avg_gradient)
    assert steep[0] < steep[1] < 0  # Velvia is the steeper film


def test_status_a_of_a_neutral_filter():
    g = spectral_grid()
    assert np.allclose(status_a(np.full((2, g.count), 1.5)), 1.5)
