"""Colour stocks made from a datasheet: they must keep matching the traced data."""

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
from filmsim.sim import colour, pipeline
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import prepare

sys.path.insert(0, str(REPO / "tools"))
import films  # noqa: E402
import make_colour_stocks as cs  # noqa: E402
from preset_groups import labels  # noqa: E402

DATA = {name: cs.load(name) for name in cs.FILMS}
each = pytest.mark.parametrize("name", list(DATA))
INTERMEDIATE = ("vision-2242", "vision3-2254")  # exposed through a printer's filters, or by a recorder's lasers
# Fujifilm's two charts disagree about D-min, mostly in green
D_MIN_OFF = {"superia-100": 0.18, "superia-200": 0.19, "superia-xtra-800": 0.16, "superia-1600": 0.28, "natura-1600": 0.29, "reala-100": 0.12, "pro-160s": 0.11, "pro-160c": 0.21,
             "portrait-160": 0.11, "ultra-50": 0.18, "optima-ii-200": 0.105, "ultra-100": 0.23}  # Agfa's too; Ultra 100's tone curves are another film's


@each
def test_sheet_agrees_with_itself(name):
    d = DATA[name]
    x, want = cs.tone(d)
    spectra = d["charts"]["dyes"]["curves"]
    # D-min in the dye chart and in the tone chart (also checks the Status M weights); Superia's differ by an even 0.12, Portra 800's by 0.10, the Nexias' by 0.3
    off = cs.status_m(cs.on_grid(spectra["d_min"])) - want[0]
    assert np.abs(off - (off.mean() if name in ("superia-xtra-400", "portra-800", "nexia-400", "nexia-800") or films.off(name, "d_min_even", 0) else 0)).max() < films.off(name, "d_min", D_MIN_OFF.get(name, 0.08))
    # exposure for 0.2 above D-min, or what the sheet says: from the sensitivity chart, and from the tone chart
    fuji = cs.FILMS[name].maker != "Kodak"  # 1.0 above D-min (Agfa's amateur films 0.5), and only relative between the layers
    diff = []
    g = spectral_grid()
    energy = colour.daylight(5503.0, g) if cs.FILMS[name].balance == "daylight" else colour.blackbody(3200.0, g)
    erg = 1e3 * energy / (683 * (energy * colour.cmf(g)[1]).sum())  # erg/cm² per nm step for 1 lux·s
    for i, c in enumerate(cs.RGB):
        a, b = cs.curve(d["charts"]["log_sensitivity"]["curves"][c])
        s = np.where((g.wavelengths >= a[0]) & (g.wavelengths <= a[-1]), 10 ** np.interp(g.wavelengths, a, b), 0)
        diff.append(-math.log10((erg * s).sum()) - np.interp(want[0, i] + (1.0 if fuji else d.get("sensitivity_above_d_min", 0.2)), want[:, i], x))
    if name in INTERMEDIATE:  # daylight without the filters: a lot more for the blue layer than on the tone chart, less for the red one
        assert np.subtract(diff, diff[1]) == pytest.approx([0.65, 0, -1.05], abs=0.1)
        return
    assert np.abs(np.array(diff) - (np.mean(diff) if fuji else 0)).max() < films.off(name, "sensitivity", {"pro-800z": 0.42, "reala-100": 0.36}.get(name, 0.35))


@each
def test_stock_matches_its_datasheet(name):
    res = Library().resolve(cs.FILMS[name].id)
    assert not res.issues
    x, want = cs.tone(DATA[name])
    fm = prepare(res.model, cs.development(name))
    got = cs.film_status_m(fm, x)
    assert np.abs((got - got[0]) - (want - want[0])).max() < films.off(name, "tone", {"reala-100": 0.035, "natura-1600": 0.035, "vista-800": 0.04, "wolfen-nc400": 0.04}.get(name, 0.03))  # above D-min
    assert np.abs(got[0] - want[0]).max() < films.off(name, "d_min", D_MIN_OFF.get(name, 0.1))  # D-min itself comes from the dye chart
    cal = calibrate(res.model, cs.development(name))
    assert cal.iso == pytest.approx(cs.sheet_iso(x, want), rel=films.off(name, "iso", 0.1 if name in ("superia-100", "superia-200", "pro-160c", "fujicolor-100") else 0.08))
    if cs.FILMS[name].at_box_speed:
        assert cs.sheet_iso(x, want) == pytest.approx(res.model.box_iso, rel=0.01)
    goal = cs.layer_rms(name)
    assert all(m.rms_granularity == pytest.approx(goal[c], rel=films.off(name, "rms", 0.08)) for c, m in cal.channels.items())


@pytest.mark.parametrize(("name", "source", "d_min"), [("wolfen-nc500", "portrait-160", [0.33, 0.565, 0.984]), ("wolfen-nc400", "optima-ii-400", [0.399, 0.632, 1.011])])
def test_wolfens_colour_films_take_only_their_colours_from_agfas(name, source, d_min):
    raw = {n: json.loads((REPO / f"tools/film_data/{n}.json").read_text(encoding="utf-8"))["charts"] for n in (name, source)}
    assert list(raw[name]) == ["tone"]  # all that its sheet has
    made, other = DATA[name]["charts"], raw[source]
    assert made["log_sensitivity"] == other["log_sensitivity"] and made["mtf"] == other["mtf"]
    a, b = made["dyes"]["curves"], other["dyes"]["curves"]
    at = np.arange(410, 701, 5)
    net = [np.interp(at, *cs.curve(d["midscale"])) - np.interp(at, *cs.curve(d["d_min"])) for d in (a, b)]
    assert np.allclose(*net, atol=2e-4)
    # base and masks are its own: they give the tone chart's D-min
    assert cs.status_m(cs.on_grid(a["d_min"])) == pytest.approx(d_min, abs=0.002)


def test_phoenix_ii_is_unmasked():
    raw = json.loads((REPO / "tools/film_data/phoenix-ii.json").read_text(encoding="utf-8"))["charts"]
    assert list(raw) == ["spectrogram"]  # all that its sheet has
    st = Library().resolve("phoenix-ii-style").model
    assert all(lay.dye.masking_coupler is None for lay in st.layers if lay.role == "emulsion")
    assert st.layers[-1].id == "base_tint" and not st.layers[-1].removed_in_processing
    d_min = cs.film_status_m(prepare(st, cs.development()), np.array([-6.0]))[0]
    assert d_min[1] > d_min[0] + 0.3 and d_min[1] > d_min[2] + 0.3  # purple, as the sheet says: green light is held back most
    first = json.loads((REPO / "tools/film_data/phoenix-200.json").read_text(encoding="utf-8"))["charts"]["tone"]["curves"]["G"]
    steepest = [np.max(np.diff(d) / np.diff(x)) for x, d in (np.array(p).T for p in (first, DATA["phoenix-ii"]["charts"]["tone"]["curves"]["G"]))]
    assert steepest[1] == pytest.approx(0.6 * steepest[0], rel=0.01)


@each
def test_neutral_patch_has_the_sheets_spectrum(name):
    sp = cs.spectra(DATA[name])
    curves = DATA[name]["charts"]["dyes"]["curves"]
    if "Y" in curves:  # the sheet has each dye; together they come near its neutral
        k = (cs.GRID >= 405) & (cs.GRID <= 695)
        least = 0.0 if name in INTERMEDIATE else -np.inf  # 2242's chart goes a little below 0
        assert all(np.allclose(sp["dye"][c][k], np.maximum(cs.on_grid(curves[d]), least)[k]) for c, d in zip("BGR", "YMC", strict=True))
        assert sp["fit"] < films.off(name, "dyes", 0.1)
        return
    net = cs.on_grid(curves["midscale"]) - cs.on_grid(curves["d_min"])
    seen = (cs.GRID >= 405) & (cs.GRID <= 675)
    assert np.allclose(sum(q * sp["dye"][c] for c, q in sp["midscale"].items())[seen], net[seen], atol=0.005)


@each
def test_layers_see_what_the_sheet_measured(name):
    # behind the layers above, each layer's sensitivity is the published one again
    st = Library().resolve(cs.FILMS[name].id).model
    g = spectral_grid()
    from filmsim import spectral
    from filmsim.sim.emulsion import light_above

    above = light_above(st, g)
    for c in cs.order(DATA[name]):
        lid = cs.LAYERS[c]
        lay = next(lay for lay in st.layers if lay.id == lid)
        s = spectral.sensitivity(lay.sensitivity.model_dump(by_alias=True), g) * above[lid] * g.wavelengths
        a, b = cs.curve(DATA[name]["charts"]["log_sensitivity"]["curves"][c])
        near = (b > b.max() - 1.5) & (a >= g.start_nm)
        got = np.log10(np.interp(a[near], g.wavelengths, s))
        assert np.ptp(got - b[near]) < 0.06


@each
def test_layers_peak_in_their_own_colour_at_the_sheets_heights(name):
    curves = DATA[name]["charts"]["log_sensitivity"]["curves"]
    st = Library().resolve(cs.FILMS[name].id).model
    from filmsim import spectral

    g = spectral_grid()
    eff = spectral.effective_sensitivities([lay.model_dump(by_alias=True) for lay in st.layers], g, (), True)
    want = {c: max(10**y / x for x, y in curves[c] if x >= g.start_nm) for c in cs.RGB}
    for c, (lo, hi) in {"B": (400, 480), "G": (525, 565), "R": (610, 690 if name in INTERMEDIATE else 675 if name.startswith("phoenix-i") else 665)}.items():
        e = eff[cs.LAYERS[c]]
        assert lo <= g.wavelengths[e["own"].argmax()] <= hi  # so that a layer absorbs most where it should
        assert e["effective"].max() == pytest.approx(want[c] / max(want.values()), rel=0.03)


@each
def test_edge_effect_and_mtf_match_the_sheet(name):
    film = cs.FILMS[name]
    target = cs.edge_effect(DATA[film.mtf_from or name])
    st = Library().resolve(film.id).model
    fm = prepare(st, cs.development())
    x, q = cs.dye_amounts(DATA[name], sp := cs.spectra(DATA[name]))
    mid = float(np.interp(sp["midscale"]["G"], q[:, 1], x))
    got = cs.edge_gain(fm, mid, np.array([1e4]))[0] - 1
    want = [target[c] for c in cs.RGB]
    fit = json.loads((cs.DATA / f"{name}.fit.json").read_text(encoding="utf-8"))
    for i, c in enumerate(cs.RGB):
        if fit["inhibition"][c] <= 0.05:  # the sheet has less than the developer's exhaustion makes by itself
            assert want[i] < got[i] < films.off(name, "edge_most", 0.33 if name == "wolfen-nc500" else 0.18)  # its curves are flat, so exhaustion makes more of it, most in blue
        else:
            assert got[i] == pytest.approx(want[i], abs=films.off(name, "edge", 0.03))
    if film.mtf_from:
        return
    for i, c in enumerate(cs.RGB):  # light × dye clouds × couplers gives the published curve
        lay = next(lay for lay in st.layers if lay.id == cs.LAYERS[c])
        f, light = np.array(lay.mtf.points).T
        assert (light <= 1).all()
        whole = light * cs.disc_mtf(lay.dye.cloud_radius_um, f) * cs.edge_gain(fm, mid, f)[:, i]
        off = np.abs(whole - cs.mtf_curve(DATA[name], c)[1] / 100)
        # some of Fujifilm's curves start above 100%, where the couplers can't have an effect yet
        assert off[f > 5].max() < films.off(name, "mtf", 0.1) and off.max() < films.off(name, "mtf_start", 0.16)


def test_couplers_and_profile_make_colour():
    lib = Library()
    for name in DATA:
        st = lib.resolve(cs.FILMS[name].id).model
        m, note = pipeline.scan_profile(prepare(st, cs.development()))
        assert note == "" and np.allclose(m.sum(axis=1), 1) and (np.diag(m) >= 0.98).all()
        assert all(e.strength < 0.6 for e in st.couplers.dir)


@each
def test_preset_is_what_the_tool_makes(name):
    fit = json.loads((cs.DATA / f"{name}.fit.json").read_text(encoding="utf-8"))
    made = Stock.model_validate(cs.stock(name, DATA[name], fit) | labels(cs.FILMS[name].id))
    assert made == Library().resolve(cs.FILMS[name].id).model


def test_2254s_dyes_are_printed_with_d_min_in_them():
    raw = json.loads((cs.DATA / "vision3-2254.json").read_text(encoding="utf-8"))["charts"]["dyes"]["curves"]
    k = (cs.GRID >= 405) & (cs.GRID <= 745)
    grey = (cs.on_grid(raw["midscale"]) - cs.on_grid(raw["d_min"]))[k]
    amounts = [np.linalg.lstsq(np.array([cs.on_grid(c[d])[k] for d in "YMC"]).T, grey, rcond=None)[0] for c in (raw, DATA["vision3-2254"]["charts"]["dyes"]["curves"])]
    assert np.ptp(amounts[0]) > 0.5 and amounts[1] == pytest.approx([1, 1, 1], abs=0.08)


def test_ektar_is_more_colourful_than_the_portras():
    # follows from the sheets' MTF curves: nothing in the presets says so
    k = {n: np.mean(list(cs.edge_effect(DATA[n]).values())) for n in ("ektar-100", "portra-400", "portra-160")}
    assert k["ektar-100"] > k["portra-400"] > k["portra-160"]


def test_fuji_grain_is_the_sheets_visual_value():
    lib = Library()
    for name in ("superia-xtra-400", "pro-400h"):
        fm = prepare(lib.resolve(cs.FILMS[name].id).model, cs.development())
        assert cs.visual_rms(fm) * 1000 == pytest.approx(DATA[name]["granularity"]["rms_x1000"], rel=0.03)


def test_fourth_layer_holds_back_red_in_cyan_light():
    st = Library().resolve("pro-400h-style").model
    assert [lay.id for lay in st.layers if lay.role == "emulsion"] == ["blue", "green", "cyan", "red"]
    fm = prepare(st, cs.development())
    ids = [m.id for m in fm.layers]

    def red_dye(cyan_light):  # the red layer's own light stays the same
        phis = [[np.array([0.05 * p.neutral_weight * (cyan_light if m.id == "cyan" else 1.0)]) for p in m.pops] for m in fm.layers]
        i = ids.index("red")
        lam, _ = fm.layers[i].coverage(phis[i], pipeline.covering(fm, phis, 1.0, uniform=True)[i])
        return float(np.ravel(lam)[0])

    assert red_dye(10.0) < red_dye(1.0) < red_dye(0.1)


def test_granularity_ratios_follow_the_print_grain_index():
    r = {n: cs.granularity_ratio(n) for n in DATA}
    assert r["portra-400"] == pytest.approx(1)
    assert r["ektar-100"] < r["portra-160"] < r["portra-400"] < r["gold-200"]
