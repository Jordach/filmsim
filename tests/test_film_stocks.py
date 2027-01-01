"""Stocks made from a datasheet: they must keep matching the traced data."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

from conftest import REPO, builtin
from filmsim.presets.library import Library
from filmsim.sim import published
from filmsim.sim.calibrate import calibrate
from filmsim.sim.pipeline import mean_density, prepare

sys.path.insert(0, str(REPO / "tools"))
import films  # noqa: E402
import make_film_stocks as stocks  # noqa: E402
from preset_groups import labels  # noqa: E402

DATA = {name: stocks.load(name) for name in stocks.FILMS}
KODAK = [n for n in DATA if not n.startswith("fomapan")]
TRACED_FROM_PIXELS = {"pan-f-plus", "fp4-plus", "delta-3200", "acros-100-ii", "neopan-400", "neopan-1600", "kodak-2234", "kodak-2366", "ferrania-p30", "ferrania-p33", "ferrania-orto", "neopan-ortho", "rollei-infrared-400", "rollei-retro-80s", "rollei-superpan-200",
                      "wolfen-un54", "wolfen-np100", "wolfen-p400", "wolfen-dn21", "wolfen-dp31", "wolfen-tf12", "kentmere-100", "kentmere-200", "kentmere-400"} | {n for n in DATA if films.off(n, "pixels", 0)}  # their charts are small pictures, so the traced curves are a little rough
SETS = [(n, v["developer"]) for n, d in DATA.items() for v in d["developments"]]


def curves(name: str, developer: str) -> tuple[dict, float]:
    v = next(v for v in DATA[name]["developments"] if v["developer"] == developer)
    return DATA[name]["charts"][v["chart"]]["curves"], v["minutes"]


@pytest.mark.parametrize(("name", "developer"), SETS)
def test_traced_curves_are_plausible(name, developer):
    family, _ = curves(name, developer)
    pts = [stocks.curve(family[t]) for t in sorted(family, key=float)]
    assert all((np.diff(d) >= (-5e-3 if name in TRACED_FROM_PIXELS else -2e-3)).all() for _, d in pts)  # denser with light
    x = np.linspace(max(x[0] for x, _ in pts), min(x[-1] for x, _ in pts), 40)
    assert (np.diff([np.interp(x, *p) for p in pts], axis=0) > -0.02).all()  # and with time


@pytest.mark.parametrize("name", [n for n in KODAK if "1.0 above fog" in DATA[n]["charts"].get("log_sensitivity", {"curves": {}})["curves"]])
def test_sensitivity_agrees_with_the_tone_curve(name):
    # the two sensitivity curves are as far apart as the exposures on the tone curve
    both = DATA[name]["charts"]["log_sensitivity"]["curves"]
    lo, hi = (dict(map(tuple, both[k])) for k in ("0.3 above fog", "1.0 above fog"))
    apart = np.mean([lo[k] - hi[k] for k in hi if k in lo])
    want = []  # the sheets don't always say how long the film was developed for this chart
    for pts in curves(name, "D-96" if name in ("double-x", "kodak-2234", "kodak-2366") else "D-76")[0].values():
        x, d = stocks.curve(pts)
        a, b = np.interp([d[0] + 0.3, d[0] + 1.0], d, x)
        want.append(b - a)
    assert min(want) - 0.05 < apart < max(want) + 0.05


@pytest.mark.parametrize("name", list(DATA))
def test_stock_matches_its_datasheet(name):
    res = Library().resolve(stocks.FILMS[name].id)
    assert not res.issues
    first = DATA[name]["developments"][0]
    x, want = stocks.at_time(*curves(name, first["developer"]))
    limit = 0.053 if name == "rollei-infrared-400" else 0.03 if name == "wolfen-tf12" else 0.022 if name == "kodak-2366" else 0.018 if name in ("double-x", "sfx-200", "apx-100", "apx-400") else 0.016 if name in ("plus-x-2002", "polaroid-55-negative", "polaroid-665-negative") else 0.02 if name in TRACED_FROM_PIXELS else 0.012 if name in KODAK else 0.045
    # 2366: the most is where its chart starts and the toe that was added below it ends
    assert np.abs(mean_density(prepare(res.model, stocks.development()), x)[0] - want).max() < films.off(name, "tone", limit)
    cal = calibrate(res.model, stocks.development())
    assert cal.iso == pytest.approx(0.8 / 10 ** stocks.speed_point(x, want)[0], rel=films.off(name, "iso", 0.12 if name == "fomapan-400" else 0.1 if name in TRACED_FROM_PIXELS else 0.08))
    assert cal.rms_granularity * 1000 == pytest.approx(DATA[name]["granularity"]["rms_x1000"], abs=films.off(name, "rms", 1.1))


@pytest.mark.parametrize(("name", "developer"), SETS)
def test_developer_presets_follow_the_sheet(name, developer):
    lib = Library()
    stock = lib.resolve(stocks.FILMS[name].id).model
    dev = lib.resolve(({"D-76": "d76-standard", "T-MAX": "tmax-standard", "HC-110": "hc110-standard", "D-96": "d96-standard", "Microphen": "microphen-standard",
                       "ILFOTEC HC": "ilfotec-hc-standard", "ILFOTEC DD-X": "ilfotec-ddx-standard", "Microfine": "microfine-standard", "XTOL": "xtol-standard",
                       "Refinal": "refinal-standard", "Rodinal 1+25": "rodinal-1-25", "Rodinal 1+50": "rodinal-1-50", "G 74 c": "g74c-standard", "ORWO 1183": "orwo-1183-standard", "D-97": "d97-standard",
                       stocks.REAGENT: "instant-negative"} | {v[0]: k for k, v in films.collect("DEVELOPERS").items()})[developer]).model
    pub, why = published.find(stock, dev)
    assert pub is not None, why
    assert pub.normal_minutes == curves(name, developer)[1]
    for c in pub.curves:
        x, want = np.array(c.points).T
        fm = prepare(stock, dev.model_copy(update={"time_scale": c.minutes / pub.normal_minutes}))
        assert np.abs(mean_density(fm, x)[0] - stock.base.base_density - want).max() < (0.012 if name == "hie" else 0.008)


@pytest.mark.parametrize(("name", "iso"), [("kodak-2234", 4), ("kodak-2366", 2)])
def test_printing_films_are_faster_in_daylight(name, iso):
    raw = json.loads((REPO / f"tools/film_data/{name}.json").read_text(encoding="utf-8"))
    minutes = raw["developments"][0]["minutes"]
    lamp, day = (stocks.speed_point(*stocks.at_time(d["charts"]["tone_d96"]["curves"], minutes))[0] for d in (raw, DATA[name]))
    assert 0.2 < lamp - day < 0.6
    assert 0.8 / 10**day == pytest.approx(iso, rel=0.25)


def test_separation_film():
    raw = json.loads((REPO / "tools/film_data/kodak-2238.json").read_text(encoding="utf-8"))["charts"]
    # the three charts agree on which curve is which, though the blue one's legend doesn't
    fog = [[raw[f"tone_{c}"]["curves"][t][0][1] for t in ("4", "6", "8", "10")] for c in ("blue", "green", "red")]
    assert np.ptp(fog, axis=0).max() < 0.025
    # its sensitivity chart is in real units: about the EI 12 that a photographer has used
    assert 0.8 / 10 ** stocks.speed_point(*stocks.at_time(*curves("kodak-2238", "D-96")))[0] == pytest.approx(10, rel=0.1)


def test_the_lamp_is_taken_out_of_fomas_sensitivity():
    raw = json.loads((REPO / "tools/film_data/fomapan-100.json").read_text(encoding="utf-8"))
    nm, h = stocks.curve(raw["charts"]["spectrogram"]["curves"]["35 mm"])
    _, s = stocks.curve(DATA["fomapan-100"]["charts"]["log_sensitivity"]["curves"]["0.3 above fog"])
    blue, red = np.searchsorted(nm, [450, 640])
    # a 2850 K lamp gives about 4.8 times as much energy at 640 nm as at 450 nm
    lamp = (s[blue] - s[red]) - stocks.SPECTROGRAM_DECADES * (h[blue] - h[red])
    assert 10**lamp == pytest.approx(4.8, rel=0.05)


def test_ferrania_strips_and_speeds():
    def seen(name):
        nm, s = stocks.curve(DATA[name]["charts"]["log_sensitivity"]["curves"]["0.3 above fog"])
        return lambda at: float(np.interp(at, nm, s, right=-9.0))

    p30, p33, orto = (seen(f"ferrania-{n}") for n in ("p30", "p33", "orto"))
    assert orto(600) < -5 and orto(550) > orto(500) + 0.05  # blind to red, with a peak in the green
    assert p30(640) - p30(550) > -0.4 and p33(575) > max(p33(520), p33(620))  # as the photographed strips show
    # one P30, two developers and two tests: about the same speed, a third of what the box says
    speeds = [0.8 / 10 ** stocks.speed_point(*stocks.at_time(*curves("ferrania-p30", d)))[0] for d in ("D-76", "XTOL")]
    assert speeds == pytest.approx([28, 28], rel=0.06)


@pytest.mark.parametrize("name", ["apx-25", "apx-100", "apx-400"])
def test_agfas_other_times_and_developers(name):
    # one printed curve: the others have its shape, the contrast of the gamma-time chart and the speed of the exposure index
    raw = json.loads((REPO / f"tools/film_data/{name}.json").read_text(encoding="utf-8"))
    ((_, drawn),) = raw["charts"]["tone"]["curves"].items()
    drawn = np.array(drawn)
    chart = {k: np.array(v) for k, v in raw["charts"]["gamma"]["curves"].items()}
    normal = np.interp(raw["developments"][0]["minutes"], *chart["Refinal"].T)
    for v in raw["developments"]:
        family, minutes = curves(name, v["developer"])
        assert 0.8 / 10 ** stocks.speed_point(*stocks.at_time(family, minutes))[0] == pytest.approx(raw["exposure_index"][v["developer"]], rel=0.01)
        for t, pts in family.items():
            net = np.ptp(np.array(pts)[:, 1]) / np.ptp(drawn[:, 1])
            assert net == pytest.approx(np.interp(float(t), *chart[v["developer"]].T) / normal, rel=0.01)
    assert normal == pytest.approx(0.65, abs=0.01)  # the contrast Agfa's normal times aim at


def test_filmotecs_speeds():
    # the sheets' exposures are relative, so the speeds put them in place
    for name, developer, iso in (("wolfen-un54", "D-96", 64), ("wolfen-un54", "ORWO 1183", 100), ("wolfen-np100", "D-96", 64), ("wolfen-np100", "ORWO 1183", 100),
                                 ("wolfen-p400", "D-76", 250), ("wolfen-dn21", "D-96", 13), ("wolfen-dp31", "D-96", 3)):
        assert 0.8 / 10 ** stocks.speed_point(*stocks.at_time(*curves(name, developer)))[0] == pytest.approx(iso, rel=0.01)
    # TF 12d: mid-grey at the density that the sheet wants for sound tracks
    x, d = stocks.at_time(*curves("wolfen-tf12", "D-97"))
    assert np.interp(math.log10(8 / 50), x, d) == pytest.approx(1.3, abs=0.01)


def test_kentmere_films_follow_their_sheets():
    # no charts on the sheets: speed, times and the contrast that the ISO speed is defined for
    minutes = {"kentmere-100": (9, 10.5, 6.5, 8.5), "kentmere-200": (7.5, 9, 6, 5.5), "kentmere-400": (9.5, 11.5, 8, 8)}
    for name, times in minutes.items():
        assert tuple(v["minutes"] for v in DATA[name]["developments"]) == times
        lh, gradient = stocks.speed_point(*stocks.at_time(*curves(name, "D-76")))
        assert 0.8 / 10**lh == pytest.approx(stocks.FILMS[name].box_iso, rel=0.01)
        assert gradient == pytest.approx(0.68 if name == "kentmere-200" else 0.615, abs=0.005)
    g = stocks.spectral_grid()
    day = stocks.colour.daylight(5503.0, g)
    for name in ("rpx-100", "rpx-400"):  # a red filter costs about what the sheet says (5, within a stop), not the 11 of its chart's straight line
        s = 10 ** np.interp(g.wavelengths, *stocks.rpx_sensitivity(name), right=-9) * day
        assert 5 < s.sum() / (s * 0.9 / (1 + np.exp(-(g.wavelengths - 598) / 5))).sum() < 10


def test_neopan_orthos_d76_curves():
    # made from Artdol's curves by average gradient; the sheet says EI 20 at 12 min in D-76
    family, minutes = curves("neopan-ortho", "D-76")
    assert 0.8 / 10 ** stocks.speed_point(*stocks.at_time(family, minutes))[0] == pytest.approx(20, rel=0.15)
    raw = json.loads((REPO / "tools/film_data/neopan-ortho.json").read_text(encoding="utf-8"))["charts"]["tone_artdol"]["curves"]
    d5, d7, made = (np.array(c)[:, 1] for c in (raw["5"], raw["7"], family["12"]))
    assert (made >= np.minimum(d5, d7) - 1e-3).all() and (made <= np.maximum(d5, d7) + 1e-3).all()  # gradient 0.50, between 0.47 and 0.53
    assert stocks.curve(DATA["neopan-ortho"]["charts"]["log_sensitivity"]["curves"]["0.3 above fog"])[0].max() < 570  # blind to red


def test_sensitivity_is_converted_to_photons():
    s = np.array(stocks.photon_sensitivity([[380, 2.0], [500, 2.0], [600, 2.0], [700, 2.0]]))
    assert s[0] == 1 and s[(600 - 380) // 5] == pytest.approx(380 / 600, rel=1e-3)


@pytest.mark.parametrize("name", list(DATA))
def test_preset_file_is_up_to_date(name):
    film = stocks.FILMS[name]
    fit = json.loads((REPO / f"tools/film_data/{name}.fit.json").read_text(encoding="utf-8"))
    assert builtin(f"stocks/{film.id}.json") == json.loads(json.dumps(stocks.stock(film, DATA[name], fit) | labels(film.id)))
