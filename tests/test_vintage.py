"""Plates and hand-coated papers, film exposed through its base, and the experimental stocks."""

from __future__ import annotations

import copy
import json
import sys

import numpy as np
import pytest

from conftest import REPO, builtin
from filmsim.presets.library import Library, new_entry
from filmsim.presets.session import resolve_session
from filmsim.render.interface import CancelToken, LinearImage
from filmsim.render.physical import PhysicalRenderer
from filmsim.schema.models import Stock
from filmsim.settings import spectral_grid
from filmsim.sim.emulsion import light_above
from filmsim.sim.pipeline import prepare, reference_curve
from filmsim.sim.positive import Plate

sys.path.insert(0, str(REPO / "tools"))
import make_experimental_stocks as ex  # noqa: E402
import make_vintage_stocks as mv  # noqa: E402
from preset_groups import labels  # noqa: E402

PLATES = [("daguerreotype-plate", "daguerreotype-mercury"), ("tintype-plate", "collodion-iron")]


def render(stock, dev, out="scan-neutral", rgb=((0.18, 0.18, 0.18),), size=48, **body):
    """Mean display colour of each even patch."""
    lib = Library()
    d = copy.deepcopy(lib.get("session-example").data)
    d["id"], d["output"] = "t", out
    d["film"] |= {"stock": stock, "development": dev}
    d |= body
    lib.add(new_entry(d))
    rs = resolve_session(lib, "t").resolved
    got = []
    for c in rgb:
        im = LinearImage(np.broadcast_to(np.float32(c), (size, size, 3)).copy(), np.zeros((size, size), bool))
        r = PhysicalRenderer().render(rs, im, None, 1.0, CancelToken())
        assert not r.placeholder
        got.append(r.data.mean((0, 1)))
        note = r.note
    return np.array(got), note


def test_presets_are_what_the_tools_make():
    for path, p in mv.presets().items():
        assert builtin(f"{path}.json") == p | labels(p["id"]), path
    for p in ex.presets():
        assert builtin(f"stocks/{p['id']}.json") == p | labels(p["id"]), p["id"]


def test_every_new_preset_resolves_without_errors():
    lib = Library()
    for pid in [*(k.split("/")[1] for k in mv.presets()), *(p["id"] for p in ex.presets())]:
        assert not [i for i in lib.resolve(pid).issues if i.severity == "error"], pid


# ---------------------------------------------------------------- plates


def test_a_plate_shows_the_share_covered_by_silver():
    look = Plate((0.9, 0.8, 0.7), (0.1, 0.1, 0.1))
    d = np.repeat(np.float32([[0.0], [np.log10(2)], [6.0]]), 3, axis=1)
    assert np.allclose(look(d), [[0.1, 0.1, 0.1], [0.5, 0.45, 0.4], [0.9, 0.8, 0.7]], atol=1e-4)


@pytest.mark.parametrize(("stock", "dev"), PLATES)
def test_plates_are_positives_that_see_only_blue(stock, dev):
    st, dv = builtin(f"stocks/{stock}.json"), builtin(f"development/{dev}.json")
    y = mv.grey_look(st, dv, np.arange(-6.0, 6.1, 1.0))
    assert (np.diff(y) >= 0).all() and y[0] < 0.03
    assert mv.grey_look(st, dv)[0] == pytest.approx(mv.GREY, rel=0.02)  # at its rated speed
    seen, note = render(stock, dev, rgb=[(0.18, 0.18, 0.18), (0.02, 0.02, 0.4), (0.4, 0.02, 0.02)])
    grey, blue, red = seen.mean(axis=1)
    assert blue > grey > red and "reflected light" in note


def test_a_plate_can_be_scanned_as_a_negative_on_glass():
    out = {"overrides": {"stock": {}, "development": {}, "output": {"scan": {"invert": "always"}}}}
    _, note = render(*PLATES[1], **out)
    assert "reflected light" not in note


def test_mid_grey_is_held_when_a_plate_is_developed_longer():
    more = {"overrides": {"stock": {}, "development": {"contrast_scale": 1.4}, "output": {}}}
    a, b = render(*PLATES[1])[0], render(*PLATES[1], **more)[0]
    assert np.allclose(a, b, atol=0.02)


# ---------------------------------------------------------------- papers


@pytest.mark.parametrize(("out", "channel"), [("print-cyanotype", 2), ("print-salt", 0)])
def test_hand_coated_papers_have_white_paper_and_one_colour(out, channel):
    greys = [(v, v, v) for v in (0.005, 0.18, 0.9)]
    seen, _ = render("tri-x-400-style", "d76-standard", out, greys)
    dark, mid, light = seen
    assert (light > mid).all() and (mid > dark).all()
    assert light.min() > 0.7
    assert dark.argmax() == mid.argmax() == channel
    assert dark.mean() < 0.45


# ---------------------------------------------------------------- through the base


def test_light_through_the_base_meets_the_layers_the_other_way_round():
    st = Library().resolve("gold-200-style").model
    back = Library().resolve("experimental-redscale-gold").model
    g = spectral_grid()
    a, b = light_above(st, g), light_above(back, g)
    top, bottom = next(iter(a)), list(a)[-1]
    assert (a[top] == 1).all() and (b[bottom] == 1).all()
    blue = (g.wavelengths > 420) & (g.wavelengths < 470)
    assert b[top][blue].max() < 0.35  # behind the filter, the other layers and the masks


def test_redscale_shows_against_a_normal_scan():
    normal = render("gold-200-style", "c41-standard")[0][0]
    red = render("experimental-redscale-gold", "c41-standard")[0][0]
    assert np.ptp(normal) < 0.03
    assert red[0] > red[1] > red[2] + 0.1
    st = Library().resolve("gold-200-style").model
    assert not st.optics.through_base  # off by default


# ---------------------------------------------------------------- experiments


@pytest.mark.parametrize("stock", ["experimental-tri-x-colour", "experimental-swapped-dyes", "experimental-ortho-colour",
                                   "experimental-portra-no-antihalation"])
def test_experiments_keep_greys_grey(stock):
    seen, _ = render(stock, "c41-standard", rgb=[(0.18, 0.18, 0.18)])
    assert np.ptp(seen) < 0.05 and 0.38 < seen.mean() < 0.56


def test_swapped_dyes_and_ortho_change_what_red_looks_like():
    red = [(0.4, 0.04, 0.04)]
    assert render("portra-400-style", "c41-standard", rgb=red)[0][0].argmax() == 0
    assert render("experimental-swapped-dyes", "c41-standard", rgb=red)[0][0].argmax() != 0
    ortho = render("experimental-ortho-colour", "c41-standard", rgb=red)[0][0]
    assert ortho[0] < 0.35


def test_lomochrome_purple_shifts_colours_as_described():
    """Foliage to purple, blue to green, yellow to pink; red and grey stay."""
    rgb = [(0.18, 0.18, 0.18), (0.07, 0.12, 0.035), (0.2, 0.35, 0.65), (0.6, 0.45, 0.04), (0.4, 0.03, 0.03), (0.4, 0.7, 1.3)]
    grey, leaf, sky, yellow, red, bright_sky = render("lomochrome-purple-style", "c41-standard", rgb=rgb)[0]
    assert np.ptp(grey) < 0.01
    assert leaf[0] > leaf[2] > 1.4 * leaf[1]  # pinkish purple
    assert sky[1] > sky[2] > sky[0] + 0.2 and sky[1] - sky[2] < 0.25 * (sky[1] - sky[0])  # turquoise, not green
    assert np.ptp(bright_sky) < 0.2 and bright_sky.min() > 0.78  # pale with a stop more light
    assert min(yellow[0], yellow[2]) > 1.3 * yellow[1] and yellow[0] > yellow[2]
    assert red.argmax() == 0 and red[0] > 2 * max(red[1], red[2])
    # in a print, a leaf in the sun: a darker one sinks into the paper's teal black
    printed = render("lomochrome-purple-style", "c41-standard", out="print-ra4-neutral", rgb=[rgb[0], (0.14, 0.24, 0.07)])[0]
    assert np.ptp(printed[0]) < 0.03 and printed[1][2] > printed[1][1] and printed[1][0] > printed[1][1]


def test_lomochrome_purple_follows_the_colour_chart():
    """Lomography's scan is not ours, so its grey patches first set a tone curve for each channel.  The preset is more saturated than the chart on purpose."""
    patches = json.loads((REPO / "tools/film_data/lomochrome-purple-chart.json").read_text(encoding="utf-8"))["patches"].values()
    chart, film = (np.array([p[k] for p in patches]) / 255 for k in ("chart", "film"))
    linear = np.where(chart <= 0.04045, chart / 12.92, ((chart + 0.055) / 1.055) ** 2.4)
    got = np.array(render("lomochrome-purple-style", "c41-standard", rgb=[tuple(c) for c in linear * 2.0])[0])
    seen = np.stack([np.interp(got[:, c], got[:17:-1, c], film[:17:-1, c]) for c in range(3)], axis=1)
    assert np.sqrt(((seen - film)[:18] ** 2).mean()) < 0.11


def test_lomochrome_purple_has_a_greenish_base_without_an_orange_mask():
    from filmsim.sim.pipeline import layers_density, mean_density, prepare

    def base(stock):
        fm = prepare(Library().resolve(stock).model, Library().resolve("c41-standard").model)
        return layers_density(fm, mean_density(fm, np.array([-9.0]))[1])[0]

    r, g, b = base("lomochrome-purple-style")
    assert g < min(r, b)
    r, g, b = base("superia-xtra-400-style")
    assert b > g > r


def test_tri_x_grain_is_coarser_than_portras():
    from filmsim.sim.calibrate import calibrate

    dev = Library().resolve("c41-standard").model
    a, b = (calibrate(Library().resolve(p).model, dev).rms_granularity for p in ("portra-400-style", "experimental-tri-x-colour"))
    assert b > 1.05 * a


def test_curve_of_the_plates_is_a_negative():
    for s, d in PLATES:
        fm = prepare(Stock.model_validate(builtin(f"stocks/{s}.json")), Library().resolve(d).model)
        assert (reference_curve(fm).gamma > 0).all()


def test_the_stock_panel_shows_the_plate_and_redscale_settings(qtbot):
    from filmsim.gui.document import Document
    from filmsim.gui.panels.stock import BaseEditor

    lib = Library()
    d = copy.deepcopy(lib.get("session-example").data)
    d["film"] |= {"stock": "tintype-plate", "development": "collodion-iron"}
    lib.add(new_entry(d | {"id": "t"}))
    doc = Document(lib, "t")
    ed = BaseEditor(doc, "stock")
    qtbot.addWidget(ed)
    ed.show()
    ed.refresh()
    assert ed.profile.mode() == "plate" and ed.plate.isVisible() and not ed.matrix.isVisible()
    assert doc.lookup("stock", ("optics", "through_base")) is not None


def test_masked_kodachrome_has_a_mask_and_stays_as_fast():
    from filmsim.sim.pipeline import layers_density, mean_density, prepare

    lib = Library()
    own, masked = (lib.resolve(s).model for s in ("kodachrome-64-style", "experimental-masked-kodachrome"))
    k14, c41 = (lib.resolve(d).model for d in ("k14-standard", "c41-cross-process"))
    fm = prepare(masked, c41)
    r, g, b = layers_density(fm, mean_density(fm, np.array([-9.0]))[1])[0]
    assert b > g > r + 0.1  # orange
    mid = np.array([np.log10(8.0 / 64)])
    assert np.allclose(np.ravel(mean_density(prepare(own, k14), mid)[1]), np.ravel(mean_density(prepare(masked, k14), mid)[1]), rtol=0.02)
    seen, _ = render("experimental-masked-kodachrome", "c41-cross-process", rgb=[(0.18, 0.18, 0.18), (0.4, 0.04, 0.04)])
    assert np.ptp(seen[0]) < 0.03 and seen[1].argmax() == 0
