"""White-balance filter: gains, temperature, RAW decode split, picker and GUI controls."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QPoint, Qt

from filmsim.gui.main_window import TAB_INPUT
from filmsim.io.raw import PickError, RawSource, Source, chart_source, open_source
from filmsim.presets.library import Library, new_entry
from filmsim.presets.session import resolve_session
from filmsim.render.interface import CancelToken, LinearImage
from filmsim.render.physical import PhysicalRenderer
from filmsim.schema.models import Input, Lens
from filmsim.sim import lens
from filmsim.sim.white_balance import (
    NEUTRAL_K,
    WhiteBalance,
    light_gains,
    light_of,
    light_xyz,
)
from test_gui import ev, field, no_dialogs, set_spin, win  # noqa: F401 - fixtures

SRGB = Source.from_xyz


@pytest.mark.parametrize("k, tint", [(2000, 0), (2850, 12), (4200, -40), (6500, 0), (6500, 30), (12000, 5)])
def test_temperature_round_trip(k, tint):
    got = light_of(light_gains(k, tint, SRGB), SRGB)
    assert got == (pytest.approx(k, rel=0.002), pytest.approx(tint, abs=0.2))


def test_temperature_filter_neutralises_its_light():
    for k, tint in ((3200, 0), (5000, 25), (9000, -10)):
        grey = SRGB @ light_xyz(k, tint) / (SRGB @ light_xyz(NEUTRAL_K))
        out = grey * light_gains(k, tint, SRGB)
        assert np.allclose(out, out[1])
    assert np.allclose(light_gains(NEUTRAL_K, 0, SRGB), 1)
    r, g, b = light_gains(3200, 0, SRGB)
    assert r < 1 < b and g == 1  # tungsten is orange: the filter is blue
    r, _, b = light_gains(NEUTRAL_K, 30, SRGB)
    assert r > 1 and b > 1  # greenish light: a magenta filter


def test_defaults_change_nothing(tmp_path):
    wb = WhiteBalance.of(Input())
    assert wb.is_none and wb == WhiteBalance()
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, np.full((20, 30, 3), 9000, np.uint16), photometric="rgb")
    src = open_source(p)
    im = src.develop(wb)
    assert im.data is src.data and im.reference is None
    # settings of a mode that is off don't matter
    assert WhiteBalance.of(Input(wb_temperature_k=3000, wb_tint=9, custom_wb=(2, 1, 1))) == wb


def test_red_and_blue_sliders_work_on_top_of_every_mode(tmp_path):
    src = chart_source(60, 90)
    trim = dict(red_ev=1.0, blue_ev=-1.0)
    for base in (WhiteBalance(), WhiteBalance("custom", (1.5, 1.0, 0.5)), WhiteBalance("temperature", temperature_k=4000)):
        a = src.develop(base).data
        b = src.develop(WhiteBalance(base.mode, base.custom, base.temperature_k, base.tint, **trim)).data
        assert np.allclose(b, a * [2, 1, 0.5], rtol=1e-5)


def _raw_source(cam, clipped=None) -> RawSource:
    """A RAW source without a file: camera RGB in daylight balance."""
    s = RawSource.__new__(RawSource)
    s.name, s.half_size = "x.raf", True
    s.daylight, s.as_shot = np.array([2.0, 1.0, 1.5]), np.array([0.6, 1.0, 1.8])
    m = np.array([[1.6, -0.5, -0.1], [-0.2, 1.5, -0.3], [0.0, -0.4, 1.4]])
    s.to_srgb, s.from_xyz = m, np.linalg.inv(m) @ Source.from_xyz
    s._camera = np.asarray(cam, np.float32)
    s._plain = np.clip(np.minimum(s._camera, 1) @ m.T.astype(np.float32), 0, 1)
    s.clipped = np.zeros(s._camera.shape[:2], bool) if clipped is None else clipped
    s.lens_profile, s.focal, s.lens_name, s.sensor_mm = None, None, "", None
    return s


def test_raw_filter_acts_on_camera_channels_and_keeps_white_neutral():
    cam = np.full((40, 40, 3), 0.2, np.float32) / [0.6, 1.0, 1.8]  # a grey lit by the as-shot light
    cam[:10] = [2.0, 1.0, 1.5]  # every photosite clipped
    s = _raw_source(cam)
    assert s.develop().data is s._plain
    im = s.develop(WhiteBalance("as_shot"))
    assert np.allclose(im.data[20:], 0.2, atol=1e-6) and im.reference is s._plain
    for wb in (WhiteBalance("as_shot"), WhiteBalance("temperature", temperature_k=2500),
               WhiteBalance(red_ev=-2.0), WhiteBalance("custom", (0.3, 1, 1), blue_ev=1.0)):
        white = s.develop(wb).data[0, 0]
        assert np.allclose(white, white[1], rtol=1e-5), wb  # not tinted by the filter
    # a slider moves continuously, and leaves green light alone
    a, b = (s.develop(WhiteBalance(red_ev=x)) for x in (-1.2, -1.201))
    assert np.allclose(a.data, b.data, atol=1e-3)


def test_neutral_picker(tmp_path):
    rng = np.random.default_rng(0)
    cam = rng.uniform(0.2, 0.4, (200, 300, 3)).astype(np.float32)
    cam[80:121, 130:171] = [0.10, 0.2, 0.35]
    clip = np.zeros((200, 300), bool)
    clip[:40, :40] = True
    s = _raw_source(cam, clip)
    g = s.neutral_at(0.5, 0.5)
    assert g == pytest.approx((2.0, 1.0, 0.2 / 0.35), rel=1e-4)
    spot = s.develop(WhiteBalance("custom", g)).data[100, 150]
    assert np.allclose(spot, spot[1], rtol=1e-3)
    with pytest.raises(PickError, match="overexposed"):
        s.neutral_at(0.05, 0.05)
    s._camera[:] = 0
    with pytest.raises(PickError, match="dark"):
        s.neutral_at(0.5, 0.5)


def test_picker_follows_the_lens_correction():
    h, w = 200, 300
    img = np.zeros((h, w, 3), np.float32)
    img[30:41, 40:51] = 1.0
    ln = Lens(correction="manual", k1=-0.12)
    out, _, _ = lens.correct(img, np.zeros((h, w), bool), ln)
    ys, xs = np.nonzero(out[..., 0] > 0.5)
    x, y = lens.source_point((xs.mean() + 0.5) / w, (ys.mean() + 0.5) / h, h, w, ln)
    assert (x * w, y * h) == (pytest.approx(45.5, abs=0.5), pytest.approx(35.5, abs=0.5))
    assert lens.source_point(0.2, 0.7, h, w, Lens()) == (0.2, 0.7)


def test_custom_multipliers_must_be_positive(make_lib):
    lib = make_lib({"schema_version": 1, "type": "session", "id": "s", "inherits": "session-example",
                    "input": {"white_balance": "custom", "custom_wb": [0, 1, 1]}}, with_builtins=True)
    assert any(i.is_error and "above 0" in i.message for i in resolve_session(lib, "s").issues)
    assert Library().get("session-example") is not None


# ---------------------------------------------------------------- GUI


@pytest.fixture
def shot(win, tmp_path, qtbot):  # noqa: F811
    """A window showing a grey card in orange light."""
    p = tmp_path / "card.tif"
    tifffile.imwrite(p, np.full((400, 600, 3), [0.4, 0.2, 0.1], np.float32), photometric="rgb")
    win.show()
    assert win.open_image(str(p))
    ev(win, TAB_INPUT)
    _rendered(win, qtbot)
    yield win
    win.autosave.stop()
    win.renderer.timer.stop()
    win.renderer.wait()


def _rendered(w, qtbot):
    qtbot.waitUntil(lambda: not w.renderer.timer.isActive() and w.renderer.current_image() is not None
                    and w.renderer.last_key == w.renderer._image_key(w.doc.sres.resolved), timeout=20000)
    w.renderer.wait()
    qtbot.wait(20)


def _get(w, key):
    return w.doc.target("session").get(("input", key))


def test_gui_pick_neutral(shot, qtbot):
    w, wb = shot, shot.input_panel.wb
    assert wb.to_temp.isVisibleTo(wb) and not wb.to_temp.isEnabled()  # no filter yet
    set_spin(field(w, "session", ("input", "wb_red_ev")), 0.5)
    _rendered(w, qtbot)
    decoded = w.renderer.cache.source(*[w.renderer.last_key[i] for i in (0, 3)])[0]
    before = w.doc.undo_stack.count()
    wb.pick_btn.click()
    c = w.preview.canvas
    assert c.picking
    with qtbot.waitSignal(w.renderer.picked, timeout=10000):
        qtbot.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(c.width() // 2, c.height() // 2))
    assert not c.picking and not wb.pick_btn.isChecked()
    assert _get(w, "white_balance") == "custom" and _get(w, "custom_wb") == pytest.approx([0.5, 1, 2], rel=1e-3)
    assert _get(w, "wb_red_ev") == 0 and w.doc.undo_stack.count() == before + 1  # one undo step
    _rendered(w, qtbot)
    img = w.renderer.current_image()
    assert np.allclose(img.data, 0.2, rtol=1e-3)
    assert w.renderer.cache.source(*[w.renderer.last_key[i] for i in (0, 3)])[0] is decoded  # not decoded again
    # hand over to the temperature sliders, with the same filter
    assert wb.light is not None and wb.to_temp.isEnabled()
    wb.to_temp.click()
    assert _get(w, "white_balance") == "temperature" and _get(w, "wb_temperature_k") == wb.light[0]
    _rendered(w, qtbot)
    assert np.allclose(w.renderer.current_image().data, 0.2, rtol=0.02)
    assert wb.to_temp.isVisibleTo(wb) and not wb.to_temp.isEnabled()  # it is a temperature already


def test_gui_pick_can_be_cancelled(shot, qtbot):
    w, wb = shot, shot.input_panel.wb
    c = w.preview.canvas
    wb.pick_btn.click()
    qtbot.mouseClick(c, Qt.MouseButton.RightButton, pos=QPoint(c.width() // 2, c.height() // 2))
    assert not c.picking and not wb.pick_btn.isChecked() and _get(w, "white_balance") == "none"
    wb.pick_btn.click()
    qtbot.keyClick(c, Qt.Key.Key_Escape)
    assert not c.picking and not wb.pick_btn.isChecked()


def test_gui_modes_and_light_sources(shot, qtbot):
    w, wb = shot, shot.input_panel.wb
    assert not wb.fields["wb_temperature_k"].isVisibleTo(wb) and not wb.fields["custom_wb"].isVisibleTo(wb)
    i = next(i for i in range(wb.sources.count()) if wb.sources.itemText(i).startswith("Studio tungsten"))
    wb.sources.setCurrentIndex(i)
    wb.sources.activated.emit(i)
    assert (_get(w, "white_balance"), _get(w, "wb_temperature_k")) == ("temperature", 3200)
    assert wb.sources.currentIndex() == i and wb.fields["wb_temperature_k"].isVisibleTo(wb)
    _rendered(w, qtbot)
    r, _, b = w.renderer.current_image().wb_gains
    # choosing custom starts from the filter in use, and is never an error
    wb.mode.editor.setCurrentIndex(wb.mode.editor.findData("custom"))
    assert _get(w, "custom_wb") == pytest.approx([r, 1, b]) and w.doc.sres.ok
    assert all(type(v) is float for v in (*_get(w, "custom_wb"), *wb.light))  # numpy's floats broke the sidecar
    assert wb.sources.currentIndex() == 0 and wb.fields["custom_wb"].isVisibleTo(wb)
    w.doc.undo_stack.undo()
    assert _get(w, "white_balance") == "temperature" and wb.mode.editor.currentData() == "temperature"


def test_daylight_filter_makes_tungsten_film_neutral_up_to_blown_highlights():
    lib = Library()
    data = np.repeat(np.array([0.05, 0.18, 0.5, 1.0], np.float32), 30)[None, :, None] * np.ones((40, 1, 3), np.float32)
    img = LinearImage(data, np.zeros(data.shape[:2], bool))

    def render(stock, on):
        d = copy.deepcopy(lib.get("session-example").data) | {"id": "t"}
        d["film"] |= {"stock": stock, "development": lib.resolve(stock).data["developers"][0]}
        d["input"] |= {"daylight_filter": on, "spectral_upsampling": "smooth"}
        r = PhysicalRenderer().render(resolve_session(lib.view([new_entry(d)]), "t").resolved, img, None, 1.0, CancelToken())
        a = np.asarray(r.data)[..., :3].mean(axis=0)
        return np.stack([a[5 + 30 * i : 25 + 30 * i].mean(axis=0) for i in range(4)])

    for stock in ("vision3-500t-style", "cinestill-800t-style"):  # the second has it from its parent
        off, on = render(stock, False), render(stock, True)
        assert off[1, 2] - off[1, 0] > 0.3 and np.ptp(on, axis=1).max() < 0.05, stock
    assert np.allclose(render("portra-400-style", False), render("portra-400-style", True))  # a daylight film ignores it


def test_gui_daylight_on_tungsten_film(shot, qtbot):
    w, wb = shot, shot.input_panel.wb
    box = wb.fields["daylight_filter"].editor
    assert not box.isChecked() and box.isVisibleTo(wb)
    box.setChecked(True)
    assert _get(w, "daylight_filter") is True and _get(w, "white_balance") == "none"
    w.doc.undo_stack.undo()
    assert not box.isChecked()


def test_every_tungsten_film_has_its_daylight_filter():
    lib = Library()
    stocks = [lib.resolve(e.id).data for e in lib.by_type("stock")]
    assert all(bool(s.get("daylight_filter_ev")) == (s.get("balance") == "tungsten") for s in stocks), \
        [s["id"] for s in stocks if bool(s.get("daylight_filter_ev")) != (s.get("balance") == "tungsten")]
