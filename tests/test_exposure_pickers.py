"""Pick darkest, middle and brightest: the settings they work out, and the buttons."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QPoint, Qt

from filmsim.gui.main_window import TAB_INPUT
from filmsim.io.raw import PickError, chart_source, level_at
from filmsim.schema.models import Tone
from filmsim.sim.tone import BLACK_STOPS, WHITE_STOPS, apply_tone, exposure_for_mid_grey, side_for
from test_gui import ev, no_dialogs, win  # noqa: F401 - fixtures
from test_white_balance import _rendered

LEVELS = (0.003, 0.05, 0.4)  # dark, middle and bright third of the picture


def _stops(level: float, tone: Tone, exposure: float) -> float:
    """Where the tone step really puts a grey, in stops from mid-grey."""
    out = apply_tone(np.full((1, 1, 3), level, np.float32), tone, exposure)[0, 0, 1]
    return float(np.log2(out * 2.0**exposure / 0.18))


@pytest.mark.parametrize("tone", [Tone(), Tone(contrast=1.4, gamma=1.3), Tone(brightness=1.5, highlights=2, shadows=-1),
                                  Tone(brightness=0.6, contrast=0.8, highlights=-2, shadows=4)])
def test_settings_put_the_spot_where_it_should_be(tone):
    for level in (0.004, 0.18, 0.9):
        assert _stops(level, tone, exposure_for_mid_grey(level, tone)) == pytest.approx(0, abs=1e-3)
    for level, key, target in ((0.5, "highlights", WHITE_STOPS), (0.004, "shadows", BLACK_STOPS)):
        n = side_for(level, target, tone, 0.3)
        # beyond the slider's range the formula still holds
        assert _stops(level, tone.model_copy(update={key: n}), 0.3) == pytest.approx(target, abs=1e-3)


def test_a_spot_on_the_wrong_side_has_no_setting():
    assert side_for(0.1, WHITE_STOPS, Tone(), 0.0) is None and side_for(0.3, BLACK_STOPS, Tone(), 0.0) is None
    assert side_for(0.18, WHITE_STOPS, Tone(), 0.0) is None


def test_overexposed_spots_only_count_as_brightest():
    img = chart_source(60, 90).develop()
    img.data = np.ones_like(img.data)
    img.clipped = np.ones_like(img.clipped)
    assert level_at(img, 0.5, 0.5, clipped_ok=True) == pytest.approx(1)
    with pytest.raises(PickError, match="overexposed"):
        level_at(img, 0.5, 0.5)
    img.data, img.clipped = np.zeros_like(img.data), np.zeros_like(img.clipped)
    with pytest.raises(PickError, match="dark"):
        level_at(img, 0.5, 0.5)


@pytest.fixture
def shot(win, tmp_path, qtbot):  # noqa: F811
    a = np.repeat(np.array(LEVELS, np.float32), 200)
    p = tmp_path / "steps.tif"
    tifffile.imwrite(p, np.broadcast_to(a[None, :, None], (400, 600, 3)).copy(), photometric="rgb")
    win.show()
    assert win.open_image(str(p))
    ev(win, TAB_INPUT)
    _rendered(win, qtbot)
    yield win
    win.autosave.stop()
    win.renderer.timer.stop()
    win.renderer.wait()


def _click(w, qtbot, what, third):
    w.pick_buttons[what].click()
    c = w.preview.canvas
    assert c.picking
    r = c.image_rect()
    with qtbot.waitSignal(w.renderer.picked, timeout=60000):
        qtbot.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(int(r.left() + r.width() * (third + 0.5) / 3), int(r.center().y())))
    assert not c.picking and not any(b.isChecked() for b in w.pick_buttons.values())


def _where(w, third):
    inp = w.doc.sres.resolved.session.input
    return _stops(LEVELS[third], inp.tone, inp.exposure_offset_ev)


def test_the_three_pickers_in_any_order(shot, qtbot):
    w = shot
    n = w.doc.undo_stack.count()
    _click(w, qtbot, "darkest", 0)
    assert w.doc.undo_stack.count() == n + 1 and _where(w, 0) == pytest.approx(BLACK_STOPS, abs=0.02)
    _click(w, qtbot, "middle", 1)  # sets the dark spot again, in the same undo step
    assert w.doc.undo_stack.count() == n + 2
    _click(w, qtbot, "brightest", 2)
    for third, target in enumerate((BLACK_STOPS, 0, WHITE_STOPS)):
        assert _where(w, third) == pytest.approx(target, abs=0.02)
    # a setting changed since, here by undoing, is left alone
    w.doc.undo_stack.undo()
    _click(w, qtbot, "middle", 1)
    assert w.doc.sres.resolved.session.input.tone.highlights == 0


def test_messages(shot, qtbot):
    w = shot
    n = w.doc.undo_stack.count()
    _click(w, qtbot, "brightest", 0)
    assert "darker than mid-grey" in w.statusBar().currentMessage() and w.doc.undo_stack.count() == n
    _click(w, qtbot, "middle", 0)  # raises the exposure by 6 stops, so the bright third is far too bright
    _click(w, qtbot, "brightest", 2)
    assert "limit of -2" in w.statusBar().currentMessage() and "still too bright" in w.statusBar().currentMessage()
    assert w.doc.sres.resolved.session.input.tone.highlights == -2


def test_only_one_picker_waits_for_a_click(shot, qtbot):
    b, c = shot.pick_buttons, shot.preview.canvas
    b["neutral"].click()
    b["darkest"].click()
    assert c.picking and b["darkest"].isChecked() and not b["neutral"].isChecked()
    b["darkest"].click()
    assert not c.picking and not b["darkest"].isChecked()
    b["middle"].click()
    qtbot.keyClick(c, Qt.Key.Key_Escape)
    assert not c.picking and not b["middle"].isChecked()
