"""The lens profile in a RAF is used by itself when an image gets its settings from a preset."""

import io
import json
import struct

import numpy as np
import pytest
from PIL import Image

from filmsim import batch
from filmsim.io.raf import focal_length
from filmsim.presets import sidecar
from filmsim.presets.library import Library
from test_gui import no_dialogs, win  # noqa: F401 - fixtures
from test_input_optics import _fake_raf

R = [0.5, 0.75, 1.0]
SESSION = "session-example"


def raf(path, distortion, mm):
    """A RAF with a lens profile and the camera's JPEG, but no picture that can be decoded."""
    _fake_raf(path, [515.0, *R, *distortion])
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x920A] = mm
    jpeg = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(jpeg, "JPEG", exif=exif)
    data = bytearray(path.read_bytes())
    data[84:92] = struct.pack(">II", len(data), len(jpeg.getvalue()))
    path.write_bytes(bytes(data) + jpeg.getvalue())
    return path


@pytest.fixture
def photos(tmp_path):
    d = tmp_path / "raws"
    d.mkdir()
    return (raf(d / "wide.raf", [-1.0, -2.0, -4.0], 16.5), raf(d / "tele.raf", [0.2, 0.5, 1.0], 50.0),
            raf(d / "manual.raf", [0.0, 0.0, 0.0], 28.0))


def lens_of(image):
    x = json.loads(sidecar.sidecar_path(image).read_text(encoding="utf-8"))["input"]["lens"]
    return x["correction"], x["focal_length_mm"]


def states(images):
    return [sidecar.state(p)[0] for p in images]


@pytest.fixture
def w(win):  # noqa: F811
    yield win
    win.autosave.stop()
    win.renderer.timer.stop()
    win.renderer.wait()
    win.strip.stop()


def test_focal_length_from_the_cameras_jpeg(photos, tmp_path):
    assert [focal_length(p) for p in photos] == [16.5, 50.0, 28.0]
    cut = tmp_path / "cut.raf"
    cut.write_bytes(photos[0].read_bytes()[:300])
    assert focal_length(cut) is None and focal_length(tmp_path / "missing.raf") is None


def test_a_batch_gives_every_image_its_own_lens(photos):
    lib = Library()
    assert len(batch.apply_preset(lib, list(photos), SESSION).of(batch.DONE)) == 3
    want = [("embedded", 16.5), ("embedded", 50.0), ("none", None)]
    assert [lens_of(p) for p in photos] == want
    assert states(photos) == [sidecar.OPENED] * 3  # it is no adjustment
    assert len(batch.apply_preset(lib, list(photos), "session-bw-example").of(batch.DONE)) == 3
    assert [lens_of(p) for p in photos] == want and states(photos) == [sidecar.OPENED] * 3


def test_a_correction_chosen_in_the_preset_stays(photos):
    lib = Library()
    lib.get(SESSION).data.setdefault("input", {})["lens"] = {"correction": "manual", "k1": -0.05}
    batch.apply_preset(lib, list(photos), SESSION)
    assert [lens_of(p) for p in photos] == [("manual", None)] * 3


def test_opening_and_choosing_presets(w, photos):
    wide, _tele, manual = photos
    w.open_image(str(wide))
    assert lens_of(wide) == ("embedded", 16.5) and states([wide]) == [sidecar.OPENED]
    w.use_preset("session", "session-bw-example")
    w.save_sidecar()
    assert lens_of(wide) == ("embedded", 16.5) and states([wide]) == [sidecar.OPENED]
    w.doc.set_session_value(("input", "lens", "correction"), "none", merge=False)
    w.open_image(str(manual))
    assert lens_of(manual) == ("none", None)
    w.open_image(str(wide))
    assert lens_of(wide)[0] == "none"  # switched off by hand: opening it again changes nothing


def test_edits_made_before_opening(w, photos):
    w.doc.set_session_value(("input", "exposure_offset_ev"), 1.0, merge=False)
    w.open_image(str(photos[0]))
    assert lens_of(photos[0]) == ("embedded", 16.5) and w.doc.session_entry.data["input"]["exposure_offset_ev"] == 1.0


def test_copied_settings_keep_each_images_lens(photos):
    lib = Library()
    wide, tele, manual = photos
    read = lambda: json.loads(sidecar.sidecar_path(wide).read_text(encoding="utf-8"))  # noqa: E731
    batch.apply_preset(lib, [wide], "session-bw-example")
    for _ in range(2):  # images without a sidecar, then with one
        batch.copy_settings(lib, read(), [tele, manual])
        assert [lens_of(p) for p in (tele, manual)] == [("embedded", 50.0), ("none", None)]
        assert states([tele, manual]) == [sidecar.OPENED] * 2
    d = read()
    d["overrides"]["stock"] = {"box_iso": 200}
    batch.copy_settings(lib, d, [tele, manual])
    assert states([tele, manual]) == [sidecar.ADJUSTED] * 2


def test_a_preset_made_from_an_image_leaves_its_lens_behind(photos):
    lib = Library()
    batch.apply_preset(lib, [photos[0]], SESSION)
    data = json.loads(sidecar.sidecar_path(photos[0]).read_text(encoding="utf-8"))
    out = sidecar.as_preset(data, "mine", [])["input"]["lens"]
    assert out["correction"] == "none" and out["focal_length_mm"] is None
    data["input"]["lens"].update(correction="manual", k1=0.1, focal_length_mm=33.0)
    out = sidecar.as_preset(data, "mine", [])["input"]["lens"]
    assert out["correction"] == "manual" and out["focal_length_mm"] == 33.0
