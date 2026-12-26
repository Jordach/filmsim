"""Lens profiles from a Lensfun database."""

import json

import numpy as np
import pytest
from PIL import Image
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog

from filmsim import settings
from filmsim.gui.widgets.lens_picker import LensPicker
from filmsim.io import lensfun
from filmsim.io.raf import sensor_width
from filmsim.schema.models import Lens
from filmsim.sim.lens import correct, factor_fn
from test_file_lens import raf
from test_gui import no_dialogs, win  # noqa: F401 - fixtures

XML = """<lensdatabase version="1">
<lens><maker>Zeiss</maker><model>Flektogon 35mm</model><mount>M42</mount><cropfactor>1.0</cropfactor>
 <calibration><distortion model="ptlens" focal="35" a="0.01" b="-0.03" c="0.01"/></calibration></lens>
<lens><maker>KMZ</maker><model lang="ru">Гелиос</model><model>KMZ Zoom 20-40</model><cropfactor>1.5</cropfactor><aspect-ratio>4:3</aspect-ratio>
 <calibration><distortion model="poly3" focal="40" k1="0.02"/><distortion model="poly3" focal="20" k1="-0.04"/></calibration></lens>
<lens><maker>No</maker><model>Data</model><cropfactor>1</cropfactor></lens>
<lens><maker>Bad</maker><model>Number</model><cropfactor>1</cropfactor>
 <calibration><distortion model="poly3" focal="x" k1="1"/></calibration></lens>
</lensdatabase>"""


@pytest.fixture
def db(tmp_path, monkeypatch):
    d = tmp_path / "lensfun"
    (d / "version_1").mkdir(parents=True)
    (d / "version_1/a.xml").write_text(XML, encoding="utf-8")
    (d / "version_1/broken.xml").write_text("<lens", encoding="utf-8")
    monkeypatch.setattr(lensfun, "folders", lambda: [tmp_path / "missing", d])
    return d


def corner(lens, hw=(2, 3)):
    fn, note = factor_fn(lens, None, hw)
    assert note == ""
    return float(fn(1.0) / fn(0.0)) - 1


def test_reading_and_searching(db):
    found = lensfun.profiles(lensfun.find_folder())
    assert [p.name for p in found] == ["KMZ Zoom 20-40", "Zeiss Flektogon 35mm"]
    assert found[0].aspect == pytest.approx(4 / 3) and [p.focal_mm for p in found[0].points] == [20, 40]
    assert lensfun.first_search(found, "FLEK BOOST") == "FLEK"
    assert lensfun.first_search(found, "unknown") == ""
    assert lensfun.search(found, "zoom kmz") == found[:1]
    assert lensfun.find_folder(str(db / "version_1")) == db / "version_1"


def test_focal_length_and_sensor_set_the_correction(db):
    zoom, prime = lensfun.profiles(lensfun.find_folder())
    at = lambda p, mm, sensor=23.5: Lens(correction="lensfun", profile=p, focal_length_mm=mm, sensor_width_mm=sensor)  # noqa: E731
    assert corner(at(zoom, 20)) < 0 < corner(at(zoom, 40))
    assert corner(at(zoom, 20)) < corner(at(zoom, 25)) < corner(at(zoom, 40))
    # measured on full frame, used on it: the formula itself, at the corner
    r = np.hypot(1, 1.5)
    f = 1 + 0.01 + (0.01 * r - 0.03 * r**2 + 0.01 * r**3)
    fn, _ = factor_fn(at(prime, 35, 36.0), None, (2, 3))
    assert float(fn(1.0)) == pytest.approx(f)
    # a 0.5x booster shows a sensor half as wide what the lens gives twice that width
    a, _ = factor_fn(at(prime, 17.5, 18.0), None, (2, 3))
    u = np.linspace(0, 1, 9)
    np.testing.assert_allclose(a(u), fn(u))
    # no focal length: the lens as measured
    np.testing.assert_allclose(factor_fn(at(prime, None, 36.0), None, (2, 3))[0](u), fn(u))


def test_picture_is_corrected_and_missing_lens_is_said(db):
    img = np.random.default_rng(1).random((40, 60, 3), np.float32)
    clip = np.zeros((40, 60), bool)
    zoom = lensfun.profiles(lensfun.find_folder())[0]
    out, _, note = correct(img, clip, Lens(correction="lensfun", profile=zoom, focal_length_mm=20))
    assert note == "" and np.abs(out - img).max() > 0.05
    out, _, note = correct(img, clip, Lens(correction="lensfun"))
    assert out is img and "no lens chosen" in note


def test_sensor_width_from_the_file(tmp_path):
    p = raf(tmp_path / "a.raf", [0.0, 0.0, 0.0], 25.0)
    assert sensor_width(p) is None
    for size, want in (((4416, 2944), 23.5), ((2944, 2944), 23.5), ((4416, 2488), 23.5)):  # also square and 16:9 JPEGs
        exif = Image.Exif()
        exif.get_ifd(0x8769).update({0xA20E: 1879.0, 0xA210: 3, 0xA002: size[0], 0xA003: size[1]})
        jpeg = tmp_path / "x.jpg"
        Image.new("RGB", (8, 8)).save(jpeg, exif=exif)
        b = bytearray(p.read_bytes())
        at = len(b)
        b[84:92] = at.to_bytes(4, "big") + jpeg.stat().st_size.to_bytes(4, "big")
        q = tmp_path / f"{size[0]}x{size[1]}.raf"
        q.write_bytes(bytes(b) + jpeg.read_bytes())
        assert sensor_width(q) == want


def test_choosing_a_lens(win, db):  # noqa: F811
    win.renderer.timer.stop()
    win.renderer.wait()
    ed = win.input_panel.lens
    ed.set_file_lens(25.0, "FLEK", None, (5178, 7752), 23.4)
    dlg = LensPicker(win, "FLEK")
    assert dlg.search.text() == "FLEK" and dlg.list.count() == 1 and dlg.ok.isEnabled()
    dlg.search.setText("nothing like it")
    assert dlg.list.count() == 0 and not dlg.ok.isEnabled()
    dlg.search.setText("")
    assert dlg.list.count() == 2
    dlg.search.setText("flektogon")
    ed.use_profile(dlg.chosen())
    lens = Lens(**win.doc.sres.session.data["input"]["lens"])
    assert (lens.correction, lens.focal_length_mm, lens.sensor_width_mm) == ("lensfun", 25.0, 23.4)
    assert "Flektogon" in ed.chosen.text() and "at the corner" in ed.effect.text()
    assert ed.form.editors["k1"].isHidden() and not ed.form.editors["focal_length_mm"].isHidden()
    before = ed.effect.text()
    ed.form.editors["focal_length_mm"].editor.spin.setValue(18.0)
    assert ed.effect.text() != before
    json.dumps(win.doc.session_entry.data)
    win.doc.undo_stack.undo()
    win.doc.undo_stack.undo()
    assert win.doc.sres.session.data["input"].get("lens", {}).get("correction", "none") == "none"
    settings.remember_lensfun_folder(str(db))
    assert settings.lensfun_folder() == str(db)
    win.renderer.timer.stop()
    win.renderer.wait()


def test_without_a_database_it_can_be_downloaded(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(lensfun, "folders", lambda: [])
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda u: opened.append(u.toString())))
    dlg = LensPicker(None, "FLEK")
    qtbot.addWidget(dlg)
    assert dlg.list.count() == 0 and not dlg.ok.isEnabled() and "No Lensfun database" in dlg.info.text()
    dlg.download.click()
    assert opened == [lensfun.DOWNLOAD_URL]
    pick = lambda d: (monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a: str(d))), dlg._pick_folder())  # noqa: E731
    pick(tmp_path)  # nothing in it
    assert "No lens profiles found" in dlg.info.text() and settings.lensfun_folder() == ""
    top = tmp_path / "extracted"
    db = top / "lensfun-master/data/db"
    db.mkdir(parents=True)
    (db / "a.xml").write_text(XML, encoding="utf-8")
    (top / "lensfun-master/other.xml").write_text("<x/>", encoding="utf-8")
    for d in (top, top / "lensfun-master", db):
        assert len(lensfun.profiles(d)) == 2
    pick(top)
    assert settings.lensfun_folder() == str(top) and dlg.list.count() == 1 and dlg.ok.isEnabled()
