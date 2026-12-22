"""Sidecar files: per-image edits beside the image, inheriting a session preset."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QMessageBox

from filmsim.gui.main_window import TAB_INPUT, TAB_STOCK
from filmsim.presets.library import Library, load_file, new_entry
from filmsim.presets.session import resolve_session
from test_gui import _pick, ev, field, ids, no_dialogs, set_spin, win  # noqa: F401 - fixtures

EXPOSURE = ("input", "exposure_offset_ev")
CONTRAST = ("input", "tone", "contrast")


@pytest.fixture
def photos(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    for n in ("a.tif", "b.tif"):
        tifffile.imwrite(d / n, np.full((40, 60, 3), 9000, np.uint16), photometric="rgb")
    return d


@pytest.fixture
def w(win):  # noqa: F811
    yield win
    win.autosave.stop()
    win.renderer.timer.stop()
    win.renderer.wait()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def value(w, path):
    return w.doc.target("session").get(path)


def test_edits_save_themselves_beside_the_image(w, photos, qtbot):
    side = photos / "a.tif.rdv"
    assert w.open_image(str(photos / "a.tif"))
    assert not side.exists() and not w.doc.dirty_entries()  # looking at an image writes nothing
    assert "a.tif" in w.windowTitle()
    ev(w, TAB_INPUT)
    set_spin(field(w, "session", CONTRAST), 1.4)
    qtbot.waitUntil(side.exists, timeout=5000)
    assert read(side) == {
        "schema_version": 1, "type": "session", "id": "image-a-tif", "name": "a.tif", "notes": "",
        "inherits": "session-example", "input": {"path": "a.tif", "tone": {"contrast": 1.4}},
    }  # only what differs from the preset
    assert w.status_label.text() == "All saved"
    qtbot.waitUntil(lambda: "a.tif" in w.input_panel.status.text(), timeout=15000)  # found beside the sidecar
    assert "not found" not in w.input_panel.status.text()


def test_each_image_keeps_its_own_edits(w, photos):
    a, b = str(photos / "a.tif"), str(photos / "b.tif")
    w.open_image(a)
    w.doc.set_session_value(EXPOSURE, 1.0)
    w.open_image(b)  # no waiting: leaving an image saves it
    assert value(w, EXPOSURE) == 0
    w.doc.set_session_value(EXPOSURE, -2.0)
    w.doc.target("stock").set(("box_iso",), 200)
    w.open_image(a)
    assert value(w, EXPOSURE) == 1 and w.doc.target("stock").get(("box_iso",)) == 400
    assert not w.doc.undo_stack.canUndo()
    w.open_image(b + ".rdv")  # the sidecar opens its image
    assert value(w, EXPOSURE) == -2 and w.doc.target("stock").get(("box_iso",)) == 200
    # sidecars are not presets, and only the open one is loaded
    assert not [e for e in w.library.by_type("session") if e.image]
    assert [e.image.name for e in w.library.entries.values() if e.image] == ["b.tif"]
    # an undo is saved too, and closing saves
    w.doc.set_session_value(EXPOSURE, 3.0, merge=False)
    w.close()
    assert read(photos / "b.tif.rdv")["input"]["exposure_offset_ev"] == 3


def test_edits_made_before_opening_move_to_the_image(w, photos):
    untitled = w.doc.session_entry
    w.doc.set_session_value(EXPOSURE, 0.5)
    w.doc.use_preset(("film", "stock"), "generic-bw-pan-400")
    w.open_image(str(photos / "a.tif"))
    assert value(w, EXPOSURE) == 0.5 and value(w, ("film", "stock")) == "generic-bw-pan-400"
    assert not untitled.dirty
    assert w.save_sidecar() and read(photos / "a.tif.rdv")["input"]["exposure_offset_ev"] == 0.5


def test_preset_from_a_sidecar_and_back_onto_another_image(w, photos, ids):  # noqa: F811
    w.open_image(str(photos / "a.tif"))
    w.doc.set_session_value(CONTRAST, 1.4)
    w.doc.target("stock").set(("box_iso",), 200)
    ids.append("my-look")
    w.save_session_as()
    assert w.doc.session_entry.image is not None  # still on the image
    look = w.library.get("my-look")
    assert look.data["input"] == {"path": None, "tone": {"contrast": 1.4}} and look.name == "my-look"

    w.open_image(str(photos / "b.tif"))
    w.doc.set_session_value(EXPOSURE, 1.0)
    w.use_preset("session", "my-look")
    e = w.doc.session_entry
    assert e.data["inherits"] == "my-look" and e.data["input"] == {"path": "b.tif"}
    assert value(w, CONTRAST) == 1.4 and w.doc.target("stock").get(("box_iso",)) == 200
    w.doc.undo_stack.undo()
    assert value(w, EXPOSURE) == 1 and value(w, CONTRAST) is None  # the default
    w.doc.undo_stack.redo()
    # tailoring the image leaves the preset alone, and applying it again resets the image
    w.doc.set_session_value(CONTRAST, 1.1)
    w.doc.target("stock").set(("box_iso",), 100)
    assert not look.dirty
    w.use_preset("session", "my-look")
    assert value(w, CONTRAST) == 1.4 and w.doc.target("stock").get(("box_iso",)) == 200
    n = w.doc.undo_stack.count()
    w.use_preset("session", "my-look")
    assert w.doc.undo_stack.count() == n
    # the next new image starts from the same preset; closing goes to the preset
    w.close_image()
    assert w.doc.session_id == "my-look"
    (photos / "b.tif.rdv").unlink()
    w.open_image(str(photos / "b.tif"))
    assert w.doc.session_entry.inherits == "my-look"


def test_choosing_an_inherited_stock_or_another(w, photos):
    lib = w.library
    look = new_entry({"type": "session", "id": "look", "name": "look", "notes": "", "inherits": "session-example",
                      "overrides": {"stock": {"layers": [{"id": "red", "thickness_um": 6.5}]}}})
    look.mark_saved()
    lib.add(look)
    w.open_image(str(photos / "a.tif"))
    w.use_preset("session", "look")
    red = lambda: w.doc.sres.parts["stock"].data["layers"][3]["thickness_um"]  # noqa: E731
    assert red() == 6.5
    ev(w, TAB_STOCK)
    w.doc.target("stock").set(("box_iso",), 100)
    _pick(w.stock_panel.film_ref.combo, "generic-colour-neg-400")  # the inherited one: reset
    assert w.doc.target("stock").get(("box_iso",)) == 400 and red() == 6.5
    assert "film" not in w.doc.session_entry.data
    _pick(w.stock_panel.film_ref.combo, "generic-bw-pan-400")  # has no red layer
    assert w.doc.sres.ok and w.doc.effective_overrides("stock") == {}


def test_overrides_to_preset_include_inherited_ones(w, photos, ids):  # noqa: F811
    look = new_entry({"type": "session", "id": "look", "name": "look", "notes": "", "inherits": "session-example",
                      "overrides": {"stock": {"layers": [{"id": "red", "thickness_um": 6.5}]}}})
    look.mark_saved()
    w.library.add(look)
    w.open_image(str(photos / "a.tif"))
    w.use_preset("session", "look")
    w.doc.target("stock").set(("box_iso",), 200)
    before = w.doc.sres.resolved.stock
    ids.append("my-stock")
    w.save_overrides_as_preset()
    after = w.doc.sres.resolved.stock
    assert after.id == "my-stock" and after.layers == before.layers and after.box_iso == 200
    assert w.doc.session_entry.data["overrides"]["stock"] == {}


def test_unreadable_sidecar_is_left_alone(w, photos, no_dialogs):  # noqa: F811
    side = photos / "a.tif.rdv"
    for text in ("{ half a file", '{"type": "stock", "id": "x"}', '{"schema_version": 99, "type": "session", "id": "x"}'):
        side.write_text(text, encoding="utf-8")
        sid = w.doc.session_id
        assert not w.open_image(str(photos / "a.tif"))
        assert "Cannot read" in no_dialogs[-1] and w.doc.session_id == sid
        assert side.read_text(encoding="utf-8") == text
    assert not w.open_image(str(photos / "missing.tif")) and "not found" in no_dialogs[-1]


def test_failed_save_is_reported_and_can_keep_the_image_open(w, photos, monkeypatch):
    w.open_image(str(photos / "a.tif"))
    w.doc.set_session_value(EXPOSURE, 1.0)
    monkeypatch.setattr(w.library, "save", lambda *a: (_ for _ in ()).throw(PermissionError("read-only")))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    assert not w.save_sidecar() and "a.tif.rdv" in w.status_label.text()
    assert not w.open_image(str(photos / "b.tif"))
    assert w.doc.session_entry.image.name == "a.tif" and value(w, EXPOSURE) == 1


def test_sidecar_follows_its_file_name(w, photos):
    w.open_image(str(photos / "a.tif"))
    w.doc.set_session_value(EXPOSURE, 1.0)
    w.save_sidecar()
    shutil.copy(photos / "a.tif.rdv", photos / "b.tif.rdv")
    e = load_file(photos / "b.tif.rdv")
    assert (e.id, e.image, e.data["input"]["path"]) == ("image-b-tif", photos / "b.tif", "b.tif")
    assert not e.dirty and not e.load_issues


def test_renaming_the_stock_in_use_keeps_the_look(w, photos, ids):  # noqa: F811
    ids.append("my-neg")
    w.browser.select("stock", "generic-colour-neg-400")
    w.browser.derive()  # activates it in the untitled session
    ids.append("look")
    w.save_session_as()
    w.doc.target("stock").set(("box_iso",), 200)
    w.save()
    w.open_image(str(photos / "a.tif"))
    assert w.doc.session_entry.inherits == "look"
    w.browser.select("stock", "my-neg")
    ids.append("my-neg-2")
    w.browser.rename()
    assert w.doc.sres.resolved.stock.id == "my-neg-2" and w.doc.sres.resolved.stock.box_iso == 200


def test_cli_renders_an_image_with_its_sidecar(photos, tmp_path):
    from filmsim import cli

    def render(target, out):
        assert cli.main(["render", str(target), "-o", str(tmp_path / out), "--scale", "1"]) == 0
        return tifffile.imread(tmp_path / out).mean()

    plain = render(photos / "a.tif", "1.tif")
    (photos / "a.tif.rdv").write_text(json.dumps({"schema_version": 1, "type": "session", "id": "x", "inherits": "session-example",
                                                  "input": {"exposure_offset_ev": 2.0}}), encoding="utf-8")
    brighter = render(photos / "a.tif", "2.tif")
    assert brighter > plain * 1.1
    assert render(photos / "a.tif.rdv", "3.tif") == brighter
    assert cli.main(["validate", str(photos / "a.tif.rdv")]) == 0


def test_child_sessions_drop_overrides_meant_for_another_stock(make_lib):
    base = Library().get("session-example").data
    parent = {**base, "id": "p", "overrides": {"stock": {"box_iso": 100}, "development": {"time_scale": 2.0}}}
    kid = {"schema_version": 1, "type": "session", "id": "c", "inherits": "p"}
    r = resolve_session(make_lib(parent, kid, with_builtins=True), "c")
    assert r.parts["stock"].data["box_iso"] == 100 and r.parts["stock"].provenance(("box_iso",)) == "session:p"
    r = resolve_session(make_lib(parent, {**kid, "film": {"stock": "generic-colour-reversal-100"}}, with_builtins=True), "c")
    assert r.parts["stock"].chain[0][0] == "generic-colour-reversal-100"
    assert r.parts["development"].data["time_scale"] == 2.0
