"""JPEG exports keep the RAW's camera, lens, exposure and date, and what was typed on the Output tab."""

import io
import json
import struct

import numpy as np
import pytest
import tifffile
from PIL import Image
from PIL.TiffImagePlugin import IFDRational as Q

from filmsim import batch
from filmsim.io import metadata
from filmsim.io.export import save_image
from filmsim.io.raw import open_source
from filmsim.presets import sidecar
from filmsim.presets.library import Library
from filmsim.schema.models import Metadata
from test_gui import no_dialogs, win  # noqa: F401 - fixtures

SESSION = "session-example"
EXIF = 0x8769


def camera_exif(**extra):
    e = Image.Exif()
    e[0x010F], e[0x0110], e[0x0131] = "FUJIFILM", "X-T5", "Digital Camera X-T5 Ver4.31"
    e[0x8825] = {1: "N"}  # position
    x = e.get_ifd(EXIF)
    x.update({0x829A: Q(1, 250), 0x829D: Q(28, 10), 0x8827: 400, 0x9003: "2026:08:23 09:52:01", 0x9204: Q(-2, 1), 0x920A: Q(25, 1),
              0xA405: 38, 0xA434: "XF25", 0xA431: "SERIAL"})
    return e


def raf(path, exif):
    jpeg = io.BytesIO()
    Image.new("RGB", (8, 8)).save(jpeg, "JPEG", exif=exif)
    head = b"FUJIFILMCCD-RAW".ljust(84) + struct.pack(">II", 108, len(jpeg.getvalue()))
    path.write_bytes(head.ljust(108) + jpeg.getvalue())
    return path


def export(path, image, **typed):
    m = Metadata(**typed)
    save_image(path, np.full((6, 9, 3), 0.5, np.float32), exif=metadata.exif_block(image, m, (6, 9)))
    with Image.open(path) as im:
        im.load()
        e = im.getexif()
        return dict(e), dict(e.get_ifd(EXIF))


def test_kept_from_the_raw(tmp_path):
    main, x = export(tmp_path / "a.jpg", raf(tmp_path / "a.raf", camera_exif()))
    assert (main[0x010F], main[0x0110]) == ("FUJIFILM", "X-T5") and main[0x0131].startswith("filmsim")
    assert (float(x[0x829A]), float(x[0x829D]), x[0x8827], float(x[0x9204])) == (1 / 250, 2.8, 400, -2.0)
    assert (x[0x9003], x[0xA434], float(x[0x920A]), x[0xA405]) == ("2026:08:23 09:52:01", "XF25", 25.0, 38)
    assert (x[0xA002], x[0xA003]) == (9, 6)
    assert 0x8825 not in main and 0xA431 not in x  # neither position nor serial number


def test_typed_values_win(tmp_path):
    src = raf(tmp_path / "a.raf", camera_exif())
    main, x = export(tmp_path / "a.jpg", src, lens="Flektogon", aperture=4, focal_length_mm=50, exposure_time_s=1 / 4700,
                     iso=102400, date="2026-08-24 10:00:00", copyright="© Jørgen")
    assert main[0x0110] == "X-T5"
    assert (x[0xA434], float(x[0x829D]), float(x[0x920A]), x[0xA405]) == ("Flektogon", 4.0, 50.0, 76)
    assert x[0x829A].denominator == 4700 and x[0x9003] == x[0x9004] == "2026:08:24 10:00:00"
    assert x[0x8827] == 65535 and x[0x8832] == 102400
    found = metadata.in_file(tmp_path / "a.jpg")
    assert found["copyright"] == "© Jørgen" and found["iso"] == 102400


def test_unknown_values_are_left_out(tmp_path):
    """A lens without contacts: no aperture, and blanks for a name."""
    e = camera_exif()
    e[0x013B] = " " * 20
    e.get_ifd(EXIF).update({0x829D: Q(0, 0), 0xA434: "\0\0\0"})
    main, x = export(tmp_path / "a.jpg", raf(tmp_path / "a.raf", e))
    assert 0x013B not in main and 0x829D not in x and 0xA434 not in x and x[0x8827] == 400


@pytest.mark.parametrize("magic", [b"II*\0", b"IIRO", b"IIU\0"])
def test_tiff_raws(tmp_path, magic):
    block = metadata.exif_block(raf(tmp_path / "a.raf", camera_exif()), Metadata(), (6, 9)).removeprefix(b"Exif\0\0")
    f = tmp_path / "a.nef"
    f.write_bytes(magic + block[4:])
    assert metadata.in_file(f)["camera_model"] == "X-T5" and metadata.in_file(f)["aperture"] == pytest.approx(2.8)


def test_cr3(tmp_path):
    def tiff(tags):
        return b"II*\0" + struct.pack("<I", 8) + metadata._table(tags, 8)

    f = tmp_path / "a.cr3"
    f.write_bytes(b"\0\0\0\x18ftypcrx " + bytes(12) + b"\0\0\0\0CMT1" + tiff({0x0110: (2, "EOS R5")})
                  + b"\0\0\0\0CMT2" + tiff({0x8827: (3, 800)}))
    assert metadata.in_file(f) == {"camera_model": "EOS R5", "iso": 800}


def test_damaged_files_have_none(tmp_path):
    good = metadata.exif_block(raf(tmp_path / "a.raf", camera_exif()), Metadata(), (6, 9)).removeprefix(b"Exif\0\0")
    f = tmp_path / "x.dng"
    for data in (b"", b"II", b"hello world, no picture", *(good[:n] for n in range(8, len(good), 7))):
        f.write_bytes(data)
        metadata.exif_block(f, Metadata(), (6, 9))
    assert metadata.in_file(tmp_path / "missing.raf") == {} == metadata.in_file(None)


def test_parse_and_show():
    for field, text, v in (("exposure_time_s", "1/250", 0.004), ("exposure_time_s", "1/250 s", 0.004), ("aperture", "f/2.8", 2.8),
                           ("aperture", "2,8", 2.8), ("focal_length_mm", "25 mm", 25.0), ("iso", "400", 400), ("lens", " FLEK ", "FLEK"),
                           ("date", "2026:08:23 09:52:01", "2026-08-23 09:52:01"), ("date", "2026-08-23", "2026-08-23 00:00:00"), ("iso", " ", None)):
        assert metadata.parse(field, text) == v
    for field, text in (("iso", "high"), ("aperture", "0"), ("exposure_time_s", "1/0"), ("date", "2026-02-31"), ("aperture", "-2")):
        with pytest.raises(ValueError):
            metadata.parse(field, text)
    for v, text in ((1 / 4700, "1/4700"), (0.25, "1/4"), (0.5, "0.5"), (30.0, "30")):
        assert metadata.show("exposure_time_s", v) == text


# ---------------------------------------------------------------- what follows a preset or a copy


@pytest.fixture
def photos(tmp_path):
    d = tmp_path / "raws"
    d.mkdir()
    for n in ("a.tif", "b.tif"):
        tifffile.imwrite(d / n, np.full((40, 60, 3), 0.18, np.float32), photometric="rgb")
    return d


def stored(image):
    return json.loads(sidecar.sidecar_path(image).read_text(encoding="utf-8"))


def put(image, **meta):
    d = stored(image)
    d["metadata"].update(meta)
    sidecar.sidecar_path(image).write_text(json.dumps(d), encoding="utf-8")


def preset(lib, pid, **meta):
    lib.add(sidecar.PresetEntry(pid, "session", {"schema_version": 1, "type": "session", "id": pid, "name": pid, "inherits": SESSION, "metadata": meta}))


def test_only_artist_and_copyright_come_from_presets_and_copies(photos):
    lib, (a, b) = Library(), (photos / "a.tif", photos / "b.tif")
    preset(lib, "mine", artist="Ann", lens="not for others")
    batch.apply_preset(lib, [a, b], "mine")
    assert stored(a)["metadata"]["artist"] == "Ann" and stored(a)["metadata"]["lens"] is None
    put(a, lens="FLEK", aperture=4, artist="Bo", copyright="Bo 2026")
    put(b, lens="Helios")
    assert sidecar.state(a)[0] == sidecar.OPENED  # the picture is the same
    batch.copy_settings(lib, stored(a), [b])
    m = stored(b)["metadata"]
    assert (m["artist"], m["copyright"], m["lens"], m["aperture"]) == ("Bo", "Bo 2026", "Helios", None)
    batch.apply_preset(lib, [a], "mine")  # the preset's artist, the rest is kept
    m = stored(a)["metadata"]
    assert (m["artist"], m["copyright"], m["lens"], m["aperture"]) == ("Ann", "Bo 2026", "FLEK", 4)
    made = sidecar.as_preset(stored(a), "new", [])["metadata"]
    assert made["artist"] == "Ann" and made["lens"] is None


def test_batch_export(photos):
    lib, a = Library(), photos / "a.tif"
    batch.apply_preset(lib, [a], SESSION)
    put(a, camera_make="FUJIFILM", lens="FLEK")
    out = photos / "out"
    assert batch.export(lib, [a], out).items[0].status == "done"
    found = metadata.in_file(out / "a.jpg")
    assert (found["camera_make"], found["lens"]) == ("FUJIFILM", "FLEK")
    assert not batch.from_camera(out / "a.jpg")  # though it names the camera
    assert batch.export(lib, [a], out, overwrite=True).items[0].status == "done"


# ---------------------------------------------------------------- the window


def test_output_tab(win, photos):  # noqa: F811
    f = photos / "c.jpg"
    Image.new("RGB", (60, 40), (120, 120, 120)).save(f, exif=camera_exif())
    w, box = win, win.output_panel.metadata
    w.output_panel.refresh()
    assert box.fields["artist"].isEnabled() and not box.fields["lens"].isEnabled()  # no image
    assert w.open_image(str(f))
    w.output_panel.refresh()
    lens, time = box.fields["lens"], box.fields["exposure_time_s"]
    assert lens.isEnabled() and lens.editor.text() == "" and lens.editor.placeholderText() == "XF25"
    assert time.editor.placeholderText() == "1/250"

    def enter(field, text):
        field.editor.setText(text)
        field.editor.editingFinished.emit()

    enter(lens, "FLEK")
    enter(time, "1/60")
    enter(box.fields["iso"], "high")  # not a number: put back
    m = w.doc.sres.resolved.session.metadata
    assert (m.lens, m.exposure_time_s, m.iso) == ("FLEK", 1 / 60, None) and box.fields["iso"].editor.text() == ""
    assert time.editor.text() == "1/60"
    enter(lens, "")
    assert w.doc.sres.resolved.session.metadata.lens is None
    w.doc.undo_stack.undo()
    w.output_panel.refresh()
    assert lens.editor.text() == "FLEK"
    assert w.open_image(str(photos / "a.tif"))  # the next image has its own
    w.output_panel.refresh()
    assert lens.editor.text() == "" == lens.editor.placeholderText()


def test_film_time_follows_the_exposure_offset(win, photos):  # noqa: F811
    f, w = photos / "c.jpg", win
    Image.new("RGB", (60, 40), (120, 120, 120)).save(f, exif=camera_exif())  # 1/250 s, ISO 400
    source = open_source(f)
    assert (source.develop().exposure_time_s, source.develop().iso) == (1 / 250, 400)
    assert w.open_image(str(f))
    iso = w.doc.sres.resolved.stock.box_iso
    tick, time = w.doc.lookup("session", ("input", "offset_changes_film_time")), w.doc.lookup("session", ("film", "exposure_time_s"))

    def shown():
        w.stock_panel.refresh()
        return time.editor.value() if time.enable.isChecked() else None, time.enable.isEnabled()

    assert shown() == (None, True)
    tick.editor.click()
    assert w.doc.sres.resolved.session.input.offset_changes_film_time
    assert shown() == (pytest.approx(0.004 * 400 / iso, rel=0.01), False)
    w.doc.set_session_value(("input", "exposure_offset_ev"), 3.0)
    assert shown() == (pytest.approx(0.032 * 400 / iso, rel=0.01), False) and not time.editor.isEnabled()
    assert w.doc.sres.resolved.session.film.exposure_time_s is None  # only shown
    tick.editor.click()
    assert shown() == (None, True)
    tick.editor.click()
    assert w.open_image(str(photos / "a.tif"))  # says nothing of its exposure
    w.doc.set_session_value(("input", "offset_changes_film_time"), True)
    assert shown() == (None, True)
