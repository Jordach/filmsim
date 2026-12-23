"""Preferences: threads and graphics card, kept per computer."""

from __future__ import annotations

import json

import numba
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QMessageBox

from filmsim import parallel, settings
from filmsim.gui import main_window, preferences
from filmsim.io.export import save_image
from filmsim.presets.library import Library
from filmsim.render import physical, tiles
from filmsim.render.interface import CancelToken
from filmsim.settings import Export, Performance
from filmsim.sim import gpu
from test_tiles import picture, session


@pytest.fixture
def config():
    p = settings.user_data_dir() / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv("FILMSIM_GPU")
    monkeypatch.setattr(gpu, "_load", lambda: (None, None, "no card here"))  # quick, and the same everywhere


@pytest.fixture
def dialog(qtbot, no_env, monkeypatch):
    monkeypatch.setattr(parallel, "MAX_WORKERS", 8)

    def make():
        d = preferences.PreferencesDialog()
        qtbot.addWidget(d)
        qtbot.waitUntil(lambda: "no card here" in d.performance.gpu_status.text())
        return d

    return make


def test_defaults_and_keeping_the_rest_of_the_file(config):
    assert settings.performance() == Performance(0, True)
    config.write_text('{"spectral_grid": {"step_nm": 5}}', encoding="utf-8")
    settings.save_preferences(Performance(3, False))
    assert settings.performance() == Performance(3, False)
    assert json.loads(config.read_text(encoding="utf-8")) == {"spectral_grid": {"step_nm": 5}, "performance": {"threads": 3, "gpu": False}}


@pytest.mark.parametrize("text", ['{"performance": {"threads": "many", "gpu": 7}}', '{"performance": {"threads": -2}}', '{"performance": 1}', "[1]", "{oops"])
def test_nonsense_in_the_file_means_defaults(config, text):
    config.write_text(text, encoding="utf-8")
    assert settings.performance() == Performance()


def test_threads_are_limited(config, monkeypatch):
    monkeypatch.setattr(parallel, "MAX_WORKERS", 8)
    assert parallel.workers() == 8
    settings.save_preferences(Performance(threads=3))
    assert parallel.workers() == 3
    settings.save_preferences(Performance(threads=99))
    assert parallel.workers() == 8


def test_a_render_keeps_to_the_limit(config, monkeypatch):
    monkeypatch.setattr(parallel, "SMALL", 1)
    monkeypatch.setattr(parallel, "MAX_WORKERS", 4)
    monkeypatch.setattr(tiles, "WHOLE_PX", 1)
    limits, pools = [], []
    monkeypatch.setattr(numba, "set_num_threads", lambda n: limits.append(n))
    real = parallel._pool
    monkeypatch.setattr(parallel, "_pool", lambda n: pools.append(n) or real(n))
    lib = Library()
    rs = session(lib, "portra-400-style", "c41-standard", "scan-neutral")

    def render():
        return physical.PhysicalRenderer(lib.curve_roots).render(rs, picture(), None, 1.0, CancelToken()).data

    settings.save_preferences(Performance(threads=2))
    two = render()
    assert limits[0] == min(2, numba.config.NUMBA_NUM_THREADS) and set(pools) == {2}
    pools.clear()
    settings.save_preferences(Performance(threads=1))
    assert np.array_equal(render(), two) and not pools


def test_the_gpu_preference_and_the_environment(config, monkeypatch):
    monkeypatch.setattr(gpu, "_load", lambda: ("kernels", "cuda", ""))
    monkeypatch.delenv("FILMSIM_GPU")
    assert gpu.available()
    settings.save_preferences(Performance(gpu=False))
    assert not gpu.available()
    monkeypatch.setenv("FILMSIM_GPU", "1")
    assert gpu.available()
    settings.save_preferences(Performance(gpu=True))
    monkeypatch.setenv("FILMSIM_GPU", "0")
    assert not gpu.available()


def test_dialog_saves_cancels_and_restores(dialog):
    d = dialog()
    assert d.performance.threads.text() == "Automatic (all 8)" and d.performance.gpu.isChecked()
    d.performance.threads.setValue(5)
    d.performance.gpu.setChecked(False)
    d.reject()
    assert settings.performance() == Performance() and not d.performance_changed
    d.accept()
    assert settings.performance() == Performance(5, False) and d.performance_changed
    d = dialog()
    assert d.performance.threads.value() == 5 and not d.performance.gpu.isChecked()
    d.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
    assert settings.performance() == Performance(5, False)  # only once accepted
    d.accept()
    assert settings.performance() == Performance()


def test_the_environment_locks_the_box_and_the_preference_survives(dialog, monkeypatch):
    settings.save_preferences(Performance(gpu=True))
    monkeypatch.setenv("FILMSIM_GPU", "0")
    d = dialog()
    assert not d.performance.gpu.isEnabled() and not d.performance.gpu.isChecked() and "FILMSIM_GPU" in d.performance.gpu_status.text()
    d.performance.threads.setValue(2)
    d.accept()
    assert settings.performance() == Performance(2, True)


def test_a_broken_file_is_not_overwritten(dialog, config, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: said.append(a[2])))
    config.write_text("{oops", encoding="utf-8")
    d = dialog()
    d.performance.threads.setValue(2)
    d.accept()
    assert said and not d.result() and config.read_text(encoding="utf-8") == "{oops"


def test_the_window_renders_again_after_a_change(qtbot, no_env, monkeypatch):
    w = main_window.MainWindow()
    w._skip_close_check = True
    qtbot.addWidget(w)
    asked = []
    monkeypatch.setattr(w.renderer, "schedule", lambda: asked.append(1))
    monkeypatch.setattr(preferences.PreferencesDialog, "exec", lambda d: (d.performance.threads.setValue(1), d.accept(), d.result())[-1])
    w.act_preferences.trigger()
    assert settings.performance().threads == 1 and len(asked) == 1
    w.act_preferences.trigger()  # nothing changed this time
    assert len(asked) == 1


# ---------------------------------------------------------------- export


@pytest.fixture
def win(qtbot, no_env):
    w = main_window.MainWindow()
    w._skip_close_check = True
    qtbot.addWidget(w)
    return w


def change(monkeypatch, win, fill):
    """Open the preferences, fill something in and press OK."""
    monkeypatch.setattr(preferences.PreferencesDialog, "exec", lambda d: (fill(d), d.accept(), d.result())[-1])
    win.act_preferences.trigger()


def test_export_preferences_are_read_with_care(config):
    config.write_text(json.dumps({"export": {"format": "webp", "folder": 3, "jpeg_quality": 101, "png_compression": True}}), encoding="utf-8")
    assert settings.export() == Export()
    config.write_text(json.dumps({"export": {"format": "tif", "jpeg_quality": 80}, "performance": {"threads": 2}}), encoding="utf-8")
    settings._preferences.cache_clear()
    assert settings.export() == Export("tif", "", 80, 6) and settings.performance().threads == 2
    settings.save_preferences(Export(jpeg_quality=70))
    assert settings.performance().threads == 2 and settings.export().jpeg_quality == 70


def test_quality_and_compression_reach_the_files(tmp_path):
    rgb = np.random.default_rng(1).normal(0.5, 0.1, (120, 160, 3)).astype(np.float32)
    size = {}
    for q, c in ((60, 0), (100, 9)):
        settings.save_preferences(Export(jpeg_quality=q, png_compression=c))
        size["jpg", q] = save_image(tmp_path / f"{q}.jpg", rgb).stat().st_size
        size["png", c] = save_image(tmp_path / f"{c}.png", rgb).stat().st_size
    assert size["jpg", 60] < 0.6 * size["jpg", 100] and size["png", 9] < 0.95 * size["png", 0]
    with Image.open(tmp_path / "0.png") as a, Image.open(tmp_path / "9.png") as b:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_export_window_starts_with_the_preferences(win, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a: asked.append(a) or ("", "")))
    win.export_image()
    assert asked[-1][2].endswith(".jpg") and asked[-1][4].startswith("JPEG")
    win._last_export_dir = str(tmp_path / "earlier")

    def fill(d):
        d.export.format.setCurrentIndex(d.export.format.findData("tif"))
        d.export.folder.setText(str(tmp_path))

    renders = []
    monkeypatch.setattr(win.renderer, "schedule", lambda: renders.append(1))
    change(monkeypatch, win, fill)
    assert not renders  # the picture has nothing to do with it
    win.export_image()
    assert asked[-1][2].startswith(str(tmp_path / "test-chart_")) and asked[-1][2].endswith(".tif") and asked[-1][4].startswith("TIFF")
    settings.save_preferences(Export(folder=str(tmp_path / "unplugged")))
    assert "unplugged" not in win._default_export_path()


def test_a_name_without_an_ending_gets_the_chosen_format(win, monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(win.renderer, "export", lambda p: out.append(p) or "stop here")
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: None))
    for flt in ("PNG (*.png)", ""):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, f=flt: (str(tmp_path / "x"), f)))
        settings.save_preferences(Export(format="tif"))
        win.export_image()
    assert [p[-4:] for p in out] == [".png", ".tif"]


def test_batch_window_follows_unless_something_else_was_chosen(win, monkeypatch, tmp_path):
    b = win.batch
    change(monkeypatch, win, lambda d: (d.export.format.setCurrentIndex(1), d.export.folder.setText(str(tmp_path))))
    assert b.format.currentData() == ".png" and b.folder.text() == str(tmp_path)
    b.format.setCurrentIndex(b.format.findData(".tif"))
    change(monkeypatch, win, lambda d: (d.export.format.setCurrentIndex(0), d.export.folder.clear()))
    assert b.format.currentData() == ".tif" and b.folder.text() == ""


def test_a_folder_that_does_not_exist_is_refused(dialog, monkeypatch, tmp_path):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: said.append(a[2])))
    d = dialog()
    d.export.folder.setText(str(tmp_path / "nowhere"))
    d.accept()
    assert said and not d.result() and settings.export() == Export()
    d.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
    d.accept()
    assert d.result()
