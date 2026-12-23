"""Preferences: threads and graphics card, kept per computer."""

from __future__ import annotations

import json

import numba
import numpy as np
import pytest
from PySide6.QtWidgets import QDialogButtonBox, QMessageBox

from filmsim import parallel, settings
from filmsim.gui import main_window, preferences
from filmsim.presets.library import Library
from filmsim.render import physical, tiles
from filmsim.render.interface import CancelToken
from filmsim.settings import Performance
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
    settings.save_performance(Performance(3, False))
    assert settings.performance() == Performance(3, False)
    assert json.loads(config.read_text(encoding="utf-8")) == {"spectral_grid": {"step_nm": 5}, "performance": {"threads": 3, "gpu": False}}


@pytest.mark.parametrize("text", ['{"performance": {"threads": "many", "gpu": 7}}', '{"performance": {"threads": -2}}', '{"performance": 1}', "[1]", "{oops"])
def test_nonsense_in_the_file_means_defaults(config, text):
    config.write_text(text, encoding="utf-8")
    assert settings.performance() == Performance()


def test_threads_are_limited(config, monkeypatch):
    monkeypatch.setattr(parallel, "MAX_WORKERS", 8)
    assert parallel.workers() == 8
    settings.save_performance(Performance(threads=3))
    assert parallel.workers() == 3
    settings.save_performance(Performance(threads=99))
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

    settings.save_performance(Performance(threads=2))
    two = render()
    assert limits[0] == min(2, numba.config.NUMBA_NUM_THREADS) and set(pools) == {2}
    pools.clear()
    settings.save_performance(Performance(threads=1))
    assert np.array_equal(render(), two) and not pools


def test_the_gpu_preference_and_the_environment(config, monkeypatch):
    monkeypatch.setattr(gpu, "_load", lambda: ("kernels", "cuda", ""))
    monkeypatch.delenv("FILMSIM_GPU")
    assert gpu.available()
    settings.save_performance(Performance(gpu=False))
    assert not gpu.available()
    monkeypatch.setenv("FILMSIM_GPU", "1")
    assert gpu.available()
    settings.save_performance(Performance(gpu=True))
    monkeypatch.setenv("FILMSIM_GPU", "0")
    assert not gpu.available()


def test_dialog_saves_cancels_and_restores(dialog):
    d = dialog()
    assert d.performance.threads.text() == "Automatic (all 8)" and d.performance.gpu.isChecked()
    d.performance.threads.setValue(5)
    d.performance.gpu.setChecked(False)
    d.reject()
    assert settings.performance() == Performance() and not d.changed
    d.accept()
    assert settings.performance() == Performance(5, False) and d.changed
    d = dialog()
    assert d.performance.threads.value() == 5 and not d.performance.gpu.isChecked()
    d.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
    assert settings.performance() == Performance(5, False)  # only once accepted
    d.accept()
    assert settings.performance() == Performance()


def test_the_environment_locks_the_box_and_the_preference_survives(dialog, monkeypatch):
    settings.save_performance(Performance(gpu=True))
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
