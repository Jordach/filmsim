import faulthandler
import logging
import sys
import threading

import pytest

from filmsim import cli, log
from filmsim.gui import app


@pytest.fixture
def clean():
    """Put logging back as it was."""
    root, level = logging.getLogger(), log.LOG.level
    handlers, hooks = list(root.handlers), (sys.excepthook, threading.excepthook)
    yield
    faulthandler.disable()
    for h in [h for h in root.handlers if h not in handlers]:
        root.removeHandler(h)
        h.close()
    log.LOG.setLevel(level)
    sys.excepthook, threading.excepthook = hooks


def boom():
    raise RuntimeError("something broke")


def test_uncaught_errors_are_logged_without_a_console(clean, monkeypatch):
    monkeypatch.setattr(sys, "stderr", None)  # as in the packaged window
    path = log.start()
    try:
        boom()
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    t = threading.Thread(target=boom, name="other")
    t.start()
    t.join()
    text = path.read_text(encoding="utf-8")
    assert log.version() in text
    assert text.count("RuntimeError: something broke") == 2 and "in boom" in text


def test_large_log_is_put_aside(clean):
    path = log.log_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * (log.KEEP_BYTES + 1))
    log.start()
    assert path.stat().st_size < 1000
    assert path.with_suffix(".old.log").stat().st_size == log.KEEP_BYTES + 1


def test_no_log_file_is_no_reason_to_stop(clean, monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("FILMSIM_USER_DIR", str(tmp_path / "file"))
    assert log.start() is None


@pytest.mark.parametrize("run", [lambda: cli.main(["--version"]), lambda: app.main(["filmsim-gui", "--version"])])
def test_version(run, capsys):
    with pytest.raises(SystemExit) as e:
        run()
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"filmsim {log.version()}"


def test_version_in_a_box_without_a_console(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit):
        app.parse(["--version"])
    assert shown == [f"filmsim {log.version()}\n"]


def test_path_argument():
    assert app.parse([]).path is None
    assert app.parse(["a folder/b.RAF"]).path == "a folder/b.RAF"
