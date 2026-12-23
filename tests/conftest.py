from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["FILMSIM_GPU"] = "0"  # the same tests everywhere; test_gpu.py switches it on


@pytest.fixture(autouse=True)
def _isolated_user_dir(tmp_path, monkeypatch):
    """Never touch the real user preset directory."""
    monkeypatch.setenv("FILMSIM_USER_DIR", str(tmp_path / "userdata"))
    monkeypatch.setenv("FILMSIM_BUILTIN_PRESETS", str(REPO / "presets"))
    yield


def builtin(rel: str) -> dict:
    return json.loads((REPO / "presets" / rel).read_text(encoding="utf-8"))


@pytest.fixture
def colour_neg() -> dict:
    return builtin("stocks/generic-colour-neg-400.json")


@pytest.fixture
def make_lib():
    """Build an in-memory library from preset dicts."""
    from filmsim.presets.library import Library, entry_from_data

    def make(*presets: dict, with_builtins: bool = False) -> Library:
        lib = Library() if with_builtins else Library(roots=[], load=False)
        for p in presets:
            e = entry_from_data(copy.deepcopy(p))
            assert e.type is not None, e.load_issues
            lib.entries[e.id] = e
        return lib

    return make


def child(pid: str, parent: str, t: str = "stock", **body) -> dict:
    return {"schema_version": 1, "type": t, "id": pid, "name": pid, "notes": "", "inherits": parent, **body}


def glowing(lib, stock_id):
    """The stock without its antihalation layer, and with halation and MTF switched on."""
    st = lib.resolve(stock_id).model.model_copy(deep=True)
    st.base.antihalation.type = "none"
    st.optics.halation = st.optics.mtf = True
    return st
