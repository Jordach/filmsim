"""Every built-in stock says first which developer it wants."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from filmsim.presets.jsonio import loads
from filmsim.presets.library import Library

STOCKS = sorted((Path(__file__).parents[1] / "presets/stocks").glob("*.json"))


@pytest.fixture(scope="module")
def lib():
    return Library()


@pytest.mark.parametrize("path", STOCKS, ids=lambda p: p.stem)
def test_notes_start_with_the_developer(lib, path):
    notes = loads(path.read_text(encoding="utf-8"))["notes"]
    first = re.match(r"Developer: ([a-z0-9-]+)", notes)
    assert first and notes.count("Developer: ") == 1
    stock = lib.resolve(path.stem).model
    dev = lib.resolve(first[1]).model
    if stock.published_development:  # the first set is the one that the grains are fitted to
        assert dev.developer.name == stock.published_development[0].developer
        named = {lib.resolve(d).model.developer.name for d in re.findall(r"\b[a-z0-9-]+-standard\b", notes.split(". ")[0])}
        assert named == {p.developer for p in stock.published_development}
