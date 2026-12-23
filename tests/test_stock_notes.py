"""Every built-in stock names the developers it wants."""

from __future__ import annotations

from pathlib import Path

import pytest

from filmsim.presets.library import Library

STOCKS = sorted(p.stem for p in (Path(__file__).parents[1] / "presets/stocks").glob("*.json"))


@pytest.fixture(scope="module")
def lib():
    return Library()


@pytest.mark.parametrize("pid", STOCKS)
def test_developers(lib, pid):
    stock = lib.resolve(pid).model
    assert stock.notes
    names = [lib.resolve(d).model.developer.name for d in stock.developers]
    assert names or stock.process_type == "passthrough"
    if stock.published_development:  # the first set is the one that the grains are fitted to
        assert names == [p.developer for p in stock.published_development]
