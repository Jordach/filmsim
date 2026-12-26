"""Every built-in stock names the developers it wants."""

from __future__ import annotations

from pathlib import Path

import pytest

from filmsim.presets.library import Library
from filmsim.schema.models import FILM_FORMATS

STOCKS = sorted(p.stem for p in (Path(__file__).parents[1] / "presets/stocks").glob("*.json"))


@pytest.fixture(scope="module")
def lib():
    return Library()


def test_stocks_with_a_film_format(lib):
    found = {p: lib.resolve(p).model.film_format for p in STOCKS}
    assert found.pop("daguerreotype-plate") == "Sixth plate" and found.pop("tintype-plate") == "Carte-de-visite plate"
    assert found.pop("autochrome-style") == "9×12 cm plate"
    assert {found.pop(p) for p in ("nexia-400-style", "nexia-zoom-master-800-style", "fujichrome-100ix-style")} == {"APS-H"}  # sold for APS only
    assert found.pop("neopan-ortho-style") == "4×5 sheet"
    assert all((f or "").startswith("Polaroid") == p.startswith("polaroid") for p, f in found.items())


def test_film_formats():
    assert all(w >= h > 0 for w, h in FILM_FORMATS.values())
    assert len(set(FILM_FORMATS.values())) == len(FILM_FORMATS)  # the list finds a format by its size
    assert FILM_FORMATS["Half plate"] == (140, 108)


@pytest.mark.parametrize("pid", STOCKS)
def test_developers(lib, pid):
    stock = lib.resolve(pid).model
    assert stock.notes
    names = [lib.resolve(d).model.developer.name for d in stock.developers]
    assert names or stock.process_type == "passthrough"
    if stock.published_development:  # the first set is the one that the grains are fitted to
        assert names == [p.developer for p in stock.published_development]
