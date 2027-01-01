"""Every built-in stock names the developers it wants, and has tags."""

from __future__ import annotations

from pathlib import Path

import pytest

from filmsim.presets import sidecar
from filmsim.presets.groups import is_paper
from filmsim.presets.library import Library, PresetEntry
from filmsim.presets.tags import SECTIONS, in_sections, tags_of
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
    aps = {p for p in found if p.startswith(("advantix-", "nexia-"))}
    assert aps and {found.pop(p) for p in aps} == {"APS-H"}
    assert found.pop("neopan-ortho-style") == "4×5 sheet"
    assert all((f or "").startswith("Polaroid") == p.startswith(("polaroid", "fp-")) for p, f in found.items())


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


def test_every_film_has_tags(lib):
    known = {t for tags in SECTIONS.values() for t in tags}
    for pid in STOCKS:
        tags = tags_of(lib, pid)
        if is_paper(lib, pid) or pid == "passthrough":
            assert not tags, pid
            continue
        assert len(set(tags) & {"Colour", "B&W"}) == 1 and set(tags) <= known, pid
        assert len(set(tags) & {"Vivid", "Muted"}) < 2 and len(set(tags) & {"Fine grain", "Coarse grain"}) < 2, pid
    assert known == {t for pid in STOCKS for t in tags_of(lib, pid)}  # none is empty


def test_tags_are_inherited_and_tidied(lib):
    child = PresetEntry("x", "stock", {"id": "x", "type": "stock", "inherits": "portra-400-style"})
    own = PresetEntry("y", "stock", {"id": "y", "type": "stock", "tags": [" moody", "Moody", "my  dog", "", 3]})
    v = lib.view([child, own, PresetEntry("z", "stock", {"id": "z", "type": "stock", "tags": "Moody"})])
    assert tags_of(v, "x") == tags_of(lib, "portra-400-style")
    assert tags_of(v, "y") == ["Moody", "my dog"] and tags_of(v, "z") == []
    assert in_sections(["my dog", "Moody", "B&W"]) == [("Type", ["B&W"]), ("Look", ["Moody"]), ("My tags", ["my dog"])]


def test_tags_do_not_change_the_look(lib):
    now = sidecar.snapshot(lib, "velvia-50-style")
    assert sidecar.same_look({k: v for k, v in now.items() if k != "tags"}, now) and sidecar.same_look(now | {"tags": ["x"]}, now)
