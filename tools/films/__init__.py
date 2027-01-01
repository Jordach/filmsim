"""Films by maker, one module each, for the tools that trace and make them.

The older films are in the tools' own tables.  A module here may have any of:

* ``sheets(t)``: entries for ``SHEETS`` in ``trace_datasheet.py``, which is given as ``t`` for its helpers.
* ``COLOUR``, ``REVERSAL``, ``BW``, ``INSTANT``: film → the arguments of ``Film`` in ``make_colour_stocks.py``, ``make_reversal_stocks.py``,
  ``make_film_stocks.py`` and ``make_instant_stocks.py``.
* ``PGI``, ``DAYLIGHT_FILTER``, ``SCATTER``, ``LOG_H_SHIFT``: more entries for the tables of those names.
* ``LOAD``: film → a function that turns its traced data into what the tool needs, given the data and the tool.
* ``DEVELOPERS``: id of a development preset → (its name, its solvent action), for B&W developers with published curves.
* ``OFF``: film → how far a check may be off where the sheet or the model can't do better, and the reason in a comment.
"""

from __future__ import annotations

import importlib
import os
from functools import cache
from pathlib import Path


@cache
def modules() -> tuple:
    """All of them, or only those in the environment variable FILM_GROUPS (a list with commas)."""
    names = sorted(p.stem for p in Path(__file__).parent.glob("[a-z]*.py"))
    if only := os.environ.get("FILM_GROUPS"):
        names = [n for n in names if n in only.split(",")]
    return tuple(importlib.import_module(f"films.{n}") for n in names)


def collect(table: str) -> dict:
    """This table of every module, in one."""
    out: dict = {}
    for m in modules():
        new = getattr(m, table, {})
        if twice := out.keys() & new.keys():
            raise ValueError(f"{table}: {sorted(twice)} is in two modules")
        out |= new
    return out


def add(table: dict, name: str, make=lambda v: v) -> None:
    """Put the modules' entries into a tool's own table."""
    new = collect(name)
    if twice := table.keys() & new.keys():
        raise ValueError(f"{name}: {sorted(twice)} is there already")
    table |= {k: make(v) for k, v in new.items()}


def off(film: str, check: str, usual: float) -> float:
    """The limit of a check for this film."""
    return collect("OFF").get(film, {}).get(check, usual)
