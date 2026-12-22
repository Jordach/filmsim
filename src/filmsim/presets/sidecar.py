"""Sidecar files: ``abc.RAF.rdv`` beside ``abc.RAF`` holds everything that makes that image.

A sidecar is a session file that stands alone: every setting is written out,
adjusted or not, and ``presets`` holds full copies of the stock, development,
output and paper presets it uses.  Changing, renaming or deleting a preset
therefore never changes an image that was made with it.  ``based_on`` only
records which session preset the settings were copied from.

The image is always the file the sidecar is named after: the id and
``input.path`` are derived from the file name on loading, so a sidecar can be
copied or renamed along with (or onto) another image.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from ..schema.models import SCHEMA_VERSION
from ..settings import spectral_grid
from .library import Library, PresetEntry, new_entry
from .migrate import migrate
from .session import COPY_TYPES, SessionResolution, merged_overrides, resolve_session

SUFFIX = ".rdv"
DEFAULT_SESSION = "session-example"  # what an image without a sidecar starts from
KEPT = ("schema_version", "type", "id", "name", "notes")  # describe the image, not the look
PARTS = ("stock", "development", "output")
LABELS = ("schema_version", "id", "name", "notes", "inherits")


# ---------------------------------------------------------------- file names


def is_sidecar(path: Path) -> bool:
    return path.suffix.lower() == SUFFIX


def sidecar_path(image: Path) -> Path:
    return image.with_name(image.name + SUFFIX)


def image_of(sidecar: Path) -> Path:
    return sidecar.with_name(sidecar.name[: -len(SUFFIX)])


def image_id(image: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", image.name.lower()).strip("-")
    return f"image-{slug}" if slug else "image"


# ---------------------------------------------------------------- preset copies


def _inline_curves(node: Any, lib: Library) -> Any:
    """Replace curves read from CSV files by their values: the file may change too."""
    from .. import spectral

    if isinstance(node, dict):
        if node.get("model") == "file":
            grid = spectral_grid()
            try:  # evaluate() reads a missing or bad file as zeros: check first
                found = spectral.find_curve_file(str(node.get("path")), lib.curve_roots)
                if found is None:
                    return node  # validation reports it
                spectral.read_curve_csv(found, str(node.get("column", "value")))
            except (OSError, ValueError, spectral.CurveFileError):
                return node
            values = spectral.evaluate(node, grid, lib.curve_roots)
            return {"model": "sampled", "start_nm": grid.start_nm, "step_nm": grid.step_nm,
                    "values": [float(v) for v in values]}
        return {k: _inline_curves(v, lib) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_curves(v, lib) for v in node]
    return node


def _full(res, lib: Library) -> dict:
    data = res.model.model_dump(mode="json", by_alias=True) if res.model is not None else copy.deepcopy(res.data)
    data["inherits"] = None
    return _inline_curves(data, lib)


def snapshot(lib: Library, preset_id: str) -> dict:
    """A preset as it is now, complete and independent of the library."""
    return _full(lib.resolve(preset_id, validate=False), lib)


def same_look(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k not in LABELS} == {k: v for k, v in b.items() if k not in LABELS}


# ---------------------------------------------------------------- session data


def _resolve(lib: Library, data: dict) -> SessionResolution:
    return resolve_session(lib.view([PresetEntry(data["id"], "session", data)]), data["id"])


def sync(data: dict, lib: Library) -> None:
    """Copy in every preset the sidecar refers to and has no copy of yet."""
    presets = data.get("presets")
    if not isinstance(presets, dict):
        presets = data["presets"] = {}
    for kind, ref in _resolve(lib, data).references().items():
        have = presets.get(kind)
        if isinstance(have, dict) and have.get("id") == ref:
            continue
        e = lib.get(ref)
        presets[kind] = snapshot(lib, ref) if e is not None and e.type == COPY_TYPES[kind] else None
        if kind in PARTS:
            sync(data, lib)  # the output decides which paper is used
            return


def freeze(data: dict, lib: Library) -> dict:
    """Session data that may inherit → the same look, complete and standing alone."""
    sres = _resolve(lib, data)
    if sres.session.model is None:
        return data  # e.g. inherits a missing preset: leave it for the user to repair
    out = _full(sres.session, lib)
    out["based_on"] = data.get("inherits") or data.get("based_on")
    out["overrides"] = {k: merged_overrides(sres.session, k) for k in PARTS}
    out["presets"] = copy.deepcopy(sres.copies)
    sync(out, lib)
    return out


def different_parts(a: dict, b: dict, lib: Library) -> list[str]:
    """Which of stock, development and output look different in two sessions (paper counts as output)."""
    pa, pb = (_resolve(lib, d).parts for d in (a, b))
    out = []
    for kind in PARTS:
        for k in (kind, *(("paper_stock", "paper_development") if kind == "output" else ())):
            x, y = pa.get(k), pb.get(k)
            if (x is None) != (y is None) or (x is not None and not same_look(_full(x, lib), _full(y, lib))):
                out.append(kind)
                break
    return out


def unsaved_parts(data: dict, lib: Library) -> list[str]:
    """Parts with edits, or whose copy differs from the library's preset: only this file has them."""
    sres = _resolve(lib, data)
    refs = sres.references()
    out = []
    for kind in PARTS:
        c = sres.copies.get(kind)
        e = lib.get(refs.get(kind, ""))
        own = c is not None and c["id"] == refs.get(kind) and (
            e is None or e.type != kind or not same_look(c, snapshot(lib, e.id)))
        if own or merged_overrides(sres.session, kind):
            out.append(kind)
    return out


def take_parts(data: dict, source: dict) -> None:
    """Replace stock, development and output (with their edits) by those of ``source``; keep the rest."""
    src = copy.deepcopy(source)
    data.setdefault("film", {}).update({k: src["film"][k] for k in ("stock", "development")})
    data.update({k: src.get(k) for k in ("output", "overrides", "presets", "based_on")})


def bind(data: dict, image: Path) -> dict:
    """Point session data at ``image``."""
    data["id"] = image_id(image)
    data["type"] = "session"
    inp = data.get("input")
    data["input"] = {**(inp if isinstance(inp, dict) else {}), "path": image.name}
    return data


def blank(image: Path, preset_id: str) -> dict:
    return bind({"schema_version": SCHEMA_VERSION, "type": "session", "id": "", "name": image.name,
                 "notes": "", "inherits": preset_id}, image)


def rebase(data: dict, preset_id: str, lib: Library) -> dict:
    """The sidecar with ``preset_id`` applied afresh: only what identifies the image stays."""
    out = {k: copy.deepcopy(data[k]) for k in KEPT if k in data}
    return freeze({**out, "inherits": preset_id, "input": {"path": data["input"]["path"]}}, lib)


def as_preset(data: dict, preset_id: str, own_copies: list[str]) -> dict:
    """Session preset data with the sidecar's look, without its image.

    A preset refers to stocks etc. by id.  Only copies that differ from the
    library's version (``own_copies``) stay, or the look would change.
    """
    out = copy.deepcopy(data)
    out.update({"id": preset_id, "name": preset_id, "notes": "", "based_on": None})
    out.setdefault("input", {})["path"] = None
    out["presets"] = {k: v for k, v in (out.get("presets") or {}).items() if k in own_copies}
    return out


# ---------------------------------------------------------------- entries


def new_sidecar(image: Path, data: dict) -> PresetEntry:
    """An entry for ``image``, not on disk yet."""
    e = new_entry(bind(data, image))
    e.path, e.image = sidecar_path(image), image
    return e


def migrate_copies(data: dict) -> None:
    """Bring the preset copies in a sidecar to the current schema version."""
    presets = data.get("presets")
    if isinstance(presets, dict):
        for k, v in presets.items():
            if isinstance(v, dict):
                presets[k] = migrate(v)[0]


def add_unique(lib: Library, e: PresetEntry) -> None:
    """Add a sidecar to the library; its id gives way to a preset's."""
    pid = lib.unique_id(e.id)
    if pid != e.id:
        clean = not e.dirty
        e.id = e.data["id"] = pid
        if clean:
            e.mark_saved()
    lib.add(e)
