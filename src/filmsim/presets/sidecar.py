"""Sidecar files: ``abc.RAF.rdv`` beside ``abc.RAF`` holds that image's edits.

A sidecar is a session file, so it inherits a session preset and stores only
what differs for this image.  Its image is always the file it is named after:
the id and ``input.path`` are derived from the file name on loading, so a
sidecar can be copied or renamed along with (or onto) another image.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from ..schema.models import SCHEMA_VERSION
from .library import Library, PresetEntry, new_entry

SUFFIX = ".rdv"
DEFAULT_SESSION = "session-example"  # what an image without a sidecar starts from
KEPT = ("schema_version", "type", "id", "name", "notes")  # describe the image, not the look


def is_sidecar(path: Path) -> bool:
    return path.suffix.lower() == SUFFIX


def sidecar_path(image: Path) -> Path:
    return image.with_name(image.name + SUFFIX)


def image_of(sidecar: Path) -> Path:
    return sidecar.with_name(sidecar.name[: -len(SUFFIX)])


def image_id(image: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", image.name.lower()).strip("-")
    return f"image-{slug}" if slug else "image"


def bind(data: dict, image: Path) -> dict:
    """Point session data at ``image``."""
    data["id"] = image_id(image)
    data["type"] = "session"
    inp = data.get("input")
    data["input"] = {**(inp if isinstance(inp, dict) else {}), "path": image.name}
    return data


def blank(image: Path, inherits: str) -> dict:
    return bind({"schema_version": SCHEMA_VERSION, "type": "session", "id": "", "name": image.name,
                 "notes": "", "inherits": inherits}, image)


def rebase(data: dict, preset_id: str) -> dict:
    """The sidecar with ``preset_id`` applied afresh: only what identifies the image stays."""
    out = {k: copy.deepcopy(data[k]) for k in KEPT if k in data}
    return {**out, "inherits": preset_id, "input": {"path": data["input"]["path"]}}


def as_preset(data: dict, preset_id: str) -> dict:
    """Session preset data with the sidecar's look, without its image."""
    out = copy.deepcopy(data)
    out.update({"id": preset_id, "name": preset_id, "notes": ""})
    out.setdefault("input", {})["path"] = None
    return out


def new_sidecar(image: Path, data: dict) -> PresetEntry:
    """An entry for ``image``, not on disk yet."""
    e = new_entry(bind(data, image))
    e.path, e.image = sidecar_path(image), image
    return e


def add_unique(lib: Library, e: PresetEntry) -> None:
    """Add a sidecar to the library; its id gives way to a preset's."""
    pid = lib.unique_id(e.id)
    if pid != e.id:
        clean = not e.dirty
        e.id = e.data["id"] = pid
        if clean:
            e.mark_saved()
    lib.add(e)
