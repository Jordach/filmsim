"""Schema migrations (§4.10).

Each step upgrades a raw file dict by one version.  Loading migrates in
memory; saving writes the current version.  Version 1 is the first format, so
the only registered step is the v1 → v1 identity used to exercise the
machinery.  Add ``STEPS[1] = _v1_to_v2`` (etc.) when the format changes.
"""

from __future__ import annotations

from collections.abc import Callable

from ..schema.models import SCHEMA_VERSION


class MigrationError(Exception):
    pass


def _v1_normalise(data: dict) -> dict:
    """v1 → v1: no-op scaffold."""
    return data


# from_version -> function returning data at from_version + 1
STEPS: dict[int, Callable[[dict], dict]] = {}
# applied after the version steps, at the current version
NORMALISE: dict[int, Callable[[dict], dict]] = {1: _v1_normalise}


def migrate(data: dict) -> tuple[dict, bool]:
    """Return ``(data at SCHEMA_VERSION, changed)``."""
    v = data.get("schema_version")
    if not isinstance(v, int) or isinstance(v, bool):
        raise MigrationError("schema_version must be an integer")
    if v > SCHEMA_VERSION:
        raise MigrationError(f"schema_version {v} is newer than this app supports ({SCHEMA_VERSION})")
    changed = False
    while v < SCHEMA_VERSION:
        step = STEPS.get(v)
        if step is None:
            raise MigrationError(f"no migration from schema_version {v}")
        data = step(dict(data))
        v += 1
        data["schema_version"] = v
        changed = True
    norm = NORMALISE.get(v)
    if norm is not None:
        data = norm(data)
    return data, changed
