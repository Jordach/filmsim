"""Id-paths: stable addresses into preset data.

An id-path is a tuple of steps:

* ``str``   – a dict key
* ``int``   – an index into a plain (wholesale-replaced) array
* ``Ident`` – an entry of an identity-keyed array (``layers``,
  ``populations``, ``couplers.dir``), addressed by its id (or ``(from, to)``)

Id-paths survive reordering and mean the same thing in a child's partial data
and in the resolved data, which is what provenance and "write a local
override" need.  JSON paths (``$.layers[2].grain``) are for display.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from ..schema.partial import IDENTITY_KEYS


@dataclass(frozen=True)
class Ident:
    key: str | tuple[str, str]

    def __repr__(self) -> str:
        k = self.key if isinstance(self.key, str) else f"{self.key[0]}>{self.key[1]}"
        return f"@{k}"


IdPath = tuple[Any, ...]
_MISSING = object()


def entry_key(field: str, entry: Any) -> str | tuple[str, str] | None:
    if not isinstance(entry, dict):
        return None
    keys = IDENTITY_KEYS.get(field)
    if not keys:
        return None
    if len(keys) == 1:
        v = entry.get(keys[0])
        return v if isinstance(v, str) else None
    vals = tuple(entry.get(k) for k in keys)
    return vals if all(isinstance(v, str) for v in vals) else None  # type: ignore[return-value]


def key_fields(field: str, key: str | tuple[str, str]) -> dict[str, str]:
    keys = IDENTITY_KEYS[field]
    if len(keys) == 1:
        return {keys[0]: key}  # type: ignore[dict-item]
    return dict(zip(keys, key, strict=True))  # type: ignore[arg-type]


def find_entry(lst: list, field: str, key: Any) -> int:
    for i, e in enumerate(lst):
        if entry_key(field, e) == key:
            return i
    return -1


def get(data: Any, path: IdPath, default: Any = None) -> Any:
    node = data
    field = None
    for step in path:
        if isinstance(step, Ident):
            if not isinstance(node, list):
                return default
            i = find_entry(node, field or "", step.key)
            if i < 0:
                return default
            node = node[i]
        elif isinstance(step, int):
            if not isinstance(node, list) or not -len(node) <= step < len(node):
                return default
            node = node[step]
        else:
            if not isinstance(node, dict) or step not in node:
                return default
            node = node[step]
            field = step
    return node


def has(data: Any, path: IdPath) -> bool:
    return get(data, path, _MISSING) is not _MISSING


def set_(data: dict, path: IdPath, value: Any) -> None:
    """Set ``value`` at ``path`` in partial data, creating parents as needed.

    Missing identity entries are created as ``{id: ...}`` patch entries, so
    setting an inherited layer's field in a child writes only that field.
    """
    if not path:
        raise ValueError("empty path")
    node: Any = data
    field: str | None = None
    for idx, step in enumerate(path[:-1]):
        nxt = path[idx + 1]
        if isinstance(step, Ident):
            i = find_entry(node, field or "", step.key)
            if i < 0:
                node.append(key_fields(field or "", step.key))
                i = len(node) - 1
            node = node[i]
        elif isinstance(step, int):
            node = node[step]
        else:
            child = node.get(step)
            want_list = isinstance(nxt, (Ident, int))
            if want_list and not isinstance(child, list):
                child = []
                node[step] = child
            elif not want_list and not isinstance(child, dict):
                child = {}
                node[step] = child
            node = child
            field = step
    last = path[-1]
    if isinstance(last, Ident):
        i = find_entry(node, field or "", last.key)
        if i < 0:
            node.append(value)
        else:
            node[i] = value
    elif isinstance(last, int):
        node[last] = value
    else:
        node[last] = copy.deepcopy(value)


def delete(data: dict, path: IdPath, *, prune: bool = True) -> bool:
    """Delete the value at ``path``. With ``prune``, drop containers left empty
    (dicts) and identity entries that only hold their key."""
    if not path or not has(data, path):
        return False
    parent_path, last = path[:-1], path[-1]
    parent = get(data, parent_path) if parent_path else data
    field = _field_of(parent_path)
    if isinstance(last, Ident):
        i = find_entry(parent, field or "", last.key)
        del parent[i]
    elif isinstance(last, int):
        del parent[last]
    else:
        del parent[last]
    if prune:
        _prune(data, parent_path)
    return True


def _field_of(path: IdPath) -> str | None:
    for step in reversed(path):
        if isinstance(step, str):
            return step
    return None


def _prune(data: dict, path: IdPath) -> None:
    while path:
        node = get(data, path)
        last = path[-1]
        empty = False
        if isinstance(node, dict):
            if isinstance(last, Ident):
                field = _field_of(path[:-1]) or ""
                kf = set(IDENTITY_KEYS.get(field, ()))
                empty = set(node) <= kf
            else:
                empty = not node
        elif isinstance(node, list) and isinstance(last, str) and last in IDENTITY_KEYS:
            empty = not node
        if not empty:
            return
        delete(data, path, prune=False)
        path = path[:-1]


# ---------------------------------------------------------------- conversions


def to_json_path(data: Any, path: IdPath) -> str:
    """Display path, with indices resolved against ``data``."""
    out = "$"
    node = data
    field = None
    for step in path:
        if isinstance(step, Ident):
            i = find_entry(node, field or "", step.key) if isinstance(node, list) else -1
            out += f"[{i}]" if i >= 0 else f"[{step!r}]"
            node = node[i] if i >= 0 else None
        elif isinstance(step, int):
            out += f"[{step}]"
            node = node[step] if isinstance(node, list) and -len(node) <= step < len(node) else None
        else:
            out += f".{step}"
            node = node.get(step) if isinstance(node, dict) else None
            field = step
    return out


def from_loc(data: Any, loc: tuple) -> IdPath:
    """Convert an index-based location (e.g. pydantic error loc) to an id-path.

    Steps that are discriminator tags inserted by pydantic for tagged unions
    are skipped.
    """
    out: list[Any] = []
    node = data
    field = None
    for step in loc:
        if isinstance(step, int):
            if isinstance(node, list) and 0 <= step < len(node):
                k = entry_key(field or "", node[step])
                out.append(Ident(k) if k is not None else step)
                node = node[step]
            else:
                out.append(step)
                node = None
        else:
            if isinstance(node, dict):
                if step in node:
                    out.append(step)
                    node = node[step]
                    field = step
                    continue
                if any(node.get(d) == step for d in ("model", "mode", "role")):
                    continue  # tagged-union discriminator in the loc
                if "[" in step or "," in step:  # e.g. 'function-after[...]', 'tuple[...]'
                    continue
            out.append(step)
            node = None
            field = step
    return tuple(out)


def leaves(data: Any, prefix: IdPath = ()) -> list[IdPath]:
    """All leaf id-paths of ``data``.  Wholesale arrays count as one leaf."""
    out: list[IdPath] = []
    if isinstance(data, dict):
        if not data:
            out.append(prefix)
        for k, v in data.items():
            if isinstance(v, list) and k in IDENTITY_KEYS:
                for e in v:
                    key = entry_key(k, e)
                    if key is None:
                        continue
                    out.extend(leaves(e, (*prefix, k, Ident(key))))
            else:
                out.extend(leaves(v, (*prefix, k)))
    else:
        out.append(prefix)
    return out
