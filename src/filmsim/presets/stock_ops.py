"""Structural edits of a stock's layers, couplers and populations.

Each function mutates ``local`` – the partial data edits are written into (a
stock file, or a session's ``overrides.stock``).  ``parent`` is the resolved
data *without* ``local`` (``None`` for a root preset that defines everything).
In a child, removing an inherited entry writes ``{"id": x, "remove": true}``
and reordering writes ``layer_order``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from . import paths
from .paths import Ident
from .templates import NEW_LAYER


def _layers(data: dict | None) -> list[dict]:
    v = (data or {}).get("layers")
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _ids(layers: list[dict]) -> list[str]:
    return [x["id"] for x in layers if isinstance(x.get("id"), str)]


def unique_layer_id(resolved: dict, base: str) -> str:
    ids = set(_ids(_layers(resolved)))
    base = re.sub(r"[^a-z0-9_]+", "_", base.lower()).strip("_") or "layer"
    if base not in ids:
        return base
    n = 2
    while f"{base}_{n}" in ids:
        n += 1
    return f"{base}_{n}"


def _set_order(local: dict, parent: dict | None, order: list[str]) -> None:
    if parent is None:
        by_id = {x["id"]: x for x in _layers(local)}
        local["layers"] = [by_id[i] for i in order if i in by_id]
        local.pop("layer_order", None)
    else:
        # the order that results without layer_order: parent order + appended
        natural = [i for i in _ids(_layers(parent)) if not _removed(local, i)]
        natural += [i for i in _ids(_layers(local)) if i not in natural and not _removed(local, i)]
        if order == natural:
            local.pop("layer_order", None)
        else:
            local["layer_order"] = list(order)


def _removed(local: dict, lid: str) -> bool:
    e = paths.get(local, ("layers", Ident(lid)))
    return isinstance(e, dict) and bool(e.get("remove"))


def add_layer(local: dict, parent: dict | None, resolved: dict, role: str, index: int | None = None,
              template: dict | None = None) -> str:
    order = _ids(_layers(resolved))
    lid = unique_layer_id(resolved, (template or {}).get("id") or role)
    layer = copy.deepcopy(template) if template else NEW_LAYER[role](lid)
    layer["id"] = lid
    layers = local.setdefault("layers", [])
    if parent is not None and paths.find_entry(layers, "layers", lid) >= 0:
        del layers[paths.find_entry(layers, "layers", lid)]
    layers.append(layer)
    index = len(order) if index is None else max(0, min(index, len(order)))
    order.insert(index, lid)
    if parent is None:
        # root: insert at the position directly
        layers.pop()
        layers.insert(index, layer)
    else:
        _set_order(local, parent, order)
    return lid


def duplicate_layer(local: dict, parent: dict | None, resolved: dict, lid: str) -> str:
    src = paths.get(resolved, ("layers", Ident(lid)))
    if not isinstance(src, dict):
        raise KeyError(lid)
    order = _ids(_layers(resolved))
    tpl = copy.deepcopy(src)
    tpl["id"] = f"{lid}_copy"
    return add_layer(local, parent, resolved, str(src.get("role")), order.index(lid) + 1, tpl)


def delete_layer(local: dict, parent: dict | None, resolved: dict, lid: str) -> None:
    order = [i for i in _ids(_layers(resolved)) if i != lid]
    layers = local.setdefault("layers", [])
    i = paths.find_entry(layers, "layers", lid)
    if i >= 0:
        del layers[i]
    inherited = parent is not None and lid in _ids(_layers(parent))
    if inherited:
        layers.append({"id": lid, "remove": True})
    if not layers and parent is not None:
        local.pop("layers", None)
    # drop coupler edges touching the layer
    for e in list(_edges(resolved)):
        if lid in (e.get("from"), e.get("to")):
            remove_coupler(local, parent, e["from"], e["to"])
    # per-population/other references are by id inside the layer, so nothing else to do
    if parent is not None and "layer_order" in local:
        _set_order(local, parent, order)


def move_layer(local: dict, parent: dict | None, resolved: dict, lid: str, new_index: int) -> None:
    order = _ids(_layers(resolved))
    if lid not in order:
        raise KeyError(lid)
    order.remove(lid)
    order.insert(max(0, min(new_index, len(order))), lid)
    _set_order(local, parent, order)


# ---------------------------------------------------------------- couplers


def _edges(data: dict | None) -> list[dict]:
    c = (data or {}).get("couplers")
    v = c.get("dir") if isinstance(c, dict) else None
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def set_coupler(local: dict, parent: dict | None, frm: str, to: str, strength: float, spread_um: float,
                runs_out_at: float | None = None) -> None:
    edges = local.setdefault("couplers", {}).setdefault("dir", [])
    i = paths.find_entry(edges, "dir", (frm, to))
    entry = {"from": frm, "to": to, "strength": strength, "spread_um": spread_um}
    if runs_out_at is not None or any((e.get("from"), e.get("to")) == (frm, to) and e.get("runs_out_at") for e in _edges(parent)):
        entry["runs_out_at"] = runs_out_at
    if i >= 0:
        edges[i] = entry
    else:
        edges.append(entry)


def remove_coupler(local: dict, parent: dict | None, frm: str, to: str) -> None:
    couplers = local.setdefault("couplers", {})
    edges = couplers.setdefault("dir", [])
    i = paths.find_entry(edges, "dir", (frm, to))
    if i >= 0:
        del edges[i]
    if parent is not None and any((e.get("from"), e.get("to")) == (frm, to) for e in _edges(parent)):
        edges.append({"from": frm, "to": to, "remove": True})
    if parent is not None and not edges:
        couplers.pop("dir")
        if not couplers:
            local.pop("couplers")


# ---------------------------------------------------------------- populations


def _pops(data: Any, lid: str) -> list[dict]:
    v = paths.get(data, ("layers", Ident(lid), "grain", "populations"))
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def add_population(local: dict, parent: dict | None, resolved: dict, lid: str) -> str:
    existing = {p.get("id") for p in _pops(resolved, lid)}
    n = 1
    while f"pop{n}" in existing:
        n += 1
    pid = f"pop{n}"
    src = _pops(resolved, lid)
    tpl = copy.deepcopy(src[-1]) if src else {"mean_diameter_um": 0.8, "log_sigma": 0.3, "per_um2": 5.0,
                                              "quantum_efficiency": 0.4, "hits_to_develop": 4}
    tpl.pop("remove", None)
    tpl["id"] = pid
    paths.set_(local, ("layers", Ident(lid), "grain", "populations", Ident(pid)), tpl)
    return pid


def remove_population(local: dict, parent: dict | None, lid: str, pid: str) -> None:
    path = ("layers", Ident(lid), "grain", "populations", Ident(pid))
    paths.delete(local, path, prune=False)
    if parent is not None and paths.has(parent, path):
        paths.set_(local, path, {"id": pid, "remove": True})
    else:
        paths.delete(local, path[:-1], prune=True) if not paths.get(local, path[:-1]) and parent is not None else None
