"""JSON Schema export (§4.10): files in schemas/ give editors autocomplete."""

from __future__ import annotations

import json
from pathlib import Path

from .models import PRESET_TYPES
from .partial import partial_preset_model


def schema_documents() -> dict[str, dict]:
    """``{relative path: schema}`` for every preset type, file and resolved forms."""
    docs: dict[str, dict] = {}
    for t, cls in PRESET_TYPES.items():
        s = partial_preset_model(t).model_json_schema(by_alias=True)
        s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        s["title"] = f"filmsim {t} preset file"
        s["description"] = (
            f"A {t} preset as stored on disk: every field optional except the envelope; "
            "omitted keys inherit from 'inherits'."
        )
        docs[f"{t}.schema.json"] = s
        r = cls.model_json_schema(by_alias=True)
        r["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        r["title"] = f"filmsim resolved {t}"
        docs[f"resolved/{t}.schema.json"] = r
    return docs


def render(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def export(out_dir: Path) -> list[Path]:
    written = []
    for rel, doc in schema_documents().items():
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        text = render(doc)
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8", newline="\n")
        written.append(p)
    return written


def stale(out_dir: Path) -> list[str]:
    """Relative paths whose checked-in schema differs from the models."""
    bad = []
    for rel, doc in schema_documents().items():
        p = out_dir / rel
        if not p.exists() or p.read_text(encoding="utf-8") != render(doc):
            bad.append(rel)
    return bad
