"""Command line: validate, resolve, schema export (§5.5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .presets import jsonio
from .presets.library import Library, load_file
from .presets.search_paths import SearchRoot, default_roots
from .schema.models import TYPE_DIRS


def _library_with(files: list[Path]) -> tuple[Library, list]:
    """Default library, plus the given files (which take precedence)."""
    roots = list(default_roots())
    for f in files:
        # a file inside <root>/<typedir>/ makes <root> a search root too
        parent = f.resolve().parent
        if parent.name in TYPE_DIRS.values():
            r = SearchRoot(parent.parent, False)
            if r.path not in [x.path for x in roots]:
                roots.append(r)
    lib = Library(roots)
    entries = []
    for f in files:
        e = load_file(f.resolve())
        if e.type is not None:
            existing = lib.get(e.id)
            if existing is not None and existing.path and existing.path.resolve() == f.resolve():
                e = existing
            else:
                lib.entries[e.id] = e
        entries.append(e)
    return lib, entries


def cmd_validate(args: argparse.Namespace) -> int:
    lib, entries = _library_with([Path(p) for p in args.files])
    n_err = 0
    for f, e in zip(args.files, entries, strict=True):
        issues = list(e.load_issues) if e.type is None else lib.resolve(e.id).issues
        if e.type == "session":
            from .presets.session import resolve_session

            issues = resolve_session(lib, e.id).issues
        errs = [i for i in issues if i.is_error]
        n_err += len(errs)
        status = "FAIL" if errs else "ok"
        print(f"{status:4} {f}")
        for i in issues:
            print("     " + i.format())
    return 1 if n_err else 0


def _jsonable(o):
    if isinstance(o, tuple):
        return [_jsonable(x) for x in o]
    return o


def cmd_resolve(args: argparse.Namespace) -> int:
    lib, entries = _library_with([Path(args.file)])
    e = entries[0]
    if e.type is None:
        for i in e.load_issues:
            print(i.format(), file=sys.stderr)
        return 1
    res = lib.resolve(e.id)
    errs = [i for i in res.issues if i.is_error]
    for i in res.issues:
        print(i.format(), file=sys.stderr)
    data = res.model.model_dump(mode="json", by_alias=True) if res.model is not None else res.data
    data = jsonio.order_keys(data, None) if res.model is None else data
    if args.provenance:
        prov = res.provenance_map()
        from .presets.paths import to_json_path

        out = {
            "resolved": data,
            "provenance": {to_json_path(res.data, p): src for p, src in prov.items()},
            "chain": [label for label, _ in res.chain],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(jsonio.dumps(data), end="")
    return 1 if errs else 0


def cmd_schema_export(args: argparse.Namespace) -> int:
    from .schema.export import export

    out = Path(args.out) if args.out else Path(__file__).resolve().parents[2] / "schemas"
    for p in export(out):
        print(p)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="filmsim", description="Film emulsion simulator (Phase 1)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate preset files (exit 1 on errors)")
    v.add_argument("files", nargs="+")
    v.set_defaults(fn=cmd_validate)
    r = sub.add_parser("resolve", help="print the fully resolved preset")
    r.add_argument("file")
    r.add_argument("--provenance", action="store_true", help="annotate where each value came from")
    r.set_defaults(fn=cmd_resolve)
    s = sub.add_parser("schema", help="JSON Schema tools")
    ssub = s.add_subparsers(dest="schema_cmd", required=True)
    se = ssub.add_parser("export", help="regenerate schemas/")
    se.add_argument("--out", help="output directory (default: repo schemas/)")
    se.set_defaults(fn=cmd_schema_export)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())



