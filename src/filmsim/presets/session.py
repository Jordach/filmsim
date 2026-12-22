"""Resolve a session: the session chain, plus the stock / development / output
it references with the session's overrides merged on top."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from ..schema.models import Development, Output, Session, Stock
from .issues import Issue
from .library import Library
from .paths import Ident
from .resolve import Merger, Resolution


@dataclass
class ResolvedSession:
    """What the renderer sees: complete, validated models only."""

    session: Session
    stock: Stock
    development: Development
    output: Output
    paper_stock: Stock | None = None
    paper_development: Development | None = None


@dataclass
class SessionResolution:
    session: Resolution
    parts: dict[str, Resolution | None] = field(default_factory=dict)
    extra_issues: list[Issue] = field(default_factory=list)

    @property
    def issues(self) -> list[Issue]:
        out: list[Issue] = []
        for i in self.session.issues:
            i.target = i.target or "session"
            out.append(i)
        for kind, res in self.parts.items():
            if res is None:
                continue
            for i in res.issues:
                i.target = i.target or kind
                out.append(i)
        return out + self.extra_issues

    @property
    def ok(self) -> bool:
        return not any(i.is_error for i in self.issues) and self.resolved is not None

    @property
    def resolved(self) -> ResolvedSession | None:
        s = self.session.model
        parts = {k: (r.model if r is not None else None) for k, r in self.parts.items()}
        if s is None or any(parts.get(k) is None for k in ("stock", "development", "output")):
            return None
        out = parts["output"]
        if out.mode == "print" and (parts.get("paper_stock") is None or parts.get("paper_development") is None):  # type: ignore[union-attr]
            return None
        return ResolvedSession(
            session=s,  # type: ignore[arg-type]
            stock=parts["stock"],  # type: ignore[arg-type]
            development=parts["development"],  # type: ignore[arg-type]
            output=out,  # type: ignore[arg-type]
            paper_stock=parts.get("paper_stock"),  # type: ignore[arg-type]
            paper_development=parts.get("paper_development"),  # type: ignore[arg-type]
        )


def _reference(data: dict, kind: str) -> object:
    if kind == "output":
        return data.get("output")
    film = data.get("film")
    return film.get(kind) if isinstance(film, dict) else None


def session_overrides(sres: Resolution, kind: str) -> list[tuple[str, dict]]:
    """``(label, partial data)`` of the session chain's overrides on ``kind``, nearest first.

    Overrides are edits to the preset their session refers to.  Once a child
    session (or an image's sidecar) refers to another preset, the parent's
    overrides no longer apply.
    """
    want = _reference(sres.data, kind)
    out = []
    for i, (label, local) in enumerate(sres.chain):
        ref = next((r for _, d in sres.chain[i:] if (r := _reference(d, kind)) is not None), None)
        if ref != want:
            break
        ov = local.get("overrides")
        body = ov.get(kind) if isinstance(ov, dict) else None
        if isinstance(body, dict) and body:
            out.append((f"session:{label}", body))
    return out


def merged_overrides(sres: Resolution, kind: str) -> dict:
    """The applied overrides on ``kind`` as one partial preset."""
    out: dict = {}
    for label, body in reversed(session_overrides(sres, kind)):
        out = Merger(label).merge(out, {"overrides": {kind: body}})
    return copy.deepcopy(out.get("overrides", {}).get(kind, {}))


def resolve_session(lib: Library, session_id: str) -> SessionResolution:
    sres = lib.resolve(session_id)
    out = SessionResolution(sres)
    data = sres.data
    film = data.get("film") if isinstance(data.get("film"), dict) else {}
    refs = {"stock": film.get("stock"), "development": film.get("development"), "output": data.get("output")}
    for kind, ref in refs.items():
        e = lib.get(ref) if isinstance(ref, str) else None
        if e is None or e.type != kind:
            out.parts[kind] = None  # reported by the session checks
            continue
        out.parts[kind] = lib.resolve(ref, overrides=session_overrides(sres, kind))

    # development layer overrides must name layers of the stock
    st, dv = out.parts.get("stock"), out.parts.get("development")
    if st is not None and dv is not None:
        layer_ids = {lay.get("id") for lay in st.data.get("layers") or [] if isinstance(lay, dict)}
        lo = dv.data.get("layer_overrides")
        if isinstance(lo, dict):
            for lid in lo:
                if lid not in layer_ids:
                    out.extra_issues.append(
                        Issue("error", f"layer override for {lid!r}, which is not a layer of stock {st.id!r}",
                              f"$.layer_overrides.{lid}", ("layer_overrides", lid), dv.id, target="development")
                    )
        kind = st.data.get("kind")
        if kind == "paper":
            out.extra_issues.append(
                Issue("warning", f"film stock {st.id!r} is a paper stock", "$.film.stock", ("film", "stock"),
                      session_id, target="session")
            )

    op = out.parts.get("output")
    if op is not None and op.data.get("mode") == "print" and isinstance(op.data.get("print"), dict):
        prn = op.data["print"]
        for kind, key in (("paper_stock", "paper_stock"), ("paper_development", "paper_development")):
            ref = prn.get(key)
            e = lib.get(ref) if isinstance(ref, str) else None
            want = "stock" if kind == "paper_stock" else "development"
            out.parts[kind] = lib.resolve(ref) if e is not None and e.type == want else None
    return out


__all__ = ["ResolvedSession", "SessionResolution", "merged_overrides", "resolve_session", "session_overrides", "Ident"]
