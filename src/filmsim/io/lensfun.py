"""Lens profiles from a Lensfun database on this computer, such as the one that comes with darktable.

The database is not part of this app.  A chosen profile is copied into the
image's settings (``schema.models.LensProfile``), so they work without it.
"""

from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

from ..schema.models import LensPoint, LensProfile

DOWNLOAD_URL = "https://github.com/lensfun/lensfun/archive/refs/heads/master.zip"  # Lensfun itself, the profiles are in data/db
COEFFICIENTS = {"poly3": ("k1",), "poly5": ("k1", "k2"), "ptlens": ("a", "b", "c")}


def folders() -> list[Path]:
    """Where databases usually are, the user's own first."""
    home = Path.home()
    out = [home / ".local/share/lensfun"]
    if sys.platform == "win32":
        if os.environ.get("LOCALAPPDATA"):
            out.append(Path(os.environ["LOCALAPPDATA"]) / "lensfun")
        for var in ("ProgramFiles", "ProgramFiles(x86)"):
            if os.environ.get(var):
                out += sorted(Path(os.environ[var]).glob("*/share/lensfun"))
    else:
        out += [Path("/usr/local/share/lensfun"), Path("/usr/share/lensfun"), Path("/var/lib/lensfun-updates"),
                Path("/opt/homebrew/share/lensfun"), Path("/Applications/darktable.app/Contents/Resources/share/lensfun")]
    return out


def _files(folder: Path) -> list[Path]:
    """The XML files of the newest version in ``folder``, of the extracted download in or just below it, or in ``folder`` itself."""
    try:
        for pattern in ("version_*", "data/db", "*/data/db", "*/*/data/db"):
            for d in sorted(folder.glob(pattern), reverse=True):
                if files := sorted(d.glob("*.xml")):
                    return files
        return sorted(folder.glob("*.xml"))
    except OSError:
        pass
    return []


def find_folder(chosen: str = "") -> Path | None:
    """The folder chosen by the user if it has a database, otherwise the first that has one."""
    return next((d for d in ([Path(chosen)] if chosen else []) + folders() if _files(d)), None)


def _text(lens: ET.Element, tag: str) -> str:
    """The name that isn't a translation."""
    found = lens.findall(tag)
    e = next((x for x in found if not x.get("lang")), found[0] if found else None)
    return (e.text or "").strip() if e is not None else ""


def _profile(lens: ET.Element) -> LensProfile | None:
    points = {}
    for d in lens.iterfind("calibration/distortion"):
        keys = COEFFICIENTS.get(d.get("model", ""))
        if keys:
            focal = float(d.get("focal", ""))
            points[focal] = LensPoint(focal_mm=focal, model=d.get("model"), coefficients=[float(d.get(k, 0)) for k in keys])
    if not points:
        return None
    aspect = _text(lens, "aspect-ratio") or "3:2"
    a, _, b = aspect.partition(":")
    maker, model = _text(lens, "maker"), _text(lens, "model")
    name = model if maker.lower() in model.lower() else f"{maker} {model}"
    return LensProfile(name=name, crop_factor=float(_text(lens, "cropfactor") or 1), aspect=float(a) / float(b or 1),
                       points=[points[f] for f in sorted(points)])


@cache
def profiles(folder: Path) -> list[LensProfile]:
    """All lenses with distortion data, by name.  What can't be read is left out."""
    out = []
    for f in _files(folder):
        try:
            root = ET.parse(f).getroot()
        except (OSError, ET.ParseError):
            continue
        for lens in root.iterfind("lens"):
            try:
                p = _profile(lens)
            except (ValueError, ZeroDivisionError):
                continue
            if p is not None:
                out.append(p)
    return sorted(out, key=lambda p: (p.name.lower(), p.crop_factor))


def _plain(s: str) -> str:
    return re.sub(r"[^\w.]", "", s.lower())


def search(found: list[LensProfile], text: str) -> list[LensProfile]:
    """Those with every word of ``text`` in their name."""
    words = [w for w in map(_plain, text.split()) if w]
    return [p for p in found if all(w in _plain(p.name) for w in words)]


def first_search(found: list[LensProfile], name: str) -> str:
    """What to look for first, from the lens name in a file: all of it, or as many words from its start as find something."""
    words = name.split()
    for n in range(len(words), 0, -1):
        if search(found, text := " ".join(words[:n])):
            return text
    return ""
