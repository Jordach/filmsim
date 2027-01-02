"""Camera, lens, exposure and date of an image, and the EXIF data of its export.

``read`` takes them from the RAW, ``exif_block`` puts them into an export together with what was typed on the
Output tab.  Read and written here and not with Pillow, which replaces letters such as © by question marks,
writes negative and positive exposure compensation as different types, and refuses the headers of some RAWs.

Left out on purpose: the position, serial numbers and the maker's own notes.
"""

from __future__ import annotations

import io
import re
import struct
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

from .. import log
from ..schema.models import Metadata
from . import raf

MAKE, MODEL, SOFTWARE, DATETIME, ARTIST, COPYRIGHT, EXIF_IFD = 0x010F, 0x0110, 0x0131, 0x0132, 0x013B, 0x8298, 0x8769
EXPOSURE_TIME, F_NUMBER, ISO, SENSITIVITY_TYPE, EXPOSURE_INDEX = 0x829A, 0x829D, 0x8827, 0x8830, 0x8832
DATE_ORIGINAL, DATE_DIGITIZED, FOCAL_LENGTH, FOCAL_35MM = 0x9003, 0x9004, 0x920A, 0xA405
LENS_SPEC, LENS_MAKE, LENS_MODEL = 0xA432, 0xA433, 0xA434
SUBSEC = (0x9291, 0x9292)

BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED, SRATIONAL = 1, 2, 3, 4, 5, 7, 10
SIZES = {BYTE: 1, ASCII: 1, SHORT: 2, LONG: 4, RATIONAL: 8, UNDEFINED: 1, 9: 4, SRATIONAL: 8}

# What an export keeps, with the type it is written as
MAIN_TAGS = {MAKE: ASCII, MODEL: ASCII, SOFTWARE: ASCII, DATETIME: ASCII, ARTIST: ASCII, COPYRIGHT: ASCII}
EXIF_TAGS = {
    EXPOSURE_TIME: RATIONAL, F_NUMBER: RATIONAL, ISO: SHORT, SENSITIVITY_TYPE: SHORT, EXPOSURE_INDEX: LONG,
    DATE_ORIGINAL: ASCII, DATE_DIGITIZED: ASCII, FOCAL_LENGTH: RATIONAL, FOCAL_35MM: SHORT,
    LENS_SPEC: RATIONAL, LENS_MAKE: ASCII, LENS_MODEL: ASCII,
    0x8822: SHORT,  # exposure program
    0x9011: ASCII, 0x9012: ASCII,  # time zone of the two dates
    0x9204: SRATIONAL,  # exposure compensation
    0x9207: SHORT,  # metering
    0x9209: SHORT,  # flash
    SUBSEC[0]: ASCII, SUBSEC[1]: ASCII,
}
POSITIVE = {EXPOSURE_TIME, F_NUMBER, ISO, EXPOSURE_INDEX, FOCAL_LENGTH, FOCAL_35MM}  # cameras write 0 for unknown
MAX_BYTES = 4096  # of one value
CR3_HEAD = 1 << 20
MAX_SHORT = 0xFFFF
ERRORS = (OSError, ValueError, TypeError, SyntaxError, struct.error)


# ---------------------------------------------------------------- reading


def _ifd(fh: BinaryIO, e: str, at: int, wanted) -> dict[int, Any]:
    def read(off: int, n: int) -> bytes:
        fh.seek(off)
        b = fh.read(n)
        if len(b) != n:
            raise ValueError("truncated")
        return b

    out: dict[int, Any] = {}
    count = struct.unpack(e + "H", read(at, 2))[0]
    table = read(at + 2, 12 * count)
    for i in range(count):
        tag, kind, n = struct.unpack_from(e + "HHI", table, 12 * i)
        size = SIZES.get(kind, 0) * n
        if tag not in wanted or not 0 < size <= MAX_BYTES:
            continue
        if size <= 4:
            raw = table[12 * i + 8 : 12 * i + 8 + size]
        else:
            try:
                raw = read(struct.unpack_from(e + "I", table, 12 * i + 8)[0], size)
            except ValueError:
                continue  # one bad value doesn't spoil the others
        if (v := _value(e, kind, n, raw)) is not None and not (tag in POSITIVE and not v > 0):
            out[tag] = v
    return out


def _value(e: str, kind: int, n: int, raw: bytes) -> Any:
    """Text, a number, or a tuple of numbers.  None: empty or unknown."""
    if kind in (ASCII, BYTE, UNDEFINED):
        if kind != ASCII:
            return None
        b = raw.split(b"\0")[0]
        try:
            return b.decode("utf-8").strip() or None
        except UnicodeDecodeError:
            return b.decode("latin-1").strip() or None
    if kind in (RATIONAL, SRATIONAL):
        v = struct.unpack(f"{e}{2 * n}{'I' if kind == RATIONAL else 'i'}", raw)
        if not all(v[1::2]):
            return None  # x/0: unknown, e.g. the aperture of a lens without contacts
        nums = tuple(Fraction(a, b) for a, b in zip(v[::2], v[1::2], strict=True))
    else:
        nums = struct.unpack(f"{e}{n}{ {SHORT: 'H', LONG: 'I', 9: 'i'}[kind]}", raw)
    return nums[0] if n == 1 else nums


def _tiff(fh: BinaryIO) -> dict[int, Any]:
    """Also the RAWs that are TIFF files with a header of their own, such as ORF and RW2."""
    head = fh.read(8)
    e = {b"II": "<", b"MM": ">"}.get(head[:2])
    if e is None or struct.unpack(e + "H", head[2:4])[0] == 43:  # 43: BigTIFF
        return {}
    tags = _ifd(fh, e, struct.unpack(e + "I", head[4:])[0], {*MAIN_TAGS, EXIF_IFD, *EXIF_TAGS})
    at = tags.pop(EXIF_IFD, None)
    if isinstance(at, int):
        try:
            tags |= _ifd(fh, e, at, EXIF_TAGS)
        except (ValueError, struct.error):
            pass
    return tags


def _picture(data: BinaryIO) -> dict[int, Any]:
    """A JPEG or PNG."""
    from PIL import Image

    with Image.open(data) as im:
        block = im.info.get("exif") or b""
    return _tiff(io.BytesIO(block.removeprefix(b"Exif\0\0")))


def _cr3(fh: BinaryIO) -> dict[int, Any]:
    """Canon keeps the main and the EXIF data in a box each."""
    head = fh.read(CR3_HEAD)
    tags: dict[int, Any] = {}
    for box in (b"CMT1", b"CMT2"):
        if (at := head.find(box)) >= 0:
            tags |= _tiff(io.BytesIO(head[at + 4 :]))
    return tags


def read(path: str | Path | None) -> dict[int, Any]:
    """The tags of ``MAIN_TAGS`` and ``EXIF_TAGS`` the image has.  Empty if it has none or can't be read."""
    if not path:
        return {}
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
            fh.seek(0)
            if head.startswith(raf.MAGIC):
                data = raf.camera_jpeg(path)
                return _picture(io.BytesIO(data)) if data else {}
            if head.startswith((b"\xff\xd8", b"\x89PNG")):
                return _picture(fh)
            if head[4:8] == b"ftyp":
                return _cr3(fh)
            return _tiff(fh)
    except ERRORS:
        return {}


def in_file(path: str | Path | None) -> dict[str, Any]:
    """What the image itself says, by the field names of ``Metadata``.  Fields it doesn't have are left out."""
    t = read(path)
    iso = t.get(ISO)
    iso = iso[0] if isinstance(iso, tuple) else iso
    if iso in (None, MAX_SHORT):  # too high for that tag
        iso = t.get(EXPOSURE_INDEX, iso)
    found = {
        "camera_make": t.get(MAKE), "camera_model": t.get(MODEL), "lens": t.get(LENS_MODEL),
        "focal_length_mm": t.get(FOCAL_LENGTH), "aperture": t.get(F_NUMBER), "exposure_time_s": t.get(EXPOSURE_TIME),
        "iso": iso, "date": _date(t.get(DATE_ORIGINAL)), "artist": t.get(ARTIST), "copyright": t.get(COPYRIGHT),
    }
    out = {k: float(v) if isinstance(v, Fraction) else v for k, v in found.items()}
    return {k: v for k, v in out.items() if isinstance(v, (str, int, float))}


# ---------------------------------------------------------------- as text, for the fields

NUMBER = re.compile(r"(?:f\s*/?\s*)?(\d+(?:[.,]\d+)?|[.,]\d+)(?:\s*/\s*(\d+(?:[.,]\d+)?))?\s*(?:mm|s|iso)?", re.IGNORECASE)
DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")


def _date(text: Any) -> str | None:
    """EXIF's 2026:08:23 09:52:01 as 2026-08-23 09:52:01."""
    try:
        return parse("date", text) if isinstance(text, str) else None
    except ValueError:
        return None


def parse(field: str, text: str) -> Any:
    """What was typed, as the value of a ``Metadata`` field.  ValueError says what is expected.  Blank: None."""
    text = text.strip()
    if not text:
        return None
    if field == "date":
        t = re.sub(r"^(\d{4})[:/.](\d{1,2})[:/.](\d{1,2})", r"\1-\2-\3", text).replace("T", " ")
        for f in DATE_FORMATS:
            try:
                return datetime.strptime(t, f).isoformat(" ")
            except ValueError:
                pass
        raise ValueError("Date must look like 2026-08-23 09:52:01")
    if field not in ("focal_length_mm", "aperture", "exposure_time_s", "iso"):
        return text
    m = NUMBER.fullmatch(text)
    a, b = (float(g.replace(",", ".")) if g else 1.0 for g in m.groups()) if m else (0.0, 1.0)
    v = a / b if b else 0.0
    if field == "iso":
        v = round(v)
    if not 0 < v < 1e7:
        raise ValueError(f"{text!r} is not a number above 0")
    return v


def show(field: str, v: Any) -> str:
    """The reverse of ``parse``."""
    if v is None:
        return ""
    if field == "exposure_time_s" and isinstance(v, (int, float)) and 0 < v < 0.3:
        return f"1/{1 / v:.0f}" if v < 0.1 or abs(1 / v - round(1 / v)) < 0.01 else f"{v:.4g}"
    return f"{v:.6g}" if isinstance(v, float) else str(v)


# ---------------------------------------------------------------- writing


def is_export(picture: str | Path) -> bool:
    return str(read(picture).get(SOFTWARE, "")).startswith("filmsim")


def tags_for(image: str | Path | None, typed: Metadata) -> dict[int, Any]:
    """The image's own tags, with what was typed in their place."""
    t = read(image)
    now = datetime.now().strftime("%Y:%m:%d %H:%M:%S")
    t.update({SOFTWARE: f"filmsim {log.version()}", DATETIME: now})
    for tag, v in ((MAKE, typed.camera_make), (MODEL, typed.camera_model), (ARTIST, typed.artist), (COPYRIGHT, typed.copyright),
                   (EXPOSURE_TIME, typed.exposure_time_s), (F_NUMBER, typed.aperture)):
        if v is not None:
            t[tag] = v
    if typed.iso is not None:
        t[ISO] = min(typed.iso, MAX_SHORT)
        t.pop(SENSITIVITY_TYPE, None)
        t.pop(EXPOSURE_INDEX, None)
        if typed.iso > MAX_SHORT:
            t[SENSITIVITY_TYPE], t[EXPOSURE_INDEX] = 2, typed.iso  # 2: it is the recommended exposure index
    if typed.date is not None:
        t[DATE_ORIGINAL] = t[DATE_DIGITIZED] = typed.date.replace("-", ":")
        for tag in SUBSEC:
            t.pop(tag, None)
    if typed.lens is not None:
        t[LENS_MODEL] = typed.lens
        t.pop(LENS_MAKE, None)  # of the lens the camera took it for
        t.pop(LENS_SPEC, None)
    if typed.focal_length_mm is not None:
        was, full = t.get(FOCAL_LENGTH), t.pop(FOCAL_35MM, None)
        if isinstance(was, (int, Fraction)) and isinstance(full, int):
            t[FOCAL_35MM] = min(max(round(full / float(was) * typed.focal_length_mm), 1), MAX_SHORT)
        t[FOCAL_LENGTH] = typed.focal_length_mm
    return t


def _ratio(v: Any, signed: bool) -> tuple[int, int]:
    top = 2**31 - 1 if signed else 2**32 - 1
    f = Fraction(v)
    for limit in (10**6, 10**3, 1):
        g = f.limit_denominator(limit)
        if g.numerator == 0 and f > 0:  # shorter than a millionth
            g = Fraction(1, min(round(1 / f), top))
        if abs(g.numerator) <= top and g.denominator <= top:
            return g.numerator, g.denominator
    raise ValueError(f"{v} is too large")


def _pack(kind: int, v: Any) -> tuple[int, bytes]:
    """(how many values, their bytes)"""
    if kind == ASCII:
        b = str(v).encode("utf-8") + b"\0"
        return len(b), b
    if kind == UNDEFINED:
        return len(v), v
    vs = v if isinstance(v, tuple) else (v,)
    if kind in (RATIONAL, SRATIONAL):
        parts = [x for one in vs for x in _ratio(one, kind == SRATIONAL)]
        return len(vs), struct.pack(f"<{len(parts)}{'I' if kind == RATIONAL else 'i'}", *parts)
    return len(vs), struct.pack(f"<{len(vs)}{'H' if kind == SHORT else 'I'}", *map(int, vs))


def _table(entries: dict[int, tuple[int, Any]], at: int) -> bytes:
    """One directory that starts ``at`` bytes into the block, followed by its longer values."""
    table, rest = struct.pack("<H", len(entries)), b""
    after = at + 2 + 12 * len(entries) + 4
    for tag in sorted(entries):
        kind = entries[tag][0]
        n, b = _pack(kind, entries[tag][1])
        table += struct.pack("<HHI", tag, kind, n)
        if len(b) <= 4:
            table += b.ljust(4, b"\0")
        else:
            table += struct.pack("<I", after + len(rest))
            rest += b + b"\0" * (len(b) % 2)
    return table + bytes(4) + rest


def exif_block(image: str | Path | None, typed: Metadata, size: tuple[int, int], srgb: bool = True) -> bytes:
    """For a JPEG of ``size`` (height, width) made from ``image``."""
    def entries(kinds: dict[int, int]) -> dict[int, tuple[int, Any]]:
        out = {}
        for tag, v in tags.items():
            if tag in kinds and isinstance(v, str) == (kinds[tag] == ASCII):
                try:
                    _pack(kinds[tag], v)
                except (ValueError, OverflowError, struct.error):
                    continue  # damaged in the file
                out[tag] = (kinds[tag], v)
        return out

    tags = tags_for(image, typed)
    main = entries(MAIN_TAGS)
    exif = entries(EXIF_TAGS) | {
        0x9000: (UNDEFINED, b"0232"),
        0xA001: (SHORT, 1 if srgb else MAX_SHORT),
        0xA002: (LONG, size[1]),
        0xA003: (LONG, size[0]),
    }
    main[EXIF_IFD] = (LONG, 0)
    main[EXIF_IFD] = (LONG, 8 + len(_table(main, 8)))  # the same length whatever the number
    first = _table(main, 8)
    return b"Exif\0\0II*\0" + struct.pack("<I", 8) + first + _table(exif, 8 + len(first))
