"""Lens distortion profile and focal length in Fujifilm RAF files, read without opening the RAW itself.

The camera writes the lens's own correction into the raw IFD (tag 0xf00b,
"GeometricDistortionParams"): a scale, n radii (1 = the image corner) and n
distortion values in percent.  An output pixel at radius r is found at
``r · (1 + d(r) / 100)`` in the uncorrected image, so barrel is negative.
"""

from __future__ import annotations

import io
import math
import struct
from pathlib import Path

import numpy as np

MAGIC = b"FUJIFILMCCD-RAW"
TAG_RAW_IFD = 0xF000
TAG_DISTORTION = 0xF00B
SRATIONAL = 10
EXIF_IFD, FOCAL_LENGTH = 0x8769, 0x920A
JPEG_HEAD = 1 << 18  # bytes, enough for the EXIF data of the camera's JPEG


def parse_distortion(values: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """(radii, source radius factor) from the tag's values, or None if malformed."""
    n = (len(values) - 1) // 2
    if n < 2 or len(values) != 2 * n + 1:
        return None
    r = np.asarray(values[1 : n + 1], float)
    f = 1.0 + np.asarray(values[n + 1 :], float) / 100.0
    if not (np.isfinite(r).all() and np.isfinite(f).all()) or r[0] <= 0 or (np.diff(r) <= 0).any() or (np.abs(f - 1) > 0.5).any():
        return None
    return r, f


def lens_distortion(path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    """The embedded profile, or None when the file has none (or isn't a RAF)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(108)
            if not head.startswith(MAGIC):
                return None
            base = struct.unpack(">I", head[100:104])[0]

            def read(off: int, n: int) -> bytes:
                fh.seek(base + off)
                b = fh.read(n)
                if len(b) != n:
                    raise ValueError("truncated RAF")
                return b

            t = read(0, 8)
            e = {b"II": "<", b"MM": ">"}.get(t[:2])
            if e is None:
                return None
            off: int | None = struct.unpack(e + "I", t[4:])[0]
            for want in (TAG_RAW_IFD, TAG_DISTORTION):
                count = struct.unpack(e + "H", read(off, 2))[0]
                for i in range(count):
                    tag, typ, cnt, val = struct.unpack(e + "HHII", read(off + 2 + 12 * i, 12))
                    if tag == want:
                        break
                else:
                    return None
                off = val
            if typ != SRATIONAL or not 5 <= cnt <= 101:
                return None
            v = struct.unpack(f"{e}{2 * cnt}i", read(off, 8 * cnt))
            return parse_distortion([v[2 * k] / (v[2 * k + 1] or 1) for k in range(cnt)])
    except (OSError, ValueError, struct.error):
        return None


def focal_length(path: str | Path) -> float | None:
    """In mm, as recorded in the camera's JPEG inside the RAF.  LibRaw says the same, but takes half a second."""
    from PIL import Image

    try:
        with open(path, "rb") as fh:
            head = fh.read(108)
            if not head.startswith(MAGIC):
                return None
            at, size = struct.unpack(">II", head[84:92])
            fh.seek(at)
            with Image.open(io.BytesIO(fh.read(min(size, JPEG_HEAD)))) as im:
                mm = float(im.getexif().get_ifd(EXIF_IFD).get(FOCAL_LENGTH) or 0.0)
    except (OSError, ValueError, TypeError, ZeroDivisionError, SyntaxError, struct.error):
        return None
    return round(mm, 1) if math.isfinite(mm) and mm > 0 else None
