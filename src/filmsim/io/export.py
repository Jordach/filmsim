"""Write display-referred renders to PNG, JPEG or TIFF."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import fast, parallel, settings
from .colourspace import from_srgb, icc_profile

EXPORT_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


class ExportError(Exception):
    pass


def _codes(rgb: np.ndarray, colourspace: str, kind: type) -> np.ndarray:
    """sRGB 0..1 → whole numbers in ``colourspace``, strip by strip.  Anything outside 0..1 is cut, and what is not a number is black."""
    rgb = np.asarray(rgb, np.float32)
    out = np.empty(rgb.shape, kind)
    top = np.float32(np.iinfo(kind).max)

    def part(s):
        a = np.ascontiguousarray(rgb[s])
        if colourspace != "sRGB":
            a = from_srgb(np.clip(np.nan_to_num(a), 0.0, 1.0), colourspace)
        fast.to_codes(a.reshape(-1), top, out[s].reshape(-1))

    parallel.strips(part, len(rgb), rgb.size)
    return out


def save_image(path: str | Path, rgb: np.ndarray, colourspace: str = "sRGB", exif: bytes = b"") -> Path:
    """Save sRGB-encoded float RGB in [0, 1], converted to ``colourspace``.

    The matching ICC profile is embedded.

    PNG is 8-bit and lossless.  JPEG uses 4:4:4 chroma (no subsampling), so
    fine grain survives.  TIFF is 16-bit.  JPEG quality and PNG compression come from the preferences.
    ``exif``: for a JPEG, see ``metadata.exif_block``.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in EXPORT_FORMATS:
        raise ExportError(f"unsupported export format {ext!r}: use .png, .jpg or .tif")
    icc = icc_profile(colourspace)
    try:
        if EXPORT_FORMATS[ext] == "TIFF":
            import tifffile

            tifffile.imwrite(str(p), _codes(rgb, colourspace, np.uint16), photometric="rgb", iccprofile=icc)
            return p
        from PIL import Image

        im = Image.fromarray(_codes(rgb, colourspace, np.uint8), "RGB")
        if EXPORT_FORMATS[ext] == "JPEG":
            im.save(p, "JPEG", quality=settings.export().jpeg_quality, subsampling=0, icc_profile=icc, exif=exif)  # optimize=True fails on grainy images
        else:
            im.save(p, "PNG", optimize=False, compress_level=settings.export().png_compression, icc_profile=icc)
    except OSError as e:
        raise ExportError(f"cannot write {p.name}: {e}") from e
    return p
