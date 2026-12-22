"""Write display-referred renders to PNG, JPEG or TIFF."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .colourspace import from_srgb, icc_profile

EXPORT_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}
JPEG_QUALITY = 95


class ExportError(Exception):
    pass


def save_image(path: str | Path, rgb: np.ndarray, jpeg_quality: int = JPEG_QUALITY, colourspace: str = "sRGB") -> Path:
    """Save sRGB-encoded float RGB in [0, 1], converted to ``colourspace``.

    The matching ICC profile is embedded.

    PNG is 8-bit and lossless.  JPEG uses 4:4:4 chroma (no subsampling), so
    fine grain survives.  TIFF is 16-bit.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in EXPORT_FORMATS:
        raise ExportError(f"unsupported export format {ext!r}: use .png, .jpg or .tif")
    rgb = np.clip(np.nan_to_num(np.asarray(rgb, np.float32)), 0.0, 1.0)
    rgb = from_srgb(rgb, colourspace)
    icc = icc_profile(colourspace)
    try:
        if EXPORT_FORMATS[ext] == "TIFF":
            import tifffile

            tifffile.imwrite(str(p), (rgb * 65535 + 0.5).astype(np.uint16), photometric="rgb", iccprofile=icc)
            return p
        from PIL import Image

        im = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8), "RGB")
        if EXPORT_FORMATS[ext] == "JPEG":
            im.save(p, "JPEG", quality=int(jpeg_quality), subsampling=0, icc_profile=icc)  # optimize=True fails on grainy images
        else:
            im.save(p, "PNG", optimize=False, compress_level=6, icc_profile=icc)
    except OSError as e:
        raise ExportError(f"cannot write {p.name}: {e}") from e
    return p
