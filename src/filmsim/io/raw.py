"""Image loading: RAW → linear float32 (§5.4 step 1), or TIFF/PNG.

RAWs decode at half size (LibRaw bins 2×2 photosites: fast, and no demosaic
artefacts) when the render needs no more than half the sensor's resolution,
and at full size (demosaiced) otherwise.  X-Trans is always demosaiced, in
three passes, and averaged 2×2 for half size (see ``_decode``).  ``LinearImage.scale`` records which.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..render.interface import LinearImage
from .raf import lens_distortion

RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".orf", ".rw2", ".pef", ".dng", ".srw", ".3fr", ".iiq", ".x3f", ".erf", ".kdc", ".mrw", ".raw", ".rwl"}
RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


# linear sRGB (D65) → XYZ, the constants LibRaw uses
SRGB_TO_XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])


class ImageLoadError(Exception):
    pass


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)


HALF_SIZE_MAX_SCALE = 0.5


def needs_full_size(scale: float) -> bool:
    """True if a render at ``scale`` of the full RAW needs a full-size decode."""
    return scale > HALF_SIZE_MAX_SCALE + 1e-9


def load_image(
    path: str | Path,
    white_balance: str = "none",
    custom_wb: tuple[float, float, float] | None = None,
    half_size: bool = True,
    highlights: str = "none",
    with_reference: bool = True,
) -> LinearImage:
    """``highlights``: clipped-highlight reconstruction (``sim/highlights.py``).

    ``with_reference`` also keeps the plain decode (for the before view) when
    the white balance or the highlights differ from it; for RAWs that is a
    second decode.
    """
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"file not found: {p}")
    ext = p.suffix.lower()
    if ext in RAW_EXTS:
        return _load_raw(p, white_balance, custom_wb, half_size, highlights, with_reference)
    if ext in RASTER_EXTS:
        return _load_raster(p, white_balance, custom_wb, highlights)
    raise ImageLoadError(f"unsupported file type {ext!r}")


def _camera_to_srgb(raw) -> np.ndarray:
    """Camera RGB → linear sRGB, as LibRaw builds it (rows of the inverse sum to 1)."""
    m = np.asarray(raw.rgb_xyz_matrix, float)[:3] @ SRGB_TO_XYZ
    if not np.isfinite(m).all() or (np.abs(m.sum(axis=1)) < 1e-6).any():
        raise ImageLoadError("no camera colour matrix, so highlights cannot be reconstructed")
    return np.linalg.inv(m / m.sum(axis=1, keepdims=True))


def _reconstructed(raw, wb: list[float], mode: str, half_size: bool) -> np.ndarray:
    """Decode without clipping in camera RGB, rebuild highlights, convert to sRGB."""
    import rawpy

    from ..sim.highlights import reconstruct

    mult = np.asarray(wb[:3], float)
    cam = _decode(raw, half_size, user_wb=wb, output_color=rawpy.ColorSpace.raw,
                  highlight_mode=rawpy.HighlightMode.Ignore)
    # Ignore scales by the largest multiplier, so nothing overflows; the
    # default decode scales by the smallest.  Undo that.
    cam *= np.float32(max(wb) / min(wb) / 65535.0)
    cam = reconstruct(cam, mult / min(wb), mode)
    return np.maximum(cam @ _camera_to_srgb(raw).astype(np.float32).T, 0.0)


def _lens_info(raw) -> tuple[float | None, str]:
    """(focal length in mm, lens name) recorded in the file; older rawpy versions don't expose them."""
    focal = float(getattr(getattr(raw, "other", None), "focal_length", 0.0) or 0.0)
    name = str(getattr(getattr(raw, "lens", None), "model", "") or "").strip("\0 ")
    return (round(focal, 1) if math.isfinite(focal) and focal > 0 else None), name


def _load_raw(p: Path, wb: str, custom_wb, half_size: bool = True, highlights: str = "none",
              with_reference: bool = True) -> LinearImage:
    import rawpy

    try:
        with rawpy.imread(str(p)) as raw:
            kwargs: dict = {"output_color": rawpy.ColorSpace.sRGB}
            flip = int(raw.sizes.flip)
            focal, lens_name = _lens_info(raw)
            # before decoding: a half-size decode halves the "visible" view's
            # size, which would leave only the sensor's top-left quarter
            vis = raw.raw_image_visible
            white = float(np.max(raw.camera_white_level_per_channel or [raw.white_level]))
            clip_full = vis >= 0.98 * white
            daylight = _daylight_wb(raw)
            if wb == "as_shot":
                kwargs["user_wb"] = _as_shot_wb(raw)
            elif wb == "custom" and custom_wb:
                # a conversion filter on the lens: relative to daylight, as for TIFF/PNG
                r, g, b = custom_wb
                d = daylight
                kwargs["user_wb"] = [d[0] * float(r), d[1] * float(g), d[2] * float(b), d[3] * float(g)]
            else:
                # none: the film sees scene light.  LibRaw's camera → sRGB matrix
                # expects white-balanced input, so use the camera's *daylight*
                # multipliers: a daylight-lit grey stays neutral, and tungsten
                # light stays orange, as on daylight film.  Unit multipliers
                # would leave the camera's native (green) cast in the image.
                kwargs["user_wb"] = daylight
            plain = kwargs["user_wb"] == daylight
            reference = None
            if highlights == "none":
                data = _decode(raw, half_size, **kwargs) / 65535.0
            else:
                data = _reconstructed(raw, kwargs["user_wb"], highlights, half_size)
                plain = False
            if with_reference and not plain:
                reference = _decode(raw, half_size, **{**kwargs, "user_wb": daylight}) / 65535.0
    except ImageLoadError:
        raise
    except Exception as e:  # rawpy raises several LibRaw error types
        raise ImageLoadError(f"cannot decode RAW {p.name}: {e}") from e
    h, w = data.shape[:2]
    clip = _clip_mask(clip_full, flip, h, w)
    # half_size output is ceil(sensor / 2); measure the scale on the long edge
    scale = 0.5 if half_size else 1.0
    return LinearImage(data, clip, str(p), wb, True, scale, reference, lens_distortion(p), focal, lens_name)


def _as_shot_wb(raw) -> list[float]:
    """Camera as-shot multipliers normalised to green, or daylight if missing."""
    wb = [float(v) for v in raw.camera_whitebalance]
    if len(wb) < 3 or not all(v > 0 for v in wb[:3]):
        return _daylight_wb(raw)
    g = wb[1]
    return [wb[0] / g, 1.0, wb[2] / g, wb[3] / g if len(wb) > 3 and wb[3] > 0 else 1.0]


def _daylight_wb(raw) -> list[float]:
    """Camera daylight multipliers (R, G, B, G2) normalised to green, or unity."""
    try:
        wb = [float(v) for v in raw.daylight_whitebalance]
    except (AttributeError, TypeError, ValueError):
        wb = []
    if len(wb) < 3 or not all(v > 0 for v in wb[:3]):
        return [1.0, 1.0, 1.0, 1.0]
    g = wb[1]
    g2 = wb[3] if len(wb) > 3 and wb[3] > 0 else g
    return [wb[0] / g, 1.0, wb[2] / g, g2 / g]


def _pad_even(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    if h % 2 == 0 and w % 2 == 0:
        return a
    return np.pad(a, [(0, h % 2), (0, w % 2)] + [(0, 0)] * (a.ndim - 2), mode="edge")


def _average_2x2(a: np.ndarray) -> np.ndarray:
    a = _pad_even(a)
    out = a[::2, ::2].astype(np.float32)
    for part in (a[1::2, ::2], a[::2, 1::2], a[1::2, 1::2]):
        out += part
    return out / 4.0


def _is_xtrans(raw) -> bool:
    p = raw.raw_pattern
    return p is not None and p.shape == (6, 6)


def _decode(raw, half_size: bool, **kwargs) -> np.ndarray:
    """Linear 16-bit-scaled decode (float32, 65535 = white).

    X-Trans always gets the 3-pass Markesteijn demosaic (what LibRaw's quality
    3 means for these sensors), which avoids the "worm" artefacts of a single
    pass.  Half size is its 2×2 average: LibRaw's own half-size mode is noisy
    on X-Trans and, through a thread race, different on every run.
    """
    import rawpy

    kwargs = dict(gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=None) | kwargs
    if _is_xtrans(raw):
        full = raw.postprocess(half_size=False, demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, **kwargs)
        return _average_2x2(full) if half_size else full.astype(np.float32)
    return raw.postprocess(half_size=half_size, **kwargs).astype(np.float32)


# LibRaw flip code → np.rot90 turns
ROT90 = {0: 0, 3: 2, 5: 1, 6: 3}


def _clip_mask(photosites: np.ndarray, flip: int, h: int, w: int) -> np.ndarray:
    """Clipped photosites → mask of the decoded image: turned like it, 'any' pooled to (h, w)."""
    m = np.rot90(photosites, ROT90.get(flip, 0))
    if m.shape != (h, w):
        m = _pad_even(m)
        m = m[::2, ::2] | m[1::2, ::2] | m[::2, 1::2] | m[1::2, 1::2]
    return np.ascontiguousarray(m) if m.shape == (h, w) else np.zeros((h, w), bool)


def _load_raster(p: Path, wb: str, custom_wb, highlights: str = "none") -> LinearImage:
    ext = p.suffix.lower()
    if ext in (".tif", ".tiff"):
        import tifffile

        arr = tifffile.imread(str(p))
    else:
        from PIL import Image

        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"))
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        data, maxv, linear = arr.astype(np.float32) / 255.0, 1.0, False
    elif arr.dtype == np.uint16:
        data, maxv, linear = arr.astype(np.float32) / 65535.0, 1.0, False
    else:
        data, maxv, linear = arr.astype(np.float32), None, True  # float TIFF: scene-linear
    clipped = (data >= 0.999).any(axis=-1) if maxv is not None else np.zeros(data.shape[:2], bool)
    if not linear:
        data = srgb_to_linear(np.clip(data, 0, 1))
    plain = data
    if highlights != "none" and maxv is not None:
        from ..sim.highlights import reconstruct

        data = reconstruct(data, (1.0, 1.0, 1.0), highlights)
    if wb == "custom" and custom_wb:
        data = data * np.asarray(custom_wb, np.float32)
    return LinearImage(np.ascontiguousarray(data, dtype=np.float32), clipped, str(p), wb, False,
                       reference=None if data is plain else plain)


def synthetic_test_image(h: int = 1440, w: int = 2160) -> LinearImage:
    """A built-in test chart, so the app shows something before a file is opened."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    data = np.zeros((h, w, 3), np.float32)
    # top: grey step wedge (log steps around mid-grey)
    steps = 12
    band = h // 3
    idx = np.minimum((x / w * steps).astype(int), steps - 1)
    wedge = 0.18 * 2.0 ** (idx - 6.0)
    data[:band] = wedge[:band, :, None]
    # middle: hue sweep at mid exposure
    hue = x / w * 6.0
    r = np.clip(np.abs(hue - 3) - 1, 0, 1)
    g = np.clip(2 - np.abs(hue - 2), 0, 1)
    b = np.clip(2 - np.abs(hue - 4), 0, 1)
    sweep = np.stack([r, g, b], -1) * 0.35 + 0.02
    data[band : 2 * band] = sweep[band : 2 * band]
    # bottom: smooth luminance ramp with a few colour patches
    ramp = (x / w) ** 2 * 1.5
    data[2 * band :] = ramp[2 * band :, :, None]
    patches = [(0.40, 0.08, 0.05), (0.08, 0.30, 0.08), (0.05, 0.08, 0.40), (0.45, 0.35, 0.25), (0.60, 0.50, 0.10)]
    pw = w // (len(patches) * 2)
    for i, c in enumerate(patches):
        x0 = pw // 2 + i * 2 * pw
        data[2 * band + band // 4 : 2 * band + 3 * band // 4, x0 : x0 + pw] = c
    data[h - 6 :, : w // 4] = 2.0  # deliberately clipped strip
    clipped = (data >= 1.0).any(-1)
    return LinearImage(np.minimum(data, 1.0).astype(np.float32), clipped, "<test chart>", "none", False)
