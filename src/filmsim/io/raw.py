"""Image loading: RAW → linear float32 (§5.4 step 1), or TIFF/PNG.

RAWs decode at half size (LibRaw bins 2×2 photosites: fast, and no demosaic
artefacts) when the render needs no more than half the sensor's resolution,
and at full size (demosaiced) otherwise.  ``LinearImage.scale`` records which.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..render.interface import LinearImage

RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".orf", ".rw2", ".pef", ".dng", ".srw", ".3fr", ".iiq", ".x3f", ".erf", ".kdc", ".mrw", ".raw", ".rwl"}
RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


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
) -> LinearImage:
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"file not found: {p}")
    ext = p.suffix.lower()
    if ext in RAW_EXTS:
        return _load_raw(p, white_balance, custom_wb, half_size)
    if ext in RASTER_EXTS:
        return _load_raster(p, white_balance, custom_wb)
    raise ImageLoadError(f"unsupported file type {ext!r}")


def _load_raw(p: Path, wb: str, custom_wb, half_size: bool = True) -> LinearImage:
    import rawpy

    try:
        with rawpy.imread(str(p)) as raw:
            kwargs = dict(
                half_size=half_size, gamma=(1, 1), no_auto_bright=True, output_bps=16,
                output_color=rawpy.ColorSpace.sRGB, user_flip=None,
            )
            if wb == "as_shot":
                kwargs["use_camera_wb"] = True
            elif wb == "custom" and custom_wb:
                # a conversion filter on the lens: relative to daylight, as for TIFF/PNG
                r, g, b = custom_wb
                d = _daylight_wb(raw)
                kwargs["user_wb"] = [d[0] * float(r), d[1] * float(g), d[2] * float(b), d[3] * float(g)]
            else:
                # none: the film sees scene light.  LibRaw's camera → sRGB matrix
                # expects white-balanced input, so use the camera's *daylight*
                # multipliers: a daylight-lit grey stays neutral, and tungsten
                # light stays orange, as on daylight film.  Unit multipliers
                # would leave the camera's native (green) cast in the image.
                kwargs["user_wb"] = _daylight_wb(raw)
            rgb = raw.postprocess(**kwargs)
            vis = raw.raw_image_visible
            white = float(np.max(raw.camera_white_level_per_channel or [raw.white_level]))
            clip_full = vis >= 0.98 * white
    except Exception as e:  # rawpy raises several LibRaw error types
        raise ImageLoadError(f"cannot decode RAW {p.name}: {e}") from e
    data = rgb.astype(np.float32) / 65535.0
    h, w = data.shape[:2]
    clip = _block_any(clip_full, h, w)
    # half_size output is ceil(sensor / 2); measure the scale on the long edge
    scale = 0.5 if half_size else 1.0
    return LinearImage(data, clip, str(p), wb, True, scale)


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


def _block_any(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    """Downsample a full-res clip mask to (h, w) with 'any' pooling."""
    fy, fx = max(1, mask.shape[0] // h), max(1, mask.shape[1] // w)
    m = mask[: h * fy, : w * fx].reshape(h, fy, w, fx).any(axis=(1, 3)) if mask.shape[0] >= h * fy and mask.shape[1] >= w * fx else np.zeros((h, w), bool)
    if m.shape != (h, w):  # orientation differs (rotated output)
        m = np.zeros((h, w), bool)
    return m


def _load_raster(p: Path, wb: str, custom_wb) -> LinearImage:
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
    if wb == "custom" and custom_wb:
        data = data * np.asarray(custom_wb, np.float32)
    return LinearImage(np.ascontiguousarray(data, dtype=np.float32), clipped, str(p), wb, False)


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
