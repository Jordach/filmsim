"""PLACEHOLDER renderer (§5.4).

Not a simulation.  Its only job is to prove that every control is wired up,
so each step is deliberately crude:

1. scale the half-size linear image; denoise = blend with a blur;
2. exposure offset (and push/pull as a brightness/contrast nudge);
3. each emulsion layer maps to a display channel by dye (yellow → B,
   magenta → G, cyan → R, silver → all).  The layer's *effective* spectral
   sensitivity (incl. filters above) mixes camera RGB, so stack order and
   filters visibly matter.  Target curve if given, else a fixed S-curve,
   scaled by contrast;
4. Gaussian noise with sigma ∝ mean grain diameter (seeded);
5. a negative stock with ``invert: never`` shows the negative (orange mask
   included); otherwise the positive;
6. scanner levels / blur / sharpen.

The GUI always shows the "PLACEHOLDER RENDER" badge over this output.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .. import spectral
from ..io.raw import linear_to_srgb
from ..presets.session import ResolvedSession
from ..schema.models import EmulsionLayer
from .interface import CancelToken, DisplayImage, LinearImage, Rect

NEGATIVE_PROCESSES = {"colour_negative", "bw_negative", "colour_paper", "bw_paper"}
DYE_CHANNEL = {"cyan": (0,), "magenta": (1,), "yellow": (2,), "silver": (0, 1, 2)}
# crude camera-RGB spectral basis (peak, fwhm) used to mix channels per layer
CAMERA_BASIS = ((600.0, 90.0), (540.0, 80.0), (455.0, 60.0))


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    r = max(1, int(3 * sigma + 0.5))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None)] * img.ndim
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if img.ndim == 2:
        if img.dtype == bool:
            return np.asarray(Image.fromarray(img.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
        return np.asarray(Image.fromarray(img.astype(np.float32)).resize((nw, nh), Image.BOX))
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(img[..., c], dtype=np.float32)).resize((nw, nh), Image.BOX)) for c in range(img.shape[2])]
    return np.stack(chans, axis=-1)


def _basis(grid) -> np.ndarray:
    wl = grid.wavelengths
    out = []
    for peak, fwhm in CAMERA_BASIS:
        g = np.exp(-0.5 * ((wl - peak) / (fwhm / 2.3548)) ** 2)
        out.append(g / g.sum())
    return np.stack(out)  # 3 x N


class PlaceholderRenderer:
    """See module docstring.  Every step is a placeholder, not physics."""

    def __init__(self, curve_roots=()):
        self.curve_roots = list(curve_roots)

    def render(
        self,
        session: ResolvedSession,
        image: LinearImage,
        roi: Rect | None,
        scale: float,
        cancel: CancelToken,
    ) -> DisplayImage:
        s = session.session
        stock, dev, out = session.stock, session.development, session.output
        lin = image.data
        clip = image.clipped
        if roi is not None:
            lin = lin[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            clip = clip[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
        lin = resize(lin, scale)
        clip = resize(clip, scale)
        cancel.check()

        ev = 2.0 ** s.input.exposure_offset_ev
        before = linear_to_srgb(lin * ev)

        # 1. denoise (placeholder: blend with a blur)
        k = s.input.noise.denoise_strength
        if k > 0:
            lin = lin * (1 - k) + gaussian_blur(lin, 1.5) * k
        cancel.check()

        # 2. exposure; push/pull nudges brightness, contrast below
        lin = lin * ev * 2.0 ** (0.5 * dev.push_pull_stops)
        scan = out.scan if out.mode == "scan" else None
        if scan is not None and scan.auto_balance:
            means = lin.reshape(-1, 3).mean(axis=0) + 1e-6
            lin = lin * (means.mean() / means)

        # 3. layers → channels
        layer_dicts = [lay.model_dump(by_alias=True) for lay in stock.layers]
        grid = spectral.spectral_grid()
        eff = spectral.effective_sensitivities(layer_dicts, grid, self.curve_roots)
        basis = _basis(grid)
        h, w = lin.shape[:2]
        acc = np.zeros((h, w, 3), np.float32)
        cnt = np.zeros(3, np.float32)
        rng = np.random.default_rng(s.render.seed)
        mid = np.log10(8.0 / stock.box_iso)
        emulsions = [lay for lay in stock.layers if isinstance(lay, EmulsionLayer)]
        for layer in emulsions:
            cancel.check()
            e = eff.get(layer.id)
            weights = basis @ e["effective"] if e is not None else np.ones(3)
            if weights.sum() <= 1e-9:
                weights = np.zeros(3)
                expo = np.zeros((h, w), np.float32)
            else:
                weights = weights / weights.sum()
                expo = lin @ weights.astype(np.float32)
            log_h = np.log10(np.maximum(expo, 1e-6) / 0.18) + mid
            lo = dev.layer_overrides.get(layer.id)
            contrast = dev.contrast_scale * dev.time_scale**0.5 * (1 + 0.1 * dev.push_pull_stops)
            fog_scale = dev.fog_scale
            if lo is not None:
                contrast *= (lo.contrast_scale or 1.0) * (lo.time_scale or 1.0) ** 0.5
                fog_scale *= lo.fog_scale if lo.fog_scale is not None else 1.0
            log_h = mid + (log_h - mid) * contrast
            resp = layer.response
            if resp.mode == "target" and len(resp.points) >= 2:
                xs = np.array([p[0] for p in resp.points])
                ys = np.array([p[1] for p in resp.points])
                d = np.interp(log_h, xs, ys)
                span = ys[-1] - ys[0]
                r = (d - ys[0]) / span if abs(span) > 1e-9 else np.zeros_like(d)
            else:
                r = 1.0 / (1.0 + np.exp(-2.2 * (log_h - mid) / 0.5))
            r = np.clip(r * min(1.5, layer.dye.max_density / 2.4), 0, 1)
            fog = min(0.5, layer.grain.fog_probability * fog_scale * 20)
            r = fog + (1 - fog) * r
            # 4. grain placeholder: sigma ∝ mean diameter (weighted by count)
            pops = layer.grain.populations
            if pops:
                wsum = sum(p.per_um2 for p in pops)
                diam = sum(p.mean_diameter_um * p.per_um2 for p in pops) / max(wsum, 1e-9)
                sigma = 0.015 * diam / max(scale, 0.05) ** 0.5
                r = r + rng.standard_normal((h, w), dtype=np.float32) * sigma * (0.3 + 2.8 * r * (1 - r))
            chans = DYE_CHANNEL.get(layer.dye.forms)
            if chans is None:  # custom: channel nearest the layer's peak sensitivity
                pk = spectral.peak_nm(e["own"], grid) if e is not None else None
                chans = (int(np.argmin([abs((pk or 550) - b[0]) for b in CAMERA_BASIS])),)
            for c in chans:
                acc[..., c] += r
                cnt[c] += 1
        cancel.check()
        present = cnt > 0
        img = np.zeros_like(acc)
        if present.any():
            img[..., present] = acc[..., present] / cnt[present]
            fill = img[..., present].mean(axis=-1)
            for c in np.where(~present)[0]:
                img[..., c] = fill

        # DIR couplers → saturation (inter-layer) and acutance (same-layer)
        inter = sum(e.strength for e in stock.couplers.dir if e.from_ != e.to) * dev.dir_scale
        same = sum(e.strength for e in stock.couplers.dir if e.from_ == e.to) * dev.dir_scale
        if inter:
            lum = img.mean(axis=-1, keepdims=True)
            img = lum + (img - lum) * (1 + inter)
        if same:
            img = img + (img - gaussian_blur(img, 2.0)) * same * 3

        # 5. inversion / negative view
        negative = (stock.process_type in NEGATIVE_PROCESSES) != dev.reversal
        notes = []
        if scan is not None:
            show_negative = (negative and scan.invert == "never") or (not negative and scan.invert == "always")
        else:
            show_negative = False
            notes.append("print stage has no preview effect yet")
        if show_negative:
            img = 1.0 - np.clip(img, 0, 1)
            dens = np.full(3, stock.base.base_density, np.float32)
            for layer in emulsions:
                mc = layer.dye.masking_coupler
                if mc is not None:
                    curve = spectral.evaluate(mc.spectral_density.model_dump(by_alias=True), grid, self.curve_roots)
                    peak = curve.max() or 1.0
                    dens += mc.density * (basis @ curve) / peak
            img = img * (10.0 ** -dens)[None, None, :]

        # 6. scanner
        if scan is not None:
            for c, ch in enumerate((scan.channels.r, scan.channels.g, scan.channels.b)):
                span = ch.white - ch.black
                v = (img[..., c] - ch.black) / (span if abs(span) > 1e-6 else 1e-6)
                img[..., c] = np.clip(v, 0, 1) ** (1.0 / ch.gamma)
            if scan.blur_px > 0:
                img = gaussian_blur(img, scan.blur_px * scale / 0.25)
            if scan.sharpen.amount > 0:
                img = img + (img - gaussian_blur(img, scan.sharpen.radius_px)) * scan.sharpen.amount
        cancel.check()
        return DisplayImage(
            data=np.clip(img, 0, 1).astype(np.float32),
            before=before,
            clipped=clip,
            placeholder=True,
            note="; ".join(notes),
        )
