"""Scanner stage (§3.9): film transmittance → display image.

The scanner measures transmittance per pixel, and the pixel is the aperture.
B&W film is neutral, so all channels see the same density.  For colour film
each channel has its own transmittance (``dye.channel_transmittance``) and
its own reference curve.

Inversion is done the way a lab scanner does it, using the stock's own
characteristic curve, which the model knows exactly:

* ``D_ref(log H)`` is the large-area neutral curve of this stock in *normal*
  development: time, contrast and fog at 1, no per-layer changes.  The scanner
  is set up for that, so departures from it show in the scan (``physical``).
  It includes the base, fog, and the exhaustion that a uniform
  area would get.
  Colour film has one per channel, and each channel is inverted with its
  own: that removes the orange mask, evens out the layers' contrasts, and
  makes daylight greys neutral at every exposure (in normal development).
* Mask removal: ``auto`` uses the modelled base + fog density (D-min).
  ``manual`` uses ``−log10(base_rgb)`` per channel.
* **Invert** maps density back to scene exposure through the curve's average
  gradient: ``L = (D − D_mid) / |γ̄|`` and ``y = 0.18 · 10^L``.  ``D_mid`` is
  the density of a correctly metered mid-grey at the box speed, so push,
  exposure offset and the curve's toe and shoulder all show, as with a fixed
  lab scan.  The black point is clear film: ``y`` is rescaled so that D-min
  (after mask removal) maps to 0 and mid-grey stays at 0.18, as a scanner's
  levels or a print's D-max would place it.  A display shoulder then maps
  ``y`` for the screen: linear to 0.6, then a smooth roll-off to 1.
* **Set up for C-41** (``ordinary_c41``): with slide film developed as a negative, dividing
  by the film's own gradient would hide what cross-processing is known for.  The
  scanner then keeps the gradients and the colour matrix of ordinary C-41 film.  It is
  still balanced on this film's metered mid-grey, as an operator would do.
* **Film profile**: a 3×3 matrix on the channels' log exposures ``L``, from the
  stock (``pipeline.scan_profile``), undoes the dyes' overlap between channels.
  Its rows add up to 1, so greys don't change.
* **Light matrix** (``MatrixProfile.acts_on`` = light): a 3×3 matrix on the linear light instead, before the
  display shoulder, as a camera's colour matrix.  It lets a film whose layers see mixtures of red, green and blue
  give them back exactly, which no matrix on densities can.
* **No invert** shows the film as it looks on a light box: ``T / T_clear``.
  For a slide with a film profile, that is worked out from its dyes and the eye
  (``positive.py``) instead of showing the three channels as they are.
* ``invert: auto`` inverts negatives (γ̄ > 0) and leaves positives
  (reversal-processed, γ̄ < 0) as they are.
* ``hold_mid_grey`` shifts the exposure of the scan so that a metered mid-grey
  keeps its brightness however the film was pushed or developed (``held`` is
  that grey's density on the actual film).  All channels shift together, so a
  layer developed differently still gives a colour cast.
* ``auto_balance`` equalises the channels' log-means ("grey world"), black
  points included.  It corrects the light's colour, not the film's, and it
  shifts scenes dominated by one colour, so it is off by default.  No effect on
  B&W, where all channels are equal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .. import fast
from ..render.imageops import gaussian_blur
from ..schema.models import MaskManual, Scan

LUMA = np.array([0.2126, 0.7152, 0.0722])
SHOULDER_START = 0.6  # display is linear below this, then rolls off smoothly towards 1
GRADIENT_SPAN = (-0.9, 0.6)  # logH range around metered mid-grey for γ̄


# means of the six C-41 films made from datasheets (Portra 160 and 400, Ektar 100, Gold 200, Superia X-TRA 400, Pro 400H) in c41-standard
C41_GRADIENT = np.array([0.624, 0.562, 0.609])  # scanner R, G, B
C41_PROFILE = np.array([[1.0, 0.0, 0.0], [-0.222, 1.395, -0.173], [0.0, -0.011, 1.011]])  # as ``pipeline.scan_profile``


@dataclass
class ReferenceCurve:
    log_h: np.ndarray
    density: np.ndarray  # total diffuse density incl. base: N, or N×3 (scanner R, G, B)
    log_h_mid: float
    gradient: np.ndarray | None = None  # what the scanner expects, if not this curve's own

    def at(self, x: float) -> np.ndarray:
        d = self.density.reshape(len(self.log_h), -1)
        return np.array([np.interp(x, self.log_h, d[:, c]) for c in range(d.shape[1])])

    @property
    def d_clear(self) -> np.ndarray:
        """Per channel (length 1 for B&W), as are ``d_mid`` and ``gamma``."""
        return self.density.reshape(len(self.log_h), -1).min(axis=0)

    @property
    def d_mid(self) -> np.ndarray:
        return self.at(self.log_h_mid)

    @property
    def gamma(self) -> np.ndarray:
        if self.gradient is not None:
            return self.gradient
        a, b = self.log_h_mid + GRADIENT_SPAN[0], self.log_h_mid + GRADIENT_SPAN[1]
        return (self.at(b) - self.at(a)) / (b - a)


def ordinary_c41(ref: ReferenceCurve) -> ReferenceCurve:
    """The same film in a scanner that is set up for the contrast of ordinary C-41 film."""
    return replace(ref, gradient=C41_GRADIENT)


def _hold_shift(log_light: np.ndarray) -> float:
    """Common log10 shift that returns grey to its luminance, from each channel's log10 change."""
    return float(np.log10((LUMA * 10.0 ** np.broadcast_to(log_light, 3)).sum() / LUMA.sum()))


@dataclass
class SetUp:
    """What the scanner does to density d = −log10 T, worked out before it sees the picture.  Everything is per channel, length 3."""

    invert: bool
    offset: np.ndarray  # inverted: density of a metered mid-grey; otherwise that of clear film
    slope: np.ndarray  # 1 ÷ gradient, denser → brighter: a negative becomes positive, a positive becomes negative
    matrix: np.ndarray
    shift: np.ndarray  # taken off the log10 exposures
    clear: np.ndarray  # log10 exposure of clear film (base + fog, or the manual base), before ``shift``
    gain: float  # on the light of a picture that isn't inverted
    view: Callable[[np.ndarray], np.ndarray] | None
    balance: bool
    note: str = ""
    light: np.ndarray | None = None  # matrix on the light of an inverted picture; a positive has it in ``view``

    def black(self, shift: np.ndarray) -> np.ndarray:
        """Light of clear film, which becomes black.  Mid-grey stays 0.18."""
        y = 0.18 * 10.0 ** (self.clear - shift)
        return np.where(y < 0.9 * 0.18, y, 0.0)


def set_up(ref: ReferenceCurve, sc: Scan, negative_hint: bool | None = None, held: np.ndarray | None = None,
           profile: np.ndarray | None = None, view: Callable[[np.ndarray], np.ndarray] | None = None, light: np.ndarray | None = None) -> SetUp:
    """See ``scan``."""
    gamma = ref.gamma
    is_negative = bool(gamma.mean() > 0) if negative_hint is None else negative_hint
    invert = sc.invert == "always" or (sc.invert == "auto" and is_negative)
    moved = np.zeros(1)
    if isinstance(sc.mask_removal, MaskManual):
        moved = -np.log10(np.clip(np.asarray(sc.mask_removal.base_rgb, np.float32), 1e-4, 1.0)) - ref.d_clear
    ones = np.ones(3)
    if not invert:
        gain = 1.0 if held is None else 10.0 ** -_hold_shift(ref.d_mid - held)
        return SetUp(False, (ref.d_clear + moved) * ones, ones, np.eye(3), np.zeros(3), np.zeros(3), gain, view, sc.auto_balance)
    g = np.maximum(np.abs(gamma), 0.05)
    note = "stock curve is nearly flat; inversion uses γ = 0.05" if (np.abs(gamma) < 0.05).any() else ""
    m = np.eye(3) if profile is None else np.asarray(profile, float)
    shift = np.zeros(3)
    if held is not None:
        shift = shift + _hold_shift(m @ ((held - ref.d_mid) / g * ones))
    return SetUp(True, (ref.d_mid + moved) * ones, 1.0 / g * ones, m, shift, m @ ((ref.d_clear - ref.d_mid) / g * ones), 1.0, None, sc.auto_balance, note, light)


def scan(
    t: np.ndarray, ref: ReferenceCurve, sc: Scan, scale: float,
    negative_hint: bool | None = None, held: np.ndarray | None = None,
    profile: np.ndarray | None = None, view: Callable[[np.ndarray], np.ndarray] | None = None, light: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """``t``: total transmittance, H×W or H×W×3.  Returns (display sRGB H×W×3, note).

    ``held``: density per channel of the grey to hold at mid-grey, if any.
    ``view``: density above clear film → linear light, for a positive.
    """
    su = set_up(ref, sc, negative_hint, held, profile, view, light)
    return scan_by(su, t, sc, scale), su.note


def scan_by(su: SetUp, t: np.ndarray, sc: Scan, scale: float, mean_light: np.ndarray | None = None, measure: bool = False) -> np.ndarray:
    """The picture that a scanner with this set-up makes of ``t``.

    ``mean_light``: per channel, what ``auto_balance`` evens out, if ``t`` is only a part of the frame (None:
    that of ``t``).  ``measure`` returns that instead of the picture: the mean log10 light of ``t``.
    """
    def density() -> np.ndarray:
        light = np.repeat(t[..., None], 3, axis=-1) if t.ndim == 2 else t
        return -np.log10(np.maximum(light, 1e-7)) - su.offset.astype(np.float32)

    if su.invert:
        shift = su.shift
        if su.balance:
            mean = mean_light
            if mean is None:
                lg = density() * su.slope @ su.matrix.T - shift
                mean = lg.reshape(-1, 3).mean(axis=0, dtype=np.float64)
            if measure:
                return mean
            shift = shift + mean - mean.mean()
        lin = np.empty((*t.shape[:2], 3), np.float32)
        fast.invert(np.ascontiguousarray(t, np.float32).reshape(-1, 3 if t.ndim == 3 else 1), su.offset.astype(np.float32), su.slope.astype(np.float32),
                    su.matrix.astype(np.float32), shift.astype(np.float32), su.black(shift).astype(np.float32), np.float32(SHOULDER_START), lin.reshape(-1, 3),
                    None if su.light is None else su.light.astype(np.float32))
    else:
        above = density()
        lin = 10.0**-above if su.view is None else su.view(above)
        if su.gain != 1.0:
            lin = lin * su.gain
        if su.balance:
            lg = np.log10(np.maximum(lin, 1e-6))
            mean = lg.reshape(-1, 3).mean(axis=0, dtype=np.float64) if mean_light is None else mean_light
            if measure:
                return mean
            lin = lin * (10.0 ** -(mean - mean.mean())).astype(lin.dtype)
    return finish(lin, sc, scale)


def levels(sc: Scan) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Each channel's black point, range and 1 ÷ gamma, and whether they do nothing."""
    chs = (sc.channels.r, sc.channels.g, sc.channels.b)
    black, span, power = (np.array(v, np.float32) for v in ([c.black for c in chs], [c.white - c.black for c in chs], [1.0 / c.gamma for c in chs]))
    plain = all((c.black, c.white, c.gamma) == (0.0, 1.0, 1.0) for c in chs)
    return black, np.where(np.abs(span) > 1e-6, span, np.float32(1e-6)), power, plain


def finish(lin: np.ndarray, sc: Scan, scale: float) -> np.ndarray:
    """Linear light → display sRGB with the scan's levels, blur and sharpening."""
    img = np.empty(lin.shape, np.float32)
    fast.levels(np.ascontiguousarray(lin, np.float32).reshape(-1, 3), *levels(sc), img.reshape(-1, 3))
    if sc.blur_px > 0:
        img = gaussian_blur(img, sc.blur_px * scale)
    if sc.sharpen.amount > 0:
        img = img + (img - gaussian_blur(img, sc.sharpen.radius_px * scale)) * sc.sharpen.amount
    return np.clip(img, 0, 1, out=img)
