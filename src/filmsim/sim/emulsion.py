"""Build per-layer simulation models from resolved presets.

Spectral exposure (§3.4): a population's effective photon density at a pixel
is

    φ = H_white · (Σ_c rgb_c · w_c + t_blue · r_blue + t_red · r_red)

    w_c    = Σ_λ∉tails photons(λ) · B(λ, c) · S_eff(λ)
    t_tail = Σ_λ∈tail  photons(λ) · S_eff(λ)
    r_tail = per-pixel tail reflectance, clamped (upsample.clamp_tail)

* ``photons(λ)`` is photons/µm² per bin for 1 lux·s of the scene illuminant.
* ``B`` is the upsampling basis.
* ``S_eff`` is the population's spectral sensitivity (layer sensitivity, or
  the population's own) times the transmittance of every filter layer above
  it.
* ``H_white`` is the exposure in lux·s that the camera value 1.0 stands for.
  The film is metered at its box speed: scene mid-grey (0.18) receives
  ``8 / box_iso`` lux·s, about one decade above the ISO speed point
  ``0.8 / iso``.  The session exposure offset and push/pull scale that.

* ``hal_*``: the same for light coming back from the base (halation).  It has
  passed every filter on the way down and passes those below the layer again,
  plus the emulsion layers below it (see ``optics.return_share``).

With ``optics.light_path``, every emulsion above absorbs too: ``absorptance`` at
the peak of its sensitivity, and in proportion to it elsewhere, because a
photon must be absorbed to be recorded.  The layer's own quantum efficiency
already holds what it absorbs itself.  Without the switch only filters absorb.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import spectral
from ..fast import interp, table
from ..schema.models import Development, EmulsionLayer, PublishedDevelopment, Stock
from ..settings import SpectralGrid, spectral_grid
from . import colour, infrared, screen, upsample
from .clump import ClumpModel
from .develop import LayerDevelopment, SelfInhibition, cross_processed, layer_development
from .dye import DyeSpectra, cloud_aperture
from .grain import (
    LN10,
    MomentLUT,
    PopulationModel,
    ReversalLUT,
    aperture_factor,
    aperture_third,
    boolean_f,
    boolean_skew,
    coupler_supply,
    covariance_integral,
    dye_statistics,
    picture_coverage,
    pixel_variance,
)
from .optics import return_share
from .published import Match
from .published import match as match_published

MID_GREY = 0.18
BALANCE_K = {"tungsten": 3200.0}  # light in which a film's greys are neutral
MID_GREY_H_ISO = 8.0  # lux·s × iso at metered mid-grey


def white_exposure(box_iso: float, exposure_offset_ev: float = 0.0, push_scale: float = 1.0) -> float:
    """lux·s at the film for linear camera value 1.0."""
    return MID_GREY_H_ISO / box_iso / MID_GREY * 2.0**exposure_offset_ev * push_scale


def exposure_weights(sens_eff: np.ndarray, grid: SpectralGrid, basis: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """(w (3,), t_blue, t_red): linear sRGB → effective photons/µm² per lux·s of white.

    ``w`` covers the visible range, where the upsampling is linear.  The tails
    contribute ``t · r_tail`` with the clamped per-pixel tail reflectance.
    ``basis``: another one than ``smooth``'s.
    """
    b = upsample.basis(grid) if basis is None else basis
    tl = upsample.tails(grid, b)
    ph = colour.illuminant_photons(grid) * sens_eff
    inner = ~(tl.blue | tl.red)
    w = (ph[inner, None] * b[inner]).sum(axis=0)
    return w, float(ph[tl.blue].sum()), float(ph[tl.red].sum())


@dataclass
class LayerModel:
    id: str
    label: str
    dye: str
    max_density: float
    covering: float  # c0 · development covering scale
    capacity: float  # Σ n·E[a]: coverage if every grain developed (covering factor 1)
    reversal: bool
    pops: list[PopulationModel]
    full_covering: float = 0.0  # covering factor that gives max_density with every grain developed (``dye_limit`` refers to it)
    luts: list[MomentLUT | ReversalLUT] = field(default_factory=list)
    kappa_lam: np.ndarray = field(default_factory=lambda: np.zeros(1))
    kappa: np.ndarray = field(default_factory=lambda: np.ones(1))
    skew_gain: np.ndarray = field(default_factory=lambda: np.ones(1))
    kappa_m1: np.ndarray = field(default_factory=lambda: np.zeros(1))
    kappa_m2: np.ndarray = field(default_factory=lambda: np.zeros(1))
    notes: list[str] = field(default_factory=list)
    third_lam: np.ndarray = field(default_factory=lambda: np.zeros(0))  # coverage at covering factor 1
    third: np.ndarray = field(default_factory=lambda: np.zeros(0))  # Λ3·Λ/Λ2² of the developed grains there: 1 if they are all equal
    third_radius: float = 0.0  # µm, of a developed grain, as it counts in the variance
    noise_radius: float = 0.0  # µm: disc with the reach of the silver grain noise at a middling exposure
    reach_span: tuple[float, float] = (0.0, 0.0)  # µm: the least and the most of ``reach``
    clump: ClumpModel | None = None
    opacity: float = 1.0  # 1 − grain transmittance
    spectra: DyeSpectra | None = None  # dye layers; None = silver
    cloud_radius: float = 0.0  # µm, from the preset
    cloud: float = 0.0  # µm, cloud radius including the developed grain
    reach: np.ndarray = field(default_factory=lambda: np.zeros(0))  # µm: radius of the clouds as they count in the variance, along third_lam
    third_reach: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the same for the skewness
    cloud_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cloud_amount: np.ndarray = field(default_factory=lambda: np.zeros(0))
    match: Match | None = None  # published curve this layer follows
    activity: float = 1.0  # of the first developer (``by_rate``), before local inhibition
    by_rate: bool = False  # inhibition acts on the rate of development: reversal, and slide film as a negative

    @property
    def local(self) -> float:
        """What local inhibition acts on: the covering factor, or with ``by_rate`` the first developer's activity."""
        return self.activity if self.by_rate else self.covering

    @property
    def is_dye(self) -> bool:
        return self.spectra is not None

    def build_luts(self) -> None:
        self.luts = [ReversalLUT.build(p, not self.reversal) if self.by_rate else MomentLUT.build(p) for p in self.pops]
        if not self.is_dye:
            self._build_kappa()
        self._build_third()

    def _build_third(self) -> None:
        """Third moment of the grain noise along the neutral axis, and how far the noise reaches."""
        if not self.pops:
            return
        phis = neutral_phi(self, 10.0 ** np.linspace(-6.0, 3.0, 91))
        s1 = s2 = s3 = r1 = r2 = r3 = x1 = 0.0
        for p, ph in zip(self.pops, phis, strict=True):
            n = p.per_um2 * p.w * p.p_develop(ph, self.reversal, self.activity)
            s = p.silver
            x = self.run_out(p, (n @ s) * self.covering) if self.limited(p) else np.zeros(len(n))
            e = np.exp(-x)
            s1, s2, s3 = s1 + n @ s * coupler_supply(x), s2 + n @ s**2 * e**2, s3 + n @ s**3 * e**3
            grain2 = self.covering * s / math.pi  # radius² of the developed grain, which its cloud surrounds
            x1 = x1 + n @ (s * grain2 / np.maximum(self.cloud_radius**2 + grain2, 1e-12)) * coupler_supply(x) ** 2
            r2 = r2 + n @ (s**2 * grain2) * e**2
            r3 = r3 + n @ (s**3 * grain2) * e**3
            r1 = r1 + n @ (s**2 * np.sqrt(s / math.pi)) * e**2  # as each size counts in the variance
        order = np.argsort(s1)
        order = order[s1[order] > 1e-6 * self.capacity]
        if not order.size:
            return
        s1, s2, s3, r1, r2 = s1[order], s2[order], s3[order], r1[order], r2[order]
        self.third_lam = s1
        self.third = s3 * s1 / s2**2
        self.third_radius = float(np.interp(0.5 * s1[-1], s1, r1 / s2)) * math.sqrt(self.covering)
        if self.is_dye:
            self.reach = np.sqrt(self.cloud_radius**2 + r2 / s2)
            self.third_reach = np.sqrt(self.cloud_radius**2 + r3[order] / s3)
            self.reach_span = float(self.reach.min()), float(self.reach.max())
            self.cloud_q = s1 * self.covering / LN10
            self.cloud_amount = x1[order] / s1 / LN10
        elif self.kappa_lam.size > 1:  # mean distance in the covariance ÷ that of a single disc
            self.noise_radius = float(np.interp(0.5 * s1[-1] * self.covering, self.kappa_lam, self.kappa_m1)) / (128.0 / (45.0 * math.pi))

    def third_moment(self, lam: np.ndarray, lam2: np.ndarray, cover: np.ndarray, side_um: float) -> np.ndarray | float:
        """Third central moment over a square pixel: of −ln T for silver, of the coverage ``lam`` for dye.  Always the denser side."""
        if self.third_lam.size < 2:
            return 0.0
        c = self.covering if self.by_rate else np.maximum(cover, 1e-12)
        lam = np.maximum(lam, 1e-12)
        third = interp(lam / c, self.third_lam, self.third) * np.square(_exact(lam2)) / lam
        if not self.is_dye:
            third = third * (interp(lam, self.kappa_lam, self.skew_gain) if self.kappa_lam.size > 1 else 1.0)
        if self.is_dye:
            r = np.linspace(self.third_reach.min(), self.third_reach.max(), 9)
            part = interp(interp(lam / c, self.third_lam, self.third_reach), r, [aperture_third(v, side_um) for v in r])
        else:
            part = aperture_third(self.third_radius, side_um)
        return third * part / side_um**4

    def amount_in_cloud(self, amount: np.ndarray, side_um: float | None = None) -> np.ndarray:
        """Density one cloud adds where it lies.  ``side_um``: only the part that varies inside a pixel of that size."""
        if self.cloud_q.size < 2:
            return np.zeros_like(np.asarray(amount, np.float32))
        inside = 1.0
        if side_um is not None:  # the rest is the pixel-to-pixel noise
            inside -= min(1.0, cloud_aperture(self.cloud, side_um) * math.pi * self.cloud**2 / side_um**2)
        return (interp(amount, self.cloud_q, self.cloud_amount) * inside).astype(np.float32)

    def _build_kappa(self) -> None:
        """κ(Λ) along the neutral axis: exact covariance integral / a_eff·F(Λ)."""
        if not self.pops:
            return
        lams, ks, m1s, m2s = [], [], [], []
        for lh in np.linspace(-6.0, 3.0, 46):
            phis = [float(v[0]) for v in neutral_phi(self, np.array([10.0**lh]))]
            exact, lam, lam2, m1, m2 = covariance_integral(
                self.pops, phis, self.covering, self.reversal, moments=True, opacity=self.opacity,
                activity=self.activity)
            if lam <= 1e-6:
                continue
            approx = lam2 / lam * float(boolean_f(np.array([self.opacity**2 * lam]))[0])
            lams.append(lam)
            ks.append(exact / approx if approx > 0 else 1.0)
            m1s.append(m1)
            m2s.append(m2)
        if lams:
            order = np.argsort(lams)
            self.kappa_lam = np.asarray(lams)[order]
            self.kappa = np.asarray(ks)[order]
            self.kappa_m1 = np.asarray(m1s)[order]
            self.kappa_m2 = np.asarray(m2s)[order]
            # Grains of mixed sizes hide each other less than equal ones do.  The variance tells how much:
            # the coverage of equal grains whose overlap raises it as much counts for the third moment
            o2 = self.opacity**2
            u = np.linspace(1e-3, 40.0, 4001)
            raised = self.kappa * boolean_f(o2 * self.kappa_lam) / np.maximum(o2 * self.kappa_lam, 1e-12)
            equal = np.interp(raised, boolean_f(u) / u, u) / o2
            self.skew_gain = self.opacity**3 * boolean_skew(equal, self.opacity)

    def aperture(self, lam: np.ndarray, side_um: float) -> np.ndarray | float:
        """Finite-pixel correction of the grain-level variance (1 for large pixels)."""
        if self.kappa_lam.size <= 1:
            return 1.0
        m1 = interp(lam, self.kappa_lam, self.kappa_m1)
        m2 = interp(lam, self.kappa_lam, self.kappa_m2)
        return aperture_factor(m1, m2, side_um)

    def _kappa(self, lam: np.ndarray) -> np.ndarray | float:
        return interp(lam, self.kappa_lam, self.kappa) if self.kappa_lam.size > 1 else 1.0

    def local_g(self, x: np.ndarray) -> np.ndarray:
        """Grain variance density without a_eff/A: e^{−2ox}·F(o²x)·κ(x) at local coverage x."""
        x = np.asarray(x, np.float64)
        o = self.opacity
        return np.exp(-2.0 * o * x) * boolean_f(o * o * x) * self._kappa(x)

    def lam_eff(self, lam: np.ndarray) -> np.ndarray:
        """−ln E[T] over a large area: opacity × coverage, lowered by clumping.

        Dye amounts simply add, whatever the clumping.
        """
        if self.is_dye:
            return np.asarray(lam, np.float64)
        ol = self.opacity * np.asarray(lam, np.float64)
        return self.clump.lam_eff(ol) if self.clump is not None else ol

    def mean_t(self, lam: np.ndarray) -> np.ndarray:
        return np.exp(-self.lam_eff(lam))

    def variance(self, lam: np.ndarray, lam2: np.ndarray, area_px: float) -> np.ndarray:
        """Var of the transmittance averaged over a square aperture of ``area_px`` µm².

        Unclumped: the exact Boolean-model variance (size-dispersion corrected).
        Clumped: the grain-level variance averaged over the clump cover, plus
        the clump-level term (see ``clump.py``).
        """
        side = math.sqrt(max(area_px, 1e-12))
        if self.clump is None:
            return pixel_variance(lam, lam2, area_px, self._kappa(lam) * self.aperture(lam, side), self.opacity)
        grain, clump = self.variance_parts(lam, lam2, area_px)
        et = self.mean_t(np.asarray(lam, np.float64))
        return np.minimum(grain + clump, et * (1.0 - et))

    def _dye_aperture(self, lam: np.ndarray, side: float) -> np.ndarray | float:
        """``cloud_aperture`` for the clouds that make the noise: big grains have big ones, and develop first."""
        if self.reach.size < 2:
            return cloud_aperture(self.cloud, side)
        r = np.linspace(self.reach.min(), self.reach.max(), 9)
        return interp(interp(lam / max(self.covering, 1e-12), self.third_lam, self.reach), r, [cloud_aperture(v, side) for v in r])

    def far_share(self, lam: np.ndarray) -> np.ndarray:
        """0 where the noise reaches as little as anywhere on the tone scale, 1 where it reaches furthest."""
        lo, hi = self.reach_span
        return interp(lam / max(self.covering, 1e-12), self.third_lam, (self.reach - lo) / max(hi - lo, 1e-9))

    def amount_variance(self, lam: np.ndarray, lam2: np.ndarray, area_px: float) -> tuple[np.ndarray, np.ndarray]:
        """(grain, clump) variance of the mean dye amount over a square aperture."""
        side = math.sqrt(max(area_px, 1e-12))
        lam64 = _exact(lam)
        grain = _exact(lam2) * self._dye_aperture(lam64, side) / max(area_px, 1e-12)
        clump = np.zeros_like(lam64)
        if self.clump is not None:
            cl = self.clump
            clump = (cl.f * lam64) ** 2 / (cl.lp * area_px) * cloud_aperture(cl.radius_eff, side)
        return grain / LN10**2, clump / LN10**2

    def picture_statistics(self, lam: np.ndarray, lam2: np.ndarray, cover: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(variance, third moment, both of the dye amount in a pixel, ``far_share``) of a dye layer over a picture, in one pass.

        None where the layer has no such tables: then ``amount_variance`` and the others have to do."""
        if self.reach.size < 2 or self.third_lam.size < 2 or self.by_rate or np.shape(cover) != lam.shape:
            return None
        lo, hi = self.reach_span
        rows = [self.reach, self.third, self.third_reach, (self.reach - lo) / max(hi - lo, 1e-9)]
        parts = [table(self.third_lam, r) for r in rows]
        spans = [(float(r.min()), float(r.max())) for r in (self.reach, self.third_reach)]
        ap = np.array([[f(v, side) for v in np.linspace(*s, 9)] for f, s in zip((cloud_aperture, aperture_third), spans, strict=True)], np.float32)
        area, cl = side * side, self.clump
        clump = cl.f**2 / (cl.lp * area) * cloud_aperture(cl.radius_eff, side) / LN10**2 if cl is not None else 0.0
        out = [np.empty(lam.shape, np.float32) for _ in range(3)]
        dye_statistics(*(np.ascontiguousarray(a, np.float32).reshape(-1) for a in (lam, lam2, cover)), np.float32(max(self.covering, 1e-12)),
                       parts[0][0], np.stack([p[1] for p in parts]), np.stack([p[2] for p in parts]),
                       np.array([s[0] for s in spans], np.float32), np.array([8.0 / max(s[1] - s[0], 1e-9) for s in spans], np.float32),
                       ap, np.float32(1.0 / area / LN10**2), np.float32(clump), np.float32(1.0 / side**4 / LN10**3),
                       *(o.reshape(-1) for o in out))
        return tuple(out)

    def variance_parts(self, lam: np.ndarray, lam2: np.ndarray, area_px: float) -> tuple[np.ndarray, np.ndarray]:
        """(grain-level, clump-level) variance over a square aperture of ``area_px`` µm²."""
        side = math.sqrt(max(area_px, 1e-12))
        lam64 = np.asarray(lam, np.float64)
        if self.clump is None:
            return (pixel_variance(lam, lam2, area_px, self._kappa(lam) * self.aperture(lam, side), self.opacity),
                    np.zeros_like(lam64))
        a_eff = np.where(lam64 > 1e-12, np.asarray(lam2, np.float64) / np.maximum(lam64, 1e-12), 0.0)
        grain = a_eff / max(area_px, 1e-12) * self.clump.mixture(lam64, self.local_g) * self.aperture(lam64, side)
        et = self.mean_t(lam64)
        clump = et * et * self.clump.aperture_g(side)(self.clump.beta(self.opacity * lam64))
        return grain, clump

    def limited(self, p: PopulationModel) -> bool:
        return self.is_dye and p.dye_limit > 0 and self.full_covering > 0

    def run_out(self, p: PopulationModel, wanted: np.ndarray) -> np.ndarray:
        """Dye that these grains would form with couplers to spare (as coverage) ÷ the most that their couplers can form.

        The fast grains of a colour film lie among few couplers.  Where those are used up, more developed
        grains add neither dye nor noise, so that the grain of a negative is finest in its dense parts.
        """
        return p.dye_limit / (self.full_covering * p.per_um2 * p.mean_silver) * wanted

    def developed_fraction(self, phis: Sequence[np.ndarray]) -> np.ndarray:
        """Share of the layer's silver developed (0..1), before inhibition.  Reversal: by the first developer."""
        if self.by_rate:
            image = sum(lut(phi, self.activity)[0] for lut, phi in zip(self.luts, phis, strict=True)) / max(self.capacity, 1e-12)
            return 1.0 - image if self.reversal else image
        lam = sum(lut(phi)[0] for lut, phi in zip(self.luts, phis, strict=True))
        return lam / max(self.capacity, 1e-12)

    def tone_factor(self, fraction: np.ndarray) -> np.ndarray | float:
        """Factor on the covering factor that makes the layer follow a published curve."""
        if self.match is None:
            return 1.0
        return interp(fraction, self.match.fraction, self.match.factor).astype(np.float32)

    def coverage(self, phis: Sequence[np.ndarray], local: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """(Λ, Λ2) for per-population photon densities and a field of the covering factor (``by_rate``: of the activity)."""
        lam = 0.0
        lam2 = 0.0
        c = np.asarray(self.covering if self.by_rate else local, np.float32)
        if not self.by_rate and c.ndim == 2 and all(p.dtype == np.float32 and p.shape == c.shape for p in phis):
            return picture_coverage(phis, self.luts, [self.run_out(p, 1.0) if self.limited(p) else 0.0 for p in self.pops], c)
        for p, lut, phi in zip(self.pops, self.luts, phis, strict=True):
            m1, m2 = lut(phi, local) if self.by_rate else lut(phi)
            if self.limited(p):
                x = self.run_out(p, m1 * c)
                m1, m2 = m1 * coupler_supply(x), m2 * np.exp(-2.0 * x)
            lam = lam + m1
            lam2 = lam2 + m2
        return np.asarray(lam * c, np.float32), np.asarray(lam2 * c * c, np.float32)


def _exact(a: np.ndarray) -> np.ndarray:
    """In double precision, apart from pictures, which stay in single."""
    a = np.asarray(a)
    return a if a.ndim >= 2 and a.dtype == np.float32 else a.astype(np.float64)


def covering_factor(
    max_density: float, pops: list[PopulationModel], clump: ClumpModel | None = None, opacity: float = 1.0,
    dye: bool = False,
) -> tuple[float, str]:
    """c0 such that every grain developed (P = 1) gives ``max_density``.

    Dye amounts add up, so ``dye`` ignores opacity and clumping.

    Solved in opacity × coverage (what sets density), then divided by the
    opacity: semi-transparent silver must cover more area.
    """
    if dye:
        clump, opacity = None, 1.0
    cap = sum(p.per_um2 * p.mean_silver * (coupler_supply(p.dye_limit) if dye else 1.0) for p in pops) * max(opacity, 1e-6)
    if cap <= 0:
        return 0.0, "layer has no grains"
    target = max_density * LN10
    if clump is not None:
        lam = clump.lam_for_eff(target)
        if not math.isfinite(lam):
            reach = clump.m / LN10
            return clump.lam_for_eff(0.999 * clump.m) / cap, (
                f"max density {max_density:g} is out of reach with every grain clumped: at most D {reach:.2f} "
                "(clumps leave gaps). Lower the clumped fraction or use more, smaller clumps")
        target = lam
    return target / cap, ""


def developed_radius(pops: list[PopulationModel], covering: float) -> float:
    """Area-weighted radius (µm) of developed grains at covering factor ``covering``."""
    num = den = 0.0
    for p in pops:
        wa = p.per_um2 * p.w * p.silver
        num += float((wa * np.sqrt(max(covering, 0.0) * p.silver / math.pi)).sum())
        den += float(wa.sum())
    return num / den if den > 0 else 0.0


def is_dye(lay: EmulsionLayer) -> bool:
    return lay.dye.forms != "silver"


def layer_opacity(lay: EmulsionLayer) -> float:
    return 1.0 if is_dye(lay) else 1.0 - float(lay.dye.grain_transmittance)


def dye_spectra(lay: EmulsionLayer, grid: SpectralGrid, roots: Sequence[Path]) -> DyeSpectra | None:
    if not is_dye(lay):
        return None

    def curve(c) -> np.ndarray:
        return np.maximum(spectral.evaluate(c.model_dump(by_alias=True), grid, roots), 0.0)

    mc = lay.dye.masking_coupler
    mask = curve(mc.spectral_density) * mc.density if mc is not None else np.zeros(grid.count)
    return DyeSpectra(curve(lay.dye.spectral_density), mask, lay.dye.max_density)


def clump_model(lay: EmulsionLayer, pops: list[PopulationModel], max_density: float | None = None) -> ClumpModel | None:
    """Clump model; the grain radius it needs depends on c0, which depends on it: two passes."""
    cl = lay.grain.clumping
    total = sum(p.per_um2 for p in pops)
    model = ClumpModel.from_schema(cl, total)
    if model is None:
        return None
    c0, _ = covering_factor(lay.dye.max_density if max_density is None else max_density, pops, model, layer_opacity(lay),
                            is_dye(lay))
    r = developed_radius(pops, c0)
    if is_dye(lay):
        r = math.hypot(r, lay.dye.cloud_radius_um)
    return ClumpModel.from_schema(cl, total, r)


TABULAR_DEFAULT_ASPECT = 8.0


def grain_thickness(layer: EmulsionLayer, pop) -> float:
    """Shared thickness (µm) of a tabular population, or 0 for cubic grains.

    The population's own aspect ratio makes it tabular; otherwise the layer's
    shape decides.  Thickness = mean diameter ÷ aspect ratio.
    """
    ar = getattr(pop, "aspect_ratio", None)
    if ar is None and layer.grain.shape == "tabular":
        ar = layer.grain.aspect_ratio or TABULAR_DEFAULT_ASPECT
    return float(pop.mean_diameter_um) / float(ar) if ar is not None else 0.0


def population_models(
    layer: EmulsionLayer,
    filt_above: np.ndarray,
    grid: SpectralGrid,
    roots: Sequence[Path],
    ld: LayerDevelopment,
    populations=None,
    filt_return: np.ndarray | None = None,
    balance: str = "daylight",
    lens_filter: str = "none",
) -> list[PopulationModel]:
    """``filt_return``: transmittance for light coming back from the base (None = as ``filt_above``).

    Infrared passes every layer; only the filter on the lens holds it back.
    """
    light = None if balance == "daylight" else colour.photons(colour.blackbody(BALANCE_K[balance], grid), grid)
    layer_sens = spectral.sensitivity(layer.sensitivity.model_dump(by_alias=True), grid, roots)
    out = []
    for p in populations if populations is not None else layer.grain.populations:
        if p.sensitivity is not None:
            s = spectral.sensitivity(p.sensitivity.model_dump(by_alias=True), grid, roots)
        else:
            s = layer_sens
        beyond = infrared.sensitivity((p.sensitivity or layer.sensitivity).infrared, grid)
        if beyond is not None:
            beyond = beyond * infrared.transmittance(lens_filter, infrared.beyond(grid))
        w, t_blue, t_red = exposure_weights(s * filt_above, grid)
        hal = (w, t_blue, t_red) if filt_return is None else exposure_weights(s * filt_return, grid)
        out.append(
            PopulationModel(
                id=p.id,
                per_um2=p.per_um2,
                mean_d=p.mean_diameter_um,
                thickness=grain_thickness(layer, p),
                log_sigma=p.log_sigma,
                qe=p.quantum_efficiency,
                k=p.hits_to_develop * ld.threshold_scale,
                fog=min(1.0, layer.grain.fog_probability * ld.fog_scale),
                weights=w,
                tail_blue=t_blue,
                tail_red=t_red,
                hal_weights=hal[0],
                hal_tail_blue=hal[1],
                hal_tail_red=hal[2],
                balanced_weight=None if light is None else float((light * s * filt_above).sum()),
                sens=s * filt_above,
                hal_sens=s * (filt_above if filt_return is None else filt_return),
                infrared=beyond,
                infrared_weight=0.0 if beyond is None else float((infrared.photons(grid) * beyond).sum()),
                dye_limit=p.dye_limit,
            )
        )
    return out


def stack_transmittances(stock: Stock, grid: SpectralGrid, roots: Sequence[Path] = ()) -> dict[str, np.ndarray]:
    """Transmittance of every layer that absorbs: filters, and emulsions with the accurate light path."""
    out = {}
    for lay in stock.layers:
        if lay.role == "filter":
            out[lay.id] = np.clip(spectral.evaluate(lay.transmittance.model_dump(by_alias=True), grid, roots), 0.0, None)
        elif isinstance(lay, EmulsionLayer) and stock.optics.light_path:
            own = spectral.sensitivity(lay.sensitivity.model_dump(by_alias=True), grid, roots)
            pops = lay.grain.populations
            if any(p.sensitivity is not None for p in pops):  # mixed emulsion: by projected grain area
                area = [p.per_um2 * p.mean_diameter_um**2 for p in pops]
                own = sum(a * (own if p.sensitivity is None else spectral.sensitivity(p.sensitivity.model_dump(by_alias=True), grid, roots))
                          for a, p in zip(area, pops, strict=True)) / sum(area)
            out[lay.id] = spectral.emulsion_transmittance(own, lay.absorptance)
    return out


def light_above(stock: Stock, grid: SpectralGrid, roots: Sequence[Path] = ()) -> dict[str, np.ndarray]:
    """Per emulsion layer: the share of the light that gets to it.

    With ``through_base`` the light comes from the other side, and passes the
    coloured masking couplers too.  (The right way round, all they could take is
    blue light that the layers below don't record; sensitivities from a datasheet contain that.)
    """
    t = stack_transmittances(stock, grid, roots)
    above, out = infrared.transmittance(stock.lens_filter, grid.wavelengths), {}
    if stock.screen is not None and stock.screen.elements:
        above = above * screen.average(stock.screen, grid, roots)
    layers = stock.layers
    if stock.optics.through_base:
        layers = layers[::-1]
        for lay in layers:
            if isinstance(lay, EmulsionLayer) and lay.dye.masking_coupler is not None:
                c = lay.dye.masking_coupler
                mask = 10.0 ** (-c.density * np.maximum(spectral.evaluate(c.spectral_density.model_dump(by_alias=True), grid, roots), 0.0))
                t[lay.id] = t.get(lay.id, 1.0) * mask
    for lay in layers:
        if isinstance(lay, EmulsionLayer):
            out[lay.id] = above
        if lay.id in t:
            above = above * t[lay.id]
    return out


def return_transmittance(stock: Stock, grid: SpectralGrid, roots: Sequence[Path] = ()) -> dict[str, np.ndarray]:
    """Per emulsion layer: what the layers do to light coming back from the base.

    All filters on the way down, then the filters and emulsions below the
    layer on the way up.  1 for a single layer without filters.
    """
    filt = {
        lay.id: np.clip(spectral.evaluate(lay.transmittance.model_dump(by_alias=True), grid, roots), 0.0, None)
        for lay in stock.layers if lay.role == "filter"
    }
    down = np.prod(list(filt.values()), axis=0) if filt else np.ones(grid.count)
    down = down * infrared.transmittance(stock.lens_filter, grid.wavelengths)
    if stock.optics.light_path:
        return _return_absorbed(stock, grid, roots)
    share = return_share(stock)
    out: dict[str, np.ndarray] = {}
    up = np.ones(grid.count)
    for lay in reversed(stock.layers):
        if lay.role == "filter":
            up = up * filt[lay.id]
        elif lay.role == "emulsion":
            out[lay.id] = down * up * share[lay.id]
    return out


def _return_absorbed(stock: Stock, grid: SpectralGrid, roots: Sequence[Path]) -> dict[str, np.ndarray]:
    """``return_transmittance`` with the accurate light path."""
    t = stack_transmittances(stock, grid, roots)
    down = np.prod(list(t.values()), axis=0) if t else np.ones(grid.count)
    if stock.base.halation.mode == "explicit":
        # its strength is already the share of the light that comes back: keep only the colour
        ph = colour.illuminant_photons(grid) * ((grid.wavelengths >= 400) & (grid.wavelengths <= 700))
        down = down * ph.sum() / max(float((ph * down).sum()), 1e-12)
    down = down * infrared.transmittance(stock.lens_filter, grid.wavelengths)
    up, out = np.ones(grid.count), {}
    for lay in reversed(stock.layers):
        if isinstance(lay, EmulsionLayer):
            out[lay.id] = down * up
        if lay.id in t:
            up = up * t[lay.id]
    return out


def build_layers(
    stock: Stock,
    dev: Development,
    roots: Sequence[Path] = (),
    grid: SpectralGrid | None = None,
    fitted: dict[str, list] | None = None,
    self_inhibition: dict[str, SelfInhibition] | None = None,
    published: PublishedDevelopment | None = None,
    matches: dict[str, object] | None = None,
) -> list[LayerModel]:
    """One LayerModel per emulsion layer, top to bottom.

    ``fitted`` maps layer id → replacement populations (response target mode).
    ``self_inhibition`` maps layer id → same-layer inhibition
    (exhaustion + same-layer DIR).  ``max_density`` is the D-max of the
    *developed* film, so the covering factor is raised by exp(inhibition) to
    cancel the inhibition a uniform, fully developed area gets.  In reversal (and for slide film developed as a negative) it
    is the D-max of film that no light and no first developer has touched.
    ``published``: curves the (single) emulsion layer follows, from ``published.find``.
    ``matches``: layer id → how it follows them, if that is already known.
    """
    grid = grid or spectral_grid()
    all_above = light_above(stock, grid, roots)
    returning = return_transmittance(stock, grid, roots)
    out = []
    for lay in stock.layers:
        if not isinstance(lay, EmulsionLayer):
            continue
        above = all_above[lay.id]
        ld = layer_development(dev, lay.id, cross_processed(stock, dev), "paper" if stock.kind == "paper" else lay.dye.forms)
        pops_src = (fitted or {}).get(lay.id)
        # c0 from standard development; the development's covering scale on top
        std = LayerDevelopment(1.0, 1.0, 1.0, False)
        std_pops = population_models(lay, above, grid, roots, std, pops_src, balance=stock.balance, lens_filter=stock.lens_filter)
        clump = clump_model(lay, std_pops)
        c0, note = covering_factor(lay.dye.max_density, std_pops, clump, layer_opacity(lay), is_dye(lay))
        full = c0  # max_density, before the room that is added for inhibition
        inhibition = (self_inhibition or {}).get(lay.id) or SelfInhibition()
        if not ld.by_rate:
            c0 *= math.exp(inhibition(1.0))
        matched = None
        if published is not None:
            matched = matches.get(lay.id) if matches is not None else match_published(stock, dev, published, std_pops, c0, inhibition, clump, layer_opacity(lay))
            if matched is not None:
                ld = matched.development
        pops = population_models(lay, above, grid, roots, ld, pops_src, returning[lay.id], stock.balance, stock.lens_filter)
        spectra = dye_spectra(lay, grid, roots)
        if spectra is not None and not spectra.dye.any():
            note = note or "the dye has no spectral density, so it is invisible"
        m = LayerModel(
            id=lay.id,
            label=lay.label,
            dye=lay.dye.forms,
            max_density=lay.dye.max_density,
            covering=c0 * ld.covering_scale,
            capacity=sum(p.per_um2 * p.mean_silver for p in pops),
            reversal=ld.reversal,
            pops=pops,
            full_covering=full * ld.dye_scale,
            notes=[note] if note else [],
            clump=clump,
            opacity=layer_opacity(lay),
            spectra=spectra,
            match=matched,
            activity=ld.activity,
            by_rate=ld.by_rate,
        )
        if spectra is not None:
            m.cloud_radius = lay.dye.cloud_radius_um
            m.cloud = math.hypot(lay.dye.cloud_radius_um, developed_radius(pops, m.covering))
        m.build_luts()
        out.append(m)
    return out


def neutral_phi(model: LayerModel, h_lux_s: np.ndarray) -> list[np.ndarray]:
    """Per-population φ for a neutral (grey) exposure of ``h_lux_s``."""
    h = np.asarray(h_lux_s, np.float64)
    return [np.maximum(h * p.neutral_weight, 0.0) for p in model.pops]


def speed_iso(h_m: float) -> float:
    return 0.8 / h_m if h_m > 0 and math.isfinite(h_m) else float("nan")
