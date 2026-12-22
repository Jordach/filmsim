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

TODO(physics): emulsion layers above also absorb light (their own
sensitivity).  Only filter transmittances are multiplied here, as the spectral
overview does; how much each layer absorbs is not in the schema.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import spectral
from ..schema.models import Development, EmulsionLayer, PublishedDevelopment, Stock
from ..settings import SpectralGrid, spectral_grid
from . import colour, upsample
from .clump import ClumpModel
from .develop import LayerDevelopment, layer_development
from .dye import DyeSpectra, cloud_aperture
from .grain import (
    LN10,
    MomentLUT,
    PopulationModel,
    aperture_factor,
    boolean_f,
    covariance_integral,
    pixel_variance,
)
from .optics import return_share
from .published import Match
from .published import match as match_published

MID_GREY = 0.18
MID_GREY_H_ISO = 8.0  # lux·s × iso at metered mid-grey


def white_exposure(box_iso: float, exposure_offset_ev: float = 0.0, push_scale: float = 1.0) -> float:
    """lux·s at the film for linear camera value 1.0."""
    return MID_GREY_H_ISO / box_iso / MID_GREY * 2.0**exposure_offset_ev * push_scale


def exposure_weights(sens_eff: np.ndarray, grid: SpectralGrid) -> tuple[np.ndarray, float, float]:
    """(w (3,), t_blue, t_red): linear sRGB → effective photons/µm² per lux·s of white.

    ``w`` covers the visible range, where the upsampling is linear.  The tails
    contribute ``t · r_tail`` with the clamped per-pixel tail reflectance.
    """
    tl = upsample.tails(grid)
    ph = colour.illuminant_photons(grid) * sens_eff
    inner = ~(tl.blue | tl.red)
    w = (ph[inner, None] * upsample.basis(grid)[inner]).sum(axis=0)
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
    luts: list[MomentLUT] = field(default_factory=list)
    kappa_lam: np.ndarray = field(default_factory=lambda: np.zeros(1))
    kappa: np.ndarray = field(default_factory=lambda: np.ones(1))
    kappa_m1: np.ndarray = field(default_factory=lambda: np.zeros(1))
    kappa_m2: np.ndarray = field(default_factory=lambda: np.zeros(1))
    notes: list[str] = field(default_factory=list)
    clump: ClumpModel | None = None
    opacity: float = 1.0  # 1 − grain transmittance
    spectra: DyeSpectra | None = None  # dye layers; None = silver
    cloud_radius: float = 0.0  # µm, from the preset
    cloud: float = 0.0  # µm, cloud radius including the developed grain
    match: Match | None = None  # published curve this layer follows

    @property
    def is_dye(self) -> bool:
        return self.spectra is not None

    def build_luts(self) -> None:
        self.luts = [MomentLUT.build(p, self.reversal) for p in self.pops]
        if not self.is_dye:
            self._build_kappa()

    def _build_kappa(self) -> None:
        """κ(Λ) along the neutral axis: exact covariance integral / a_eff·F(Λ)."""
        if not self.pops:
            return
        lams, ks, m1s, m2s = [], [], [], []
        for lh in np.linspace(-6.0, 3.0, 46):
            phis = [float(v[0]) for v in neutral_phi(self, np.array([10.0**lh]))]
            exact, lam, lam2, m1, m2 = covariance_integral(
                self.pops, phis, self.covering, self.reversal, moments=True, opacity=self.opacity)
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

    def aperture(self, lam: np.ndarray, side_um: float) -> np.ndarray | float:
        """Finite-pixel correction of the grain-level variance (1 for large pixels)."""
        if self.kappa_lam.size <= 1:
            return 1.0
        m1 = np.interp(lam, self.kappa_lam, self.kappa_m1)
        m2 = np.interp(lam, self.kappa_lam, self.kappa_m2)
        return aperture_factor(m1, m2, side_um)

    def _kappa(self, lam: np.ndarray) -> np.ndarray | float:
        return np.interp(lam, self.kappa_lam, self.kappa) if self.kappa_lam.size > 1 else 1.0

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

    def amount_variance(self, lam: np.ndarray, lam2: np.ndarray, area_px: float) -> tuple[np.ndarray, np.ndarray]:
        """(grain, clump) variance of the mean dye amount over a square aperture."""
        side = math.sqrt(max(area_px, 1e-12))
        lam64 = np.asarray(lam, np.float64)
        grain = np.asarray(lam2, np.float64) * cloud_aperture(self.cloud, side) / max(area_px, 1e-12)
        clump = np.zeros_like(lam64)
        if self.clump is not None:
            cl = self.clump
            clump = (cl.f * lam64) ** 2 / (cl.lp * area_px) * cloud_aperture(cl.radius_eff, side)
        return grain / LN10**2, clump / LN10**2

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

    def developed_fraction(self, phis: Sequence[np.ndarray]) -> np.ndarray:
        """Fraction of the layer's crystal area developed (0..1), before inhibition."""
        lam, _ = self.coverage(phis, 1.0)
        return lam / max(self.capacity, 1e-12)

    def tone_factor(self, fraction: np.ndarray) -> np.ndarray | float:
        """Factor on the covering factor that makes the layer follow a published curve."""
        if self.match is None:
            return 1.0
        return np.interp(fraction, self.match.fraction, self.match.factor).astype(np.float32)

    def coverage(self, phis: Sequence[np.ndarray], cover: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """(Λ, Λ2) for per-population photon densities and a covering-factor field."""
        lam = 0.0
        lam2 = 0.0
        for lut, phi in zip(self.luts, phis, strict=True):
            m1, m2 = lut(phi)
            lam = lam + m1
            lam2 = lam2 + m2
        c = np.asarray(cover, np.float32)
        return np.asarray(lam * c, np.float32), np.asarray(lam2 * c * c, np.float32)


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
    cap = sum(p.per_um2 * p.mean_silver for p in pops) * max(opacity, 1e-6)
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
) -> list[PopulationModel]:
    """``filt_return``: transmittance for light coming back from the base (None = as ``filt_above``)."""
    layer_sens = spectral.sensitivity(layer.sensitivity.model_dump(by_alias=True), grid, roots)
    out = []
    for p in populations if populations is not None else layer.grain.populations:
        if p.sensitivity is not None:
            s = spectral.sensitivity(p.sensitivity.model_dump(by_alias=True), grid, roots)
        else:
            s = layer_sens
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
            )
        )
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
    share = return_share(stock)
    out: dict[str, np.ndarray] = {}
    up = np.ones(grid.count)
    for lay in reversed(stock.layers):
        if lay.role == "filter":
            up = up * filt[lay.id]
        elif lay.role == "emulsion":
            out[lay.id] = down * up * share[lay.id]
    return out


def build_layers(
    stock: Stock,
    dev: Development,
    roots: Sequence[Path] = (),
    grid: SpectralGrid | None = None,
    fitted: dict[str, list] | None = None,
    self_inhibition: dict[str, float] | None = None,
    published: PublishedDevelopment | None = None,
) -> list[LayerModel]:
    """One LayerModel per emulsion layer, top to bottom.

    ``fitted`` maps layer id → replacement populations (response target mode).
    ``self_inhibition`` maps layer id → total same-layer inhibitor strength
    (exhaustion + same-layer DIR).  ``max_density`` is the D-max of the
    *developed* film, so the covering factor is raised by exp(strength) to
    cancel the inhibition a uniform, fully developed area gets.
    ``published``: curves the (single) emulsion layer follows, from ``published.find``.
    """
    grid = grid or spectral_grid()
    above = np.ones(grid.count)
    returning = return_transmittance(stock, grid, roots)
    out = []
    for lay in stock.layers:
        if lay.role == "filter":
            above = above * np.clip(spectral.evaluate(lay.transmittance.model_dump(by_alias=True), grid, roots), 0.0, None)
            continue
        if not isinstance(lay, EmulsionLayer):
            continue
        ld = layer_development(dev, lay.id)
        pops_src = (fitted or {}).get(lay.id)
        # c0 from standard development; the development's covering scale on top
        std = LayerDevelopment(1.0, 1.0, 1.0, False)
        std_pops = population_models(lay, above, grid, roots, std, pops_src)
        clump = clump_model(lay, std_pops)
        c0, note = covering_factor(lay.dye.max_density, std_pops, clump, layer_opacity(lay), is_dye(lay))
        inhibition = (self_inhibition or {}).get(lay.id, 0.0)
        c0 *= math.exp(inhibition)
        matched = None
        if published is not None:
            matched = match_published(stock, dev, published, std_pops, c0, inhibition, clump, layer_opacity(lay))
            if matched is not None:
                ld = matched.development
        pops = population_models(lay, above, grid, roots, ld, pops_src, returning[lay.id])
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
            notes=[note] if note else [],
            clump=clump,
            opacity=layer_opacity(lay),
            spectra=spectra,
            match=matched,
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
