"""Film pipeline core: exposure → development → grain → transmittance.

Headless and renderer-agnostic.  ``render/physical.py`` wraps it in the
Renderer protocol, and ``calibrate.py`` drives it with step wedges.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import spectral
from ..render.imageops import gaussian_blur
from ..schema.models import Development, EmulsionLayer, Stock
from ..settings import spectral_grid
from . import colour, mc, upsample
from .clump import explicit_needed
from .develop import InhibitionSource, inhibition_factor, inhibition_sources
from .emulsion import LayerModel, build_layers, neutral_phi
from .fit import fit_layer
from .grain import LN10
from .rng import normal_field
from .scan import ReferenceCurve

REF_LOG_H = np.linspace(-5.0, 2.0, 351)


@dataclass
class FilmModel:
    stock: Stock
    development: Development
    layers: list[LayerModel]
    inhibition: list[InhibitionSource]
    notes: list[str] = field(default_factory=list)
    filter_density: float = 0.0

    @property
    def base_density(self) -> float:
        """Clear-film density: the base plus filters that stay after processing."""
        return self.stock.base.base_density + self.filter_density

    def index(self, layer_id: str) -> int | None:
        for i, m in enumerate(self.layers):
            if m.id == layer_id:
                return i
        return None


_PREP_CACHE: dict[str, FilmModel] = {}


def prepare(stock: Stock, dev: Development, roots: Sequence[Path] = ()) -> FilmModel:
    """Build (and cache) the film model for a resolved stock + development."""
    key = json.dumps([stock.model_dump(mode="json", by_alias=True), dev.model_dump(mode="json", by_alias=True), [str(r) for r in roots]])
    hit = _PREP_CACHE.get(key)
    if hit is not None:
        return hit
    grid = spectral_grid()
    notes: list[str] = []
    fitted: dict[str, list] = {}
    above = np.ones(grid.count)
    kept = np.ones(grid.count)
    for lay in stock.layers:
        if lay.role == "filter":
            t = np.clip(spectral.evaluate(lay.transmittance.model_dump(by_alias=True), grid, roots), 0.0, None)
            above = above * t
            if not lay.removed_in_processing:
                kept = kept * t
        elif isinstance(lay, EmulsionLayer) and lay.response.mode == "target":
            pops, rms = fit_layer(lay, above, grid, roots)
            fitted[lay.id] = pops
            if math.isfinite(rms):
                notes.append(f"{lay.id}: populations fitted to target (RMS ΔD {rms:.3f})")
    inhib = inhibition_sources(stock, dev)
    self_inhib: dict[str, float] = {}
    for src in inhib:
        if src.source == src.target:
            self_inhib[src.target] = self_inhib.get(src.target, 0.0) + src.strength
    layers = build_layers(stock, dev, roots, grid, fitted, self_inhib)
    for m in layers:
        notes.extend(f"{m.id}: {n}" for n in m.notes)
    # The B&W scan is monochrome, so a coloured filter counts by its visual density.
    # TODO(Phase 3): per channel, against the scanner's spectral response.
    vis = colour.illuminant(grid) * colour.cmf(grid)[1]
    filter_density = -math.log10(max(float((kept * vis).sum() / vis.sum()), 1e-6))
    fm = FilmModel(stock, dev, layers, inhib, notes, filter_density)
    if len(_PREP_CACHE) > 16:
        _PREP_CACHE.clear()
    _PREP_CACHE[key] = fm
    return fm


def exposure(fm: FilmModel, lin: np.ndarray, h_white: float) -> list[list[np.ndarray]]:
    """Per layer, per population: effective photons/µm² (H×W float32)."""
    tl = upsample.tails()
    r_blue = upsample.clamp_tail(lin, tl.b_blue.astype(np.float32)).astype(np.float32)
    r_red = upsample.clamp_tail(lin, tl.b_red.astype(np.float32)).astype(np.float32)
    out = []
    shared: dict[bytes, np.ndarray] = {}  # populations with the same sensitivity see the same light
    for m in fm.layers:
        layer = []
        for p in m.pops:
            key = np.r_[p.weights, p.tail_blue, p.tail_red].tobytes()
            if key in shared:
                layer.append(shared[key])
                continue
            phi = lin @ p.weights.astype(np.float32) + np.float32(p.tail_blue) * r_blue + np.float32(p.tail_red) * r_red
            shared[key] = np.maximum(np.float32(h_white) * phi, 0.0).astype(np.float32)
            layer.append(shared[key])
        out.append(layer)
    return out


def covering(fm: FilmModel, phis: list[list[np.ndarray]], px_um: float, uniform: bool = False) -> list[np.ndarray]:
    """Covering-factor field per layer: development × local inhibition.

    The inhibitor released by a layer is proportional to the fraction of its
    grains developed, before inhibition (one fixed-point step).  ``uniform``
    treats the input as large uniform areas (no blur), which is what a
    densitometer reading of a step wedge sees.
    """
    base = [m.developed_fraction(ph) for m, ph in zip(fm.layers, phis, strict=True)]
    inhib = [np.zeros_like(b) for b in base]
    for src in fm.inhibition:
        i_from, i_to = fm.index(src.source), fm.index(src.target)
        if i_from is None or i_to is None:
            continue
        d = base[i_from]
        if not uniform and d.ndim >= 2:
            d = gaussian_blur(d, src.spread_um / px_um)
        inhib[i_to] = inhib[i_to] + src.strength * d
    return [m.covering * inhibition_factor(i) for m, i in zip(fm.layers, inhib, strict=True)]


def analytic_layer(
    m: LayerModel, phis: list[np.ndarray], cover: np.ndarray, px_um: float,
    origin_px: tuple[int, int], seed: int, stream: int,
) -> np.ndarray:
    """Analytic-preview transmittance: exact mean and variance per pixel.

    Grain-level noise is independent per pixel (log-normal, seeded by pixel
    position): grains are far smaller than pixels at any realistic scan.  No
    noise is ever blurred.  Clumps that are not small against the pixel are
    placed one by one at fixed film positions and rasterised by area (see
    ``mc.render_clumps``); smaller clumps enter the per-pixel statistics.
    """
    lam, lam2 = m.coverage(phis, cover)
    lam64 = lam.astype(np.float64)
    h, w = lam.shape
    if m.clump is not None and explicit_needed(m.clump.radius, px_um):
        origin_um = (origin_px[0] * px_um, origin_px[1] * px_um)
        et, gmean = mc.render_clumps(m, lam64, px_um, origin_um, seed, stream)
        a_eff = np.where(lam64 > 1e-12, lam2 / np.maximum(lam64, 1e-12), 0.0)
        var = np.minimum(a_eff / (px_um * px_um) * gmean * m.aperture(lam64, px_um), et * (1.0 - et))
    else:
        et = m.mean_t(lam64)
        var = m.variance(lam, lam2, px_um * px_um)
    s2 = np.log1p(var / np.maximum(et * et, 1e-300))
    z = normal_field(h, w, origin_px[0], origin_px[1], seed, stream)
    t = np.exp(np.log(np.maximum(et, 1e-300)) - 0.5 * s2 + np.sqrt(s2) * z)
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def transmittance(
    fm: FilmModel,
    phis: list[list[np.ndarray]],
    px_um: float,
    origin_px: tuple[int, int],
    seed: int,
    mode: str = "analytic_preview",
    check: Callable[[], None] | None = None,
    quality: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Total film transmittance (base × all silver layers), H×W."""
    covers = covering(fm, phis, px_um)
    h, w = phis[0][0].shape if phis and phis[0] else (0, 0)
    t = np.full((h, w), 10.0 ** -fm.base_density, np.float32)
    info: dict = {}
    for li, (m, ph, cv) in enumerate(zip(fm.layers, phis, covers, strict=True)):
        if check is not None:
            check()
        if not m.pops:
            continue
        if mode == "monte_carlo":
            origin_um = (origin_px[0] * px_um, origin_px[1] * px_um)
            tl, info[m.id] = mc.render_layer(m, ph, cv, px_um, origin_um, seed, li, check, quality)
        else:
            tl = analytic_layer(m, ph, cv, px_um, origin_px, seed, li)
        t = t * tl
    return t, info


def mean_density(fm: FilmModel, log_h: np.ndarray, uniform: bool = True) -> tuple[np.ndarray, list[np.ndarray]]:
    """Large-area neutral density (incl. base) and per-layer densities vs log H."""
    h = 10.0 ** np.asarray(log_h, np.float64)
    phis = [neutral_phi(m, h) for m in fm.layers]
    covers = covering(fm, phis, 1.0, uniform=uniform)
    per = []
    for m, ph, cv in zip(fm.layers, phis, covers, strict=True):
        lam, _ = m.coverage(ph, cv)
        per.append(m.lam_eff(lam) / LN10)
    total = fm.base_density + (np.sum(per, axis=0) if per else np.zeros_like(h))
    return total, per


def reference_curve(fm: FilmModel) -> ReferenceCurve:
    d, _ = mean_density(fm, REF_LOG_H)
    return ReferenceCurve(REF_LOG_H, d, math.log10(8.0 / fm.stock.box_iso))
