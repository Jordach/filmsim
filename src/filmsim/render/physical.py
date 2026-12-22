"""Physical renderer (B&W film, colour negative and colour reversal, scanned).

Linear RAW → lens correction, denoise, contrast and gamma (``input_stage``) →
spectral exposure per population → optional light spread (MTF, halation) → development
(threshold, fog, covering power, adjacency/DIR inhibition, reversal) →
grain (analytic preview or Monte Carlo) → silver transmittance, or dye clouds and
masking couplers read by the scanner's channels → scanner (inversion via the
stock's own curves) → display.

Stocks the engine can't simulate yet (paper, print output) go to
the PlaceholderRenderer, whose output keeps its PLACEHOLDER badge.  See
``select_renderer``.
"""

from __future__ import annotations

import math

from ..presets.session import ResolvedSession
from ..schema.models import EmulsionLayer
from ..sim import positive, upsample
from ..sim.develop import exposure_scale, normal_development
from ..sim.emulsion import white_exposure
from ..sim.optics import halation_strength, spread
from ..sim.pipeline import (
    exposure,
    metered_grey_density,
    prepare,
    reference_curve,
    returning_exposure,
    scan_profile,
    transmittance,
)
from ..sim.scan import scan
from .input_stage import film_input
from .interface import CancelToken, DisplayImage, LinearImage, Rect
from .placeholder import PlaceholderRenderer

ENGINE_LABEL = "SIMULATION"


def support(rs: ResolvedSession) -> tuple[bool, str]:
    """Can the physical engine render this session?  (ok, reason if not)."""
    stock, out = rs.stock, rs.output
    if stock.kind != "film":
        return False, "paper stocks are Phase 4"
    if out.mode != "scan" or out.scan is None:
        return False, "print output is Phase 4"
    ems = [lay for lay in stock.layers if isinstance(lay, EmulsionLayer)]
    if not ems:
        return False, "stock has no emulsion layer"
    return True, ""


def film_pixel_um(rs: ResolvedSession, full_hw: tuple[int, int]) -> float:
    """Film µm per pixel of the full source (long image edge = long frame edge)."""
    fmt = rs.session.film.format
    return max(fmt.width_mm, fmt.height_mm) * 1000.0 / max(full_hw)


class PhysicalRenderer:
    def __init__(self, curve_roots=()):
        self.curve_roots = list(curve_roots)

    def render(
        self,
        rs: ResolvedSession,
        image: LinearImage,
        roi: Rect | None,
        scale: float,
        cancel: CancelToken,
        quality: float = 1.0,
    ) -> DisplayImage:
        s = rs.session
        stock, dev, sc = rs.stock, rs.development, rs.output.scan
        assert sc is not None
        notes: list[str] = []

        px_um = film_pixel_um(rs, image.full_hw) / scale
        ox, oy = (round(roi.x * scale), round(roi.y * scale)) if roi is not None else (0, 0)
        ev = s.input.exposure_offset_ev
        film_in = film_input(s.input, image, roi, scale, cancel)
        lin, clip, before = film_in.lin, film_in.clipped, film_in.before
        notes.extend(film_in.notes)
        if n := upsample.method_note(s.input.spectral_upsampling):
            notes.append(n)

        fm = prepare(stock, dev, self.curve_roots)
        notes.extend(fm.notes)
        cancel.check()
        h_white = white_exposure(stock.box_iso, ev, exposure_scale(dev))
        phis = exposure(fm, lin, h_white)
        ret = returning_exposure(fm, lin, h_white, phis) if stock.optics.halation else None
        phis = spread(phis, stock, px_um, cancel.check, ret)
        if stock.optics.halation:
            h = halation_strength(stock)
            if fm.is_colour or stock.optics.light_path:
                notes.append("halation " + ", ".join(f"{m.id} {h * m.pops[0].halation_ratio:.1%}" for m in fm.layers if m.pops))
            else:
                notes.append(f"halation {h:.1%}")
        if stock.optics.mtf:
            notes.append("layer MTF")
        if roi is not None and (stock.optics.halation or stock.optics.mtf):
            notes.append("light from outside the region is not included")
        cancel.check()

        mode = s.render.grain
        t, info = transmittance(fm, phis, px_um, (ox, oy), s.render.seed, mode, cancel.check, quality)
        if mode == "monte_carlo" and any(i.get("under_resolved") for i in info.values()):
            notes.append("Monte Carlo under-resolved at this scale (grain finer than sub-samples): raise preview scale")
        cancel.check()

        # scanned as normally developed film: a reference with this development's own
        # time, contrast, fog and per-layer changes would cancel them
        normal = normal_development(dev)
        fm_normal = fm if normal == dev else prepare(stock, normal, self.curve_roots)
        ref = reference_curve(fm_normal)
        profile, view, n = None, None, ""
        if sc.film_profile and not dev.reversal:
            profile, n = scan_profile(fm_normal)
        elif sc.film_profile and sc.invert != "always":
            view, n = positive.view(fm_normal, ref.d_clear)
        if n:
            notes.append(n)
        held = None
        if sc.hold_mid_grey and (normal != dev or dev.push_pull_stops != 0):
            held = metered_grey_density(fm, dev.push_pull_stops)
        img, n = scan(t, ref, sc, scale, negative_hint=not dev.reversal, held=held, profile=profile, view=view)
        if n:
            notes.append(n)
        if stock.process_type.endswith("_reversal") and not dev.reversal:
            notes.append("reversal stock developed as a negative")
        elif stock.process_type.endswith("_negative") and dev.reversal:
            notes.append("negative stock reversal-processed")

        grain = "Monte Carlo grain" if mode == "monte_carlo" else "analytic grain"
        fmt = s.film.format
        head = (f"{ENGINE_LABEL} · {'colour' if fm.is_colour else 'B&W'} · {grain} · {fmt.label} film ({max(fmt.width_mm, fmt.height_mm):g}×"
                f"{min(fmt.width_mm, fmt.height_mm):g} mm) · {px_um:.1f} µm/px")
        return DisplayImage(
            data=img,
            before=before,
            clipped=clip,
            before_clipped=film_in.before_clipped,
            placeholder=False,
            note="; ".join([head, *notes]),
        )


def select_renderer(rs: ResolvedSession, curve_roots=()):
    """(renderer, reason): the physical engine where supported, else the placeholder."""
    ok, why = support(rs)
    if ok:
        return PhysicalRenderer(curve_roots), ""
    return PlaceholderRenderer(curve_roots), why


def estimate_grains(rs: ResolvedSession) -> float:
    """Grains on the whole frame (a Monte Carlo cost estimate)."""
    fmt = rs.session.film.format
    area = fmt.width_mm * fmt.height_mm * 1e6
    n = 0.0
    for lay in rs.stock.layers:
        if isinstance(lay, EmulsionLayer):
            n += sum(p.per_um2 for p in lay.grain.populations)
    return area * n if math.isfinite(n) else float("nan")
