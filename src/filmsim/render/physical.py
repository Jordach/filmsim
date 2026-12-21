"""Physical renderer (Phase 2: B&W film, scanned).

Linear RAW → optional denoise → spectral exposure per population → development
(threshold, fog, covering power, adjacency/DIR inhibition, reversal) →
Boolean-model grain (analytic preview or Monte Carlo) → silver transmittance →
scanner (inversion via the stock's own curve) → display.

Stocks the engine can't simulate yet (colour dyes, paper, print output) go to
the PlaceholderRenderer, whose output keeps its PLACEHOLDER badge.  See
``select_renderer``.
"""

from __future__ import annotations

import math

from ..io.raw import linear_to_srgb
from ..presets.session import ResolvedSession
from ..schema.models import EmulsionLayer
from ..sim import upsample
from ..sim.denoise import denoise
from ..sim.develop import exposure_scale
from ..sim.emulsion import white_exposure
from ..sim.pipeline import exposure, prepare, reference_curve, transmittance
from ..sim.scan import scan
from .imageops import resize
from .interface import CancelToken, DisplayImage, LinearImage, Rect
from .placeholder import PlaceholderRenderer

ENGINE_LABEL = "SIMULATION · Phase 2 B&W"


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
    if any(lay.dye.forms != "silver" for lay in ems):
        return False, "colour dyes are Phase 3"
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
        lin, clip = image.data, image.clipped
        ox = oy = 0
        if roi is not None:
            lin = lin[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            clip = clip[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            ox, oy = round(roi.x * scale), round(roi.y * scale)
        lin = resize(lin, image.resize_factor(scale))
        clip = resize(clip, image.resize_factor(scale))
        cancel.check()

        ev = s.input.exposure_offset_ev
        before = linear_to_srgb(lin * 2.0**ev)

        lin = denoise(lin, s.input.noise.denoise_strength)
        cancel.check()
        if n := upsample.method_note(s.input.spectral_upsampling):
            notes.append(n)
        if s.input.highlights.reconstruction != "none":
            notes.append("highlight reconstruction not implemented yet")

        fm = prepare(stock, dev, self.curve_roots)
        notes.extend(fm.notes)
        cancel.check()
        h_white = white_exposure(stock.box_iso, ev, exposure_scale(dev))
        phis = exposure(fm, lin, h_white)
        cancel.check()

        mode = s.render.grain
        t, info = transmittance(fm, phis, px_um, (ox, oy), s.render.seed, mode, cancel.check, quality)
        if mode == "monte_carlo" and any(i.get("under_resolved") for i in info.values()):
            notes.append("Monte Carlo under-resolved at this scale (grain finer than sub-samples): raise preview scale")
        cancel.check()

        ref = reference_curve(fm)
        img, n = scan(t, ref, sc, scale, negative_hint=not dev.reversal)
        if n:
            notes.append(n)
        if stock.process_type == "bw_reversal" and not dev.reversal:
            notes.append("reversal stock developed as a negative")
        elif stock.process_type == "bw_negative" and dev.reversal:
            notes.append("negative stock reversal-processed")

        grain = "Monte Carlo grain" if mode == "monte_carlo" else "analytic grain"
        fmt = s.film.format
        head = (f"{ENGINE_LABEL} · {grain} · {fmt.label} film ({max(fmt.width_mm, fmt.height_mm):g}×"
                f"{min(fmt.width_mm, fmt.height_mm):g} mm) · {px_um:.1f} µm/px")
        return DisplayImage(
            data=img,
            before=before,
            clipped=clip,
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
