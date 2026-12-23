"""Physical renderer (B&W film, colour negative and colour reversal, scanned).

Linear RAW → lens correction, denoise, contrast and gamma (``input_stage``) →
spectral exposure per population → optional light spread (MTF, halation) → development
(threshold, fog, covering power, adjacency/DIR inhibition, reversal) →
grain (analytic preview or Monte Carlo) → silver transmittance, or dye clouds and
masking couplers read by the scanner's channels → scanner (inversion via the
stock's own curves), or an enlarger and paper (``sim/printing.py``) → display.

What the engine can't simulate (paper used as film, paper without an emulsion) goes to
the PlaceholderRenderer, whose output keeps its PLACEHOLDER badge.  See
``select_renderer``.
"""

from __future__ import annotations

import math

import numpy as np

from ..io.raw import linear_to_srgb
from ..presets.session import ResolvedSession
from ..schema.models import EmulsionLayer
from ..sim import positive, upsample
from ..sim.develop import exposure_scale, normal_development
from ..sim.emulsion import white_exposure
from ..sim.optics import halation_strength, spread
from ..sim.passthrough import PerfectNegative
from ..sim.pipeline import (
    develop_layers,
    exposure,
    metered_grey_density,
    prepare,
    reference_curve,
    returning_exposure,
    scan_profile,
    transmittance,
)
from ..sim.printing import Printer
from ..sim.scan import finish, scan
from .input_stage import film_input
from .interface import CancelToken, DisplayImage, LinearImage, Rect
from .placeholder import PlaceholderRenderer

ENGINE_LABEL = "SIMULATION"


def support(rs: ResolvedSession) -> tuple[bool, str]:
    """Can the physical engine render this session?  (ok, reason if not)."""
    stock, out = rs.stock, rs.output
    if stock.kind != "film":
        return False, "paper can't be used as film"
    if out.mode == "print":
        if rs.paper_stock is None or rs.paper_development is None or not any(isinstance(lay, EmulsionLayer) for lay in rs.paper_stock.layers):
            return False, "the paper has no emulsion layer"
    elif out.scan is None:
        return False, "no scan settings"
    ems = [lay for lay in stock.layers if isinstance(lay, EmulsionLayer)]
    if not ems and stock.process_type != "passthrough":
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
        printing = rs.output.mode == "print"
        notes: list[str] = []

        px_um = film_pixel_um(rs, image.full_hw) / scale
        ox, oy = (round(roi.x * scale), round(roi.y * scale)) if roi is not None else (0, 0)
        ev = s.input.exposure_offset_ev
        film_in = film_input(s.input, image, roi, scale, cancel)
        lin, clip, before = film_in.lin, film_in.clipped, film_in.before
        notes.extend(film_in.notes)
        if stock.process_type == "passthrough":
            return self._passthrough(rs, film_in, px_um, (ox, oy), image.full_hw, scale, cancel)
        if n := upsample.method_note(s.input.spectral_upsampling):
            notes.append(n)

        fm = prepare(stock, dev, self.curve_roots)
        notes.extend(fm.notes)
        cancel.check()
        h_white = white_exposure(stock.box_iso, ev, exposure_scale(dev))
        phis = exposure(fm, lin, h_white)
        lit = stock
        if stock.optics.through_base:
            lit = stock.model_copy(update={"optics": stock.optics.model_copy(update={"halation": False})})
            notes.append("exposed through the base" + (", without halation" if stock.optics.halation else ""))
        ret = returning_exposure(fm, lin, h_white, phis) if lit.optics.halation else None
        phis = spread(phis, lit, px_um, cancel.check, ret)
        if lit.optics.halation:
            h = halation_strength(stock)
            if fm.is_colour or stock.optics.light_path:
                notes.append("halation " + ", ".join(f"{m.id} {h * m.pops[0].halation_ratio:.1%}" for m in fm.layers if m.pops))
            else:
                notes.append(f"halation {h:.1%}")
        if stock.optics.mtf:
            notes.append("layer MTF")
        if roi is not None and (lit.optics.halation or stock.optics.mtf):
            notes.append("light from outside the region is not included")
        cancel.check()

        mode = s.render.grain
        amounts: list = []
        if printing:
            t, amounts, info = develop_layers(fm, phis, px_um, (ox, oy), s.render.seed, mode, cancel.check, quality)
        else:
            t, info = transmittance(fm, phis, px_um, (ox, oy), s.render.seed, mode, cancel.check, quality)
        if mode == "monte_carlo" and any(i.get("under_resolved") for i in info.values()):
            notes.append("Monte Carlo under-resolved at this scale (grain finer than sub-samples): raise preview scale")
        cancel.check()

        # scanned as normally developed film: a reference with this development's own
        # time, contrast, fog and per-layer changes would cancel them
        normal = normal_development(dev)
        # and as film that was loaded the right way round
        usual = stock.model_copy(update={"optics": stock.optics.model_copy(update={"through_base": False})}) if stock.optics.through_base else stock
        fm_normal = fm if normal == dev and usual is stock else prepare(usual, normal, self.curve_roots)
        if printing:
            img, n = self._print(rs, fm, fm_normal, t, amounts, px_um, (ox, oy), image.full_hw, scale, cancel)
        else:
            img, n = self._scan(sc, fm, fm_normal, t, scale)
        notes.extend(n)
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

    def _passthrough(self, rs, film_in, px_um, origin, full_hw, scale, cancel) -> DisplayImage:
        """No film and no developer: the picture itself, or a print from a perfect negative of it."""
        lin = film_in.lin * np.float32(2.0**rs.session.input.exposure_offset_ev)
        if rs.output.mode == "print":
            film = PerfectNegative(rs.stock)
            colour = len({lay.dye.forms for lay in rs.paper_stock.layers if isinstance(lay, EmulsionLayer)} - {"silver"}) >= 3
            img, notes = self._print(rs, film, film, np.float32(1.0), film.amounts(lin, colour), px_um, origin, full_hw, scale, cancel)
            head = f"{ENGINE_LABEL} · paper only, no film"
        else:
            img, notes = finish(lin, rs.output.scan, scale), []
            head = "NO SIMULATION · passthrough: the picture as it came in"
        return DisplayImage(data=img, before=film_in.before, clipped=film_in.clipped, before_clipped=film_in.before_clipped, placeholder=False,
                            note="; ".join([head, *film_in.notes, *notes]))

    def _print(self, rs, fm, fm_normal, silver, amounts, px_um, origin, full_hw, scale, cancel) -> tuple[np.ndarray, list[str]]:
        pr = rs.output.print
        push = rs.development.push_pull_stops if rs.stock.process_type != "passthrough" else 0.0
        positive_film = rs.development.reversal and rs.stock.process_type != "passthrough"
        paper_stock = rs.paper_stock
        profile = rs.stock.scan_profile
        plate = profile is not None and profile.mode == "plate"
        paper = prepare(paper_stock, rs.paper_development, self.curve_roots)
        cancel.check()
        p = Printer(paper, pr.enlarger, pr.viewing)
        p.set_up(fm, fm_normal, push)
        cancel.check()
        paper_px = pr.enlarger.print_long_edge_mm * 1000.0 / max(full_hw) / scale
        blur = None
        if paper_stock.optics.mtf:
            only_mtf = paper_stock.model_copy(update={"optics": paper_stock.optics.model_copy(update={"halation": False})})

            def blur(phis):
                return spread(phis, only_mtf, paper_px, cancel.check)

        lin = p.print(fm, silver, amounts, px_um, paper_px, origin, rs.session.render.seed, cancel.check, blur)
        notes = [p.describe(), *p.notes, *(f"paper {n}" for n in paper.notes)]
        if paper_stock.optics.halation:
            notes.append("halation in paper is not simulated")
        if positive_film != rs.paper_development.reversal:
            notes.append("a positive on negative paper, or the other way round, gives a negative print")
        if plate:
            notes.append("the plate is printed as if it were glass; a metal plate can't be")
        return linear_to_srgb(np.clip(lin, 0.0, 1.0).astype(np.float32)), notes

    def _scan(self, sc, fm, fm_normal, t, scale) -> tuple[np.ndarray, list[str]]:
        dev, normal, notes = fm.development, fm_normal.development, []
        ref = reference_curve(fm_normal)
        profile, view, n = None, None, ""
        held = None
        if sc.hold_mid_grey and (normal != dev or dev.push_pull_stops != 0):
            held = metered_grey_density(fm, dev.push_pull_stops)
        if sc.film_profile and sc.invert != "always" and not dev.reversal:
            plate = positive.plate(fm_normal, ref.d_clear, ref.d_mid, held)
            if plate is not None:
                img, n = scan(t, ref, sc, scale, negative_hint=False, view=plate)
                return img, ["plate seen by reflected light", *([n] if n else [])]
        if sc.film_profile and not dev.reversal:
            profile, n = scan_profile(fm_normal)
        elif sc.film_profile and sc.invert != "always":
            view, n = positive.view(fm_normal, ref.d_clear)
        if n:
            notes.append(n)
        img, n = scan(t, ref, sc, scale, negative_hint=not dev.reversal, held=held, profile=profile, view=view)
        if n:
            notes.append(n)
        return img, notes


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
