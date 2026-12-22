"""Development model (Phase 2: B&W).

The brief leaves the chemistry open, so everything here is a **simple,
documented first model** with its constants in one place.  The TODOs list the
open questions for the user (also in docs/decisions.md).

With ``match_published`` these rules only fill in around measured curves (see
``published.py``).

How each development control acts on the grain model
-------------------------------------------------------
* ``push_pull_stops``: the film was exposed at ``box_iso · 2^push``, so the
  exposure reaching the film is scaled by ``2^−push``.  The *development*
  side of a push lives in ``time_scale`` (``c41-push-1`` sets both).
* ``time_scale`` t (× the per-layer override):
  - development threshold ``k_eff = k · t^−TIME_THRESHOLD_EXP``: longer
    development also develops grains with smaller latent images, which gives
    a speed gain;
  - covering factor ``× t^TIME_COVERING_EXP``: developed silver grows, which
    gives more density and contrast and *coarser* grain, as with real
    push processing;
  - fog probability ``× t^TIME_FOG_EXP``.
* ``contrast_scale`` (× override): covering factor multiplier (developer
  activity).
* ``fog_scale`` (× override): fog probability multiplier.
* ``developer.solvent_action`` s: silver-halide solvent gives finer, more
  compact silver (developed area × (1 − SOLVENT_AREA·s)) and some speed loss
  (``k_eff × (1 + SOLVENT_THRESHOLD·s)``).
* ``developer.exhaustion`` / ``exhaustion_spread_um`` and DIR couplers: local
  inhibition (see ``inhibition``).  Development is reduced where nearby
  development was heavy.  At an edge, the dense side borders a thin area,
  sees less inhibition and gets denser (border and fringe effects), and large
  dense areas are compressed (compensating development).  A DIR coupler with
  ``runs_out_at`` F₀ releases ``1 − e^(−F/F₀)`` instead of the developed share F
  itself: there is only so much of it in the film.
* ``reversal``: first developer, bleach, fog, second developer.  The image is
  formed by the grains the first developer did *not* develop.

TODO(physics): calibrate these exponents against datasheet time/gamma
families.  ``contrast_scale`` acts on covering power, not on the spread of
thresholds: the user's choice, because the latter equals the input's contrast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..schema.models import Development

TIME_THRESHOLD_EXP = 0.3
TIME_COVERING_EXP = 0.5
TIME_FOG_EXP = 1.5
SOLVENT_AREA = 0.4
SOLVENT_THRESHOLD = 0.5


@dataclass(frozen=True)
class LayerDevelopment:
    threshold_scale: float  # × hits_to_develop
    covering_scale: float  # × covering factor
    fog_scale: float  # × fog_probability
    reversal: bool


def layer_development(dev: Development, layer_id: str) -> LayerDevelopment:
    lo = dev.layer_overrides.get(layer_id)
    t = dev.time_scale * (lo.time_scale if lo is not None and lo.time_scale is not None else 1.0)
    contrast = dev.contrast_scale * (lo.contrast_scale if lo is not None and lo.contrast_scale is not None else 1.0)
    fog = dev.fog_scale * (lo.fog_scale if lo is not None and lo.fog_scale is not None else 1.0)
    s = dev.developer.solvent_action
    return LayerDevelopment(
        threshold_scale=t**-TIME_THRESHOLD_EXP * (1.0 + SOLVENT_THRESHOLD * s),
        covering_scale=contrast * t**TIME_COVERING_EXP * (1.0 - SOLVENT_AREA * s),
        fog_scale=fog * t**TIME_FOG_EXP,
        reversal=dev.reversal,
    )


def normal_development(dev: Development) -> Development:
    """The same process at its normal time, contrast and fog: what a scanner is set up for."""
    return dev.model_copy(update={"time_scale": 1.0, "contrast_scale": 1.0, "fog_scale": 1.0, "layer_overrides": {}})


def exposure_scale(dev: Development) -> float:
    """Push/pull: the film was rated at box_iso · 2^push."""
    return 2.0 ** (-dev.push_pull_stops)


@dataclass(frozen=True)
class InhibitionSource:
    """``to`` layer is inhibited by ``from`` layer's normalised density."""

    source: str
    target: str
    strength: float
    spread_um: float
    runs_out_at: float | None = None

    def released(self, fraction):
        """Inhibitor released (per unit of strength) where this share of the source's grains is developed."""
        return fraction if self.runs_out_at is None else 1.0 - np.exp(-fraction / self.runs_out_at)


class SelfInhibition:
    """What a layer does to itself in a large even area, as a function of its developed share."""

    def __init__(self, sources=()):
        self.linear = sum((s.strength for s in sources if s.runs_out_at is None), 0.0)
        self.limited = [s for s in sources if s.runs_out_at is not None]

    def __call__(self, fraction):
        return self.linear * fraction + sum(s.strength * s.released(fraction) for s in self.limited)


def inhibition_sources(stock, dev: Development) -> list[InhibitionSource]:
    """Developer exhaustion (each layer on itself) and DIR coupler edges."""
    out = []
    ex = dev.developer.exhaustion
    if ex > 0:
        for lay in stock.layers:
            if lay.role == "emulsion":
                out.append(InhibitionSource(lay.id, lay.id, ex, dev.developer.exhaustion_spread_um))
    for e in stock.couplers.dir:
        if e.strength > 0 and dev.dir_scale > 0:
            out.append(InhibitionSource(e.from_, e.to, e.strength * dev.dir_scale, e.spread_um, e.runs_out_at))
    return out


def inhibition_factor(total: np.ndarray) -> np.ndarray:
    """Covering-factor multiplier for an inhibitor level (≥ 0)."""
    return np.exp(-np.maximum(total, 0.0)).astype(np.float32)
