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
  - covering factor ``× growth(t)`` (``GROWTH``): developed silver or dye grows, which
    gives more density and contrast and *coarser* grain, as with real
    push processing.  Silver: t^0.65, the middle of 20 published time series.  Dye: Kodak's
    curves of Portra 800 pushed by one and two stops (3:45 and 4:15 instead of 3:15) get
    21% and 34% steeper on average, magenta most and yellow least, hence the colour cast of pushed film.
    Beyond the published times growth levels off;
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
* ``reversal``: the first (black-and-white) developer develops the exposed
  grains, then the rest is fogged and the second developer turns all of it into
  the image: dye in E-6, silver in B&W.  So:
  - Everything that varies happens in the **first developer**.  Development is
    a rate process: a grain that is still undeveloped with probability U at
    normal activity is so with probability ``U^a`` at activity a.  a is the
    time t (relative to normal) to the power REVERSAL_TIME_EXP, times
    ``exp(−inhibition)``, counted from the inhibition of a fully developed area.
  - Exhaustion and DIR couplers follow what the first developer has developed,
    so a strongly exposed layer keeps more dye in its neighbours.
  - The second developer runs to completion: ``max_density`` is the dye of a
    layer that no light reached, and pushing can't raise it.  Longer first
    development raises speed and lowers D-max, through the first developer's fog.
  - ``contrast_scale`` still scales the dye or silver per grain.  Solvent action
    only costs speed, because the first developer's silver is bleached away.

* **Slide film developed as a negative** (cross-processing, ``by_rate``): the C-41
  developer meets the same exposed grains as E-6's first developer, and the couplers
  slow it down in the same way, so the grains it develops are those that the first
  developer would have: ``1 − U^a``, with the same a.  What is dye on the slide is
  missing on the negative, and the other way round, which makes the negative as steep as
  the slide.  Assumed: normal C-41 develops as far as a normal first developer, and
  gives the film's own dyes.  (The strengths of a slide film's couplers are fitted to
  act on that rate.  Acting on the dye per grain, as in a negative film, they were so
  strong that density fell again in the highlights.)

``contrast_scale`` acts on covering power, not on the spread of
thresholds: the user's choice, because the latter equals the input's contrast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..schema.models import Development

TIME_THRESHOLD_EXP = 0.3
# What the layer forms → (exponent, up to this time, then towards this limit).  The limits are assumed
GROWTH = {"silver": (0.65, 2.0, 1.85), "cyan": (1.2, 1.31, 1.7), "magenta": (1.3, 1.31, 1.8), "yellow": (1.0, 1.31, 1.6),
          "paper": (0.5, 10.0, 10.0)}
TIME_FOG_EXP = 1.5
SOLVENT_AREA = 0.4
SOLVENT_THRESHOLD = 0.5
# So that E-6's usual push times (first developer 8 min for one stop, 11½ for two, instead of 6) give about those speeds
REVERSAL_TIME_EXP = 3.5


@dataclass(frozen=True)
class LayerDevelopment:
    threshold_scale: float  # × hits_to_develop
    covering_scale: float  # × covering factor
    fog_scale: float  # × fog_probability
    reversal: bool
    activity: float = 1.0  # of the first developer (``by_rate`` only)
    by_rate: bool = False  # time and inhibition act on the rate of development: reversal, and slide film as a negative
    dye_scale: float = 1.0  # × the dye that the couplers can form: growth was measured in dye, so it applies to that too


def cross_processed(stock, dev: Development) -> bool:
    """Is this slide film developed as a colour negative?"""
    return stock.process_type == "colour_reversal" and not dev.reversal


def growth(t: float, forms: str) -> float:
    """Density per grain at development time t, 1 at the normal time."""
    e, known, limit = GROWTH.get(forms, GROWTH["cyan"])
    if t <= known:
        return t**e
    at = known**e
    return limit - (limit - at) * math.exp(-e * at / known * (t - known) / (limit - at))


def layer_development(dev: Development, layer_id: str, cross: bool = False, forms: str = "silver") -> LayerDevelopment:
    """``cross``: slide film developed as a negative (``cross_processed``).  ``forms``: a key of ``GROWTH``."""
    lo = dev.layer_overrides.get(layer_id)
    t = dev.time_scale * (lo.time_scale if lo is not None and lo.time_scale is not None else 1.0)
    contrast = dev.contrast_scale * (lo.contrast_scale if lo is not None and lo.contrast_scale is not None else 1.0)
    fog = dev.fog_scale * (lo.fog_scale if lo is not None and lo.fog_scale is not None else 1.0)
    s = dev.developer.solvent_action
    if dev.reversal or cross:
        return LayerDevelopment(
            threshold_scale=t**-TIME_THRESHOLD_EXP * (1.0 + SOLVENT_THRESHOLD * s),
            covering_scale=contrast,
            fog_scale=fog,  # the activity already speeds it up
            reversal=dev.reversal,
            activity=t**REVERSAL_TIME_EXP,
            by_rate=True,
        )
    return LayerDevelopment(
        threshold_scale=t**-TIME_THRESHOLD_EXP * (1.0 + SOLVENT_THRESHOLD * s),
        covering_scale=contrast * growth(t, forms) * (1.0 - SOLVENT_AREA * s),
        fog_scale=fog * t**TIME_FOG_EXP,
        reversal=False,
        dye_scale=contrast * growth(t, forms),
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


def first_developer_inhibition(sources: list[InhibitionSource], layer_id: str) -> float:
    """Inhibition of a layer where the first developer has developed every grain of the film: activity counts from there."""
    return sum(float(s.strength * s.released(1.0)) for s in sources if s.target == layer_id)


def inhibition_factor(total: np.ndarray) -> np.ndarray:
    """Multiplier for an inhibitor level (≥ 0): on the covering factor, or on the first developer's activity."""
    return np.exp(-np.maximum(total, 0.0)).astype(np.float32)
