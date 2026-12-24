"""Small random differences between one roll of film and the next, and between one development and the next.

Every value draws one number from its seed and its own name, so the same seed
always gives the same film, and adding a layer doesn't change the others.  The
number is Gaussian, cut off at three standard deviations and mapped to 0…1,
where 0 is the largest change down, 0.5 none and 1 the largest change up.

The scanner and the enlarger are set up for the film as specified
(``render/physical.py``), or they would take the differences out again.

The sizes are the user's choice, not measurements.  Sensitivities and dye
colours don't vary.
"""

from __future__ import annotations

import hashlib
from statistics import NormalDist

from ..schema.models import Development, EmulsionLayer, Film, Stock
from . import published

FILM = 0.02  # largest change of a film value, as a share of it
CHEMISTRY = 0.02  # of the developer's exhaustion and fog
SECONDS = 30.0  # largest error in the development time …
TIME_SHARE = 0.15  # … but never more than this share of it, for the short processes
SIGMAS = 3.0
MINUTES = {"C-41": 3.25, "ECN-2": 3.0, "E-6": 6.0, "Instant": 0.5}  # normal development time where the film has no curves
OTHER_MINUTES = 8.0  # assumed for the rest


def draw(seed: int, name: str) -> float:
    """0…1, Gaussian around 0.5."""
    n = int.from_bytes(hashlib.blake2b(f"{seed}/{name}".encode(), digest_size=8).digest(), "big")
    z = NormalDist().inv_cdf((n + 0.5) / 2.0**64) if 0 < n < 2**64 - 2**11 else 0.0
    return (min(max(z, -SIGMAS), SIGMAS) + SIGMAS) / (2.0 * SIGMAS)


def change(seed: int, name: str, limit: float) -> float:
    """Between −limit and +limit."""
    return -limit + draw(seed, name) * 2.0 * limit


def vary_stock(stock: Stock, seed: int) -> Stock:
    def f(value: float, *name: str) -> float:
        return value * (1.0 + change(seed, "/".join(name), FILM))

    layers = []
    for lay in stock.layers:
        new = {"thickness_um": f(lay.thickness_um, lay.id, "thickness")}
        if isinstance(lay, EmulsionLayer):
            pops = [p.model_copy(update={"mean_diameter_um": f(p.mean_diameter_um, lay.id, p.id, "diameter"),
                                         "per_um2": f(p.per_um2, lay.id, p.id, "count")}) for p in lay.grain.populations]
            new["grain"] = lay.grain.model_copy(update={"populations": pops})
            new["dye"] = lay.dye.model_copy(update={"max_density": f(lay.dye.max_density, lay.id, "max_density")})
        layers.append(lay.model_copy(update=new))
    couplers = [c.model_copy(update={"strength": f(c.strength, c.from_, c.to, "coupler")}) for c in stock.couplers.dir]
    return stock.model_copy(update={"layers": layers, "couplers": stock.couplers.model_copy(update={"dir": couplers})})


def minutes(stock: Stock, dev: Development) -> float:
    """The development time asked for."""
    pub = published.find(stock, dev)[0]
    normal = pub.normal_minutes if pub is not None else MINUTES.get(dev.process, OTHER_MINUTES)
    return normal * dev.time_scale


def time_error(stock: Stock, dev: Development, seed: int) -> float:
    """Seconds too long (+) or too short (−)."""
    asked = minutes(stock, dev) * 60.0
    return change(seed, "time", min(SECONDS, TIME_SHARE * asked))


def varies(dev: Development) -> bool:
    return dev.process != "none"  # without a development there is nothing to get wrong


def vary_development(stock: Stock, dev: Development, seed: int) -> Development:
    if not varies(dev):
        return dev
    d = dev.developer
    return dev.model_copy(update={
        "time_scale": dev.time_scale * (1.0 + time_error(stock, dev, seed) / (minutes(stock, dev) * 60.0)),
        "fog_scale": dev.fog_scale * (1.0 + change(seed, "fog", CHEMISTRY)),
        "developer": d.model_copy(update={"exhaustion": d.exhaustion * (1.0 + change(seed, "exhaustion", CHEMISTRY))}),
    })


def vary(film: Film, stock: Stock, dev: Development) -> tuple[Stock, Development, list[str]]:
    """The film and development as they turned out, and what to say about them."""
    new_stock, new_dev, notes = stock, dev, []
    if film.stock_variation.on:
        new_stock = vary_stock(stock, film.stock_variation.seed)
        notes.append(f"film variation, seed {film.stock_variation.seed}")
    if film.development_variation.on and varies(dev):
        seed = film.development_variation.seed
        new_dev = vary_development(stock, dev, seed)
        notes.append(f"developed {describe_time(stock, dev, seed)}")
    return new_stock, new_dev, notes


def _clock(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 60}:{s % 60:02d}"


def describe_time(stock: Stock, dev: Development, seed: int) -> str:
    """E.g. "3:27 instead of 3:15"."""
    asked = minutes(stock, dev) * 60.0
    return f"{_clock(asked + time_error(stock, dev, seed))} instead of {_clock(asked)}"
