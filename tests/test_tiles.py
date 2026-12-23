"""Large frames are rendered in tiles: the picture must be the one rendered in one piece."""

from __future__ import annotations

import numpy as np
import pytest

from filmsim.presets.library import Library
from filmsim.presets.session import resolve_session
from filmsim.render import physical, tiles
from filmsim.render.interface import CancelToken, LinearImage
from filmsim.sim import mc
from filmsim.sim.pipeline import prepare


@pytest.fixture(scope="module")
def lib():
    return Library()


H, W = 300, 420


def picture():
    y, x = np.mgrid[0:H, 0:W]
    base = 0.18 * 2.0 ** (3 * np.sin(x / 37.0) * np.cos(y / 29.0))
    img = np.stack([base * (1 + 0.5 * np.sin(x / 50.0 + c)) for c in range(3)], -1).astype(np.float32)
    img[150:156, 200:206] = 8.0  # a lamp
    return LinearImage(img, np.zeros((H, W), bool))


def session(lib, stock, dev, output, um_per_px=4.66, grain="analytic_preview", optics=False, **scan):
    def m(pid):
        return lib.resolve(pid).model.model_copy(deep=True)

    rs = resolve_session(lib, "session-example").resolved
    rs.stock, rs.development, rs.output = m(stock), m(dev), m(output)
    if optics:
        rs.stock.optics.halation = rs.stock.optics.mtf = True
    for k, v in scan.items():
        setattr(rs.output.scan, k, v)
    if rs.output.mode == "print":
        rs.paper_stock, rs.paper_development = m(rs.output.print.paper_stock), m(rs.output.print.paper_development)
    rs.session.film.format.width_mm, rs.session.film.format.height_mm = W * um_per_px / 1000, H * um_per_px / 1000
    rs.session.render.grain = grain
    return rs


def both(lib, rs, monkeypatch, roi=None):
    out = []
    for whole in (10**9, 1):
        monkeypatch.setattr(tiles, "WHOLE_PX", whole)
        monkeypatch.setattr(tiles, "TILE_PX", 130)
        monkeypatch.setattr(tiles, "GRAIN_WHOLE_PX", whole)
        monkeypatch.setattr(tiles, "GRAIN_TILE_PX", 130)
        out.append(physical.PhysicalRenderer(lib.curve_roots).render(rs, picture(), roi, 1.0, CancelToken()).data)
    return out


@pytest.mark.parametrize("stock,dev,output,more", [
    ("portra-400-style", "c41-standard", "scan-neutral", {"optics": True}),
    ("portra-400-style", "c41-standard", "scan-neutral", {"auto_balance": True, "blur_px": 2.0}),
    ("provia-100f-style", "e6-standard", "scan-neutral", {"auto_balance": True}),
    ("portra-400-style", "c41-standard", "print-ra4-neutral", {}),
    ("provia-100f-style", "e6-standard", "print-ra4-neutral", {}),
    ("tri-x-400-style", "d76-standard", "print-bw-multigrade", {}),
    ("passthrough", "passthrough-development", "print-ra4-neutral", {}),
    ("generic-bw-pan-400", "bw-standard", "scan-neutral", {"grain": "monte_carlo", "um_per_px": 1.0}),
    ("velvia-50-style", "e6-standard", "scan-neutral", {"grain": "monte_carlo", "um_per_px": 1.0}),
])
def test_tiles_give_the_whole_picture(lib, monkeypatch, stock, dev, output, more):
    a, b = both(lib, session(lib, stock, dev, output, **more), monkeypatch)
    assert np.abs(a - b).max() < 1e-5


def test_without_overlap_there_would_be_seams(lib, monkeypatch):
    monkeypatch.setattr(physical, "develop_margin", lambda *_: 0)
    a, b = both(lib, session(lib, "portra-400-style", "c41-standard", "scan-neutral"), monkeypatch)
    assert np.abs(a - b).max() > 1e-3


def test_monte_carlo_grain_does_not_depend_on_what_else_is_in_the_picture(lib):
    m = prepare(lib.resolve("generic-bw-pan-400").model, lib.resolve("bw-standard").model).layers[0]
    phi, cover = np.full((60, 90), 40.0, np.float32), np.full((60, 90), m.local, np.float32)
    more = phi.copy(), cover.copy()
    more[0][:, 70:] *= 50.0  # brighter and more developed, over there
    more[1][:, 70:] *= 1.5
    a, _ = mc.render_layer(m, [phi] * len(m.pops), cover, 1.0, (0.0, 0.0), 3, 0, typical=float(m.local))
    b, _ = mc.render_layer(m, [more[0]] * len(m.pops), more[1], 1.0, (0.0, 0.0), 3, 0, typical=float(m.local))
    assert np.array_equal(a[:, :60], b[:, :60]) and not np.array_equal(a[:, 70:], b[:, 70:])


@pytest.mark.parametrize("h,w,margin", [(5178, 7752, 33), (3000, 2100, 0), (4000, 2500, 900)])
def test_tiles_cover_the_frame_once(h, w, margin):
    seen = np.zeros((h, w), np.uint8)
    for t in tiles.tiles(h, w, margin):
        seen[t.inner] += 1
        assert seen[t.outer][t.keep].shape == seen[t.inner].shape
        for o, i, n in zip(t.outer, t.inner, (h, w), strict=True):
            assert o.start == max(i.start - margin, 0) and o.stop == min(i.stop + margin, n)
    assert (seen == 1).all()
