"""Renders larger than the image: smooth light, and grain that belongs to the film and not to the pixels."""

from __future__ import annotations

import numpy as np
import pytest

from filmsim import batch
from filmsim.presets.library import Library
from filmsim.render.imageops import resize
from filmsim.render.input_stage import film_input
from filmsim.render.interface import CancelToken, LinearImage
from filmsim.render.physical import PhysicalRenderer
from filmsim.schema.models import Input
from test_tiles import session


@pytest.fixture(scope="module")
def lib():
    return Library()


def halves(a):
    h, w = a.shape[0] // 2, a.shape[1] // 2
    return a.reshape(h, 2, w, 2, -1).mean((1, 3))


def test_a_ramp_stays_a_ramp_and_nothing_moves():
    y, x = np.mgrid[:20, :30].astype(np.float32)
    big = resize(np.stack([x, y, x + y], -1), 2.0)
    assert big.shape == (40, 60, 3) and big.dtype == np.float32
    yy, xx = (np.mgrid[:40, :60] + 0.5) / 2 - 0.5
    inside = (slice(4, -4), slice(4, -4))
    np.testing.assert_allclose(big[inside], np.stack([xx, yy, xx + yy], -1)[inside], atol=1e-4)
    np.testing.assert_allclose(resize(x, 2.0), big[..., 0])


def test_no_dark_edge_beside_a_highlight():
    a = np.full((16, 16, 3), 0.01, np.float32)
    a[:, 8:] = 50.0
    big = resize(a, 2.0)
    assert big.min() >= 0.01 and big.max() <= 50.0
    assert len(np.unique(big[8, :, 0])) > 2  # an edge, not repeated pixels


def test_texture_is_kept():
    a = np.random.default_rng(1).random((64, 64, 3)).astype(np.float32)
    back = halves(resize(a, 2.0))
    assert abs(back.mean() - a.mean()) < 2e-3
    assert np.corrcoef(back.ravel(), a.ravel())[0, 1] > 0.98


def test_noise_is_taken_out_before_the_pixels_are_spread():
    noise = np.random.default_rng(2).normal(0.2, 0.02, (64, 64, 3)).astype(np.float32)
    img = LinearImage(noise, np.zeros(noise.shape[:2], bool))
    inp = Input()
    inp.noise.denoise_strength = 1.0
    one, two = (film_input(inp, img, None, s, CancelToken(), with_before=False).lin for s in (1.0, 2.0))
    np.testing.assert_allclose(two, resize(one, 2.0))


@pytest.mark.parametrize("grain", ["analytic_preview", "monte_carlo"])
def test_twice_the_size_is_the_same_film_scanned_finer(lib, grain):
    rs = session(lib, "generic-bw-pan-400", "bw-standard", "scan-neutral", grain=grain)
    img = LinearImage(np.full((64, 64, 3), 0.18, np.float32), np.zeros((64, 64), bool))
    one, two = (PhysicalRenderer(lib.curve_roots).render(rs, img, None, s, CancelToken(), with_before=False).data[..., :1] for s in (1.0, 2.0))
    assert two.shape[:2] == (128, 128)
    assert abs(two.mean() - one.mean()) < 0.03
    assert two.std() > 1.3 * one.std()  # a quarter of the film per pixel
    if grain == "monte_carlo":  # the very same grains
        assert np.corrcoef(halves(two).ravel(), one.ravel())[0, 1] > 0.9


def test_batch_export_at_twice_the_size(lib, tmp_path):
    import tifffile
    from PIL import Image

    f = tmp_path / "a.tif"
    tifffile.imwrite(f, np.full((40, 60, 3), 0.18, np.float32), photometric="rgb")
    batch.apply_preset(lib, [f], "session-bw-example")
    assert batch.export(lib, [f], tmp_path / "out", ".png", 2.0).summary() == "1 done"
    with Image.open(tmp_path / "out" / "a.png") as im:
        assert im.size == (120, 80)
