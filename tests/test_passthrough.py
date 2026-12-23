"""Passthrough (no film, no developer), and the groups of the preset lists."""

from __future__ import annotations

import numpy as np
import pytest

from filmsim.io.raw import linear_to_srgb
from filmsim.presets import sidecar
from filmsim.presets.groups import MINE, OTHER, group_of, grouped, is_paper
from filmsim.presets.library import Library, PresetEntry
from filmsim.presets.session import resolve_session
from filmsim.render.interface import CancelToken, LinearImage, Rect
from filmsim.render.physical import select_renderer


@pytest.fixture(scope="module")
def lib():
    return Library()


def picture():
    rng = np.random.default_rng(1)
    return LinearImage(rng.random((40, 60, 3), np.float32), np.zeros((40, 60), bool))


def render(lib, output, image, dev="passthrough-development", ev=0.0, roi=None, **scan):
    ses = resolve_session(lib, "session-example").resolved
    ses.stock, ses.development, ses.output = (lib.resolve(p).model for p in ("passthrough", dev, output))
    if scan:
        ses.output.scan = ses.output.scan.model_copy(update=scan)
    if ses.output.print is not None:
        ses.paper_stock, ses.paper_development = (lib.resolve(p).model for p in (ses.output.print.paper_stock, ses.output.print.paper_development))
    ses.session.input.exposure_offset_ev = ev
    r, why = select_renderer(ses)
    assert why == ""
    return r.render(ses, image, roi, 1.0, CancelToken())


def test_a_scan_is_the_picture_itself(lib):
    img = picture()
    out = render(lib, "scan-neutral", img, ev=-1.0)
    assert np.array_equal(out.data, linear_to_srgb(img.data * 0.5))
    assert "NO SIMULATION" in out.note and not out.placeholder
    pushed = render(lib, "scan-neutral", img, dev="c41-push-1", ev=-1.0)  # no developer either
    assert np.array_equal(out.data, pushed.data)
    assert render(lib, "scan-neutral", img, blur_px=2.0).data.std() < out.data.std()  # the scan's own settings still work


@pytest.mark.parametrize("output", ["print-ra4-neutral", "print-bw-multigrade", "print-cyanotype", "print-salt"])
def test_a_print_is_a_positive_with_mid_grey_in_place(lib, output):
    steps = 0.18 * 2.0 ** np.arange(-3, 3)
    ramp = np.repeat(np.repeat(steps, 12)[None, :, None], 40, 0).repeat(3, 2).astype(np.float32)
    out = render(lib, output, LinearImage(ramp, np.zeros(ramp.shape[:2], bool)))
    got = out.data.reshape(40, 6, 12, 3).mean(axis=(0, 2))
    assert (np.diff(got.mean(axis=1)) > 0).all()
    grey = got[3] @ [0.2126, 0.7152, 0.0722]
    assert "no film" in out.note
    if output != "print-cyanotype":  # nor is any grey neutral there
        assert grey == pytest.approx(float(linear_to_srgb(np.float32([0.18]))[0]), abs=0.02)
    if output == "print-ra4-neutral":
        assert np.ptp(got[3]) < 0.01


def test_colours_keep_their_order_on_colour_paper(lib):
    colours = np.float32([[0.5, 0.05, 0.05], [0.05, 0.4, 0.05], [0.05, 0.05, 0.5]])
    img = np.repeat(np.repeat(colours[:, None], 20, 1), 20, 0).reshape(60, 20, 3)
    out = render(lib, "print-ra4-neutral", LinearImage(img, np.zeros((60, 20), bool))).data.reshape(3, 20, 20, 3).mean(axis=(1, 2))
    assert out.argmax(axis=1).tolist() == [0, 1, 2]


def test_a_region_equals_the_same_part_of_the_whole(lib):
    img = picture()
    whole = render(lib, "print-ra4-neutral", img).data
    part = render(lib, "print-ra4-neutral", img, roi=Rect(10, 5, 30, 20)).data
    assert np.abs(part - whole[5:25, 10:40])[4:-4, 4:-4].max() < 2e-3


def test_validation(lib):
    assert not lib.resolve("passthrough").issues
    e = PresetEntry("x", "stock", {**lib.get("passthrough").data, "id": "x", "kind": "paper"})
    assert any(i.is_error for i in lib.view([e]).resolve("x").issues)


# ---------------------------------------------------------------- groups


def test_every_builtin_has_a_group(lib):
    for t in ("stock", "development", "output", "session"):
        for e in lib.by_type(t):
            assert group_of(lib, e) not in (MINE, OTHER), e.id
    assert is_paper(lib, "salt-paper") and not is_paper(lib, "tintype-plate")
    order = [g for g, _ in grouped(lib, lib.by_type("stock"))]
    assert order[:3] == ["No simulation", "Generic", "Experimental"] and order[-1] == "Vintage"


def test_sidecars_from_before_the_group_field_still_match(lib):
    now = sidecar.snapshot(lib, "velvia-50-style")
    old = {k: v for k, v in now.items() if k != "group"}
    old["scan_profile"] = {"mode": "dyes"}  # without the later field ``neutral``
    assert "neutral" in now["scan_profile"]
    assert sidecar.same_look(old, now)
    assert not sidecar.same_look(old | {"box_iso": 51}, now)
