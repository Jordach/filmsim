"""Renderer interface (§5.4).  Headless: no GUI imports."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..presets.session import ResolvedSession


class Cancelled(Exception):
    pass


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise Cancelled()


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class LinearImage:
    """Scene-linear RGB, float32 HxWx3, plus a mask of clipped sensor pixels."""

    data: np.ndarray
    clipped: np.ndarray  # bool HxW
    source: str = ""
    white_balance: str = "none"
    is_raw: bool = False
    # resolution relative to the full source (0.5 for a half-size RAW decode)
    scale: float = 1.0
    # the plain decode for the "before" view, when ``data`` has a white-balance
    # choice or highlight reconstruction in it (None: ``data`` is plain)
    reference: np.ndarray | None = None
    # embedded lens distortion: (radii, source radius factor), 1 = corner
    lens_profile: tuple[np.ndarray, np.ndarray] | None = None
    focal_length_mm: float | None = None  # as recorded in the file
    lens_name: str = ""
    # the white-balance filter in ``data``: gains relative to daylight (green = 1),
    # and XYZ → the channels they act on
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    wb_from_xyz: np.ndarray | None = None
    camera_to_srgb: np.ndarray | None = None  # RAWs: the matrix that made ``data`` from camera RGB

    # the last preview's input (settings, ``FilmInput``): most edits leave it alone
    prepared: tuple | None = field(default=None, repr=False, compare=False)
    # the last preview's developed film (what it was made with, its light and dyes): scan and print settings leave that alone
    developed: tuple | None = field(default=None, repr=False, compare=False)

    def resize_factor(self, scale: float) -> float:
        """Resize factor for a render at ``scale`` of the full source."""
        return scale / self.scale

    @property
    def full_hw(self) -> tuple[int, int]:
        """Height and width of the full source, in pixels."""
        h, w = self.data.shape[:2]
        return round(h / self.scale), round(w / self.scale)


@dataclass
class DisplayImage:
    """Display-referred RGB, float32 HxWx3 in [0, 1]."""

    data: np.ndarray
    before: np.ndarray | None = None  # unprocessed input at the same scale
    clipped: np.ndarray | None = None  # saturated photosites, aligned with ``data``
    before_clipped: np.ndarray | None = None  # the same, aligned with ``before``
    placeholder: bool = True
    note: str = ""
    screen: tuple | None = None  # ``data`` and ``before`` as Qt pictures, if already made


class Renderer(Protocol):
    def render(
        self,
        session: ResolvedSession,
        image: LinearImage,
        roi: Rect | None,
        scale: float,
        cancel: CancelToken,
        with_before: bool = True,
    ) -> DisplayImage: ...
