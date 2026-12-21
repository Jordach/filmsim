"""Renderer interface (§5.4).  Headless: no GUI imports."""

from __future__ import annotations

import threading
from dataclasses import dataclass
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


@dataclass
class DisplayImage:
    """Display-referred RGB, float32 HxWx3 in [0, 1]."""

    data: np.ndarray
    before: np.ndarray | None = None  # unprocessed input at the same scale
    clipped: np.ndarray | None = None
    placeholder: bool = True
    note: str = ""


class Renderer(Protocol):
    def render(
        self,
        session: ResolvedSession,
        image: LinearImage,
        roi: Rect | None,
        scale: float,
        cancel: CancelToken,
    ) -> DisplayImage: ...
