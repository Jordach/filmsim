"""What the "Clipped" overlay marks.

* **Too bright / too dark**: pixels of the *displayed* picture that reached
  full white (any channel) or full black (every channel), at 8-bit display
  precision.  They follow the exposure offset and every other control.
* **Sensor**: photosites that saturated in the camera.  No exposure offset
  brings those back.
"""

from __future__ import annotations

import numpy as np

HALF_CODE = 0.5 / 255.0


def too_bright(rgb: np.ndarray) -> np.ndarray:
    return (rgb >= 1.0 - HALF_CODE).any(axis=-1)


def too_dark(rgb: np.ndarray) -> np.ndarray:
    return (rgb <= HALF_CODE).all(axis=-1)
