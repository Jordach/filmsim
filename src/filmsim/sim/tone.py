"""Scene contrast and gamma, applied to the linear image before the film.

Both act on scene luminance after the exposure offset, and scale R, G and B
together, so hue and saturation stay put:

* ``contrast`` c: ``Y → 0.18 · (Y / 0.18)^c``.  Mid-grey is fixed.
* ``gamma`` g: ``Y → Y^(1/g)``.  White (1.0) is fixed; g > 1 lifts the shadows.
"""

from __future__ import annotations

import numpy as np

from ..schema.models import Tone

MID_GREY = 0.18
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
FLOOR = 2.0**-16  # below this the gain is held constant


def apply_tone(lin: np.ndarray, tone: Tone, exposure_ev: float = 0.0) -> np.ndarray:
    """``lin`` excludes the exposure offset, and so does the result."""
    if tone.contrast == 1.0 and tone.gamma == 1.0:
        return lin
    ev = 2.0**exposure_ev
    y = np.maximum((lin @ LUMA) * ev, FLOOR)
    log_y = np.log(y)
    log_out = (np.log(MID_GREY) + tone.contrast * (log_y - np.log(MID_GREY))) / tone.gamma
    return (lin * np.exp(log_out - log_y)[..., None]).astype(np.float32)
