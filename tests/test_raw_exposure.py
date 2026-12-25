"""The exposure comes from the sensor's data only, never from what is in the picture."""

import numpy as np

from filmsim.io.raw import _decode


class Raw:
    raw_pattern = np.zeros((2, 2), int)

    def postprocess(self, **kwargs):
        self.kwargs = kwargs
        return np.zeros((2, 2, 3), np.uint16)


def test_libraw_does_not_scale_by_the_picture():
    raw = Raw()
    _decode(raw, True)
    assert raw.kwargs["no_auto_bright"] is True
    assert raw.kwargs["adjust_maximum_thr"] == 0.0
