"""Film simulation engine (Phase 2+).  Headless: no GUI imports.

Modules
-------
colour     CIE 1931 colour matching functions (analytic fit), illuminant, sRGB
upsample   camera RGB → spectrum (smooth linear basis)
exposure   per-layer / per-population spectral exposure, in photons per µm²
rng        counter-based hashed RNG shared by numpy and numba code
grain      Boolean-model grain statistics: development probability, LUTs,
           analytic (Zhang-style) mean and variance
mc         Monte Carlo Boolean-model renderer (Newson-style), numba
develop    development: thresholds, fog, covering power, adjacency/DIR
emulsion   build per-layer simulation models from resolved presets
scan       scanner stage: density, inversion, mask removal, display
denoise    sensor-noise reduction before the film sees the image
fit        population fitting for response target mode
calibrate  step wedge: characteristic curve, speed, RMS granularity
"""
