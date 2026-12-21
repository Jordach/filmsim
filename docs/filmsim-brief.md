# Film emulsion simulator — project brief

Working title: **filmsim**. Rename freely.

> **For Claude Code:** read this whole brief before writing code. Confirm the
> decisions in §2 with the user first. Then build **Phase 1 only** (§5): the
> JSON preset system and a GUI whose processing is a clearly labelled
> placeholder. Do not write simulation physics or GPU code yet. §3 and §6 are
> there so the data model you build now can carry the physics later without
> breaking changes.

---

## 1. What this is

A post-processing tool for camera RAW files that simulates photographic film
(black-and-white and colour) by modelling the emulsion itself: silver halide
grains, stacked colour layers, filter layers, dyes, development chemistry and
the final scan or print. It does not apply a "look" LUT.

The defining feature is that **the simulation is the interface**. Every layer of
a stock is an editable object: spectral sensitivity, position in the stack,
thickness, grain populations, response curve, dye, and coupler interactions.
Stocks are user-defined, not picked from a fixed list. Presets are plain JSON
files that can be saved, loaded, diffed, layered through inheritance, and tuned
further.

### Goals
- Full per-layer control of colour and B&W stocks, including stack order and
  impossible or creative stocks.
- Composable, human-editable JSON presets (stock / development / output /
  session) with inheritance.
- A physically grounded pipeline (later phases) where grain and tone come from
  the same underlying model.
- A scanner stage that inverts negatives properly, removing the orange mask and
  balancing each channel, so the user doesn't have to chain a separate tool.

### Non-goals (for now)
- Reproducing named commercial stocks with claimed accuracy.
- Plugin integration with darktable, GIMP or others.
- Video.

### Prior art and how this differs
- **darktable 5.8 `spektrafilm`**: spectral simulation of negative, development,
  print and scan, based on Andrea Volpato's spektrafilm/agx-emulsion work.
  Its limitations, as seen by the user: no control over individual colour
  layers, only the bundled stocks, and scanning a negative directly
  (print = "none") gives an uninverted negative, because inversion is left to a
  separate module.
- **Dehancer**: commercial, with good grain built from local image content;
  stock-preset driven.
- **Newson et al. 2017** and **Zhang et al. 2023**: grain rendering research
  that this project builds on (§3, §8).

---

## 2. Decisions to confirm with the user before starting

Ask these up front, ideally in one go. The recommended defaults are marked.

1. **GUI toolkit.** Recommended: **PySide6 + pyqtgraph**. It has mature custom
   widgets, draggable-point curve editors through pyqtgraph, `QUndoStack` for
   undo/redo, `QThreadPool` for background rendering, and an LGPL licence.
   Alternatives: Dear PyGui (fast and GPU-drawn, but undo and complex editors
   are DIY), or a local web UI (FastAPI + browser; nice widgets, but two
   languages).
2. **Python and environment.** Recommended: Python 3.11+, `uv`, `ruff`,
   `pytest`, `pytest-qt`.
3. **Preset file syntax.** Recommended: strict JSON on save, with a `notes`
   field on every object in place of comments. Optionally accept JSONC (with
   comments) on load.
4. **External curve files.** Recommended: support both inline arrays and CSV
   references by relative path (for digitised datasheet curves), plus an
   "embed" action that inlines a referenced curve for portability.
5. **Project licence.** This decides whether digitised curve data from other
   open-source projects (such as agx-emulsion) can be reused later. Check their
   licences before copying any data.
6. **Default white balance into the film.** Recommended: **none**. The film
   sees scene light, and colour is corrected at the scan or print stage, as
   with real film. Camera as-shot WB is an option, treated like a conversion
   filter on the lens.

---

## 3. The physical model (context; preserve these decisions)

Phase 1 doesn't implement any of this. The schema must be able to express all
of it, and later phases depend on these choices. Don't "simplify" them away.

1. **Grain is a Boolean model, not a Voronoi tessellation.** Grains are discs
   (projected crystals) at Poisson-random positions, with log-normal size
   distributions. They overlap, leave gaps, and stack through the emulsion
   depth. Voronoi fills the plane with no gaps and reads as
   crackle/reticulation. *The Worley/Voronoi machinery is still reused:* grains
   are generated procedurally from a hashed cell grid with a seeded RNG, never
   stored.
2. **Tone curves emerge from grain populations.** Bigger grains catch more
   photons, so they are faster and coarser. A grain develops once its photon
   hits (Poisson, from the exposure) reach a threshold. Sum this over the size
   distribution and you get the characteristic curve: a narrow size spread
   gives high contrast, a wide spread gives long latitude. Each layer can hold
   several populations (fast/slow). A user-drawn curve is a **target** that the
   backend fits populations to, which keeps grain and tone consistent.
3. **Film ISO is a property of the stock** (grain sizes and efficiency), separate
   from the RAW file's ISO, which is only sensor gain.
4. **Exposure comes from linear RAW data.** Camera RGB is turned into a spectrum
   by spectral upsampling (optionally helped by the camera's measured spectral
   sensitivities), then integrated against each layer's spectral sensitivity.
   Per-channel curves on RGB can't reproduce film's colour separation.
5. **No ray tracing inside the emulsion.** Grains (0.1–2 µm) are about the size
   of light's wavelength, so geometric optics doesn't hold. Light spread is
   modelled per layer as an MTF/PSF, either from datasheet MTF curves or derived
   from depth. Halation is a broad kernel from reflection off the back of the
   base; it reaches the bottom (usually red) layer first.
6. **Stack order is free in the editor, and the physics follows from it.**
   Silver halide is natively blue/UV-sensitive. Every emulsion layer responds to
   blue unless a filter layer above it removes the blue. Real colour stocks are
   blue → yellow filter → green → red. Other orders are allowed (the editor
   warns, never forbids), and their consequences have to emerge from the model.
7. **Sensor noise is a user dial.** The grain simulation re-samples photon shot
   noise at the film's scale, so keeping the full sensor noise counts it twice.
   Denoising, on the other hand, can smear real detail. `denoise_strength` runs
   from 0 (RAW as captured) to 1 (fully denoised), default 0.25. Clipped pixels
   carry no information. Flag them and offer highlight reconstruction, since
   film would have kept gradation on its shoulder there.
8. **Interlayer chemistry.** DIR couplers (development in one layer inhibits
   development nearby, in the same or another layer) drive saturation and edge
   sharpening. Masking couplers produce the orange mask. Developer exhaustion
   produces adjacency effects.
9. **Inversion belongs in the scanner stage.** Scanning a negative gives a
   positive by default (invert, remove the mask, balance per channel), as lab
   scanners do.
10. **Paper is just another stack.** Print paper is a layered emulsion, using
    the same model as film. One engine handles both the negative and the print.
11. **Seeded grain.** A session carries a seed. The same seed gives the same
    grain pattern, so changing a parameter shows that parameter's effect rather
    than reshuffled grain.

---

## 4. Data model and presets

### 4.1 Preset types and file envelope

There are four preset types, each in its own file:

| type          | what it holds                                                                         |
|---------------|---------------------------------------------------------------------------------------|
| `stock`       | a film or paper: base, ordered layer stack, couplers                                  |
| `development` | process, push/pull, time, contrast, developer behaviour, per-layer overrides          |
| `output`      | `scan` (inversion, mask removal, per-channel levels) or `print` (paper, enlarger, viewing) |
| `session`     | an input RAW, references to the three presets above, local overrides, render settings |

Every file starts with the same envelope:

```json
{
  "schema_version": 1,
  "type": "stock",
  "id": "generic-colour-neg-400",
  "name": "Generic colour negative 400",
  "notes": "",
  "inherits": null
}
```

- `id` is unique across all preset search paths, in kebab-case.
- `inherits` is the `id` of a preset of the same type, or `null`.
- `schema_version` is an integer. Migrations run on load (§4.10).

### 4.2 Units and conventions

| quantity               | unit / convention                                                    |
|------------------------|----------------------------------------------------------------------|
| wavelength             | nm. Common spectral grid 380–780 nm, 5 nm step (81 samples), app-configurable |
| sizes, thicknesses     | µm                                                                   |
| grain density          | grains per µm² of film area, per population                          |
| optical density        | log10                                                                |
| exposure (curves)      | log10 H, with H in lux·s                                             |
| spatial frequency      | cycles/mm                                                            |
| spectral curves        | stored linear (sensitivity normalised to peak 1); the GUI may show log |
| film format            | mm                                                                   |
| stack order            | array order; index 0 is the top (light enters first), and the base sits below the last layer |

Physical units are stored in JSON. The GUI may show friendly controls (such as
"fine ↔ coarse") mapped onto those units, but never stores UI units.

### 4.3 Spectral curves

One `SpectralCurve` type, used everywhere:

```json
{ "model": "bands", "bands": [ { "peak_nm": 545, "fwhm_nm": 60, "gain": 1.0 } ] }
```
```json
{ "model": "sampled", "start_nm": 380, "step_nm": 5, "values": [0.0, 0.01, 0.03] }
```
```json
{ "model": "file", "path": "curves/my-red-layer.csv", "column": "sensitivity" }
```
```json
{ "model": "edge", "cut_nm": 505, "slope_nm": 12, "pass": "above" }
```
```json
{ "model": "neutral", "value": 1.0 }
```

- `bands` is a sum of Gaussians. It covers ortho, pan, extended-red and dye
  absorption shapes.
- `edge` is a smooth step, for filter transmittance.
- `neutral` is flat, for silver density.
- A layer's **sensitivity** is
  `{ "native_blue": <0..1>, "sensitised": SpectralCurve }`. `native_blue` scales
  a built-in intrinsic silver-halide blue/UV response, kept in the app's spectral
  data and overridable. It is explicit so that the consequences of stack order
  and filters are visible and editable.

### 4.4 Stock

Top-level fields: `kind` (`film` | `paper`), `process_type`
(`colour_negative` | `colour_reversal` | `bw_negative` | `bw_reversal` |
`colour_paper` | `bw_paper`), `box_iso`, `base`, `layers`, `couplers`.

**Layer roles:**

- **`emulsion`**: `id`, `label`, `thickness_um`, `sensitivity`, `grain`,
  `response`, `dye`, `mtf`.
  - `grain`: `shape` (`cubic` | `tabular`; tabular takes an `aspect_ratio`),
    `fog_probability`, and `populations[]`. Each population has `id`,
    `mean_diameter_um`, `log_sigma`, `per_um2`, `quantum_efficiency`,
    `hits_to_develop`.
  - `response`: `{ "mode": "emergent" }` or
    `{ "mode": "target", "points": [[logH, D], ...] }`. In target mode the
    backend fits populations later; Phase 1 only stores and edits the points.
  - `dye`: `forms` (`yellow` | `magenta` | `cyan` | `silver` | `custom`),
    `spectral_density` (SpectralCurve), `max_density`, `cloud_radius_um`, and
    `masking_coupler`, which is `null` or
    `{ "spectral_density": SpectralCurve, "density": n }`.
  - `mtf`: `{ "mode": "derived" }` (from depth) or
    `{ "mode": "sampled", "points": [[cycles_per_mm, response], ...] }`.
- **`filter`**: `id`, `label`, `thickness_um`, `transmittance` (SpectralCurve),
  `removed_in_processing`.
- **`interlayer`**: `id`, `label`, `thickness_um`. A spacer that affects depth
  blur only.

**`base`:** `material`, `thickness_um`, `base_density`, `antihalation`
(`{ "type": "none" | "dyed_base" | "remjet", "strength": 0..1 }`), and
`halation` (`{ "mode": "derived", "back_reflectance": n }`, or explicit
`strength` / `spread_um`).

**`couplers.dir[]`:** a list of edges, `{ "from": layer_id, "to": layer_id,
"strength", "spread_um" }`. This is an edge list rather than a 3×3 matrix
because stocks can have any number of layers. `from == to` is same-layer
inhibition, which gives edge effects and acutance.

**Generality test for the schema:** it must be able to express variable-contrast
B&W paper. That is two emulsion populations or layers with different spectral
sensitivities (blue-sensitive high contrast, green-sensitive low contrast), with
contrast chosen by enlarger filtration. If the schema can't express that
cleanly, fix the schema.

### 4.5 Development

`process` (a free label such as `C-41`, `E-6`, `ECN-2`, `RA-4` or `B&W`),
`push_pull_stops`, `time_scale`, `contrast_scale`, `fog_scale`, `dir_scale`,
`developer` (`exhaustion`, `exhaustion_spread_um`, `solvent_action`), `reversal`
(bool), and `layer_overrides`, an object keyed by layer id, for example
`{ "red": { "contrast_scale": 1.05 } }`.

### 4.6 Output

`mode`: `scan` | `print`. Exactly one of `scan` / `print` is non-null.

- **`scan`**: `invert` (`auto` | `always` | `never`; `auto` inverts negatives
  but not reversal stocks), `mask_removal` (`{ "mode": "auto" }` or
  `{ "mode": "manual", "base_rgb": [r, g, b] }`), `auto_balance`, `channels`
  (`r`/`g`/`b`, each with `black`, `white`, `gamma`), `blur_px`, `sharpen`
  (`amount`, `radius_px`), `output_colourspace`.
- **`print`**: `paper_stock` (a stock id of kind `paper`), `paper_development`
  (a development id), `enlarger` (`illuminant`, `filtration_cc` `{c, m, y}`,
  `exposure_stops`, `diffusion`), `viewing` (`illuminant`, `flare`),
  `output_colourspace`.

### 4.7 Session

```json
{
  "schema_version": 1,
  "type": "session",
  "id": "session-example",
  "name": "Example session",
  "notes": "",
  "inherits": null,
  "input": {
    "path": "photos/DSC01234.ARW",
    "exposure_offset_ev": 0.0,
    "white_balance": "none",
    "noise": { "denoise_strength": 0.25 },
    "highlights": { "reconstruction": "none" },
    "camera_spectral_sensitivity": null,
    "spectral_upsampling": "placeholder"
  },
  "film": {
    "stock": "generic-colour-neg-400",
    "format": { "label": "135", "width_mm": 36, "height_mm": 24 },
    "development": "c41-standard"
  },
  "output": "scan-neutral",
  "overrides": { "stock": {}, "development": {}, "output": {} },
  "render": { "preview_scale": 0.25, "grain": "analytic_preview", "seed": 1234 }
}
```

- `input.white_balance` is `none` | `as_shot` | `custom` (see §2.6).
- `input.highlights.reconstruction` is `none` | `inpaint` | `extend`.
- `render.grain` is `analytic_preview` | `monte_carlo`.
- `overrides` are partial presets, merged using the inheritance rules (§4.8).
  The GUI provides "Save overrides as new preset…".

### 4.8 Inheritance and overrides

- Resolve the chain to its root, and report a cycle as an error.
- Merge parent → child:
  - Objects merge recursively.
  - Scalars are replaced.
  - **An omitted key inherits; `null` explicitly sets none.** (This is not
    RFC 7396, where `null` deletes a key.)
- **Arrays of objects with an identity key merge by that key.** The key is `id`
  for `layers` and `populations`, and the pair (`from`, `to`) for `couplers.dir`.
  - A matching child entry deep-merges into the parent entry.
  - A new key is appended.
  - `{ "id": "x", "remove": true }` deletes an entry.
  - An optional `layer_order: [ids]` on a child stock reorders the resolved
    layers, and must list each resolved id exactly once.
- All other arrays (bands, sampled values, curve points) are replaced wholesale.
- Use **two model layers**: a *partial* model for files on disk (every field
  optional) and a *resolved* model that is complete and fully validated. The
  renderer only ever sees resolved models.
- The resolver records **per-field provenance**: which preset in the chain
  supplied each value. The GUI uses it (§5.3).

### 4.9 Validation

There are two severities.

- **Errors** block saving and rendering:
  - structural or type problems
  - duplicate ids
  - a stock with no emulsion layer
  - a sampled curve whose length doesn't match the grid
  - curve points that don't increase in logH
  - references to unknown preset or layer ids
  - a bad `layer_order`
  - an inheritance cycle
  - a `type` mismatch in `inherits`
- **Warnings** are shown but never block. They flag things that are physically
  unusual but allowed, for example:
  - an emulsion layer with `native_blue > 0` that has no blue-blocking filter
    above it, while another layer above is meant to own blue ("blue light will
    also expose this layer")
  - a colour stock with no layer forming a given dye
  - `hits_to_develop` < 1
  - a `log_sigma` that is extreme

Error and warning messages carry a JSON path to the offending field, so the GUI
can jump to it.

### 4.10 Storage and I/O

- **Search paths:** built-in `presets/` in the repo (read-only, shipped), then
  the user directory (`platformdirs` user data dir `/filmsim/presets`). A user
  preset with the same id as a built-in shadows it, and the UI shows a warning.
- **Layout:** `presets/{stocks,development,output,sessions}/<id>.json`, plus
  `curves/` for CSVs.
- **Stable formatting on save:**
  - 2-space indent, UTF-8, trailing newline
  - keys in model field order
  - floats in shortest round-trip form
  - The aim is clean git diffs.
- **A child preset saves only its local fields**, never the resolved values.
- **Migrations:** `migrate.py` holds a function per version step. Loading an old
  file migrates it in memory, and saving writes the current version.
- **JSON Schema** files are exported from the models into `schemas/` and
  checked in. This gives editors such as VS Code autocomplete and validation
  when presets are edited by hand.

### 4.11 Starter presets (illustrative values, not calibrated)

Ship these built-ins:

- `generic-colour-neg-400`
- `generic-bw-pan-400`
- `generic-colour-reversal-100`
- `generic-ra4-paper`
- `generic-vc-bw-paper` (the variable-contrast test)
- `impossible-no-yellow-filter` (inherits the colour neg, removes the filter)
- `c41-standard`, `c41-push-1`, `bw-standard`, `ra4-standard`
- `scan-neutral`, `print-ra4-neutral`

Don't name presets after real commercial stocks.

**`generic-colour-neg-400`**

```json
{
  "schema_version": 1,
  "type": "stock",
  "id": "generic-colour-neg-400",
  "name": "Generic colour negative 400",
  "notes": "Illustrative starter values. Not calibrated to any real stock.",
  "inherits": null,
  "kind": "film",
  "process_type": "colour_negative",
  "box_iso": 400,
  "base": {
    "material": "triacetate",
    "thickness_um": 125,
    "base_density": 0.05,
    "antihalation": { "type": "dyed_base", "strength": 0.6 },
    "halation": { "mode": "derived", "back_reflectance": 0.04 }
  },
  "layers": [
    {
      "id": "blue",
      "role": "emulsion",
      "label": "Blue-sensitive, forms yellow dye",
      "thickness_um": 4.0,
      "sensitivity": {
        "native_blue": 1.0,
        "sensitised": { "model": "bands", "bands": [] }
      },
      "grain": {
        "shape": "cubic",
        "fog_probability": 0.002,
        "populations": [
          { "id": "fast", "mean_diameter_um": 1.1, "log_sigma": 0.35, "per_um2": 2.5, "quantum_efficiency": 0.4, "hits_to_develop": 4 },
          { "id": "slow", "mean_diameter_um": 0.55, "log_sigma": 0.3, "per_um2": 9.0, "quantum_efficiency": 0.4, "hits_to_develop": 4 }
        ]
      },
      "response": { "mode": "emergent" },
      "dye": {
        "forms": "yellow",
        "spectral_density": { "model": "bands", "bands": [ { "peak_nm": 450, "fwhm_nm": 70, "gain": 1.0 } ] },
        "max_density": 2.2,
        "cloud_radius_um": 3.0,
        "masking_coupler": null
      },
      "mtf": { "mode": "derived" }
    },
    {
      "id": "yellow_filter",
      "role": "filter",
      "label": "Yellow filter",
      "thickness_um": 1.0,
      "transmittance": { "model": "edge", "cut_nm": 505, "slope_nm": 12, "pass": "above" },
      "removed_in_processing": true
    },
    {
      "id": "green",
      "role": "emulsion",
      "label": "Green-sensitive, forms magenta dye",
      "thickness_um": 5.0,
      "sensitivity": {
        "native_blue": 1.0,
        "sensitised": { "model": "bands", "bands": [ { "peak_nm": 545, "fwhm_nm": 60, "gain": 1.0 } ] }
      },
      "grain": {
        "shape": "tabular",
        "aspect_ratio": 6.0,
        "fog_probability": 0.002,
        "populations": [
          { "id": "fast", "mean_diameter_um": 1.3, "log_sigma": 0.35, "per_um2": 2.0, "quantum_efficiency": 0.45, "hits_to_develop": 4 },
          { "id": "slow", "mean_diameter_um": 0.6, "log_sigma": 0.3, "per_um2": 8.0, "quantum_efficiency": 0.45, "hits_to_develop": 4 }
        ]
      },
      "response": { "mode": "emergent" },
      "dye": {
        "forms": "magenta",
        "spectral_density": { "model": "bands", "bands": [ { "peak_nm": 550, "fwhm_nm": 80, "gain": 1.0 } ] },
        "max_density": 2.4,
        "cloud_radius_um": 3.5,
        "masking_coupler": {
          "spectral_density": { "model": "bands", "bands": [ { "peak_nm": 445, "fwhm_nm": 60, "gain": 1.0 } ] },
          "density": 0.35
        }
      },
      "mtf": { "mode": "derived" }
    },
    {
      "id": "red",
      "role": "emulsion",
      "label": "Red-sensitive, forms cyan dye",
      "thickness_um": 5.0,
      "sensitivity": {
        "native_blue": 1.0,
        "sensitised": { "model": "bands", "bands": [ { "peak_nm": 645, "fwhm_nm": 55, "gain": 1.0 } ] }
      },
      "grain": {
        "shape": "cubic",
        "fog_probability": 0.002,
        "populations": [
          { "id": "fast", "mean_diameter_um": 1.2, "log_sigma": 0.35, "per_um2": 2.2, "quantum_efficiency": 0.4, "hits_to_develop": 4 },
          { "id": "slow", "mean_diameter_um": 0.6, "log_sigma": 0.3, "per_um2": 8.5, "quantum_efficiency": 0.4, "hits_to_develop": 4 }
        ]
      },
      "response": { "mode": "emergent" },
      "dye": {
        "forms": "cyan",
        "spectral_density": { "model": "bands", "bands": [ { "peak_nm": 680, "fwhm_nm": 110, "gain": 1.0 } ] },
        "max_density": 2.4,
        "cloud_radius_um": 4.0,
        "masking_coupler": {
          "spectral_density": { "model": "bands", "bands": [ { "peak_nm": 530, "fwhm_nm": 70, "gain": 1.0 } ] },
          "density": 0.3
        }
      },
      "mtf": {
        "mode": "sampled",
        "points": [[2, 1.02], [10, 0.95], [20, 0.8], [40, 0.5], [80, 0.2]]
      }
    }
  ],
  "couplers": {
    "dir": [
      { "from": "green", "to": "red", "strength": 0.15, "spread_um": 12 },
      { "from": "red", "to": "green", "strength": 0.1, "spread_um": 12 },
      { "from": "blue", "to": "green", "strength": 0.08, "spread_um": 12 },
      { "from": "green", "to": "green", "strength": 0.1, "spread_um": 8 }
    ]
  }
}
```

**`generic-bw-pan-400`**

```json
{
  "schema_version": 1,
  "type": "stock",
  "id": "generic-bw-pan-400",
  "name": "Generic B&W panchromatic 400",
  "notes": "Illustrative starter values. Not calibrated to any real stock.",
  "inherits": null,
  "kind": "film",
  "process_type": "bw_negative",
  "box_iso": 400,
  "base": {
    "material": "triacetate",
    "thickness_um": 125,
    "base_density": 0.08,
    "antihalation": { "type": "dyed_base", "strength": 0.7 },
    "halation": { "mode": "derived", "back_reflectance": 0.04 }
  },
  "layers": [
    {
      "id": "emulsion",
      "role": "emulsion",
      "label": "Panchromatic emulsion",
      "thickness_um": 10.0,
      "sensitivity": {
        "native_blue": 1.0,
        "sensitised": {
          "model": "bands",
          "bands": [
            { "peak_nm": 540, "fwhm_nm": 60, "gain": 0.8 },
            { "peak_nm": 630, "fwhm_nm": 50, "gain": 0.7 }
          ]
        }
      },
      "grain": {
        "shape": "cubic",
        "fog_probability": 0.003,
        "populations": [
          { "id": "fast", "mean_diameter_um": 1.2, "log_sigma": 0.4, "per_um2": 3.0, "quantum_efficiency": 0.4, "hits_to_develop": 4 },
          { "id": "slow", "mean_diameter_um": 0.6, "log_sigma": 0.3, "per_um2": 10.0, "quantum_efficiency": 0.4, "hits_to_develop": 4 }
        ]
      },
      "response": { "mode": "emergent" },
      "dye": {
        "forms": "silver",
        "spectral_density": { "model": "neutral", "value": 1.0 },
        "max_density": 2.8,
        "cloud_radius_um": 0.0,
        "masking_coupler": null
      },
      "mtf": { "mode": "derived" }
    }
  ],
  "couplers": { "dir": [] }
}
```

**`impossible-no-yellow-filter`** (an inheritance example: removes one layer)

```json
{
  "schema_version": 1,
  "type": "stock",
  "id": "impossible-no-yellow-filter",
  "name": "Impossible: no yellow filter",
  "notes": "Green and red layers also record blue light.",
  "inherits": "generic-colour-neg-400",
  "layers": [ { "id": "yellow_filter", "remove": true } ]
}
```

**Development: `c41-standard` and `c41-push-1`**

```json
{
  "schema_version": 1,
  "type": "development",
  "id": "c41-standard",
  "name": "C-41 standard",
  "notes": "",
  "inherits": null,
  "process": "C-41",
  "push_pull_stops": 0,
  "time_scale": 1.0,
  "contrast_scale": 1.0,
  "fog_scale": 1.0,
  "dir_scale": 1.0,
  "developer": { "exhaustion": 0.2, "exhaustion_spread_um": 40, "solvent_action": 0.0 },
  "reversal": false,
  "layer_overrides": {}
}
```
```json
{
  "schema_version": 1,
  "type": "development",
  "id": "c41-push-1",
  "name": "C-41 push +1",
  "notes": "",
  "inherits": "c41-standard",
  "push_pull_stops": 1,
  "time_scale": 1.3
}
```

**Output: `scan-neutral`**

```json
{
  "schema_version": 1,
  "type": "output",
  "id": "scan-neutral",
  "name": "Neutral scan",
  "notes": "",
  "inherits": null,
  "mode": "scan",
  "scan": {
    "invert": "auto",
    "mask_removal": { "mode": "auto" },
    "auto_balance": true,
    "channels": {
      "r": { "black": 0.0, "white": 1.0, "gamma": 1.0 },
      "g": { "black": 0.0, "white": 1.0, "gamma": 1.0 },
      "b": { "black": 0.0, "white": 1.0, "gamma": 1.0 }
    },
    "blur_px": 0.0,
    "sharpen": { "amount": 0.0, "radius_px": 1.0 },
    "output_colourspace": "sRGB"
  },
  "print": null
}
```

---

## 5. Phase 1: GUI, presets and a placeholder pipeline

### 5.1 Stack (pending §2)

- Python 3.11+, managed with `uv`
- Pydantic v2 for models, validation and JSON Schema export
- PySide6 + pyqtgraph for the GUI
- `rawpy` (LibRaw) for RAW loading, `numpy`, `platformdirs`
- Tooling: `ruff`, `pytest`, `pytest-qt`

### 5.2 Architecture

```
filmsim/
  pyproject.toml
  src/filmsim/
    schema/      # Pydantic models (partial + resolved), units, field metadata, validators
    presets/     # io.py (load/save, stable format), resolve.py (inheritance, provenance),
                 # migrate.py, search_paths.py
    render/      # interface.py (Renderer protocol), placeholder.py
    io/          # raw.py: RAW → linear float32 preview image
    cli.py
    gui/
      app.py, main_window.py, document.py   # document = models + QUndoStack commands
      panels/    # input, stock, development, output, render
      widgets/   # layer_stack, spectral_editor, curve_editor, coupler_matrix,
                 # population_table, preset_browser
  presets/       # built-ins (stocks/, development/, output/, sessions/, curves/)
  schemas/       # exported JSON Schema, checked in
  tests/
```

Rules:

- **`schema/`, `presets/` and `render/` must not import any GUI code.** The
  backend must run headless.
- The GUI changes models only through **commands on a `QUndoStack`** in
  `document.py`. Build undo/redo in from the start; retrofitting it is painful.
- Put **field metadata in the schema**: unit, hard min/max (for validation), soft
  min/max (for slider range), step, and description (for tooltips), using
  `Field(json_schema_extra=...)`. Generate simple scalar forms from it, and
  hand-build only the complex widgets.

### 5.3 Window and panels

- **Left: preset browser.** Tabs for stocks, development, output and sessions.
  Built-in presets carry a lock icon, and shadowed ids show a warning. Actions:
  New, Duplicate, **Derive from** (creates a child with `inherits` set), Rename,
  Delete (user presets only), Import, Export, Reveal in folder.
- **Centre: preview.** The image, a before/after split, zoom (including 100%,
  for grain later), a clipped-highlight overlay toggle, and a visible
  **"PLACEHOLDER RENDER"** badge.
- **Right: inspector tabs:**
  - **Input:** open a RAW (or TIFF/PNG), exposure offset, white balance mode,
    denoise strength, highlight reconstruction, spectral upsampling method
    (placeholder list), and a camera spectral sensitivity file picker.
  - **Stock:**
    - **Layer stack:** a cross-section view with bands drawn proportional to
      thickness, light entering from the top and the base at the bottom. Drag to
      reorder; add an emulsion, filter or interlayer; duplicate or delete. Each
      layer shows a colour chip for its dye or peak sensitivity.
    - **Layer editor** for the selected layer:
      - Spectral sensitivity editor: parametric bands with sliders, or sampled
        with draggable points, plus `native_blue`.
      - Grain population table.
      - Response editor: toggle between emergent and target, with a draggable
        target curve.
      - Dye editor, including the masking coupler.
      - MTF editor: derived or sampled.
    - **Spectral overview plot:** every emulsion layer's sensitivity and every
      filter's transmittance, plus each layer's **effective sensitivity** (its
      own sensitivity × the transmittance of the filters above it) drawn dashed.
      This is a cheap multiply, so it is allowed in Phase 1, and it makes the
      consequences of stack order visible immediately.
    - **Coupler matrix:** a grid with the current emulsion layers as rows and
      columns, rebuilt when the stack changes. Click a cell to edit strength and
      spread.
    - **Base:** antihalation and halation settings.
  - **Development:** all fields, plus per-layer overrides keyed from the current
    stock's layers.
  - **Output:** a scan/print toggle. Print shows a paper stock picker; paper
    stocks open in the same stack editor.
  - **Render:** preview scale, grain mode, seed (with a "new seed" button).
- **Inheritance display.** Inherited values appear dimmed, and local overrides
  appear in normal weight with a "reset to parent" button. Hovering shows
  provenance ("from c41-standard").
- **Dirty state and validation.** Unsaved changes are marked. A validation panel
  lists errors and warnings, and clicking one jumps to its field. Errors block
  saving.
- **Session overrides.** Editing a referenced preset from inside a session can
  either edit the preset itself or write a session override; the user chooses,
  with session override as the default. "Save overrides as new preset…" turns
  overrides into a child preset.

### 5.4 Renderer interface and placeholder

```python
class Renderer(Protocol):
    def render(self, session: ResolvedSession, image: LinearImage,
               roi: Rect | None, scale: float, cancel: CancelToken) -> DisplayImage: ...
```

- Rendering runs on a worker thread, with roughly 150 ms debounce after edits,
  and is cancelled when a newer edit arrives. Build this now, because the real
  renderer will be slow.
- `PlaceholderRenderer` is deliberately trivial. Its job is only to prove that
  every control is wired up:
  1. Load the preview with `rawpy` at half size, as linear output (gamma 1,1),
     with no auto-bright, honouring the white balance mode.
  2. Apply the exposure offset.
  3. Map each emulsion layer to a display channel by dye (yellow → B,
     magenta → G, cyan → R, silver → all). Apply the target curve if the layer
     has one, otherwise a fixed S-curve, scaled by `contrast_scale`.
  4. Add Gaussian noise with sigma ∝ mean grain diameter, so the grain controls
     visibly do something.
  5. For a negative stock with `invert: never`, show the inverted (negative)
     image; otherwise show the positive.
  6. Show the placeholder badge.
- **Every control must change the preview** or be explicitly marked in the UI as
  "no preview effect yet".
- Optional stretch goal: in emergent mode, show a rough analytic curve from the
  grain populations, using a Poisson hit-threshold model per population, summed
  and scaled to `max_density`. Label it as an estimate.

### 5.5 CLI

- `filmsim validate <file>...`: prints errors and warnings with JSON paths, and
  exits non-zero on errors.
- `filmsim resolve <file>`: prints the fully resolved preset, with
  `--provenance` to annotate where each value came from.
- `filmsim schema export`: regenerates `schemas/`.

### 5.6 Tests

- Round-trip: load → save → load gives an equal model, and the saved bytes are
  stable.
- Inheritance:
  - deep merge
  - omit versus `null`
  - merge-by-id for layers and populations
  - merge by (`from`, `to`) for couplers
  - `remove`
  - `layer_order`
  - cycle detection
  - provenance
- Validation: one test per error and per warning listed in §4.9.
- The variable-contrast paper preset validates and resolves.
- The exported JSON Schema matches the models, via a test that fails if
  `schemas/` is stale.
- A migration scaffold (a v1 → v1 no-op) with a test.
- GUI smoke tests (pytest-qt):
  - open every panel
  - edit a field in each
  - undo and redo
  - save a derived preset
  - reorder layers and check that the effective-sensitivity plot updates

### 5.7 Phase 1 acceptance criteria

- [ ] The app launches, opens a RAW or TIFF, and shows the preview.
- [ ] Every built-in preset loads, validates and resolves.
- [ ] A new stock can be built from scratch and by "Derive from": add, remove
      and reorder emulsion, filter and interlayer layers; edit spectral
      sensitivity (bands and sampled), grain populations, response target, dye
      with masking coupler, MTF and couplers; save; reload with identical values.
- [ ] Inherited and local values are visually distinct, reset-to-parent works,
      and provenance shows on hover.
- [ ] Errors block saving and jump to their field; warnings show without
      blocking. Removing the yellow filter triggers the blue-exposure warning.
- [ ] Undo and redo cover every edit.
- [ ] Every control affects the placeholder preview or is marked as having no
      preview effect yet.
- [ ] The CLI's validate, resolve and schema export commands work.
- [ ] Tests pass, and `schemas/` is up to date.

---

## 6. Later phases (do not build yet)

- **Phase 2: B&W pipeline.**
  - Linear RAW → optional denoise → spectral upsampling → spectral exposure of a
    single layer.
  - Boolean-model grain, generated procedurally from hashed cells, with
    log-normal sizes and Poisson hits against a threshold.
  - Development → silver density → scan with inversion → display.
  - Two grain modes: analytic preview (Zhang et al. 2023) and Monte Carlo final
    render (Newson et al. 2017).
  - Torch for spectral integration and FFT convolutions; Numba CUDA or NVIDIA
    Warp for the per-grain kernels; a CPU fallback for development.
  - A **calibration harness**: simulate a step wedge, measure RMS granularity
    (48 µm aperture around D = 1.0) and the characteristic curve, and compare
    them with target figures. Population fitting is used for response target
    mode.
- **Phase 3: colour negative.**
  - The multi-layer stack, with filters and native blue response.
  - Per-layer depth blur from the MTF, and halation.
  - Dye clouds, DIR couplers and masking couplers.
  - Scanner mask removal and per-channel balance.
- **Phase 4: print and reversal.**
  - Paper stocks through the same engine, with enlarger illuminant, filtration
    and viewing.
  - The reversal process.
  - Variable-contrast B&W paper.
- **Phase 5: production.**
  - Tiled full-resolution rendering and batch export.
  - Performance work.
  - Optional plugin or host integration.

---

## 7. Working agreement

- Confirm §2 before starting. Make small, focused commits, each with tests.
- Treat the physics notes in §3 as decisions. If the code seems to need
  something that contradicts them, ask the user; don't silently change course.
- When a physical detail is unclear, leave a clearly marked TODO and a question
  for the user rather than inventing behaviour.
- Never present placeholder output as simulation output.

---

## 8. References

- Newson, Faraj, Galerne, Delon, *Realistic Film Grain Rendering*, IPOL 2017:
  https://www.ipol.im/pub/art/2017/192
- Zhang, Wang, Tian, Pappas, *Film Grain Rendering and Parameter Estimation*,
  ACM TOG 2023: https://doi.org/10.1145/3592127
- darktable 5.8 `spektrafilm` module documentation:
  https://docs.darktable.org/usermanual/5.8/en/module-reference/processing-modules/spektrafilm/
- "Spectral film simulations from scratch" (agx-emulsion), pixls.us:
  https://discuss.pixls.us/t/spectral-film-simulations-from-scratch/48209
- Film manufacturers' technical datasheets (characteristic curves, spectral
  sensitivity, spectral dye density, MTF, granularity). These are the source for
  calibrated stocks in later phases.
