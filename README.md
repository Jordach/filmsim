# filmsim

A film emulsion simulator for camera RAW files, built around the idea that
**the simulation is the interface**: every layer of a stock (spectral
sensitivity, stack position, grain populations, response, dye, couplers) is an
editable object, and presets are plain JSON with inheritance.

**Status: Phase 6 built (B&W, colour negative and slide film, cross-processing, prints on colour and B&W paper, tiled and GPU rendering).** Presets, validation, CLI and
the editor GUI, plus a physical **film simulation**:

- a white-balance filter in front of the film: neutral picker, temperature and tint, light sources, red and blue;
- lens distortion correction (the profile embedded in Fujifilm RAFs, used by itself for new images, a lens from the Lensfun database that comes with darktable, or manual),
  clipped-highlight reconstruction, brightness, contrast, highlights, shadows, gamma, saturation and hue before the film;
- spectral exposure from linear RAW;
- optional halation and layer MTF, switched by the stock preset (on for films made from a datasheet);
- Boolean-model silver grain from log-normal populations with a Poisson
  hit threshold, rendered analytically (preview) or by Monte Carlo (every
  grain);
- development: time, contrast, fog, solvent, exhaustion and DIR adjacency
  effects, reversal;
- colour negative: a stack of layers and filters, dye clouds, masking couplers,
  DIR couplers between layers, and halation that favours the bottom layer;
- a scanner that reads the film spectrally and inverts each channel through the
  stock's own curve, which removes the orange mask;
- colour slides: a first developer, then a colour developer that runs to completion,
  and a view of the slide as the eye sees it on a light box;
- cross-processing: slide film in C-41, as steep as the slide itself, in a scanner set up for ordinary negatives;
- prints: an enlarger with colour or contrast filters exposes the paper through the negative, and
  the paper is developed by the same engine;
- a calibration harness.

- the film `passthrough` leaves film and developer out: a scan is then the picture as it came in, and a print shows only
  what the paper does, from a perfect negative of the picture.

What can't be simulated, such as a stock without an emulsion layer, uses the **placeholder renderer** (red badge). See
[`docs/filmsim-brief.md`](docs/filmsim-brief.md) for the plan and
[`docs/decisions.md`](docs/decisions.md) for the decisions and open
questions.

## Setup

See [`docs/install.md`](docs/install.md): the Windows package, or from source on Windows and Linux. In short, from source:

```sh
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

Renders use the graphics card through OpenCL, which comes with the card's normal driver. Only NVIDIA cards have been
tried so far. Without a usable card everything runs on the CPU: a full-size export then takes about 7 s instead of 2 to 3 s,
and Monte Carlo grain takes hours instead of a minute.

*Edit › Preferences…* sets how many CPU threads are used, whether the graphics card is, and
the export defaults: format, size, folder, JPEG quality and PNG compression.

PySide6 is capped below 6.10 because Anaconda's bundled MSVC runtime is too
old for newer wheels (see `docs/decisions.md`).

## Run

```sh
.venv\Scripts\filmsim-gui [image.ARW or folder]   # GUI
.venv\Scripts\filmsim validate presets\*\*.json
.venv\Scripts\filmsim resolve presets\stocks\impossible-no-yellow-filter.json --provenance
.venv\Scripts\filmsim schema export          # regenerate schemas/
.venv\Scripts\filmsim render photo.RAF -o out.png          # with photo.RAF.rdv if present
.venv\Scripts\filmsim render session-bw-example -o out.png [--input photo.ARW] [--scale 0.5] [--grain monte_carlo]
.venv\Scripts\filmsim batch apply session-example photos\        # each RAW gets its own .rdv; adjusted images keep theirs
.venv\Scripts\filmsim batch export photos\ -o exported\ [--format tif]   # each with its own settings
.venv\Scripts\filmsim calibrate generic-bw-pan-400 [-d bw-standard] [--mc]   # curve, ISO, gradient, RMS granularity
.venv\Scripts\filmsim calibrate tri-x-400-style -d d76-standard   # stocks made from datasheets: see presets/stocks/*-style.json
.venv\Scripts\filmsim calibrate portra-400-style   # colour negatives: Portra 400 and 160, Ektar 100, Gold 200, Superia X-TRA 400, Pro 400H
.venv\Scripts\filmsim calibrate velvia-50-style   # slides, in e6-standard: Velvia 50 and 100, Provia 100F
.venv\Scripts\filmsim calibrate kodachrome-64-style   # also 25 and 200, in k14-standard
.venv\Scripts\filmsim calibrate vision3-500t-style   # tungsten film, in ecn2-standard
.venv\Scripts\filmsim calibrate tintype-plate -d collodion-iron   # vintage: also daguerreotype-plate; papers through print-cyanotype and print-salt
.venv\Scripts\python -m pytest               # tests (GUI tests run offscreen)
.venv\Scripts\ruff check src tests tools
```

## Layout

```
src/filmsim/
  schema/    resolved models with field metadata, generated partial models, JSON Schema export
  presets/   JSON(C) I/O, id-paths, inheritance + provenance, validation, library, session, stock ops
  sim/       film engine: colorimetry, spectral upsampling, exposure, grain (analytic + numba
             Monte Carlo), development, scanner, denoise, target fitting, calibration harness
  render/    Renderer protocol, PhysicalRenderer (film, scans and prints), PlaceholderRenderer, analytic curve estimate
  io/        RAW (rawpy, linear; half size up to preview scale 0.5, full size above) / TIFF / PNG loading
  gui/       document (undo stack, edit targets), panels, widgets
  batch.py   one preset over many images, and export with each image's own sidecar
  cli.py
presets/     built-in presets (read-only; illustrative values, not calibrated)
schemas/     exported JSON Schema (checked in; a test fails if stale)
tools/       make_builtin_presets.py makes the generic presets, make_debias_stocks.py the neutral ones; make_*_stocks.py those that follow a datasheet, the vintage processes and the experiments,
             from curves that trace_datasheet.py reads out of its PDF (tools/film_data/)
```

Built-in presets are read-only: the app never writes to their folder, and a
built-in id can't be reused. Saving a changed built-in asks for a new id and
stores it with your own presets (*Presets → Open my presets folder*).
User presets live in the platform user-data dir (`…/filmsim/presets`). Set
`FILMSIM_USER_DIR` to override it.

## Using the GUI

- **Images and sidecars:** opening `abc.RAF` loads its settings from `abc.RAF.rdv`
  beside it. An image without one copies the session preset in use into a new
  sidecar, and edits save themselves. A sidecar holds every setting, with copies of
  the stock, development and output presets, so changing or deleting a preset never
  changes your images. *Save as session preset* makes
  a preset from an image, and double-clicking a session preset applies it to the
  open image. *File → Close image* goes back to editing the session preset.
- **Thumbnails (bottom):** *File → Open folder…*, or drop a folder or images on the window. Double-click a thumbnail to open it (it gets a frame), or step with
  Space and Shift+Space. The status bar shows which one is open, as `folder/file.RAF (1/10)`. An orange dot marks images you have adjusted, the tooltip says if an image was opened. The thumbnails are the camera's previews, without the film.
  Select several with Ctrl or Shift and right-click to add them to the batch.
- **Copy settings:** open the image to copy from, select others in the strip (Ctrl+A for all), then right-click → *Copy settings of …*. The Input tab's settings aren't copied.
- **Variation:** *manufacturing variation* on the Stock tab and *development variation* on the Development tab add small random differences, as between two real
  rolls. The same seed always gives the same differences. Seeds are kept with the image and in session presets, so a batch under one preset is like one roll.
- **Batch:** *File → Batch…* gives many images a session preset, each in its own sidecar,
  and exports them. The size and grain chosen there, such as 2x with Monte Carlo, are for those exports only. Double-click an image in the list to open and correct it first.
  It asks first and says how many images change. Images you have adjusted (orange dot) are left alone unless you tick *Also replace adjusted images*.
- **White balance:** *Pick neutral…*, then click something that should be grey. *Edit as
  temperature* turns the result into temperature and tint sliders.
- **Red and blue balance** (Input → *red ±*, *blue ±*) tilt the colour of the light on the film. Two uses:
  - *The colour negatives' cyan.* The red density weights that Portra 400 and 160, Ektar 100, Gold 200, Superia X-TRA 400 and Pro 400H
    were fitted with start 10 nm too short, so their cyan dye is up to about 10% off. If their colours lean one way for you, a small tilt
    corrects it. It shifts all tones alike, so it is an approximation: shadows and highlights may keep a trace.
  - *Tungsten film in daylight.* `vision3-500t-style` and `cinestill-800t-style` turn daylight blue, as the real ones do. Red +0.75 and
    blue −0.95 do about what an orange 85 filter does.
- **Problems:** the status bar shows how many errors and warnings there are, click it for the list.
- **Preview:** Ctrl+0 fits, Ctrl+1 and Ctrl+2 show it at 100% and 200%, F6 is before/after, F7 marks clipped areas.
- **Histogram:** red, green and blue of the picture shown, below the presets. Drag its title to move it, for example below the settings on the right.
- **Layout:** remembered when the window closes. *View* shows and hides the panels, and has *Reset layout*.
- **Theme:** *View › Theme* is light, dark or the same as the system.
- **Prints:** Output → *Print*, or the presets `print-ra4-neutral` and `print-bw-multigrade`. The enlarger finds the filters for a neutral
  grey itself; your own filtration comes on top (more yellow filter makes the print bluer, more magenta greener). For B&W, the
  contrast filter goes from 00 (soft) to 5 (hard). Paper holds only about five stops, so prints have more contrast than scans.
  The paper's layers are on the Output tab, under *Paper layers*. Every film can be printed. *source* on the Output tab chooses what the paper is exposed through: the film itself, or a scan of it,
  which is how slides give positive prints (*auto* does this for you). `print-ra4-reversal` prints a slide straight onto the paper instead, with much more contrast.
- **Cross-processing:** choose a slide film and the development `c41-cross-process`. *set up for* on the Output tab decides how it is scanned: *c41* (what *auto* does here) shows
  the contrast and the drifting colours, *film* evens them out.
- **Paper negatives:** the film `paper-negative-multigrade` with `bw-paper-standard`. It holds few stops, so lower the contrast under Input.
- **Presets (left):** double-click to use a preset for the open image. 🔒 marks a
  built-in, ⚠ a user preset that shadows a built-in id, ● unsaved changes.
  Right-click for the rest: *Derive* creates a child that inherits the preset. The search box (Ctrl+F) searches all tabs.
  *Tags* above the film list shows only films with all of the ticked tags, e.g. Moody and B&W. To tag your own films, right-click one and choose *Tags*.
  Each stock shows its developers, the preferred one first. Your own stocks can have them too: add
  `"developers": ["d76-standard", "tmax-standard"]` to the preset file.
  Polaroid stocks and the vintage plates also set the film format. Your own can too: add `"film_format": "120 6×7"`, with a name from the format list on the Stock tab.
- **Inspector (right):** Input · Stock · Development · Output · Render.
  - Inherited values have a dimmed, italic label. Local values show a ↺
    reset-to-parent button. Hover any field to see where its value comes from.
  - Fields that no renderer uses yet carry **⊘ no preview**.
- **Before/after:** *before* is the image with only the exposure offset applied.
- **Clipped** marks full white (red) and full black (blue) in the picture shown, so
  it follows the exposure offset, and photosites clipped in the camera (magenta).
- **Halation and MTF** have a checkbox each (Stock → *Stock & base*, and above
  the layer order in Stock → *Layers*). A stock preset stores both, and applying a stock sets them.
  For a strong glow, also set the antihalation layer to *none* under *Stock & base*.
- **Preview:** film renders through the simulation, scanned or printed (neutral badge: grain mode, film µm per
  pixel, and for prints the paper and filters). Anything else shows the red **PLACEHOLDER RENDER** badge and the
  reason. Try the `session-bw-example` session. The preview always uses
  analytic grain; Monte Carlo grain (Render tab) is for exports.
- **Export size** (Render tab and batch window): 2x renders the film at twice the width and height, like a finer scan. It shows more of the
  grain, best with Monte Carlo, but adds no detail to the image itself. Fast B&W films get much
  harsher grain and lighter mid-greys at 2x, colour film suits it better. On the command line: `--scale 2`.
- **Toolbar → "Edits … go to":** *This image / session* (default) leaves preset
  files untouched. Use *Presets → Save overrides as new preset* to turn the
  overrides into a child preset. *The preset file* edits the preset itself;
  saving a built-in asks for a new id.
- **Validation (bottom):** errors block saving and rendering, warnings never
  block. Click an issue to jump to its field.
- **Undo/redo** covers every edit to preset or session contents. File
  operations (new, derive, rename, delete, import) are not undoable.

## Rewriting the app's text

`text/app-text.csv` lists the text in the app: preset notes, tooltips and messages. Write the new text in the column *new*; leave it empty to keep the
current text. Words in `{braces}` are filled in by the app and must stay as they are. Save it as CSV UTF-8.

```sh
.venv\Scripts\python tools\text_sheet.py check    # look for mistakes
.venv\Scripts\python tools\text_sheet.py apply    # put it into the app, and start a new sheet
.venv\Scripts\python tools\text_sheet.py export   # update the sheet; the column "new" is kept
```
