# Decisions log

Confirmed with the user on 2026-12-21 (brief §2), before Phase 1 started.

| § | Decision |
|---|----------|
| 2.1 GUI toolkit | **PySide6 + pyqtgraph** |
| 2.2 Environment | **Anaconda Python 3.13 + plain `venv`/pip** (not uv). `pyproject.toml` is standard, so uv can be adopted later. Tooling: ruff, pytest, pytest-qt. |
| 2.3 Preset syntax | **Strict JSON on save**, `notes` on every preset; **JSONC accepted on load** (comments and trailing commas stripped). |
| 2.4 Curve files | **Inline arrays and CSV references** (relative path), plus an **Embed** action that inlines a referenced curve as `sampled`. |
| 2.5 Licence | **MIT**. Consequence: GPL-licensed data (e.g. agx-emulsion/darktable curves) must **not** be bundled. Check every data source's licence before importing. |
| 2.6 White balance into film | **None** by default; `as_shot` / `custom` behave like a conversion filter on the lens. |

## Implementation decisions taken during Phase 1

- **PySide6 pinned `<6.10`.** Anaconda's `python.exe` ships `msvcp140.dll`
  14.42; PySide6 6.10+ needs a newer runtime and fails with "DLL load failed
  while importing QtCore". 6.8/6.9 work.
- **Per-population `sensitivity` (schema extension).** A grain population may
  carry its own optional `sensitivity`, overriding the layer's. This expresses
  variable-contrast paper (the §4.4 generality test) as one mixed-emulsion layer
  whose blue-sensitive, narrow-spread population gives high contrast and whose
  green-sensitive, wide-spread population gives low contrast. That is how such
  papers are made, and contrast then emerges from the populations. The
  two-layer form is also expressible.
- **Discriminator change replaces wholesale.** When a child changes the
  discriminator of a nested union object (`model` of a spectral curve, `mode`
  of a response/MTF/halation/mask removal, or `role` of a layer), the child's
  object replaces the parent's instead of deep-merging. Otherwise fields of the
  old variant would leak into the new one. The top-level `mode` of an output
  preset still merges normally.
- **Sampled curves must match the app grid exactly** (`start_nm`, `step_nm` and
  length). That's the §4.9 "length doesn't match the grid" error.
- **`hits_to_develop` is an integer ≥ 0.** A value of 0 triggers the `< 1`
  warning.
- **Placeholder exposure mapping.** The placeholder maps linear scene value
  `v` to `log10 H = log10(v / 0.18) + log10(8 / box_iso)`. Mid-grey sits about
  one decade above the ISO speed point. This is only so that target curves are
  drawn in plausible logH units. It is not physics.
