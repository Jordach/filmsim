# Import spektrafilm profiles, bundle none

**Build two things: a B&W preset you digitise yourself from Kodak's Tri-X 400 datasheet, and an importer that converts a user's own spektrafilm files into presets on their machine.** Only the first can ship under MIT. The spektrafilm profiles are CC BY-SA 4.0, and they are fitted models built from datasheets, not raw datasheet readings. A colour-negative profile supplies spectral sensitivities, tone curves, dye spectra and a minimum-density spectrum, and nearly all of that fits today's schema. In a throwaway test, Portra 400's greys were reproduced to about 0.002 D RMS. It does not supply grain, DIR strengths, layer geometry, box speed or development data. Colour will therefore look muted until filmsim has a stronger DIR mechanism. Three kinds of double counting (DIR, masking, filters) and a shifted exposure zero can spoil an import. So can a unit mismatch the research notes missed: datasheet sensitivities are per unit of energy, while filmsim counts photons. Tri-X 400 in D-76 also answers the open D7 question of which film and developer to match first.

*Evidence labels.* **Verified**: read in the source or datasheet, or computed from the files. **Experiment**: measured with a throwaway converter during this research, not in the repo. **Inferred**: reasoning. spektrafilm was read at `main` commit `3bb2c2d` (June 2026); its code was never run.

## Build Tri-X first, then the importer, then colour

| Step | Build | Why now | Needs from you |
|---|---|---|---|
| 1 | Energy-to-photon conversion for datasheet sensitivities (`S / λ`, renormalised to peak 1) | Steps 2 and 4 are both wrong without it | Nothing |
| 2 | "Tri-X 400 style" B&W stock, digitised from Kodak F-4017 | MIT-clean; B&W needs no engine work; the sheet also has granularity, MTF and development times | Confirm film and developer (D7); someone to trace and check the charts |
| 3 | Fit option: hold grain diameter, fit quantum efficiency, accept a granularity target | The present fit matches curves with impossible grains | Nothing |
| 4 | `filmsim import spektrafilm <file.json> --iso N`, writing to the user preset folder; Portra 400 first, Gold 200 second | Gives real curves and dyes for the colour pass without shipping them | Agree the licence approach |
| 5 | D8 with a `surface` sensitivity flag, a base density spectrum and a new DIR mode | Fixes halation and muted colour on imported stocks | Choose the DIR mechanism |
| 6 | D7: development matched to the Tri-X time series | Data exists for this film | Nothing further |

Five decisions are yours:

| Decision | Recommendation |
|---|---|
| Ship any spektrafilm-derived data? | No. If users ask later, use a separate CC BY-SA package, as darktable does |
| First film and developer for D7 | Tri-X 400, 35 mm, D-76, large tank, 20 °C |
| Should an imported film meter at box speed, or match spektrafilm's mid-grey placement? | Box speed. The two differ by about 1.2 stops for Portra 400 (see the exposure trap) |
| Add a DIR mode that shifts the receiving layer's exposure? | Yes, with today's behaviour as the default |
| Contact spektrafilm's author? | Optional. Nothing here depends on it |

## Profiles are fitted models on fixed grids

`main` holds 28 colour profiles: 16 negatives, 4 reversal films, 6 papers and 2 cine print films ([profiles](https://github.com/andreavolpato/spektrafilm/tree/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/data/profiles)). It has no B&W. The `dev` branch's `kodak_trix` is Tri-X *Reversal* 7266, not Tri-X 400 ([dev profiles](https://github.com/andreavolpato/spektrafilm/tree/dev/src/spektrafilm/data/profiles)).

Every file has the same three blocks: `metadata`, `info` tags and `data` arrays. Wavelengths run 380–780 nm in 5 nm steps, which matches filmsim. Exposure runs from log10 −3 to +4 in 256 samples ([config.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/config.py)). There is no schema version: `metadata.version` is only the package version, so an importer must check array shapes ([io.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/profiles/io.py)).

**The engine path is short.** Scene light is integrated against `10^log_sensitivity`, with zero log exposure defined as an 18.4% grey ([filming.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/runtime/stages/filming.py)). `density_curves` turns that into an amount per channel. The film's spectral density is then the sum of amount × `channel_density`, plus `base_density` ([develop.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/model/develop.py)). The curves are therefore **per-dye amounts above base, not Status M readings**, and they only make sense with their own dye spectra. For printing, the engine shines a filtered enlarger lamp through that density onto a paper profile ([printing.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/runtime/stages/printing.py)).

**The numbers are processed.** The author traced datasheet PDFs by hand and then adjusted them, mainly so a grey ramp reproduces without a tint ([forum post 143](https://discuss.pixls.us/t/spectral-film-simulations-from-scratch/48209/143)). Some curve ends were invented, and missing data came from "donor" stocks ([post 18](https://discuss.pixls.us/t/2026-q2-data-sheets-digitization-campaign/58032/18)). The README calls the dye densities generic "because they are usually not published" ([README](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/README.md)). In the old build script, Portra, Gold, Ektar, UltraMax and the Fujifilm negatives all start from one textbook dye set ([make_profiles.py](https://github.com/andreavolpato/spektrafilm/blob/v0.2.0-legacy/scripts/make_profiles.py)). **An imported Portra's dye panel does not describe Portra's own dyes.** The current build tool is private, so whether these donors still apply is inferred.

### Field-by-field mapping

| spektrafilm field | Unit or meaning | filmsim target | Conversion |
|---|---|---|---|
| `info.type`, `support`, `stage` | negative/positive; film/paper; filming/printing | `kind`, `process_type` | Direct. Use `stage`, because print films are tagged `film` |
| `info.reference_illuminant` | D55, tungsten or enlarger lamp | None | Keep in notes; tungsten stocks need the planned reference-light field |
| `info.antihalation` | strong / weak / no | `base.antihalation` | An ordering only; you choose the strengths |
| `info.densitometer`, `log_sensitivity_density_over_min` | How the source was read | None | Keep in notes |
| `log_sensitivity` (81×3) | Relative log10, energy-based, at the film surface | `sensitivity.sensitised` | `10^x / λ`, peak 1; `native_blue` = 0; no filter layers |
| `log_exposure` (256) | Relative; 0 = 18.4% grey | Exposure scale | Add log10(8/ISO), then correct the speed |
| `density_curves` (256×3) | Dye amount above base, after DIR on a grey ramp | `response` target, `dye.max_density` | Divide out filmsim's own inhibition, then fit |
| `density_curves_model` (3×3) | Three normal-CDF parts, **[channel, sublayer]** | Three `populations` | Centre → quantum efficiency, width → `log_sigma`, amplitude → count |
| `density_curves_layers` (256×3×3) | The same parts, **[exposure, sublayer, channel]** | None | Check only; note the swapped axes |
| `channel_density` (81×3) | Net dye spectrum; R, G, B = cyan, magenta, yellow | `dye.spectral_density`, `masking_coupler` | Split off a minimum mask |
| `base_density` (81) | D-min spectrum, including fog and orange mask | `base.base_density` is one number | Retained filter below all emulsions; `fog_probability` = 0 |
| `midscale_neutral_density` (81) | Grey patch spectrum; used only for plotting | None | Good import check |
| `hanatos2025_*` | Corrections for spektrafilm's own spectral reconstruction | None | Ignore |
| `metadata.*` | Licence, credit, source | `notes` (later a `source` block) | Copy in full |

Fields and shapes are from [io.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/profiles/io.py); the filmsim side is `src/filmsim/schema/models.py`.

## Five traps turn a good fit into a wrong film

**DIR couplers.** The stored curves already include coupler effects on a grey ramp, and spektrafilm derives "before couplers" curves from them ([couplers.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/model/couplers.py)). filmsim's target is the curve *before* adjacency and DIR (`sim/fit.py`). Passing the curves straight in applies inhibition twice, and `c41-standard` adds exhaustion of 0.2 even with no DIR edges. A fixed-point division removes it; with generic couplers the whole-film error stayed at 0.0014–0.0019 D RMS (experiment).

The strengths cannot be copied either. spektrafilm lowers the receiving layer's *log exposure*, while filmsim lowers its *density per grain*. On `main`, one matrix serves all negatives and is commented "just eyeballed" ([params_builder.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/runtime/params_builder.py)). Matching its effect at mid-grey needed filmsim strengths of about 0.3–0.85, against 0.08–0.15 today. That pushed `max_density` past its limit of 6 (experiment). This is the case for a new DIR mode.

**Masking.** The orange mask is already in the data, as slightly negative lobes in the dye spectra plus the orange base ([README](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/README.md)). Adding filmsim's usual masking couplers on top counts it twice. Use the smallest mask that keeps each dye non-negative, `mask = max × max(0, −net)` and `dye = net + mask / max`, and put the rest of D-min in the base. For Portra 400 that mask peaks at only 0.06–0.08 D, and D-min matched to 0.001 D (experiment). Many other splits give the same scan, so record the choice as an assumption.

**Filters and `native_blue`.** The sensitivities are measured at the film surface, so the yellow filter's effect is already in them. A second filter costs the green layer about a third of a stop. Setting `native_blue` to 1 without a filter adds 1.3–1.5 stops to green and red (experiment, Portra 400). Leaving the filter out has a cost: returning halation light would then reach the blue layer. D8's upper-layer absorption would be another double count. Hence the `surface` flag: skip upper layers for direct light, keep them for halation.

**Exposure zero.** Zero means mid-grey, not a speed point, and no ISO is stored. With the obvious offset of log10(8/ISO), Portra 400 measured **ISO 933** and Gold 200 **ISO 532**. Shifting by log10(measured/box) gave 397 and 200 without changing the fits (experiment). The consequence is easy to miss: the film then meters correctly, but Portra's mid-grey sits about 0.37 log units (1.2 stops) lower on its curve than in spektrafilm.

The notes explain the zero by a legacy rule, three stops above the green speed point ([legacy factory](https://github.com/andreavolpato/spektrafilm/blob/v0.2.0-legacy/agx_emulsion/profiles/factory.py)). They also measure 2.9–4.1 stops in the current files, so that rule no longer holds exactly. Kodak's sheet offers a better anchor. It has an absolute lux-second axis, prints "Log H Ref: −1.44", and gives a grey-card red density of 0.77–0.87 ([E-4050](https://www.kodakprofessional.com/sites/default/files/2025-07/e4050.pdf)). Use the grey-card density as a check on whichever placement you choose.

**Energy versus photons (not in the notes).** Kodak defines sensitivity as the reciprocal of exposure in erg/cm² ([F-4017](https://www.kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/f4017_TriX.pdf)). spektrafilm likewise multiplies it by a power spectrum ([illuminants.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/model/illuminants.py)). filmsim multiplies by *photons* per bin, which already contains a factor of λ (`sim/colour.py`, `sim/emulsion.py`; verified). Without dividing by λ, 650 nm is overweighted against 450 nm by about **0.53 stop**. In colour stocks each layer's level is re-anchored to grey, so only the shape within a layer shifts. In Tri-X, a single layer spanning the whole spectrum, reds would render visibly too light. The experiments above did not apply this correction. Grey fits should barely move, but re-check them.

Two smaller points. The built-in fit allows 10,000 grains/µm² while the schema stops at 1,000 (verified), and one run produced 2,859/µm² (experiment); step 3 fixes this. The notes also disagree on missing spectral ends: spektrafilm treats a null as no light ([conversions.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/utils/conversions.py)), while the experiment held the end value. Holding is the better choice for filmsim, because the gaps lie outside its scanner bands.

## What the profiles cannot supply

| Missing | What spektrafilm does instead | Where filmsim can get it |
|---|---|---|
| Grain | One global particle model ([params_schema.py](https://github.com/andreavolpato/spektrafilm/blob/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/src/spektrafilm/runtime/params_schema.py)) | RMS granularity where published; otherwise a labelled assumption |
| DIR strengths | One matrix, plus Velvia 100 and Provia 100F | Fit to a colour-separation target |
| Layer order, thickness | Not modelled | Generic C-41 template |
| Halation | Presets by tag | Your D3 physics |
| Box ISO | Not modelled | User input |
| Development time or developer | One curve per file; Portra 800 has two push files | Datasheets |
| MTF | Global scatter constants | Datasheet MTF charts |

**Granularity is harder for colour than the notes suggest.** They propose typing in the datasheet value, but Kodak's Portra 400 sheet gives only a Print Grain Index, which it says "cannot be compared to rms granularity" ([E-4050](https://www.kodakprofessional.com/sites/default/files/2025-07/e4050.pdf)). The `dev` branch has per-stock figures, such as 4.5 for Portra 400, but no source for them ([grain.toml](https://github.com/andreavolpato/spektrafilm/blob/dev/src/spektrafilm/data/presets/grain.toml)). Colour grain therefore stays an assumption and should be labelled as one. That sheet does supply per-channel MTF curves and base thickness (0.10 mm), which the profile lacks.

Reversal films and papers wait for Phase 4. filmsim's fit cannot yet follow a curve that falls with exposure, and a paper's layer speeds encode its filter pack, so they must not be normalised away.

## Licence: convert locally, bundle only your own data

*This is not legal advice. For a commercial release, ask a lawyer.*

**What is clear.** The code is GPLv3. The JSON profiles have been CC BY-SA 4.0 since 28 May 2026, covering copies, LUTs "or any other format that encodes the same content" ([licence file](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt)). Converted presets that are shared must carry credit, a link, a note of changes and the same licence. They cannot be relicensed as MIT. Decision §2.5 still reaches the right result, but it calls this data GPL, which is out of date. Import only files from v0.3.2 or later, because older ones came with only the GPL text.

**What practice shows.** darktable keeps the profiles in a separate CC BY-SA repository ([darktable-spektrafilm](https://github.com/darktable-org/darktable-spektrafilm)). vkdt, a BSD-2 project, ships converted data with the notice in its module readme ([vkdt](https://github.com/hanatos/vkdt/blob/master/src/pipe/modules/filmsim/readme.md)). Separately marked data inside a permissive project is therefore established practice, not a court ruling.

**What is uncertain.** No ruling was found on traced film curves. US law leaves raw facts free to copy ([Feist](https://www.law.cornell.edu/supremecourt/text/499/340)), but these profiles contain fitting and judgement, and an EU database right is possible. "It's only facts" is a weak basis for ignoring the terms. The README also claims tools "directly inspired by its methods" as derivatives. That is probably broader than copyright allows, but it shows what the author expects. The notes differ on the importer: one calls it the cleanest route, another leaves its status open. My reading is that CC BY-SA's duties attach to *sharing*, so private conversion is low risk ([legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en)). The author has not visibly answered a similar request from another MIT project ([issue 59](https://github.com/andreavolpato/spektrafilm/issues/59)).

**Consequences for filmsim.** Write the parser from the JSON format and translate no spektrafilm code. Do not use its spectral table, lamp filter or neutral-filter files, whose licence is an open question ([issue 84](https://github.com/andreavolpato/spektrafilm/issues/84)). Because `.rdv` sidecars hold full copies of the stock, **a sidecar sent to someone else shares the converted profile**. The credit must travel inside the preset, and export should warn. Rendered photos are not affected, according to the licence preamble.

## Tri-X 400's datasheet covers the whole B&W job

I opened Kodak's F-4017 (February 2016) to check this ([F-4017](https://www.kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/f4017_TriX.pdf)). The charts appear to be vector artwork, since the PDF contains no raster images, so they should trace accurately.

| Datasheet content | filmsim use |
|---|---|
| D-76 curves at 6, 8, 10 and 12 min, 35 mm and 120, large tank, 20 °C, in lux-seconds | Target curve with no exposure guess; D7 time series |
| T-MAX curves at 6, 7, 9 and 11 min, small tank | Second developer |
| Contrast index against time for seven developer setups, small tank | D7 contrast; normal contrast is 0.56 |
| Spectral sensitivity at D 0.3 and D 1.0 above fog | `sensitised`, after dividing by λ; `native_blue` = 0 |
| **Diffuse RMS granularity 17** at net D 1.0, 48 µm aperture | The same density and aperture `filmsim calibrate` uses |
| MTF in D-76 | `mtf.points` |
| Push times to EI 1600 and 3200 | D7 check |

`generic-bw-pan-400` already measures 17.1, so Tri-X's grain level is within reach. Three cautions apply. The granularity was measured in HC-110, not D-76. The curves use a large tank while the contrast-index chart uses a small one. The D-76 curves are still rising at the right edge, so maximum density must be extrapolated. For the standard curve, interpolate at 7¾ minutes, Kodak's large-tank time for contrast index 0.56, and divide out the inhibition in `bw-standard` as for colour.

Other sheets support less. The research checked these by text search only, so look at the charts before relying on them.

| Films | Official data | Limit |
|---|---|---|
| [HP5 Plus](https://www.ilfordphoto.com/amfile/file/download/file/1903/product/695/), [FP4 Plus](https://www.ilfordphoto.com/amfile/file/download/file/1919/product/690/) | One curve each, wedge spectrogram | No time series; the spectrogram includes the lamp's spectrum |
| [Fomapan 100](https://www.foma.cz/en/fomapan-100), [200](https://www.foma.cz/en/fomapan-200), [400](https://www.foma.cz/en/fomapan-400) | Curves in Microphen, relative sensitivity | Number of times per chart unconfirmed |
| [Portra 400](https://www.kodakprofessional.com/sites/default/files/2025-07/e4050.pdf), [Portra 160](https://www.kodakprofessional.com/sites/default/files/2025-07/e4051.pdf), [Ektar 100](https://www.kodakprofessional.com/sites/default/files/2025-07/e4046.pdf) | Status M curves, sensitivity, D-min and mid-grey spectra | No separate dye spectra (confirmed for Portra 400), so an MIT version needs its own labelled dye model |
| [Vision3 500T](https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-500T-5219-7219-technical-information.pdf), [250D](https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-250D-5207-7207-technical-information.pdf) | Curves, sensitivity, dye spectra | ECN-2 preset needed; 500T also needs the tungsten reference |
| CineStill 800T | None found | Approximation only |

The notes conflict on Vision3. One treats every negative's dyes as modelled; another finds that Vision3 had its own dye curves and no donor in the old build. The second rests on named files ([legacy data](https://github.com/andreavolpato/spektrafilm/tree/v0.2.0-legacy/agx_emulsion/data)), so I trust it. That makes Vision3 250D the best candidate for an independently digitised colour stock.

Independent has to mean independent: never fill a gap from spektrafilm, or check a bundled preset against it.

## Conclusion

The profiles are most useful to filmsim as a test bench. An imported Portra 400 shows exactly where the colour engine falls short, above all in DIR strength, before you spend effort on data you can ship. The shippable path runs through B&W first, because Tri-X is the one film here whose maker publishes tone, spectrum, grain, sharpness and development data together.

Three things remain untested: rendering a photograph with an imported stock, halation on one, and colour compared with spektrafilm's own output. `filmsim calibrate` checks greys only. Add a colour-patch comparison before calling any imported stock finished.
