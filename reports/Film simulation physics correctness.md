# Keep the model, correct its grain statistics

**The structure of filmsim is sound, but several constants and one grain mechanism are wrong.** Random grains, a hit threshold, light spread by scattering, the halation ring and the slide model all agree with published measurements. The largest error is in colour negative grain. Real film is grainiest in the thin tones and gets smoother as density rises; filmsim does the opposite, and fits its films with roughly 30 to 130 times too much silver. The missing part is a limit on the dye that each area can form. Next come reciprocity failure (absent), C-41 pushing (too weak), 4 µm grain clumps (not supported by measured noise spectra), daylight and native blue sensitivity (both too strong in violet), and the default `smooth` spectrum, which makes foliage too yellow. Infrared film can be modelled: Kodak's curves exist, and a short formula halves the error of today's flat tail, though it can't know how a dye behaves. Dye grain doesn't need Monte Carlo: drawing grain counts per cell keeps the statistics, and a prototype did three layers at 40 MP in 2 to 3.5 seconds on the CPU. Most corrections change the fitted presets, so make them together and refit once.

*How to read the evidence.* **Measured**: a number read in a datasheet, patent or paper. **Read off a graph**: by eye, about ±10%. **Abstract only**: the full text was closed. **Calculated**: worked out in the research notes. **Checked here**: run on the current code for this report. **Inferred**: reasoning, or a suggested value. The long tables stay in `research_notes/Film simulation physics correctness/`.

## Colour negative grain runs the wrong way

### Real grain peaks in the thin tones

Kodak's charts for two Vision3 films show granularity rising to a peak just above the base, then falling (read off a graph, local sheets `Kodak-VISION3_5219_7219_Technical-data.pdf` and `Kodak-Vision3-250D-5207.pdf`, page 3; Kodak says its measuring technique was modified). filmsim matches the sheet at a net density of 1.0, because it was fitted there. Away from that point it is wrong in both directions.

| Vision3 500T, σ × 1000, 48 µm | Peak, net density 0.1–0.2 | Net density 1.0 | Net density about 1.8–2.1 |
|---|---|---|---|
| Red: Kodak / filmsim | **10.5 / 4.7** | 6.4 / 6.3 | **5.5 / 6.3** |
| Green: Kodak / filmsim | **13.5 / 5.1** | 7.1 / 7.2 | **5.8 / 7.2** |
| Blue: Kodak / filmsim | **31 / 13.1** | 19.5 / 19.3 | **10 / 19.8** |

*filmsim's values: checked here, with the analytic model at net densities 0.15, 1.0 and 1.8. Vision3 250D shows the same pattern.*

Real thin tones therefore have about **2.2 to 2.6 times** filmsim's grain, and dense tones have less. The cause is documented. Dye per cloud falls as density rises, and too little coupler makes it fall further ([J. Photogr. Sci. 1992, abstract only](https://informahealthcare.com/doi/abs/10.1080/00223638.1992.11737174)). Coarse cine coatings fell from 21.6 at their maximum to 1.98 at maximum density ([US5190851, measured](https://patents.google.com/patent/US5190851A/en)). Makers do this on purpose, by giving the fast layer too little coupler ([US5545513](https://patents.google.com/patent/US5545513A/en)).

**Recommended model (inferred).** Give each grain population its own coupler amount C, and let the dye formed be `C · (1 − exp(−demand / C))`. The noise is then multiplied by the slope of that curve. Fit C to the whole granularity curve, using the Vision3 charts as the test. No maker publishes C, so it will be a fitted value.

### The fitted films contain impossible amounts of silver

A Kodak multilayer example has about 9 / 5 / 4 grains per µm² in its red, green and blue records, calculated from its measured sizes and coating weights ([US6045983](https://patents.google.com/patent/US6045983A/en)). Fast colour negatives contained **1.8–6.0 g of silver per m²** ([US5962206, measured](https://patents.google.com/patent/US5962206A/en)). Counted from their grain sizes and numbers, filmsim's Vision3 500T has about **243 g/m²** and 880 grains per µm² in red alone, and Portra 400 about 190 g/m² (checked here). As solid silver bromide, 500T's red layer would be 38 µm thick.

The black-and-white films are off by less. Tri-X 400 comes to 46 g/m² and T-Max 100 to 30, against 3.2–10.8 quoted for fast negative emulsions ([US4439520](https://patents.google.com/patent/US4439520A/en)). Velvia 50, at 1.1 g/m², has less than the 1.4 g/m² in the red layers alone of a Fuji slide example ([US5213942](https://patents.google.com/patent/US5213942A/en)).

This doesn't damage the tone curves, because the code only uses relative silver. It is a symptom: without a dye limit, the fit can reach smooth mid-tones only by adding grains. With the limit, counts should fall towards real ones, and Monte Carlo would become faster too (inferred, not tested).

### Clumps lack support; dye clouds are a little large and too sharp

Noise spectra of four black-and-white films from about 1964 are nearly flat up to 20–50 cycles/mm. Tri-X keeps 96% of its power at 50 ([BBC Monograph 54](https://worldradiohistory.com/UK/BBC/BBC-Technical/BBC-Monograph/bbc-monograph-54-OCR.pdf), levels measured, shape read off a graph). A disc of 8 µm diameter, filmsim's clump, keeps only 67% there (calculated). Yet clumps carry **39%** of the variance in Tri-X 400 and 27% in HP5 Plus (checked here), and 64% in T-Max 100 (from the notes). Published granularity needs single grains of only about 0.6 to 1.2 µm diameter (calculated), so clumps aren't needed to reach it.

Turn clumps off in the datasheet presets and refit, or use a radius of 1–1.5 µm if you want to keep some. No spectrum of a current film was found, so this rests on old emulsions.

Measured dye clouds in C-41 magenta layers have a mean **diameter** of 2.2–2.8 µm, and 3.1–3.5 µm in a film made for large clouds ([US6696230](https://patents.google.com/patent/US6696230B2/en)). filmsim uses a **radius** of 3 to 4 µm for Portra 400. A Gaussian profile predicts noise spectra better than a hard edge, and a mix of two sizes does best ([Graves & Saunders 1985, abstract only](https://informahealthcare.com/doi/abs/10.1080/00223638.1985.12035787)). Start at a radius of 1.1–1.8 µm for C-41. No sizes were found for E-6, Kodachrome or cine film.

### Smaller grain corrections

Three or four silver atoms are the smallest developable centre, so a threshold of 4 is right as a minimum. Ordinary grains need roughly 10–30 *absorbed* photons for half of them to develop, and fast film uses about a third of the incident light at an efficiency of about 1/5 ([Tani 1989](https://aip.brightspotcdn.com/PTO.v42.i9.36_1.online.pdf), partly read off a graph). That makes about **0.06–0.10 per incident photon**, against the generic default of 0.4. The fast grains of the datasheet films I checked lie between 0.005 and 0.37, but their slow grains go down to 0.000015. Those low values are a fitting device, not physics.

Undyed halide absorbs blue light by volume, while dyed grains absorb by surface (Tani, cited in [US4439520](https://patents.google.com/patent/US4439520A/en)). For cubic grains, blue capture should therefore go with diameter cubed; today's rule makes a grain twice as wide 0.3 log H too slow. Thinner tabular grains cover better: 60 at 0.42 µm against 115 at 0.10 µm ([US4414304, measured](https://patents.google.com/patent/US4414304A/en)). A factor of thickness^−0.45 fits that table, but it was a rapid process, so treat this as optional.

## Development, light and spectra need these new values

### What to change

| Item | Now | Use | Basis |
|---|---|---|---|
| Reciprocity | none | table below | Makers' tables, measured |
| `c41-push-1` time | 1.30 | **1.154** (3:45); push 2 is 1.308 (4:15) | [Kodak Z-131](https://business.kodakmoments.com/sites/default/files/wysiwyg/pro/chemistry/z131.pdf) |
| C-41 contrast against time | t^0.5 | t^1.2 to start (red 1.2, green 1.3, blue 1.0) | Calculated from Kodak's Portra 800 charts, local `e4040_Kodak_Portra_800.pdf` |
| B&W contrast, no published curves | t^0.5 | t^0.65 | Median 0.67 of 20 traced time series, calculated |
| E-6 activity | t^3.5 | keep, stop at about 14 min | [Kodak E-28](https://125px.com/docs/unsorted/kodak/e28.pdf): 8, 11, 14 min give EI 320, 640, 1000 |
| Colour antihalation | 0.5 D per pass | **0.9 D** (strength 0.98) | Patent design minimum, [US3333960](https://patents.google.com/patent/US3333960A/en); no named film |
| 35 mm B&W grey base | 0.26 D per pass | 0.20–0.22 D (strength 0.60–0.64) | [US2622026](https://patents.google.com/patent/US2622026A/en), measured |
| Reflection inside the critical angle | flat 4% | Fresnel by angle; total 0.573 → 0.596 | Calculated, checked here |
| Callier factor, silver negatives | flat 1.2 | `(c · D)^(1/m)`: c 1.37, m 1.088; fine grain 1.31, 1.036 | [Tuttle 1926, measured](https://archive.org/details/journalofsociety20socirich) |
| Scene daylight | 6504 K blackbody | CIE D65 from S0, S1, S2 | [CIE](https://files.cie.co.at/Publications-datasets/CIE_illum_Dxx_comp.csv) |
| Native blue sensitivity | half at 485 nm | half at about **447 nm** for slow undyed emulsions; in between for camera film | Traced from [Kodak 2302](https://www.kodak.com/content/products-brochures/Film/KODAK-Black-and-White-Print-Film-2302-3302-technical-data.pdf) |
| Default upsampling | `smooth` | **`jakob_hanika`** | Test on 344 measured leaves, below |
| Velvia 100 granularity | net density 1.0 | **gross** density 1.0 | Local sheet; the code still says net (checked here) |

Keep fog at t^1.5, the threshold at t^−0.3 and the 1931 observer fit. Keep the 30 µm inhibitor spread too: a patent describes diffusion of "tens of micrometers" ([EP0167173](https://patents.google.com/patent/EP0167173B2/en)). 8–12 µm, as in the generic stock, is probably too short. The Status M red table does start at 620 nm ([IT2.18-1996](https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf)), as the decisions log says; nothing found reopens your decision to leave it.

### Long exposures and pushing

One formula covers most films. With T the real exposure time, the loss in stops is `b · log2(1 + T/t0)`. The constants are fits to only a few points each.

| Film | b | t0 (s) | Source |
|---|---|---|---|
| Tri-X, Plus-X | 0.283 | 0.12 | [Kodak F-4017](https://125px.com/docs/unsorted/kodak/f4017.pdf) |
| T-Max 100 / T-Max 400 | 0.107 / 0.257 | 0.26 / 3.0 | [Kodak E-31](https://cyberphoto.se/storage/C0254BB2DFD47BB7DDA9286256ACEF3E997E98C198A401C96283EB306112A972/b21c65bff8d846ad9d061cd1bcbf6adb/pdf/media/c160c5da59fe4ecea361a56f50c24052/Kodak_Reciprocity.pdf), local sheets |
| Superia 200, X-TRA 400 | 0.238 | 3.4 | [Fuji sheet](https://github.com/juneleung/juneleung.github.io/blob/master/filmdoc/fuji/superia_200_datasheet.pdf) |
| Pro 400H | 0.461 | 4.5 | Local `Fujifilm-Pro-400H.pdf` |
| Velvia 50, red and blue / green | 0.344 / 0.283 | 5.0 / 10.5 | Local `Fujifilm-Velvia-50.pdf` |
| HP5 Plus / FP4 Plus, above 1 s | (1 − 1/P) · log2 T, P = 1.31 / 1.26 | – | Local Ilford sheets |

Acros loses nothing up to 120 s, then half a stop. Velvia 50 goes green because its green layer loses least. **No numbers beyond 1 s exist for today's Portra, Ektar, Gold or Vision3**; Kodak only says to test. Leave them uncorrected and say so. For Tri-X, Kodak's table conflicts with a tester's report of a much smaller loss at 100 s (311 s instead of 1200 s; [forum extract, not checked](https://www.photrio.com/forum/threads/reciprocity-misbehavior.6192)). A choice is also needed in the app: a RAW shot at ISO 6400 for 1/60 s would have needed about 1 s on ISO 100 film. The user should pick which of the two times counts.

Portra 800's own charts show push 1 raising contrast by 18–22% and speed by 0.10–0.20 log H. filmsim's `c41-push-1` gives **12%** and 0.085 (checked here), at the time that Kodak uses for push 2. Because the gradient rises slightly less than the exponent alone suggests, fit the exponent to the resulting curve rather than copying it.

### Light spread is right in shape, uncertain in strength

A 1940 measurement found the halo ring at 237 µm where theory gave 249 ([Frayne & Pagliarulo](https://archive.org/details/journalofsociety34socirich)). That confirms the geometry. With 70% of the light reaching the base, a grey base of 0.20 D gives B&W film a halo of about 7% instead of today's 4.5% (calculated).

A permanent grey dye must also show in the base density. Strength 0.7 implies 0.26 D, but Pan F Plus has 0.056, FP4 Plus 0.082 and HP5 Plus 0.12 (checked here). Either those curves leave the base out, or the strength is wrong. Roll and sheet films use a backing that clears in development, so they need a separate setting; its density was not found.

The colour value is the least certain in the table. It would cut colour halation from 0.7–0.8% to below 0.1%. **No halo measurement was found for any modern film, including CineStill 800T.** The 40% absorption per layer and the 30% that reaches the base stay assumptions as well.

The derived sharpness of films without an MTF chart, "1.5 × depth", has no support as a rule: Frieser's K runs from 6 to 28 µm in films of similar thickness (calculated from traced sheets). Set K by the nearest charted film. These are judgements: Acros 6–8 µm, Pan F Plus 7–10, FP4 Plus 11, HP5 Plus and Neopan 400 14, Neopan 1600 and Delta 3200 17–20. Leave paper MTF out, because no usable figure was found.

### Colour: the spectrum matters more than the observer

The blackbody has 2.1 times D65's energy at 380 nm and gives Portra 400's blue layer 11.6% too much light (calculated). The observer fit moves white by only 0.0001. CIE's own file is CC BY-SA; the same numbers in [colour-science](https://github.com/colour-science/colour/blob/develop/colour/colorimetry/datasets/illuminants/sds_d_illuminant_series.py) are BSD, which avoids share-alike.

You saw that `jakob_hanika` renders foliage greener than `smooth`. **It is also closer to the truth.** On [measured cottonwood leaves](https://data.ecosis.org/dataset/2cada1c4-6573-4b0a-ae4b-afafd21a72dd), `smooth` gives the blue layer 0.31 stop too little and red 0.19 too much, relative to green. `jakob_hanika` is off by 0.16 and 0.06. On skin and sky it is as good or better. This was one tree species, reflected light only, and Portra 400's layers. Burns's tanh method did best on 190 other patches ([method](https://arxiv.org/pdf/1710.05732)) and is worth adding later.

Interlayer strength can now be tested instead of guessed. Expose a grey scale once in white light and once per layer. In two conventional films the ratio of the slopes was 1.15–1.49 in red, 1.42–1.64 in green and 1.29–1.50 in blue ([US6274299, measured](https://patents.google.com/patent/US6274299B1/en)). The same patent supports the cross-processing model: a slide film in C-41 had gammas of 1.52 / 2.26 / 2.00, inside filmsim's 1.5–2.3.

Two choices are open but not errors. Metering at 10/ISO fits the makers' grey-card densities better than 8/ISO, by a third of a stop. A Frontier SP-3000 scanner profile (464 / 537 / 630 nm) is possible, but rests on [one forum graph](https://discuss.pixls.us/t/input-color-profile-to-use-for-negatives/20271/13).

## Infrared film needs a guess about plants

### Kodak's film data is complete enough

The local `Kodak-2443.pdf` has no spectral curves, but other Kodak sheets do. [AS-77](https://125px.com/docs/unsorted/kodak/EN_ti2562.pdf) covers Aerochrome III 1443, [TI2323](https://125px.com/docs/unsorted/kodak/ti2323.pdf) covers Ektachrome EIR, and [F-13](https://125px.com/docs/unsorted/kodak/f13.pdf) covers HIE to 920 nm. All are traced in the notes. EIR and 1443 share curves as far as they can be read. Using them for 2443 is an assumption.

For Aerochrome, pair the layers as Kodak does: infrared forms cyan, red forms magenta, green forms yellow. All three layers also see blue, so a Wratten 12 must always be in front, using its real curve. **Do not balance the film to grey.** Its infrared layer is about 0.3–0.4 log H slower by design, and removing that makes everything too red. About half of that layer's exposure from a grey comes from below 700 nm (calculated), which halves any error in the estimated infrared.

HIE needs its curve and its filters, with exposure set from Kodak's filtered speeds (EI 50 with No. 25). Its glow is usually explained by a missing antihalation layer, but Kodak's sheet doesn't say so, and secondary sources disagree. With none, the existing halation model puts the ring at 0.155 mm on its 0.10 mm polyester base (calculated).

Ilford SFX responds to about 760 nm and fits the present wavelength grid. Its chart matches Ilford's filter factors only if read as log sensitivity *without* dividing by the lamp (2.7 and 14.4 calculated, 2.8 and 16 published). For Rollei Infrared 400, use the [Agfa Aviphot Pan 200 curve](https://www.freestylephoto.com/static/pdf/product_pdfs/rollei/Rollei_Superpan_Agfa_Aviphot_pan200_en.pdf) and label it so; that they are related is only a forum claim.

### A short formula beats a flat tail

An RGB photograph holds no infrared, so it has to be estimated from colour. Today's spectrum stays flat after 700 nm, which leaves plants far too dark. The recommended model continues the visible slope as a power law and lifts anything greener than that slope to a foliage plateau. A weaker step handles saturated bluish greens.

```
R,G,B  linear sRGB in daylight balance; each at least 0.01 × the largest;  S = smoothstep
n = ln(B/R) / 0.27142                          slope: 0 grey, 4 clear sky
x = ln G − 0.6185 ln R − 0.3815 ln B           green excess
q = clamp(n if n > 0 else 0.45 n, −1.3, 4.1)   base(λ) = R · (λ/610)^(−q)
p = S(x; 0.6, 1.1) · S(n; −2.5, −0.5)                      paint, dye
v = S(x; 0.05, 0.25) · (1 − S(n; −1.5, 1.0)) · (1 − p)     foliage
cap(N) = N / (1 + (N/0.8)^4)^(1/4)
Nleaf = max(cap(5.5 G), base(820));   Npaint = max(cap(1.8 G), base(820))
step(N,λ) = 0.65 R + (N − 0.65 R) · T(λ)
tail = (1 − v − p) · base + v · step(Nleaf) + p · step(Npaint)
use tail above 700 nm; blend from the visible spectrum over 680–700 nm
T: 680 0 | 690 .03 | 700 .14 | 710 .30 | 720 .48 | 730 .65 | 740 .79 | 750 .88 | 760 .92 | 780 .96 | 800 .98 | 820 1.00 | 860 1.04 | 900 1.065
```

The constants were fitted for the notes to the [USGS spectral library](https://doi.org/10.5066/F7RR1WDJ). The lower limit of −1.3 is the notes' later correction for bright yellow and red paint.

| Error in stops (RMS, calculated) | Flat tail now | Formula |
|---|---|---|
| 750–900 nm, all natural groups weighted equally | 1.14 | **0.56** |
| Green plants, Aerochrome infrared layer | 1.63 | **0.41** |
| Green plants, HIE with No. 25 | 2.03 | **0.49** |
| Water, HIE with No. 25 | 0.21 | 0.63 (worse) |

A free-form fit reached 0.57, so colour alone has little more to give. The 0.56 is slightly flattering, because the constants were tuned on the same spectra. On 12 of your RAFs the result looked plausible, but there was no infrared reference. The [EPFL set of 477 matched pairs](https://www.epfl.ch/labs/ivrl/research/downloads/rgb-nir-scene-dataset) is the right next test.

**It can't identify dyes.** Black polyester reflects 0.70 in infrared and looks black; blue cloth will be taken for sky. Skin was not tested. Offer a "foliage strength" control (default 5.5, range 3–8) and a flat setting, and say in the app that infrared is estimated. Work out the weights from denoised colour, or dark areas will speckle.

The wavelength grid must grow from 780 to about 930 nm. D65 tables stop at 830, so use the ASTM G173 sunlight table for these films ([copy in pvlib](https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/data/ASTMG173.csv)). The existing blackbody is 0.2–0.45 stop low there.

## Faster grain without losing its statistics

### Dye layers: count grains per cell

Yes, there are methods faster than Monte Carlo, and for dye layers one is close to exact. A pixel's dye is a plain sum over independent grains, so grains can be added up per small cell before being spread into clouds. A random pattern of this kind is exactly a kernel applied to independent Poisson counts ([Galerne et al. 2014](https://helios2.mi.parisdescartes.fr/~moisan/papers/2014-08.pdf)). The step added in the notes is to replace the range of grain sizes by **two size classes** chosen so that the first four cumulants stay right: mean, variance, skewness and tail weight. That is standard quadrature, but no publication was found that uses it for film.

For each layer, look up two rates and two grain sizes for the local exposure. Draw two Poisson numbers per half-pixel cell, then spread the result with the cloud's shape. Spread the mean and the fluctuation separately, using the noise kernel that `cloud_kernels` already makes; this keeps the variance exact even with coarse cells. On a flat field the prototype gave a standard deviation of 0.0588 against 0.0592 and a skewness of 0.291 against 0.295 (calculated in the notes).

Drawing and spreading three layers at 40 MP took **about 2 to 3.5 s on the CPU**. The full Monte Carlo render takes 2 min 24 s on your RTX 3090, but that figure includes exposure and scanning, so the comparison is not like for like. Clumped layers and strong edges were not tested.

### Silver: draw only the big grains

Opaque grains hide each other, so their sum isn't simple. No formula for the exact distribution was found. Two shortcuts help.

The first is exact: draw only the grains that develop, instead of every crystal. For a film like HP5 Plus that means 2 to 40 times fewer (calculated).

The second is a hybrid: draw developed grains with a radius above 0.4 µm one by one, and treat the rest as noise. In a test, about **1% of the grains carried 69–93% of the variance**, and the standard deviation matched full Monte Carlo within 3%. It drifts in very dense areas (skewness 0.57 against 0.91 at density 2.35), where a lower limit of 0.25 µm helps. It suits pixels of about 3 µm and larger. Below about 2 µm, where single grains show, keep Monte Carlo.

| Case | Method | Status |
|---|---|---|
| Dye, any pixel size | Counts per cell, two classes | Prototype on one film |
| Silver, pixels ≥ 3 µm | Large grains drawn, small ones as noise | Tested on one film, not timed |
| Silver, pixels < 2 µm | Monte Carlo, developed grains only | Exact in theory, not built |
| Previews | Analytic, with corrected skewness | In the working tree |

### Published alternatives don't fit, and your analytic mode is being repaired

Newson's exact renderer needed 2.4 to 40 s for a 512 × 512 image ([IPOL](https://www.ipol.im/pub/art/2017/192/article.pdf)). Zhang's method is fast but matches only mean, variance and correlation, and its own text recommends Newson's when grains are visible ([patent text](https://patents.google.com/patent/US12705810B2/en)). A 2026 comparison found that it no longer reproduces the reference once the grain radius reaches 0.8 pixel ([arXiv 2610.39868](https://arxiv.org/pdf/2610.39868)). Video-codec grain and repeating tiles also fail the test of correct statistics.

The notes found that the analytic mode's log-normal noise has the wrong skew for silver: Monte Carlo gave −0.61 where it gave +0.30. That describes the committed code. **Uncommitted changes in this worktree already add the third moment and the correlation between pixels**, with a new test file. I read them but did not run that test.

One thing needs your attention. The Zhang patent, US 12705810 B2, was granted on 11 August 2026 and is listed as active, and filmsim's analytic mode belongs to the same family of methods. Whether its claims cover filmsim is a legal question that this research did not judge. Get it checked before distributing the program.

## Conclusion

The errors are linked, and that sets the order of work. The missing dye limit forces absurd grain counts, which make Monte Carlo slow and leave the thin tones too clean. Matching granularity at a single density hid all of this. The most useful change to the project is therefore a harder test: the whole granularity curve, the published push charts, the slope ratios between layers, and the leaf spectra, all run by `filmsim calibrate`.

I would do the independent fixes first: reciprocity, the push times, the Callier formula, Velvia 100, and `jakob_hanika` for new images. Then change daylight, native blue, blue capture, cloud size, clumps and the dye limit together, and refit the presets **once**. Infrared and the faster grain can follow in either order. Sidecars keep their presets but not the engine, so decide before the refit whether old images should keep their look. Two sources would close the biggest remaining gaps: James's *Theory of the Photographic Process*, for covering power and emulsion absorption, which needs a library, and [Kodak's Module 14](https://www.kodak.com/content/products-brochures/Film/Processing-KODAK-Motion-Picture-Films-Module-14.pdf), whose charts of slide development time have to be read by eye.
