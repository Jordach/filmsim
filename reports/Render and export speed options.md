# Compute less first, then compile more

**Yes, there are several faster routes, and the best ones need no new library and no graphics card.** filmsim has no adaptive profiling system: nothing in the code picks a route or a quality from measured speed. What limits it is repeated work, pixels nobody sees, and slow per-pixel steps in NumPy. For previews, draw only the visible part and keep two in-between pictures. A film edit then falls from 2.9 s to about 1 s, and a scan edit to an estimated 0.1 to 0.15 s. For analytic exports, compiled per-pixel loops should bring a 40 MP colour render from 9.7 s to about 2.5 to 3.5 s. For batches, overlapping decode, render and save already gave 16 to 20% in a test. For Monte Carlo grain, one small change to the random numbers made a test 2.2 times faster, but it moves a few grains, so that is your decision. Moving the analytic render to the graphics card can wait: once the CPU loops are done, RAW decoding sets the pace.

*How to read the figures.* **Measured**: timed with the app's own code. **Prototype**: a test version of one step, outside the app. **Estimate**: worked out from the other two. Everything was timed on a Ryzen 7 9800X3D with an RTX 3090, mostly on one 40 MP X-Trans file. Differences under about 20% mean little. The savings overlap, so they can't be added up.

## What to do, in order

| # | Change | Helps | Effort | Risk | Same picture? |
|---|---|---|---|---|---|
| 1 | Small fixes: keep the halation table; prepare the display picture outside the interface thread; make the clipping overlay only when shown; one compiled loop for saving; decode once instead of twice for the "before" view | All | Small | Low | Yes, apart from rounding; the "before" view shifts slightly at edges |
| 2 | Single-precision random numbers in the Monte Carlo kernels | Monte Carlo | Very small | Low | **No, a few grains change. Your decision** |
| 3 | Compiled loops for the scan step and for light through the dyes | Analytic | Small | Low | Yes, within 0.000003 |
| 4 | Render only the visible part, and keep the pictures after light spread and after development | Previews | Medium | Medium | Kept pictures: yes. Visible part: almost |
| 5 | Overlap decode, render and save | Batches | Medium | Medium: cancelling and errors | Should be; not compared yet |
| 6 | Compiled loops for development, and a faster table for light spread | Analytic | Large | Medium: many film types | Yes, within about 0.00001 to 0.0001 |
| 7 | Quick draft while dragging, full render after a pause | Previews | Medium | Medium | The final picture, yes |
| 8 | PNG writer that uses all cores | PNG only | Small to medium | Low | Yes, PNG is lossless |
| 9 | Analytic render on the graphics card | Large exports | Large | High | Rounding differences |
| 10 | Draft size chosen from measured speed | Slower computers | Small, after 7 | Low | The final picture, yes |

If you do only three things, take 1, 4 and 5. Add 2 if you use Monte Carlo grain and accept the change.

| Case (Portra 400, 40 MP) | Now | After | Basis for "after" |
|---|---|---|---|
| Film edit, preview scale 0.5 | 2.9 s render, 3.6 s with the pause and display | 1.05 s render for a 1920 × 1280 view | Measured |
| Same, with 1, 3 and 6 as well | | about 0.4 to 0.6 s render | Estimate |
| Scan edit, scale 0.5 | same 2.9 s | 0.5 s whole frame, 0.1 to 0.15 s visible part | Estimate |
| Film edit, scale 1.0 | 9.7 s | 1.0 s for a 1920 × 1280 view | Measured |
| One analytic JPEG export | about 13 s | about 11 s with 1 and 3; 5.5 to 6.5 s with 6 | Estimate |
| Monte Carlo render, RTX 3090 | 2 min 24 s | about 65 to 75 s | Prototype, scaled up |
| Analytic colour batch, per image | 9.4 s | 7.9 s over 3 images; about 6.6 s in a long batch | Measured; estimate |
| Same, with 1, 3 and 6 as well | | about 2.5 to 3.5 s | Estimate |
| Monte Carlo batch, per image | about 147 s | about 144 s with overlap; 65 to 75 s with 2 and overlap | Estimate |

Sources: [baseline](../research_notes/Render%20and%20export%20speed%20options/local_baseline.md), [preview notes](../research_notes/Render%20and%20export%20speed%20options/interactive_preview.md), [CPU notes](../research_notes/Render%20and%20export%20speed%20options/cpu_routes.md), [GPU notes](../research_notes/Render%20and%20export%20speed%20options/gpu_routes.md), [decode and batch notes](../research_notes/Render%20and%20export%20speed%20options/decode_encode_batch.md). The batch test used a lighter film setup (about 6.2 s per render) than the 9.7 s export, so don't compare the two directly.

## An adaptive system would only help drafts, and only later

Today the app waits 150 ms after the last change, cancels the older render, and draws the whole frame at a fixed scale. It keeps the last two decoded files, the film model and the prepared input. It uses all CPU cores in small tiles, and an NVIDIA card for Monte Carlo grain if there is one ([baseline](../research_notes/Render%20and%20export%20speed%20options/local_baseline.md)).

Among the photo editors checked, none picks its preview size from measured speed. darktable times its renders only to decide whether to restart one ([source](https://raw.githubusercontent.com/darktable-org/darktable/master/src/develop/develop.c)). Games do adapt, with a history, a smallest step and a minimum time between changes ([Unreal Engine](https://dev.epicgames.com/documentation/en-us/unreal-engine/dynamic-resolution-in-unreal-engine)).

It would not help filmsim yet. Every render has about 0.3 s of fixed cost, so with a goal of 0.1 s the system would always pick the smallest size. After steps 1 to 7 it becomes a small addition: predict the time from the last few renders and choose between fixed draft sizes. It should **never change the final preview or an export**, or the picture would depend on the computer's speed.

## Previews: stop drawing what is not on screen

**Visible part.** The renderer already accepts a region, but the preview never passes one. This gives the largest gain when zoomed in. With the whole picture fitted to the window, rendering near window size takes 1.2 s instead of 2.9 s. Its grain is then worked out at that size, so it won't match a shrunken 0.5 render pixel by pixel.

A region matched the full render to 0.00005 on average, with a largest difference of 0.027. Two things need care: automatic scan balance must still measure the whole frame, and halation from a bright lamp just outside the view must be included. A small whole-frame halation pass can supply that light, with an error under 0.01 stop at 1/8 size on the one picture tested ([preview notes](../research_notes/Render%20and%20export%20speed%20options/interactive_preview.md)). That is the real light spread on a coarser grid, not a substitute blur.

**Kept pictures.** Editors such as darktable restart from the first step that changed ([source](https://raw.githubusercontent.com/darktable-org/darktable/master/src/develop/pixelpipe_cache.c)). filmsim repeats everything after the input. Keeping two pictures costs about 250 to 360 MB at scale 0.5. This matters most with Monte Carlo grain, where changing the scan contrast now repeats the whole grain render.

**Hidden costs.** The halation table never changes for a given film and size, yet it is rebuilt each time, for 0.12 to 0.16 s. Turning the result into a display picture blocks the interface for up to 0.6 s at scale 0.5. Drawing it takes only a few milliseconds, so a graphics card display route isn't needed.

**Drafts.** During a steady drag nothing updates now. Starting a small draft at once, letting it finish, and rendering fully after a pause would fix that. A draft takes 0.3 to 0.5 s today. About 0.1 s feels immediate ([Nielsen Norman Group](https://www.nngroup.com/articles/response-times-3-important-limits/)), and film edits need the compiled loops to get close. Drafts should be labelled as drafts and leave grain out.

**Opening a file.** With a white balance filter or highlight setting, the preview decodes the file twice, once for the "before" view. I timed this again: **4.6 to 4.7 s with two decodes, 2.3 s with one**. Making the "before" view from the first decode saves that time. It changes the "before" view slightly at edges, but not the film picture.

## Analytic exports: the CPU has room for three to four times

The numba loops run mostly one value at a time, for two reasons. numba lost its fast maths library (SVML) in version 0.62 ([release notes](https://numba.readthedocs.io/en/latest/release/0.66.0-notes.html)), and its default division check blocks the fast path. Short approximations in single precision and the setting `error_model="numpy"` solve both without a new package.

| Step, one thread | Now | Prototype | Largest difference |
|---|---|---|---|
| Scan and display curve | 196 ns per pixel | 3.9 | 0.0000026 |
| Light through the dyes | 95 | 11.3 | 0.00000003 |
| Grain skewness | 30 to 36 | 1.35 | 0.000011 |

Source: [CPU notes](../research_notes/Render%20and%20export%20speed%20options/cpu_routes.md). These ratios apply to single steps. **The whole render should gain about 3 to 4 times**, because blurs, exposure and input remain. The full development loop hasn't been built, so that figure is an estimate.

Start with the scan step and the dye step. At full size they should take the render from 9.7 s to about 7.5 to 8 s. Part of that comes from not working out light for tile edges that are then thrown away, 37% of the pixels. Development comes next and brings the most, but slides, clumped B&W grain and other film types each have their own branch.

Two larger steps on light spread can follow: a faster lookup table, then halation on a quarter-size grid. For Portra 400, the halation lost that way is at most 0.00004 of the direct light. Films with strong halation need a finer grid.

Saving takes 0.7 to 0.9 s for a JPEG, but the encoder only 0.3 s of it. One compiled loop should halve the total. For Display P3 it also removes most of a 2.1 s colour conversion. An 8-bit PNG took 0.22 s instead of 3.6 s in a prototype, at about the same size ([decode and batch notes](../research_notes/Render%20and%20export%20speed%20options/decode_encode_batch.md)). That file still needs a check that it reads back exactly, and a colour profile.

## The graphics card matters most for Monte Carlo grain

**Monte Carlo.** About 87% of the time goes into generating grains, roughly 24,000 per pixel. Fewer samples would therefore save at most 13%. The kernels draw random numbers in double precision, which gaming cards do slowly. Single precision cut a 4 MP test from 17.3 to 7.8 s. Mean and noise strength agreed to four digits. It wasn't tried on a real photo or on B&W film with clumps.

Leaving out grains that hardly matter could reach perhaps 45 to 50 s. That replaces part of the simulation with statistics, so I would not start there.

**Analytic render on the card.** The estimate is 0.2 to 0.6 s for 40 MP, but nobody has built it. Published gains for comparable programs are more modest: a GTX 1660 made darktable's pixel work 2.5 times faster ([user timings](https://discuss.pixls.us/t/searching-benchmark-with-geforce-rtx-3060/50169)). After the CPU work, a single export would fall from about 6 s to 3.3 s, and a batch would hardly gain, because decoding takes 2.3 s per file. A small test of light spread plus one grain layer should come before any decision to port.

**A risk to plan for.** numba-cuda is in maintenance mode, and its makers recommend moving to numba-cuda-mlir ([NVIDIA](https://nvidia.github.io/numba-cuda/)). A maintainer says NumPy 2.5 support will probably not come ([issue 907](https://github.com/NVIDIA/numba-cuda/issues/907)). filmsim runs on that pairing only through a workaround. Test the successor before writing new kernels.

## Batches: overlap first, then decoding becomes the limit

One thread decodes the next file, one renders and one saves, with at most one picture waiting at each step. Three colour images took 23.8 s instead of 28.3 s, and three B&W images 16.2 s instead of 20.4 s. Memory rose from 2.2 to 4.0 GB. A long batch should gain about 30%, but only three images were tried.

Rendering sets the pace today. With compiled loops it would drop below the decode time, so more render speed would no longer shorten a batch. Monte Carlo batches gain only 2% from overlap. There the random number change is what counts: 100 images would take about 2 hours instead of 4.

## Two decisions for you

**1. May the grain of a given seed change?** This comes up in two places.

For Monte Carlo there are three options. Changing only the card's kernels gives the full gain, but the card and the CPU then differ in a few more grains than now. Changing both keeps them closer, but existing pictures change slightly on either. Leaving it keeps 2 min 24 s. In the test the typical (RMS) difference was 0.0002 in dye amount, with single pixels up to 0.27. **I would change both, once a real photo and a B&W film have been checked.** A conversion that rounds the same random number straight to single precision may keep more of the present grains. I haven't tested that.

For analytic grain, no change is needed. A new noise generator is about 26 times faster but gives another pattern. Keeping today's random numbers and only compiling the maths better should cost less than 0.1 s more at 40 MP (estimate). **Keep the pattern.**

**2. Do AMD and Intel cards matter?** Everything in steps 1 and 3 to 8 works on every computer. The question only concerns Monte Carlo grain, which takes an estimated 2¾ hours on the CPU, and a later port of the analytic render. For NVIDIA only, the existing kernels can mostly stay. For all cards, [wgpu-py](https://pypi.org/project/wgpu/) is the likely choice at 3.5 MB, but every kernel must be rewritten in another language and kept equal to the CPU version. It also has no Fourier transform, and the app's 64-bit random numbers need an optional feature of the card ([wgpu](https://github.com/gfx-rs/wgpu/blob/trunk/wgpu-types/src/features.rs)). **I would stay with NVIDIA unless you or your users have other cards.**

## Where the notes disagreed

| Figure | Values in the notes | What I use |
|---|---|---|
| RAW decode | 2.6 s half and 4.0 s full; 6.1 and 4.6 s | **2.3 s per decode, 4.6 to 4.7 s for two**, the same at half and full size. Timed again three times for this report. The 6.1 s did not come back. The baseline doesn't say how many decodes it timed |
| Monte Carlo, 40 MP | 144 s; 160 to 194 s | 144 s is a whole frame, timed before the latest film model changes. The rest is scaled up from small test pictures. Time it again before and after the change |
| JPEG save | 0.7 to 0.8 s; 0.87 s; 0.65 s in the batch | 0.65 to 0.9 s, normal variation between runs |

## What to leave alone

One-pass demosaic saves 0.8 s, but the project already rejected it because of false patterns ("sensor worms"). JPEG with reduced colour detail (4:2:0) loses 4 dB on grain. Box blurs in place of the real light spread are inaccurate ([Getreuer](https://www.ipol.im/pub/art/2013/87/article.pdf)) and break the no-blur rule. Halide, C++, Rust and JAX offer little over good numba loops here, by the researcher's judgement; none was tried. PySide6 below 6.10 rules out free-threaded Python for now. Other Fourier libraries, large memory pages and faster file writing bring too little to matter yet.

## Conclusion

The question of CPU or graphics card turns out to be the second one. The first is how much work a given edit really needs, and for most edits the answer is one step on a few million pixels. That also protects the physics: the best steps run the same model on fewer pixels, or run it faster, and none needs a simpler model.

Build a comparison test before step 3. It should render each film type from one saved decode, because decoding the same file twice already differs in a few pixels. After step 6, time everything again. Only then is it clear whether the graphics card port is worth its cost.
