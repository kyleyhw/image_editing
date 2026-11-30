# Changelog

## 0.4.3 (2026-11-30)

- Curves: axis labels (*Input* across, *Output* up, both 0–255) and tone strips along both axes
  (black to white, or black to the channel's colour for R, G and B).

## 0.4.2 (2026-11-30)

**Start screen**
- Eight new sample photos, chosen by eye from about 1,700 unedited camera pictures (the camera's own
  JPEGs in CC0 raw files, raw.pixls.us) and checked with the looks they suit: old town and beach cove
  from above (tilt-shift), a dog and a graduation portrait (telephoto blur, Portrait), fruit and
  bread, a sunset tree, Venice, asters with a butterfly. Each opens with its look applied, and its
  card names the subject and what to try. The earlier six are kept as test fixtures.
- New introduction listing what the editor does; the before/after showcase leads with its clearest
  examples (Teal & orange first); "Model loaded" shows only while loading.
- On phones: the introduction and *Choose a photo* first, then the samples, then the showcase.
- The lens section is now *Lens blur & tilt-shift*, right after *Detail*.

## 0.4.1 (2026-11-29)

**Phone navigation** (owner's report from an iPhone: no easy way back after opening a sample)
- A photos button (top left on phones) and the *Irodori* name return to the start screen without
  reloading; the start screen lists *Your photos* to reopen or remove, so it is the phone's photo
  switcher (the editor's Photos panel is hidden on small screens).
- The phone top bar fits: *Export* was cut off at the right edge.
- `tools/check_phone_nav.py` checks the flow in iPhone 14 Pro emulation.

## 0.4.0 (2026-11-29)

**Auto-correct with portraits** ([docs/data.md](docs/data.md#auto-correct))
- PPR10K (11,161 portraits retouched by three experts) downloaded; Auto-correct is retrained on FiveK
  expert C and PPR10K expert A together, with a portrait flag as an extra input.
- A *Portrait* switch next to Auto-correct (per photo) selects the portrait retoucher's style:
  23.3 dB against 20.9 dB for the previous model on 2,286 test portraits. Off, the model is 0.16 dB
  below the previous one on FiveK. Auto-correct stays off by default.

**Lens (plan amendment A7)** ([docs/pipeline.md](docs/pipeline.md#2a-lens-depth-of-field-telephoto-tilt-and-compression),
reports `tests/reports/a7_telephoto_proto.md`, `a7_lens.md`)
- *Telephoto*: the blur of a lens up to 6x longer used from 6x farther away (unchanged near the
  focus, the far background melts); *Aperture* replaces *Blur amount*; the blur radius can reach
  12 % of the long edge.
- *Tilt*: a tilted plane of focus along (or against) the scene's own plane, fitted to the depth map;
  *Miniature* preset.
- *Band*: the classic tilt-shift band, without depth.
- *Compression*: the background enlarged up to 1.3x, as by a long lens from far away (the background
  next to the subject is invented; best on plain backgrounds).
- Large blurs are smooth (samples read from an image pyramid at the sample spacing); sharp detail
  next to a strong blur stays sharp.
- Edits saved with the old lens blur render differently (no equivalent in the new model).

## 0.3.0 (2026-11-15)

Plan amendment A6: a professional editor. Every control is a slider of one image pipeline with a
PyTorch reference (`photostyle/pipeline.py`) and a WebGL2 port (`studio/web/src/lib/pipeline.js`)
that agrees with it (147 of 151 cases within 1 code value or mean ΔE00 0.5). Reports:
`tests/reports/phase19_editor.md`, `phase20_data.md`, `phase21_models.md`, `phase22_25_editor.md`,
`phase26_release.md`.

**Pipeline** ([docs/pipeline.md](docs/pipeline.md))
- Linear Rec. 2020 float working space; white balance on the Planckian locus; exposure in stops.
- Hue-preserving tone (blacks, shadows, contrast, highlights, whites) and RGB/R/G/B point curves.
- Oklab colour: vibrance, saturation, 8-band colour mixer, colour grading, black and white mix,
  calibration.
- Detail: texture, clarity, dehaze, sharpening with masking, luminance and colour noise reduction.
- Effects: grain, halation, vignette. Lens blur from an on-device depth model.
- Geometry: crop, straighten, perspective, lens distortion, scale.
- Up to four local masks (linear, radial, brush, luminance and colour range) with twelve local
  sliders each.
- Output in sRGB or Display P3, with a luminance-preserving gamut clip.

**Editor**
- Raw files decoded in the browser (LibRaw in WebAssembly) to linear float data.
- Exports: JPEG with EXIF, PNG, 16-bit PNG and TIFF, `.cube`, Lightroom preset (`.xmp`), JSON.
- Workflow: photos and edits kept on the device, offline and installable (PWA), copy, paste and
  sync, presets, snapshots, history, match to a reference photo.

**Looks and models** ([docs/looks.md](docs/looks.md), [docs/data.md](docs/data.md))
- *Auto-correct*: ten correction sliders predicted per photo by a model trained on FiveK expert C
  (test set: 20.4 → 22.4 dB PSNR, ΔE00 9.95 → 7.92). Off by default: the owner's blind ratings
  found no preference for it (21–22, 17 ties).
- Tutorial looks are now exact slider settings; `styles.json` version 3 (5.3 MB → 0.5 MB).
- Twelve film stocks fitted to film colour tables (held-out ΔE00 0.7–1.7).
- Expert styles A–E: per-photo slider predictions trained on each FiveK retoucher.

**Large photos and examples (16 November)**
- Tiled export for photos above 16.7 MP or the GPU's texture size (48 MP iPhone ProRAW): output in
  2048 px tiles, coarse detail means tiled at full resolution, raw data read window by window,
  16-bit RGB buffers, canvas-free JPEG (jpeg-js) and PNG above Safari's canvas limit. Matches the
  one-pass render to 2 code values on a 24 MP photo.
- Every example "before" panel and every try-it sample is now an unedited camera picture (the
  camera's own JPEG from CC0 raw files); the previous ones were photos their authors had already
  edited. New README figure.
- Learned **Sky** and **Subject** masks in the browser (SegFormer-B0, 15 MB, guided-filter edges);
  sky masks agree with the server's much larger model at IoU 0.96–1.00.
- The whole repository passes ty (121 diagnostics in the pre-A6 code fixed).

**Tools**: `check_pipeline.py` (browser against reference), `check_editor.py` (end to end),
`bench_pipeline.py`, `train_auto.py`, `oracle_study.py`, `fit_film.py`, `fetch_fivek.py`,
`make_rating_set.py`.

## 0.2.0 (2026-09-23)

The project's purpose was redefined: learn the edit that takes *each* photo
to a look, as editable parameters (PROJECT_PLAN §1). This release carries
out the plan end to end. Every phase report is in `tests/reports/`, and the
gate outcomes are in PROJECT_PLAN amendment A4.

**Engine (`photostyle/`)**
- Content-adaptive head (frozen ResNet-18 + CDF features → MLP) predicting
  per-channel curves, a colour matrix, bias and a vignette.
- Shrinkage calibration for small data.
- Paired and unpaired learning (the unpaired default is pseudo-pairs, from
  Phase 11).
- Style conditioning: `StyleHead`, `StyleEncoder`, and `CodedHead` (a style
  as a code on a shared base).
- Regional tools (graduated filter, range masks, sky).
- Learned sky segmenter (UperNet-ConvNeXt-tiny, MIT).
- Depth-aware scene tools (Depth Anything V2 Small): haze, dehaze,
  near/far clarity, sky light.
- `EditParams` with strength and user overrides, and `scene`.
- Exports: `.cube` LUT, Lightroom XMP (curves), JSON.
- Style packs with OOD scores and a per-pack default strength.

**Studio**
- v2 front end in Svelte:
  - customisable panels;
  - WebGL preview matching the Python renderer to 1/255;
  - curves with monotone knots;
  - Scene panel;
  - style strip;
  - batch with series consistency;
  - create-a-style;
  - "remember" and "personalise".
- The v1 page stays at `/legacy`.

**Styles and data**
- `photostyle style …`: the pipeline from an idea to a style pack. It
  searches openly licensed references, lets you pick, finds more like your
  picks, trains, previews and packs with attribution.
- Clean Cool, a pilot look for landscapes.
- Placeholder styles `natural` and `cyberpunk`.
- The FiveK landscape tools and the benchmark harness (`bench/`).

**Licence**
- MIT for the code. Datasets and weights keep their own licences; see the
  README and the commercial checklist in PROJECT_PLAN A4.5.

## 0.1.0

The Phases 1–6 groundwork: fixed-function styles (Classic Chrome,
Cyberpunk, Tilt-shift), a Streamlit UI and a first FiveK expert-C model. It
is kept in `legacy/` and the root scripts.
