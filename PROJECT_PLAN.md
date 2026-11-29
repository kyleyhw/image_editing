# Project Plan: Content-Adaptive, Editable Photo Styles

> **One-line pitch.** Show it a photographer's edits or a folder of photos
> in a look you like, and it learns to edit *your* photos toward that look,
> differently for each photo, as sliders and curves you can still adjust,
> and as a `.cube` LUT you can take into any editor.

Rationale and literature review:
[`reports/project_direction/project_direction.pdf`](reports/project_direction/project_direction.pdf)
(one-page research report) and
[`reports/Content adaptive photo edit models.md`](reports/Content%20adaptive%20photo%20edit%20models.md)
(full comparison of 18 methods). Source notes are in [`research_notes/`](research_notes/).

> **Amended.** Amendment A1 (§17, 2026-09-23) adds the first target look
> (*Neon Street Portrait*, a pilot run right after Phase 7), a new
> Phase 18 for depth-of-field and light-shaping emulation, and a
> project-wide style-data policy.
>
> **Amended again.** Amendment A2 (§17) puts **urban and natural landscapes
> first**. It re-targets Pilot A to the *Clean Cool* landscape look, promotes
> Phase 16 (graduated filter, sky and range masks), and re-scopes Phase 18
> to depth-aware atmosphere. Amendment A3 adds the owner's own photos as test
> inputs and, once originals are supplied, as paired data for an
> "owner look". Amendment A4 records every phase gate outcome from the
> execution run and the decisions waiting on the owner.
> Precedence: A4 > A3 > A2 > A1 > earlier text.
>
> **Amendment A6** (§17, 2026-11-14) re-plans the product as a professional
> editor: one slider-based pipeline for edits and looks, expert-edit training
> data, raw files, local adjustments. Phases 19 to 26. Precedence: A6 > A5 > A4.

---

## Contents

1. [Purpose](#1-purpose)
2. [Design principles](#2-design-principles)
3. [Users, use cases and user stories](#3-users-use-cases-and-user-stories)
4. [Success metrics](#4-success-metrics)
5. [Status: Phases 1–6 (groundwork, complete)](#5-status-phases-16-groundwork-complete)
6. [Target system architecture](#6-target-system-architecture)
7. [Roadmap overview](#7-roadmap-overview)
8. [Detailed phases (7–17)](#8-detailed-phases) — Pilot A and Phase 18 are specified in §17 (A1)
9. [UI / UX specification](#9-ui--ux-specification)
10. [Data strategy](#10-data-strategy)
11. [Evaluation protocol](#11-evaluation-protocol)
12. [Engineering standards](#12-engineering-standards)
13. [Risks and mitigations](#13-risks-and-mitigations)
14. [Non-goals](#14-non-goals)
15. [Open questions for the project owner](#15-open-questions-for-the-project-owner)
16. [Backlog and housekeeping](#16-backlog-and-housekeeping)
17. [Amendments](#17-amendments) — **A1:** style-data policy, capture emulation · **A2:** landscapes first · **A3:** owner's own photos · **A4:** execution results, course corrections, owner decisions · **A5:** new-style pipeline, shared base, Studio v2, twenty looks · **A6:** professional editor (Phases 19–26)

---

## 1. Purpose

Learn **content-adaptive photo edits toward a target look**.

- A **style** is a target appearance, not a fixed operation. A dark street
  and a bright beach need *different* edits to reach the same look;
  predicting that per-image edit is the model's job.
- A look is specified by **paired examples** (a photographer's before/after
  edits, e.g. MIT-Adobe FiveK experts, PPR10K retouchers, a user's own
  Lightroom catalogue, RAW+JPEG pairs from a camera) or by **unpaired
  examples** (a folder of photos already in the style, e.g. cyberpunk,
  Portra-like film).
- **One model, many looks.** A single network conditioned on a *style code*:
  a learned embedding for known styles, or one computed from a handful of
  example images for new styles.
- **Editable, trustworthy output.** The model outputs parameters (per-channel
  curves, colour matrix, a small learned LUT, grain, vignette) that render
  deterministically, can be adjusted by hand, and bake to a `.cube` file. It
  never generates pixels, so it cannot invent or remove content.
- **Constraints.** Trains on a CPU. Useful with tens to hundreds of examples
  per style. Interactive on a laptop.

### Why this is worth building

Existing tools cover two ends: static presets and LUTs (same edit for every
photo) and generative AI editors (powerful, but they change content and are
not editable). Research models such as 3D-LUT enhancers are adaptive and
fast but single-style and not packaged for people. The gap is an
**adaptive, personal, editable** look engine that runs locally.

---

## 2. Design principles

1. **Edits, not pixels.** Every output is a parameter set applied by a
   known renderer. If a user can't see it as a slider, curve or LUT, it
   doesn't ship.
2. **Identity is always one click away.** Every parameter has a neutral
   value; strength 0 % returns the original exactly.
3. **Adaptive by default, controllable always.** The model proposes; the
   user disposes. Hand adjustments are never overwritten.
4. **Small data first.** Every feature must work with 10–100 examples. Big
   datasets are for benchmarks and pretraining, not a user requirement.
5. **Local and private.** Photos never leave the machine unless the user
   chooses. No telemetry by default.
6. **Measure before building.** Each research phase ends with a numeric
   gate; a feature that fails its gate is dropped or redesigned.
7. **Honest uncertainty.** The system says when a photo is unlike anything
   the style was learned from.
8. **Instant feedback.** Slider changes preview in under 50 ms; a new style
   applied to a photo in under 1 s on CPU.

---

## 3. Users, use cases and user stories

### Personas

| Persona | Who | What they want | What they bring |
|---|---|---|---|
| **The hobbyist** | Shoots on phone or mirrorless, edits occasionally | "Make my photos look like *that*" without learning curves | A few Pinterest / Instagram images of a look |
| **The working photographer** | Weddings, events, portraits; edits thousands of photos | Their *own* look applied consistently to a whole shoot, then fine-tune | Hundreds of before/after pairs in Lightroom |
| **The colourist / video editor** | Uses Resolve / Premiere | A per-shot adaptive LUT that drops into their grading pipeline | Stills from reference films, `.cube` workflows |
| **The landscape & travel photographer** *(A2)* | Shoots cities and nature, often on trips | A consistent look across a trip; quick sky and haze control | Hundreds of landscape photos, a few reference looks |
| **The researcher / student** | Studies learned enhancement | A clean, CPU-friendly codebase with honest baselines | FiveK / PPR10K, experiment ideas |

### Core use cases

1. **Apply a built-in look** (e.g. "Expert C", "Warm film", "Cyberpunk") to a
   photo, adjust strength and sliders, export.
2. **Learn my style from my edits**: point at a folder of originals + edited
   versions (or a Lightroom export), get a personal style in minutes.
3. **Learn a style from inspiration images**: drop 20–300 images in a look,
   no originals needed.
4. **Batch-apply a style to a shoot** with series consistency (similar
   frames get similar edits).
5. **Export a LUT** for use in Resolve, Premiere, Photoshop, Lightroom
   profiles, OBS or a camera's LUT slot.
6. **Blend styles** ("70 % Expert C, 30 % film") and explore a style space.
7. **Research**: reproduce the benchmark table, run ablations, add a renderer.

### User stories (acceptance-level)

- *As a hobbyist*, I can drag a photo into the app and see six styles
  previewed on **my** photo within 2 seconds, so I can pick one by looking.
- *As a hobbyist*, I can drag a strength slider from 0 to 150 % and the
  preview updates continuously.
- *As a photographer*, I can create a style from 50 before/after pairs, and
  the app shows me held-out previews of *my own* photos, so I can judge
  quality before trusting it on a shoot.
- *As a photographer*, after the model edits a photo I can nudge the
  shadows curve, and choose "remember this", so future predictions shift
  toward my correction.
- *As a photographer*, I can apply a style to 800 photos and export
  full-resolution JPEGs/TIFFs with EXIF preserved, unattended.
- *As a colourist*, I can export (a) the style's average LUT, or (b) one
  LUT per image, as 33³ `.cube` files that render identically to the app
  (≤ 1/255 max error).
- *As any user*, I get a visible warning when a photo is out of
  distribution for the chosen style (e.g. a night photo for a style
  learned only from beach shots).
- *As a researcher*, `make benchmark` reproduces every number in the README
  from a clean checkout with a fixed seed.

---

## 4. Success metrics

### Research (measured on held-out data, 3 seeds, ≥ 100 test images)

| Metric | Target | Why |
|---|---|---|
| FiveK expert C PSNR, 480p protocol, 4,500 train pairs | ≥ 25.0 dB (Zeng et al. 25.21) | Competitive with published global methods |
| Same, 100 train pairs | ≥ 23.5 dB | Small-data usefulness |
| Same, 25 train pairs | beats "average edit" baseline by ≥ 1 dB | Few-shot usefulness |
| Learning curve | monotone non-decreasing in #pairs | Fixes the 80 → 500 regression |
| Held-out expert E via style encoder (n = 20 examples) | within 1 dB of a model trained on E's pairs | Few-shot style transfer works |
| Unpaired expert C (disjoint images) | ≥ 22.5 dB (Zeng unpaired 22.86) | Unpaired route viable |
| Parameter spread for unpaired styles | significantly > 0 across diverse inputs | Proves content adaptivity |
| `.cube` export fidelity | ≥ 45 dB PSNR vs. in-app render | Export is trustworthy |

### Product

| Metric | Target |
|---|---|
| Predict + render, 12 MP photo, laptop CPU | < 1 s (predict at 256 px, apply LUT at full res) |
| Slider interaction latency (browser, WebGL) | < 50 ms / frame at 2 K preview |
| Train a personal style from 100 pairs, CPU | < 5 min (cached features) |
| Train a style from 100 unpaired images, CPU | < 15 min |
| Blind preference vs. static preset of the same look (small user study) | adaptive preferred in ≥ 60 % of trials |
| Crash-free batch export of 1,000 photos | 100 % |

---

## 5. Status: Phases 1–6 (groundwork, complete)

These phases built the infrastructure under the original, broader goal ("a
general-purpose stylization engine"). Their role has changed: the synthetic
styles are now **sanity tests** for the renderer, not deliverables.

- [x] **Phase 1 – Fujifilm data pipeline.** `StyleGenerator` base,
  `FujifilmGenerator`, `generate_dataset.py`.
- [x] **Phase 2 – Hybrid model.** Differentiable CDF + ResNet-18 features, 7-D
  Fujifilm head and renderer. *Legacy: effect ratio ≈ 0 %.*
- [x] **Phase 3 – Generic renderer.** Shared tone curve, 3×3 colour matrix +
  bias, grain, vignette (21 params, identity at init); L1 + VGG + CDF loss.
- [x] **Phase 4 – Cyberpunk** trained without model changes.
- [x] **Phase 5 – Tilt-shift** with a 3-parameter focus band.
- [x] **Phase 6 – UI and real data.** Streamlit UI; FiveK streaming
  downloader; expert-C model.

**Lessons carried forward**

1. Fixed-function styles don't need a network; the network earns its place
   only when the right edit depends on the image.
2. FiveK expert C: 80 pairs → held-out mean L1 0.0917 → 0.0741 (≈ 19 %
   closer, 4/5 improved); 500 pairs → 0.1030 (1/5). Five test images, one
   seed, confounded training ⇒ **not** evidence of an architectural ceiling.
3. Image adaptivity carries most of the FiveK gain (fixed LUT 20.4 dB →
   adaptive LUT 25.2 dB); spatial processing adds ≈ 0.3–0.5 dB.

---

## 6. Target system architecture

```
                         ┌──────────────────────── Style store ─────────────────────────┐
                         │ style cards (JSON) · embeddings · basis LUTs · model weights │
                         └───────────────▲───────────────────────────┬──────────────────┘
                                         │ create / update           │ load
 ┌───────────┐   ┌─────────────────┐   ┌─┴─────────────────┐   ┌─────▼──────────────┐
 │  Ingest   │──▶│ Feature cache   │──▶│ Style learner     │   │  Predictor         │
 │ RAW/JPEG/ │   │ ResNet-18 GAP + │   │ paired · unpaired │   │  head(feat, s) → θ │
 │ TIFF/HEIC │   │ CDF (+ OOD stats)│   │ · few-shot encode │   └─────┬──────────────┘
 └───────────┘   └─────────────────┘   └───────────────────┘         │ θ (EditParams)
                                                                     ▼
            ┌──────────────────────────────── Renderer ─────────────────────────────────┐
            │ per-channel curves → 3×3 matrix + bias → Σ wₙ·LUTₙ (9³ residual) →         │
            │ grain → vignette           (PyTorch · NumPy · GLSL — bit-matched)          │
            └──────┬───────────────────────────┬─────────────────────────┬──────────────┘
                   ▼                           ▼                         ▼
             Studio (web UI)            CLI / Python API          Exporters: .cube, XMP,
             + WebGL preview            batch, benchmark          JSON, JPEG/TIFF
```

### Components

| Component | Responsibility | Notes |
|---|---|---|
| `photostyle.io` | Decode RAW (rawpy), JPEG, PNG, TIFF 16-bit, HEIC (optional); colour-manage to linear/sRGB working space; preserve EXIF/ICC | Neutral RAW develop defines "before" for camera pairs |
| `photostyle.features` | Frozen ResNet-18 (ImageNet-normalised) + differentiable CDF; disk cache keyed by file hash | Makes CPU training fast |
| `photostyle.render` | Renderer primitives with identity-at-zero; three bit-matched backends: PyTorch (training), NumPy (CLI), GLSL (browser) | Golden-image tests keep backends in sync |
| `photostyle.params` | `EditParams` dataclass: typed, versioned, serialisable, interpolable (`lerp`, `scale`) | The contract between model, UI and exporters |
| `photostyle.model` | Head (MLP + FiLM), style embedding table, style encoder | No BatchNorm; LayerNorm or none |
| `photostyle.train` | Paired, unpaired, few-shot and fine-tune loops; early stopping; seeds; logging | Configs in YAML |
| `photostyle.styles` | Style store: create, list, version, delete, blend; style cards | Plain files on disk |
| `photostyle.ood` | Distance of an image's features from a style's training distribution | Drives the UI warning |
| `photostyle.export` | `.cube` (per image, per style average), Lightroom XMP (approximate), JSON, images | Round-trip tests |
| `photostyle.server` | FastAPI: predict, render, train jobs (background queue), export | Localhost only by default |
| `studio/` | Web front end (see §9) | WebGL renderer for instant sliders |
| `bench/` | Benchmark harness, baselines, report generation | Reproduces README tables |

### `EditParams` schema (v1, draft)

```yaml
version: 1
style_id: expert_c@3            # style name @ version
strength: 1.0                   # global blend toward identity, 0..1.5
curves:                         # per-channel monotone curves, K knots each
  knots_x: [0, 0.125, ..., 1]   # fixed grid
  r: [0, 0.11, ..., 1]
  g: [...]
  b: [...]
  master: [...]                 # optional luminance curve (UI convenience)
color:
  matrix: [[1.02, 0.01, -0.03], [...], [...]]
  bias: [0.004, -0.002, 0.01]
  derived:                      # human-readable views of matrix (read-only)
    temperature_shift_k: +310
    tint_shift: -4
    saturation: 1.08
look:
  basis_weights: [0.62, 0.21, -0.05, 0.12]   # over the style's shared basis LUTs
  lut_strength: 1.0
grain: {amount: 0.02, size: 1.0}
vignette: {amount: 0.15, midpoint: 0.5}
provenance:
  predicted: true
  user_overrides: [curves.r]    # fields the user touched
  ood_score: 0.8                # 0 = typical, >2 = unusual
```

### Public Python API (sketch)

```python
from photostyle import Engine

eng = Engine.load()                       # built-in styles + user styles
params = eng.predict("IMG_0042.CR3", style="expert_c")
params = params.with_strength(0.8).override(vignette={"amount": 0})
img = eng.render("IMG_0042.CR3", params)  # full-res, colour-managed
params.to_cube("IMG_0042.cube", size=33)

style = eng.learn_style(
    name="my_wedding_look",
    pairs="exports/lightroom/",           # or examples="inspo/" for unpaired
)
```

### CLI (sketch)

```
photostyle styles list
photostyle apply  --style expert_c --strength 0.8 photos/*.jpg -o out/
photostyle learn  --name my_look --pairs before/ after/     # paired
photostyle learn  --name neon    --examples inspo/          # unpaired
photostyle export-cube --style my_look --average -o my_look.cube
photostyle bench  --protocol fivek-480p --train-sizes 25,100,500,4500 --seeds 3
photostyle serve  # launches Studio on http://localhost:8765
```

---

## 7. Roadmap overview

Work runs in four tracks that interleave. **R** = research, **E** = engine,
**P** = product/UI, **I** = infrastructure. Effort: S ≈ days, M ≈ 1–2 weeks,
L ≈ 3–6 weeks (part-time pace).

| Phase | Track | Title | Effort | Depends on | Gate / exit criterion |
|---|---|---|---|---|---|
| 7 | R | Evaluation harness & confound removal | M | – | Learning curve measured; ceiling hypothesis accepted or retired |
| 8 | I | Engineering foundations | M | – (parallel with 7) | Package, tests, CI green |
| 9 | R/E | Renderer v2 (SepLUT-style cascade) | M | 7, 8 | LUT stage kept only if +0.3 dB at ≤ 250 pairs |
| 10 | R | Style conditioning & few-shot styles | L | 9 | Shared model ≥ separate models |
| 11 | R | Unpaired styles | L | 9 (10 helpful) | Simplest loss within 0.5 dB of best |
| 12 | E | Engine API, exporters, performance | M | 9 | Latency + `.cube` fidelity targets met |
| 13 | P | Studio v1 (web app) | L | 12 | Core use cases 1, 5 usable end to end |
| 14 | P/R | Style creation wizard & personal styles | L | 10, 11, 13 | Use cases 2, 3 usable; held-out preview shown |
| 15 | P/R | Personalisation loop, series consistency, blending | L | 14 | Measurable gain from user corrections |
| 16 | R | Regional edits *(A2: no longer conditional; graduated filter, sky mask, range masks)* | L | Pilot A | Per-region gain over global-only; horizon halo audit |
| 17 | I/P | Packaging, docs, release | M | 13 | Installable release + public demo |
| **A** | R | **Pilot: Clean Cool landscapes** *(A2; was Neon Street Portrait in A1)* | M | 7 (8 helpful) | Beats static preset per region in all night/day × urban/nature cells; ≥ 60 % preference |
| **18** | R/E/P | **Capture emulation** *(A1, re-scoped by A2)*: depth-aware atmosphere and scene light first; DoF/bokeh later | L | A, 16, 12 | Preference ≥ 60 %; halo-free in ≥ 80 % |

~~Suggested sequencing (amended by A1):~~ *Superseded by A2.6.* **7 ∥ 8 → Pilot A → 9 → (10 ∥ 12) →
11 ∥ 13 → 18 → 14 → 15 → 17**, with 16 decided after 11. Phase 18 can be
prototyped in the research lab straight after Pilot A.

---

## 8. Detailed phases

### Phase 7: Evaluation harness and confound removal  *(R, M)*

**Goal.** A trustworthy measurement of how accuracy scales with data, and
of how far the current renderer is from its own ceiling.

Tasks
- [ ] **Data splits.** FiveK expert C at the 480p protocol used by Zeng et
      al. / AdaInt (4,500 train / 500 test, short side 480 px). Freeze file
      lists as manifests with SHA-256 hashes in `bench/manifests/`.
- [ ] **Metrics.** PSNR, SSIM, ΔE2000 (CIELAB), L1, LPIPS (optional);
      per-image CSV + summary JSON; bootstrap 95 % CIs.
- [ ] **Baselines.**
  - identity (no edit);
  - mean-parameter edit (average θ over the train set, same for all images);
  - per-channel histogram matching to the train-target mean CDF;
  - **per-image oracle**: optimise θ directly against each test target
        with Adam (renderer's ceiling);
  - published numbers for context (Zeng 25.21, SepLUT 25.42, CSRNet 25.17).
- [ ] **Training fixes.**
  - ImageNet normalisation before ResNet;
  - frozen ResNet, features cached to disk (`.npy`/`.safetensors`);
  - remove BatchNorm from the head (LayerNorm or none);
  - validation split (10 % of train) + early stopping on val PSNR;
  - aspect-preserving resize (short side 256 for features; loss at 480p);
  - global seed control (`torch`, `numpy`, `random`), deterministic loaders.
- [x] **Learning curve.** 25 / 50 / 100 / 250 / 500 / 1,000 / 4,500 pairs × 3
      seeds; plot PSNR vs. log(#pairs) with baselines and oracle as lines.
- [ ] **Loss ablation.** L1 only vs. L1 + CDF vs. full composite (VGG is
      expensive on CPU; keep only if it helps).
- [x] **Report.** `tests/reports/phase7_learning_curve.md` with figure.

Deliverables: `bench/` harness, `photostyle bench` command, learning-curve
figure, report.

Gate: if accuracy rises with data after fixes → retire the ceiling story
and adopt the curve as the small-data baseline. If it still falls →
investigate optimisation/labels before any renderer work.

### Phase 8: Engineering foundations  *(I, M, parallel with 7)*

**Goal.** Turn a research script collection into a maintainable package.

Tasks
- [ ] Restructure to `src/photostyle/` (see §6 components); keep thin
      compatibility shims for `train.py`, `inference.py` until Phase 12.
- [ ] Config system: dataclasses + YAML (`configs/*.yaml`), CLI overrides.
- [ ] Logging: structured JSON logs per run in `runs/<timestamp>_<name>/`
      (config, git SHA, metrics, checkpoints); optional TensorBoard.
- [ ] Tests with `pytest`:
  - renderer identity at zero parameters (exact);
  - monotonicity of curves and LUTs after regularisation;
  - gradient flow to every parameter;
  - `EditParams` serialisation round trip and `lerp` properties;
  - golden images for each renderer backend;
  - dataset loaders on a 3-image fixture.
- [ ] CI (GitHub Actions): `ruff`, `ty`, `pytest` on CPU, `detect-secrets`;
      cache uv environment; < 10 min.
- [ ] `Makefile` / `just` targets: `setup`, `test`, `lint`, `bench-small`,
      `serve`.
- [ ] Remove stubs (`main.py`, `test.py`, print in `misc_funcs.py`); move
      legacy Fujifilm architecture to `legacy/` with a clear label.

Gate: CI green on main; `uv sync && make test` works from a clean clone.

### Phase 9: Renderer v2 — SepLUT-style cascade  *(R/E, M)*

**Goal.** A more expressive yet still editable global renderer.

Tasks
- [ ] **Per-channel monotone curves** (K = 9–17 knots each), parameterised as
      cumulative softplus increments so monotonicity holds by construction;
      optional master luminance curve.
- [ ] Keep **3×3 matrix + bias**; add read-only derived views (temperature,
      tint, saturation) for the UI.
- [ ] **Residual 9³ LUT** = identity + Σₙ wₙ·Bₙ with N ∈ {4, 8} shared
      bases; trilinear lookup via `torch.nn.functional.grid_sample`
      (CPU-friendly, no custom CUDA); Zeng's TV (1e-4) and monotonicity (10)
      regularisers.
- [ ] Grain (amount, size) and vignette (amount, midpoint) as explicit
      sliders; grain excluded from the training loss or trained with a
      noise-aware loss (it is not learnable from single pairs).
- [ ] Head resized for ~40–60 outputs (e.g. 1280 → 256 → P).
- [ ] **Ablation grid** at 100 / 250 / 4,500 pairs: current renderer →
      per-channel curves → + matrix → + LUT (N = 4, 8) → Zeng 33³ × 3 →
      CSRNet-style baseline (36K params).
- [ ] Re-run the Phase 7 oracle for each renderer (ceiling per renderer).
- [ ] Re-validate synthetic styles as sanity tests: the model must recover
      Fujifilm/cyberpunk parameters on held-out images (PSNR ≥ 35 dB).

Gate: keep the LUT stage only if it beats curves + matrix by > 0.3 dB at
≤ 250 pairs; otherwise ship curves + matrix (fully slider-editable).

### Phase 10: Style conditioning and few-shot styles  *(R, L)*

**Goal.** One model for many looks; new looks from a few examples.

Tasks
- [ ] **FiLM** conditioning of every head layer on a 32–64-D style code.
- [ ] **Style embedding table** for known styles: FiveK experts A–E,
      PPR10K experts a–c (if adopted, §10), synthetic styles.
- [ ] **Style encoder**: maps cached features of n "after" images to a code;
      mean-pool; trained on random style subsets (n ∈ [1, 32]) so it
      tolerates small n (StarEnhancer / PieNet recipe).
- [ ] **Contrastive auxiliary loss** on style codes (same style closer than
      different styles) to sharpen subtle expert differences.
- [ ] **Few-shot protocols** (train on A–D, test on E):
  - (a) encoder code from n = 5 / 10 / 20 / 50 unpaired "after" images;
  - (b) embedding-only fine-tune on n pairs (CSRNet-style);
  - (c) FiLM-only fine-tune on n pairs;
  - (d) separate model trained from scratch on n pairs.
- [ ] **Style-space analysis**: t-SNE/UMAP of codes; interpolation sanity
      (blending two codes gives an edit between the two).
- [ ] Report: `tests/reports/phase10_conditioning.md`.

Gate: conditioning kept if the shared model ≥ separate models at equal data
per style, and few-shot (a) or (b) at n = 20 is within 1 dB of (d) at
n = 500.

### Phase 11: Unpaired styles  *(R, L)*

**Goal.** Learn looks like cyberpunk or film from example photos only.

Tasks
- [ ] **Losses** (ablated individually and together):
  - batch-level **CDF / sliced-Wasserstein** distance between rendered
        outputs and the style set in RGB and Lab;
  - luminance-conditioned colour statistics (e.g. shadow / mid / highlight
        chroma means) to capture split-toning;
  - **identity anchor** (‖R(I) − I‖ small in structure; VGG fidelity);
  - **distort-and-recover pseudo-pairs**: perturb in-style images with
        random global edits, learn to recover them;
  - optional small **WGAN-GP critic** on 64×64 thumbnails.
- [ ] **Measurable protocol**: FiveK expert-C retouches of *disjoint* images
      as the "style set" (Zeng's unpaired protocol) at 25 / 100 / 500 /
      2,250 images → PSNR remains computable.
- [ ] **Real style sets**: collect ~300 images each for "neon/cyberpunk",
      "warm film", "cool matte" (licence-clean sources, §10).
- [ ] **Content-adaptivity metric**: variance of predicted θ across a
      diverse input set (must be > 0 and correlated with input statistics).
- [ ] Small **preference study** (2AFC): adaptive model vs. the old
      fixed-function style vs. histogram matching.

Gate: adopt the simplest loss combination within ~0.5 dB of the best on
the FiveK protocol and preferred ≥ 60 % over the fixed preset.

### Phase 12: Engine API, exporters and performance  *(E, M)*

**Goal.** A fast, stable engine that everything else builds on.

Tasks
- [ ] `EditParams` v1 (schema above), with JSON Schema file and migrations.
- [ ] `Engine` API and CLI (§6); deprecate `train.py` / `inference.py`.
- [ ] **Full-resolution path**: predict θ on a 256 px proxy; bake curves ∘
      matrix ∘ LUT into one 33³ (or 65³) LUT; apply to full-res image with
      trilinear interpolation (NumPy, vectorised, tiled); add grain and
      vignette at full res.
- [ ] **16-bit and colour management**: process TIFF 16-bit without
      banding; honour embedded ICC (convert to sRGB working space, tag
      output); preserve EXIF/XMP metadata.
- [ ] **RAW ingest** with rawpy: neutral, documented develop settings (camera
      WB, no auto-bright, linear → sRGB tone); cache developed proxies.
- [ ] **Exporters**:
  - `.cube` per image and per-style average (`TITLE`, `LUT_3D_SIZE`,
        `DOMAIN_MIN/MAX`); verify in DaVinci Resolve and Photoshop;
  - Lightroom/ACR **XMP preset** (approximate): per-channel tone curves map
        to `ToneCurvePV2012Red/Green/Blue`; the LUT stage cannot be expressed
        as sliders, so offer "curves-only preset" + separate LUT;
  - JSON (`EditParams`) sidecar for re-editing.
- [ ] **Performance**: predict + render 12 MP < 1 s on a 4-core laptop CPU;
      optional ONNX export of the head + encoder; benchmark script.
- [ ] **OOD score**: Mahalanobis distance of image features to the style's
      training feature distribution (stored in the style card).

Gate: all product latency targets met; `.cube` ≥ 45 dB vs. in-app render;
ONNX output matches PyTorch within 1e-4.

### Phase 13: Studio v1 — web app  *(P, L)*

**Goal.** A polished local app for applying and adjusting styles
(use cases 1 and 5). Full specification in §9.

Tasks
- [ ] Stack decision (recommendation): **FastAPI** backend + **Svelte or
      React** front end + **WebGL2** renderer (curves as 1D textures, LUT as
      a 3D texture) so slider changes never round-trip to Python. Keep the
      Streamlit app as `lab/` for research.
- [ ] Screens: Library, Editor, Style gallery, Export (§9.2).
- [ ] Before/after: split slider, toggle (`\` key), side-by-side.
- [ ] Style strip with live thumbnails of each style on the current photo.
- [ ] Adjustment panels bound to `EditParams`; "predicted" vs. "edited"
      indicators per field; reset per field / per panel.
- [ ] Histogram + per-channel CDF overlay (before vs. after) — the project's
      CDF heritage as a user-facing tool.
- [ ] Undo/redo history; non-destructive edits saved as JSON sidecars.
- [ ] Export dialog (image formats, `.cube`, XMP, JSON).
- [ ] Golden tests: GLSL render equals NumPy render (≤ 1/255).
- [ ] Usability test with 3–5 people; fix top issues.

Gate: a first-time user can apply a style, adjust it and export a JPEG and
a `.cube` without instructions in under 3 minutes.

### Phase 14: Style creation wizard and personal styles  *(P/R, L)*

**Goal.** Users create their own styles (use cases 2 and 3).

Tasks
- [ ] Wizard flow (§9.3): choose source → import → quality check → train →
      review → save.
- [ ] **Importers**: before/after folders (match by filename/EXIF time);
      Lightroom export pairs; a folder of unpaired inspiration images;
      RAW+JPEG from the same camera (neutral RAW develop as "before").
- [ ] **Dataset quality checks**: duplicates (perceptual hash), mismatched
      pairs (geometry check via downsampled correlation), too few images,
      low diversity (feature-space coverage), crops/rotations between
      before and after (warn: renderer can't learn geometry).
- [ ] **Background training job** with progress, ETA, cancel; runs on CPU
      using cached features; uses Phase 10 few-shot path when n is small
      and fine-tunes when n is large.
- [ ] **Honest review screen**: held-out examples (before / target / model)
      and a quality score vs. baselines on the user's own data.
- [ ] **Style cards**: name, description, cover image, source type, #examples,
      training date, metrics, OOD reference stats, version history.
- [ ] Style import/export as a single `.photostyle` (zip) file for sharing.

Gate: a photographer creates a usable style from 50 pairs in < 10 minutes
end to end, and the review screen's metrics match an offline benchmark.

### Phase 15: Personalisation loop, series consistency, blending  *(P/R, L)*

**Goal.** Features that make the tool feel like it learns *with* the user.

Tasks
- [ ] **Learn from corrections**: when a user edits a predicted photo and
      clicks "remember", store (image features, final params) as a new
      pair; periodically fine-tune the style's embedding (cheap, seconds).
      Measure: prediction error on the user's next photos decreases.
- [ ] **Series consistency** for a shoot: cluster photos by time/scene;
      regularise θ within a cluster (shrink toward the cluster mean) with a
      user-controlled "consistency" slider. PPR10K's group-level consistency
      metric can serve as the benchmark.
- [ ] **Style blending**: interpolate style codes (and basis weights);
      2-D "style map" UI where the user drags a point between styles.
- [ ] **Match a reference photo**: pick one reference image; the encoder
      makes a one-shot style code; show confidence.
- [ ] **Auto-strength**: predict a per-image strength so already-in-style
      photos get lighter edits (evaluated on the identity-anchor data).

Gate: corrections reduce error on subsequent photos in a simulated
user study (replaying FiveK expert edits as "corrections").

### Phase 16 (conditional): Regional edits  *(R, L)*

**Goal.** Region-dependent edits (sky vs. face) — only if Phases 7–11 show
that global edits leave a clear gap, e.g. the per-image oracle's residual
error is concentrated in specific regions.

Candidates, in order of editability:
- [ ] StarEnhancer-style **x/y spatial curves** (smooth gradients);
- [ ] a few explicit **graduated / radial filters** (DeepLPF-style) exposed as
      draggable masks in the UI;
- [ ] **semantic masks** (sky, skin, foreground) with per-mask curve offsets
      (RSFNet-style), masks from a small pretrained segmenter;
- [ ] trade-off documented: per-image `.cube` export no longer captures the
      whole edit; exporters must fall back to image export + mask files.

Gate: ≥ 0.5 dB gain on FiveK and a visible win in the preference study.

### Phase 17: Packaging, documentation and release  *(I/P, M)*

Tasks
- [ ] Installable package (`uv tool install photostyle` / `pipx`); optional
      desktop wrapper (Tauri or PyInstaller) with bundled weights.
- [ ] Documentation site (MkDocs Material): quick start, user guide with
      screenshots, style-creation guide, API reference, research notes,
      reproducibility guide.
- [ ] **Model cards** and **style cards** for built-in styles: data source,
      licence, metrics, known failure cases.
- [ ] Public demo (e.g. Hugging Face Space) with built-in styles only; no
      uploads stored.
- [ ] Versioning (SemVer), CHANGELOG, release workflow building wheels.
- [ ] Short technical write-up / paper draft from Phases 7–11 results.

---

## 9. UI / UX specification

### 9.1 Information architecture

```
Studio
├── Library        (import, browse, select photos; batch actions)
├── Editor         (one photo: style, strength, panels, compare, export)
├── Styles         (gallery of built-in + personal styles; create, blend, share)
│   └── Create style wizard
├── Batch          (apply to many; series consistency; progress; export queue)
└── Settings       (performance, colour management, privacy, shortcuts)
```

### 9.2 Editor layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ◀ Library   IMG_0042.CR3                         [Before|After ▾]  Export ▸ │
├───────────────────────────────────────────────────────┬──────────────────────┤
│                                                       │ STYLE                │
│                                                       │ [Expert C ▾] ⓘ       │
│                 image canvas                          │ Strength ━━━●━━ 85 % │
│         (split-view divider draggable ⇆)              │ ⚠ Unusual photo for  │
│                                                       │   this style (why?)  │
│                                                       ├──────────────────────┤
│                                                       │ ▸ Curves   R G B L   │
│                                                       │ ▸ Colour   temp tint │
│                                                       │            sat  mat. │
│                                                       │ ▸ Look     LUT str.  │
│                                                       │            ingredients│
│                                                       │ ▸ Grain & vignette   │
│                                                       │ ▸ Histogram / CDF    │
├───────────────────────────────────────────────────────┴──────────────────────┤
│ Style strip:  [orig] [Expert C] [Warm film] [Neon] [My wedding] [+ Create]   │
└──────────────────────────────────────────────────────────────────────────────┘
```

Interaction details
- **Style strip** renders every style on the current photo as thumbnails
  (predict is cheap on cached features; thumbnails render in WebGL).
  Hover = temporary preview on the canvas; click = apply.
- **Strength** scales all parameters toward identity (0–150 %); 100 % is
  the model's prediction. Double-click resets.
- **Curves panel**: R, G, B and luminance tabs; draggable knots; predicted
  curve shown as a faint ghost line after the user edits, so they can see
  how far they moved from the model.
- **Colour panel**: temperature, tint, saturation sliders derived from the
  matrix; "advanced" reveals the raw 3×3 matrix and bias.
- **Look panel**: LUT strength plus *look ingredients* — the basis-LUT
  weights shown as named sliders (names learned by inspecting what each
  basis does, e.g. "teal shadows", "warm highlights"); a colour-wheel
  visualisation of the LUT's hue shifts.
- **Per-field provenance**: a dot next to each control — hollow = model
  prediction, filled = user override; "Reset to model" per panel.
- **Compare modes**: split (drag divider), toggle (hold `\`), side-by-side,
  and "difference" (amplified |after − before|) for pixel peepers.
- **Histogram/CDF panel**: before (grey) and after (colour) per channel;
  optional target-style CDF band for unpaired styles ("how close to the
  look am I?").
- **OOD warning**: shown when the OOD score exceeds a threshold, with an
  explanation ("This style was learned from daylight portraits; this photo
  is a night scene") and a suggestion (lower strength, or pick another
  style).
- **Explain panel** (ⓘ): a plain-language summary of the edit, generated
  from θ: "Lifted shadows (+12 %), warmed ≈ 300 K, reduced saturation in
  greens, light vignette."

### 9.3 Create-style wizard

1. **Source**: "My before/after edits" · "Photos in a style I like" · "My
   camera's RAW+JPEG" · "Import a .photostyle file".
2. **Import**: drag folders; automatic pairing preview; counts; problems
   highlighted inline (unpaired files, duplicates, crops).
3. **Check**: diversity map (feature-space scatter coloured by cluster),
   warnings ("All your examples are outdoors — indoor photos may be edited
   poorly"), recommended minimum counts.
4. **Train**: progress with ETA; live preview on 3 held-out photos updating
   each epoch; cancel/resume.
5. **Review**: held-out grid (before / your edit / model), score vs.
   baselines ("closer to your edits than a single preset by X"), accept or
   add more examples.
6. **Save**: name, cover image auto-chosen, description, optional tags.

### 9.4 Batch

- Select photos → choose style → optional **consistency** slider (0 = fully
  per-image, 1 = one shared edit per scene cluster) → preview grid of 12
  random samples → export queue with progress and per-file status →
  summary report (failures, OOD images flagged for manual review).

### 9.5 Styles gallery

- Cards with cover, source badge (paired / unpaired / built-in), #examples,
  quality score, version.
- Actions: apply, duplicate, rename, retrain with more data, export
  `.photostyle`, export average `.cube`, delete (with undo).
- **Style map**: 2-D projection of style codes; drag a point to blend; save
  a blend as a new style.

### 9.6 Keyboard shortcuts (initial)

| Key | Action |
|---|---|
| `\` (hold) | Show original |
| `Y` | Cycle compare mode |
| `1`–`9` | Apply style *n* from the strip |
| `[` / `]` | Strength −/+ 5 % |
| `R` | Reset all to model prediction |
| `Ctrl/Cmd+Z`, `Shift+Ctrl/Cmd+Z` | Undo / redo |
| `E` | Export dialog |
| `←` / `→` | Previous / next photo |

### 9.7 Accessibility and quality bar

- WCAG 2.1 AA contrast for chrome; UI chrome is neutral grey so it doesn't
  bias colour judgement (industry convention for editors).
- All controls keyboard-reachable; sliders accept typed values; ARIA
  labels on every control.
- No information conveyed by colour alone (provenance dots also differ in
  shape).
- Reduced-motion setting honoured.
- Responsive down to a 1280 px-wide laptop; read-only viewer on tablet.

### 9.8 Performance budget (UI)

| Interaction | Budget |
|---|---|
| Open 24 MP JPEG to first preview | < 1.5 s |
| Style strip thumbnails (8 styles) | < 2 s |
| Slider drag frame | < 16 ms (60 fps) at preview size |
| Apply new style (predict + upload θ) | < 300 ms |
| Full-res export 24 MP | < 2 s |

---

## 10. Data strategy

| Source | Type | Size | Use | Notes |
|---|---|---|---|---|
| **MIT-Adobe FiveK** (Bychkovsky et al. 2011) | Paired, 5 experts | 5,000 RAW + 5 × 5,000 edits | Main benchmark; multi-style training; few-shot hold-out (expert E) | Research licence; streamed via `logasja/mit-adobe-fivek` |
| **PPR10K** (Liang et al., CVPR 2021) | Paired portraits, 3 experts, grouped by shoot, human masks | ~11K photos | Portrait styles; **series consistency** benchmark; masks for Phase 16 | Check licence before use |
| **HDR+ burst** (Hasinoff et al. 2016) | Paired (merged RAW → Google's rendering) | ~3.6K bursts | Robustness; a "camera look" style | Used by Zeng et al. |
| **User's own Lightroom exports** | Paired | 10s–1000s | Personal styles (the product's core) | Stays local |
| **RAW+JPEG from cameras** (e.g. Fujifilm film simulations) | Paired, content-adaptive camera processing | Any | "Camera look" styles — real, adaptive Fujifilm styles replace the synthetic one | Needs a documented neutral RAW develop |
| **Unpaired style sets** (cyberpunk, film, matte…) | Unpaired | ~300 per style | Phase 11 | Use CC-licensed sources (Openverse, Wikimedia Commons, Unsplash licence); record licences in a manifest |
| **Synthetic fixed-function styles** (existing generators) | Paired | Unlimited | Unit/sanity tests of renderer and training | Content-independent by construction |
| **Unedited photo pool** (picsum / Unsplash / COCO) | Inputs only | 1–10K | Inputs for unpaired training; OOD calibration | |
| **Clean Cool landscape set** *(A2)* | Unpaired, openly licensed, gated on the split tone | ~100–150 | Pilot A style set (landscapes) | `data/manifests/clean_cool_landscape.csv` |
| **FiveK landscape subset** *(A2)* | Paired, experts A–E | ≈ 55 % of FiveK (≈ 2,700 pairs per expert) | Paired landscape benchmark | `tools/download_fivek_landscapes.py`; filter `location=outdoor`, `subject∈{man_made,nature}`; the mirror is the full FiveK (corrected) |
| **Neon Street Portrait stand-in set** *(A1; deferred portrait track)* | Unpaired, openly licensed (CC0 / PDM / BY / BY-SA) via Openverse | ~100–150 | Pilot A style set | Collected by `tools/collect_style_set.py`; manifest + attribution in `data/manifests/neon_street_portrait.csv` |

Rules
- Every dataset gets a **manifest** (file list, hashes, licence, source
  URL, date) under `data/manifests/`; nothing enters training without one.
- **Splits are fixed** and versioned; test images never appear in style
  sets or feature caches used for training.
- Personal data stays on the user's machine; built-in styles use only
  licence-compatible data and ship with style cards stating provenance.

---

## 11. Evaluation protocol

- **Primary benchmark**: FiveK expert C, 480p protocol, 4,500/500 split;
  report PSNR / SSIM / ΔE2000 with bootstrap CIs; 3 seeds; mean ± std.
- **Learning curves**: 25 → 4,500 pairs, log-x axis, baselines + oracle.
- **Multi-style**: experts A–E; per-expert and mean; leave-one-expert-out.
- **Unpaired**: FiveK disjoint-image protocol (PSNR) + style-set SWD +
  parameter-spread + preference study.
- **Consistency**: PPR10K group-level metric (variance of edits within a
  shoot vs. expert).
- **Robustness**: OOD sets (night, indoor tungsten, snow, high-ISO noise);
  report failure modes with images.
- **Export fidelity**: `.cube` vs. in-app render PSNR and max error;
  GLSL vs. NumPy golden images.
- **Human evaluation**: 2AFC preference with ≥ 10 participants × 30 image
  pairs; randomised left/right; report binomial CIs.
- **Reporting**: every result table in the README is generated by
  `photostyle bench` and stored with config + git SHA under `bench/results/`.

---

## 12. Engineering standards

- Python ≥ 3.10, `uv`, `ruff` (lint + format), `ty` (types), `pytest`,
  `pre-commit`, `detect-secrets` (already configured).
- Type hints on public APIs; docstrings with shapes for tensor functions.
- No notebooks in `src/`; exploratory notebooks go in `notebooks/` and are
  not imported.
- Checkpoints and datasets never committed; built-in style weights
  distributed via GitHub Releases or Hugging Face Hub with checksums.
- Every PR: CI green, tests for new behaviour, README/doc updates if user
  facing.
- Reproducibility: runs record config, seed, git SHA, data manifest hash.

---

## 13. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Learning curve still degrades after fixes | Medium | High | Phase 7 gate stops renderer work; investigate label noise, loss, optimisation; try CSRNet baseline to separate model vs. data issues |
| Few-shot codes too noisy for subtle photographer styles (StarEnhancer Recall@1 as low as 24.6 %) | High | Medium | Contrastive code loss; fall back to embedding fine-tune on a few pairs; show quality score honestly |
| Unpaired styles look washed out or inconsistent | Medium | High | Combine distribution loss with pseudo-pairs; critic as last resort; preference study gate |
| Basis LUTs learned on FiveK don't span stylised looks (cyberpunk) | Medium | Medium | Per-style extra basis LUTs; larger N; fine-tune bases for unpaired styles |
| GLSL / NumPy / PyTorch renders drift apart | Medium | Medium | Golden-image tests in CI with tolerance 1/255 |
| CPU training too slow for good UX | Low | Medium | Feature caching; small heads; progress + preview during training |
| Dataset licences restrict distributing built-in styles | Medium | Medium | Ship FiveK-derived styles as research-only; build public styles from CC data |
| Lightroom XMP export can't represent the LUT stage | High | Low | Offer curves-only preset + separate LUT; document clearly |
| Scope creep (UI before research gates pass) | High | Medium | Track dependencies in §7; Studio v1 only needs Phase 12 |
| Colour-management bugs (wrong gamma/ICC) | Medium | High | Explicit working space; test images with known ICC profiles; compare with reference tools |

---

## 14. Non-goals

- Generative editing (adding/removing objects, generative relighting, sky
  replacement). *A1 clarification:* parametric, mask-based light shaping and
  synthetic depth of field (Phase 18) are in scope, because they only
  re-weight and blur existing pixels.
- Training on an identifiable artist's copyrighted work without licence or
  consent, or scraping platforms against their terms (A1 policy).
- Geometry changes (crop, rotate, lens correction, perspective).
- Denoising, sharpening, super-resolution (LUTs amplify noise; out of scope
  except the grain slider).
- Video-specific features beyond `.cube` export (no temporal model in v1).
- Cloud hosting of user photos or accounts.
- Matching Lightroom's full slider set one-to-one.

---

## 15. Open questions for the project owner

1. **Primary audience**: research codebase first, or product (Studio) first?
   This plan front-loads research gates; a product-first plan would start
   Phase 13 against the current renderer.
2. **Front-end stack**: FastAPI + Svelte/React + WebGL (recommended), stay
   on Streamlit, or a desktop app (Tauri)?
3. ~~**Which looks matter most?**~~ *Answered in A1, revised in A2:* the
   first look is **Clean Cool** (the grade from the Bleg style study) on
   **urban and natural landscapes**. Portraits come later.
4. **Real Fujifilm data**: do you have access to a Fujifilm (or other)
   camera for RAW+JPEG pairs?
5. **Datasets**: is PPR10K's licence acceptable for your use?
6. **Distribution**: open-source release and public demo, or private?
7. **Compute**: strictly CPU, or is occasional GPU (e.g. Colab) acceptable
   for benchmarks at 4,500 pairs?

---

## 16. Backlog and housekeeping

Immediate (fold into Phase 8)
- [x] Remove PyCharm stub `main.py`, matplotlib demo `test.py`, print in
      `misc_funcs.py`.
- [x] Move the legacy 7-D Fujifilm architecture to `legacy/`.
- [x] Replace square resize with aspect-preserving resize.
- [x] Add `tests/` unit tests (currently only reports live there).

Ideas parking lot (not scheduled)
- Hue-vs-saturation and hue-vs-luminance curves (CURL-style) as an HSL panel.
- Adaptive LUT resolution (AdaInt) if accuracy gaps appear in saturated hues.
- In-browser inference (ONNX Runtime Web) for a zero-install demo.
- Mobile companion app that applies exported LUTs.
- Plug-ins: Lightroom Classic (Lua SDK) or Photoshop (UXP) calling the local
  server.
- "Explain this style" page: visualise what each basis LUT does on a colour
  checker and a skin-tone ramp.
- Style marketplace/sharing format with signed style cards.
- Temporal smoothing of θ for video sequences.

---

## 17. Amendments

### A1 — First target look, capture emulation, and style-data policy

*Adopted 2026-09-23. Status: active.*

**Why.** The project owner chose a first concrete look: the night/day
street-portrait style of the photographer **Bleg** (Bleg Bayraktar,
@itsbleg), studied in [`research_notes/styles/bleg.md`](research_notes/styles/bleg.md).
Three consequences did not fit the plan as written:

1. The look is only available as finished photos (no before/after pairs),
   and those photos are the photographer's copyrighted work.
2. Much of the look comes from capture, not grading: shallow depth of field
   with neon bokeh, and a subject that is brighter and warmer than a darker,
   cooler background. The plan had no place for these.
3. The plan front-loaded research gates and gave no early, visible end-to-end
   result on a look the owner actually cares about.

A1 answers each in turn.

#### A1.1 Style-data policy (project-wide)

These rules apply to every style from now on, built-in or experimental.

- **Only openly licensed or consented data is stored or trained on.**
  Allowed licences: CC0, Public Domain Mark, CC BY, CC BY-SA. Also allowed:
  data the user owns, or data with the author's written permission. NC and
  ND licences are excluded, so built-in styles stay redistributable.
- **No scraping against platform terms** (e.g. Instagram), and no bulk
  downloading of an identifiable artist's portfolio.
- **Reference artists may be studied, not copied.** Looking at a small
  number of publicly published images and recording *summary statistics*
  (black point, split-tone direction, saturation) is allowed; these numbers
  guide data selection. Their images are not stored in the repo or used as
  training data.
- **Descriptive names.** Styles are named after what they look like
  (*Neon Street Portrait*), not after people. An artist's name may appear
  only in research notes as "inspired by", unless the artist has consented.
- **Manifests are mandatory.** Every image has a row with licence, creator,
  source URL, attribution text and SHA-256 in `data/manifests/`. Built-in
  styles ship with a style card that lists the attributions.
- **Takedown.** A creator's request removes their images from the manifest,
  and any affected style is retrained.
- **Users' own data** (their photos, or images they save themselves for
  private study) stays local and is their responsibility. The app shows a
  short notice in the style-creation wizard.

#### A1.2 Pilot A: *Neon Street Portrait* (runs right after Phase 7)

> **Superseded by A2.2** (landscapes first). Kept for the deferred portrait track.

**Goal.** A first end-to-end result on the chosen look, using the Phase 7
harness and the smallest renderer upgrade that can express the look. It
also serves as an early rehearsal of Phase 11.

**The look, as a target** (from the style study):
- deep, true blacks (L\* p1 ≈ 1) with no matte lift;
- cool shadows (b\* −4 to −10), warm skin and midtones, neutral highlights;
- **night:** low-key (median L\* ≈ 15–18) with saturated, glowing neon;
- **day:** airy, soft, low saturation, almost-white highlights.

The night/day contrast is the reason this look needs a *content-adaptive*
model.

**Data**
- [x] Style set: openly licensed night and day street portraits from
      Openverse. `tools/collect_style_set.py` filters for a person as the
      main subject and scores each image against the look's colour profile.
      Manifest: `data/manifests/neon_street_portrait.csv`; images in
      `data/styles/neon_street_portrait/` (gitignored).
- [x] Hand-review the set: drop off-look images, check night/day balance,
      aim for ≥ 100 kept. **Done:** 142 kept (71 night / 71 day), 74
      exclusions with reasons. Datasheet:
      [`data/manifests/neon_street_portrait.md`](data/manifests/neon_street_portrait.md).
- [ ] Input pool (the photos to be edited): FiveK *original* renders, plus a
      disjoint set of openly licensed, un-stylised night street photos.
      Night coverage matters, because FiveK has few night scenes.
- [ ] Hold out 20 % of both sets for evaluation.

**Update after data collection (2026-09-23).** The stand-in set matches the
reference look on black point, tonal key, saturation, framing and shallow
depth of field. It does **not** match the split tone: its night images are
warm (median shadow b\* +2.9, highlight b\* +10.8), while the reference
look has cool shadows (b\* −4 to −10) and neutral highlights. The pilot
therefore uses a **hybrid target**:
- the **grade** (banded chroma per luminance range, black point, key,
  saturation) is matched to the *look profile*: per-regime target
  statistics taken from the style study. This is the "goal-based" route from
  §1, without copying any image;
- the **stand-in set** provides realistic night and day inputs,
  distribution-level supervision only for the attributes it shares (L\*
  distribution, saturation, DoF statistics for Phase 18), and held-out
  evaluation images;
- profile targets are stored in the style card and exposed as editable
  numbers, so the look can be tuned without new data.

Collection follow-ups: cap images per creator at ~10 (two creators supply
32 %), add Wikimedia Commons as a second source for night scenes, and use the
owner's own night photos as inputs.

**Model** (minimum viable): the Phase 7 fixed trainer, frozen cached
features, and the current renderer with **per-channel curves** brought
forward from Phase 9 (the split tone needs them). No 3D LUT yet.

**Losses** (unpaired, from Phase 11):
- a luminance-conditioned colour-statistics loss: chroma means and
  variances in shadow, mid and highlight bands, matched to the **look
  profile** targets (see the update above);
- a batch CDF / sliced-Wasserstein loss on Lab;
- an identity anchor on structure;
- distort-and-recover pseudo-pairs built from style-set images.

**Baselines**
- (i) identity;
- (ii) a **hand-built static preset**: black point to 0, blue-lifted shadow
  curve, warm mid matrix;
- (iii) per-channel histogram matching to the style set's mean CDF.

**Metrics**
- Colour-statistics distance to the held-out style set, reported separately
  for night and day.
- **Parameter spread**: predicted θ must differ between night and day
  inputs (effect size > 0.8 on at least 3 parameters).
- A small blind preference test (≥ 5 people × 30 images) against baseline
  (ii).

**Gate.** The adaptive model beats the static preset on colour-statistics
distance in **both** regimes, and is preferred in ≥ 60 % of trials. If it
fails, the result still informs Phase 11's loss choice, and Phase 9 proceeds
unchanged.

**Deliverables**
- `tests/reports/pilotA_neon_street_portrait.md` with before/after grids
  (openly licensed images only).
- A `neon_street_portrait` style card.
- An exported average `.cube`.

#### A1.3 New Phase 18: Capture emulation — depth of field and light shaping  *(R/E/P, L)*

> **Re-scoped by A2.4:** atmosphere and scene light come first; portrait depth of field is deferred.

**Goal.** Emulate the capture side of the look with *parametric, editable*
spatial operations, without generating new content.

Building blocks (pretrained, frozen, used at inference and for training
targets):
- [ ] **Monocular depth**: Depth Anything V2 **Small** (Apache-2.0; the
      Base/Large/Giant checkpoints are CC BY-NC 4.0, so they are excluded
      by A1.1).
      Run at ≤ 518 px and upsample with an edge-aware (guided) filter.
- [ ] **Subject matte**: person segmentation plus a matting refinement
      around hair and glasses. The model is chosen by licence and CPU speed,
      and it is user-correctable with a brush in Studio.

Synthetic depth of field (the **Lens** controls):
- [ ] Parameters:
  - **focus depth**, set by clicking the subject to focus;
  - **aperture**: maximum blur radius as a fraction of the image diagonal;
  - **bokeh highlight gain**: how strongly the brightest lights bloom into
    discs;
  - **bokeh shape**: disc or slight cat's-eye toward the corners;
  - **transition softness**.
- [ ] Renderer: layered depth compositing, not a single variable blur.
  1. Slice the scene into K depth layers.
  2. Blur each layer with a disc kernel after **boosting linear-light
     highlights**, so neon lights become bright discs rather than grey
     smudges.
  3. Composite back to front with occlusion-aware alpha, so the background
     never bleeds onto the subject.
  4. Keep the subject matte sharp.
  Work in linear light; add matched grain after the blur so blurred regions
  don't look plasticky.
- [ ] Differentiable approximation (a soft layer assignment) so the head can
      *predict* default lens parameters. Adaptive example: wide street scenes
      get more blur, tight portraits less.

Light shaping (the **Light** controls):
- [ ] Parameters: **subject exposure, subject warmth, background exposure,
      background coolness, feather**, and an optional **directional
      gradient** (angle and strength) to suggest key-light direction.
- [ ] These are mask-weighted offsets to the existing curves and matrix, so
      they only re-weight existing pixels. True 3D relighting stays a
      non-goal.

Evaluation:
- [ ] **Halo audit**: manual review of 50 images for edge artefacts around
      hair, glasses, hands and transparent objects. Pass if ≥ 80 % show no
      visible halo at 100 % zoom.
- [ ] **Bokeh realism check**: compare blur-disc statistics of rendered
      night lights with real shallow-depth-of-field night photos in the
      openly licensed set.
- [ ] **Preference test**: Neon Street Portrait grade with Lens + Light vs.
      the grade alone, ≥ 60 % preferred.
- [ ] **Performance**: depth, matte and blur on a 12 MP photo in < 3 s on a
      laptop CPU (depth runs on a proxy; the blur is tiled).

Export consequences:
- Lens and Light are spatial, so a `.cube` file can no longer carry the full
  edit. Exporters write the graded image plus the `.cube` (colour only), and
  optionally the depth map and matte as 16-bit PNGs for use in other tools.
- The `EditParams` schema gains optional `lens` and `light` blocks (schema
  v1.1).

Studio (§9) additions:
- **Lens panel**: click-to-focus on the canvas, aperture and bokeh sliders,
  and a *depth overlay* toggle that tints near and far regions.
- **Light panel**: subject and background sliders, a gradient direction dial,
  and a *mask overlay* with refine and erase brushes.
- **Compare modes** gain a "grade only / grade + lens + light" toggle.

**Gate.** Halo audit and preference test pass. Otherwise Lens ships as
"experimental", with the controls off by default.

#### A1.4 Other changes made by A1

- **§7 roadmap:** Pilot A and Phase 18 rows added; sequencing updated.
- **§10 data:** stand-in style-set row added.
- **§14 non-goals:** clarifies that parametric light shaping and synthetic
  depth of field are in scope, and adds the style-data policy.
- **§15 open questions:** Q3 answered.
- **§13 risks**, added here:

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Openly licensed stand-in set doesn't capture the look (licence filter shrinks the pool; Flickr-era images are graded differently) | Medium | High | Profile scoring plus hand review; widen queries; the user may add images they own; later, ask the photographer for consented examples |
| Depth or matte errors cause halos around hair and glasses | High | Medium | Guided upsampling; matting refinement; user brush; the halo audit gate |
| Synthetic bokeh looks fake (no highlight bloom, wrong occlusion) | Medium | Medium | Linear-light highlight boost; layered occlusion-aware compositing; grain matching |
| Style is perceived as a copy of a living artist | Low | High | A1.1 naming and data rules; no artist images in training; attribution only as inspiration |

### A2 — Landscapes first (urban and natural)

*Adopted 2026-09-23. Status: active. Supersedes A1.2 and re-scopes A1.3.
A1.1 (style-data policy) is unchanged.*

**Why.** The owner's priority is **urban and natural landscapes**, not
portraits. The owner also judged, and the data agrees, that the portrait
stand-in set did not look like the reference style:

1. **Wrong grade.** Warm, sodium-lit nights (shadow b\* +2.9, highlight b\*
   +10.8) instead of cool shadows and neutral highlights.
2. **Wrong era and finish.** Older Flickr-era snapshots with heavy
   vignettes, HDR processing and dated framing. The reference look is
   clean, modern and restrained.
3. **The selection score was too lenient.** It averaged soft per-statistic
   matches, so an image could fail the split tone badly and still pass on
   black point and key.

A2 moves the first target domain to landscapes and fixes the selection
method. The *portrait* work (subject matte, bokeh around people, skin
handling) is deferred, not deleted.

#### A2.1 Domain priority

| Priority | Domain | Examples | Status |
|---|---|---|---|
| **1** | **Urban landscapes** | streets and alleys at night and by day, neon, rain reflections, skylines, blue hour, architecture | first target |
| **1** | **Natural landscapes** | mountains, mist and forest, lakes, coast, snow, cherry blossom, desert | first target |
| 2 | Street portraits | Pilot A as specified in A1.2 | deferred; the portrait stand-in set is kept as-is |
| 3 | Other (indoor, events, products) | — | not planned |

Everything in the plan stays domain-agnostic in *code*. The priority
decides which data, evaluation sets and features come first.

#### A2.2 Pilot A (re-targeted): *Clean Cool* landscapes

**The look.** The grade measured in the style study, applied to scenes
instead of people:
- deep, true blacks with no matte lift;
- cool shadows and neutral highlights;
- **night:** low-key, with saturated but clean neon and street light;
  mixed light is neutralised toward cool rather than left sodium-orange;
- **day:** airy, soft, restrained saturation, pale highlights and skies.

Style name: **Clean Cool** (descriptive, per A1.1). The reference
photographer is credited only as inspiration in research notes.

**Data**
- [x] `clean_cool_landscape` profile in `tools/collect_style_set.py`:
  - scene subject mode (rejects images where a person covers > 5 % of the
    frame);
  - **hard gates** on the split tone (shadow b\* ≤ −2; highlight b\* within
    ±5–6; black point) in addition to the soft score;
  - a cap of 10 images per creator.
- [x] Hand-review the collected set on contact sheets. Reject the
      Flickr-era finish too: HDR halos, heavy vignettes, over-sharpening,
      tilted horizons, watermarks. **Seed done:** 31 kept (14 night / 17
      day), and the grade statistics now match the profile (shadow b\* −7.5
      / −5.1, highlight b\* ≈ 0). See
      [`data/manifests/clean_cool_landscape.md`](data/manifests/clean_cool_landscape.md).
- [ ] Grow the set to ≥ 100: re-query Openverse on a fresh daily quota,
      try Wikimedia Commons *Quality images* from another network, and
      add the owner's own photos.
- [ ] **Paired landscape benchmark from FiveK.** The Hugging Face mirror
      carries per-image labels (`location`, `time`, `light`, `subject`) and
      a `license` field (Adobe / AdobeMIT). Select
      `location = outdoor` and `subject ∈ {man_made, nature}`; this is about
      60 % of images in a 240-image sample.
  - *Correction (2026-09-23):* the mirror is the **full** FiveK: 44 / 7 / 13
    train / validation / test parquet shards of 77 rows, about 3,400 / 500 /
    1,000 pairs per expert, ~123 GB at full resolution. An earlier count of
    ~730 came from a truncated dataset-viewer summary. The landscape subset
    is therefore ≈ 2,700 pairs per expert. Its split differs from the 480p
    protocol's 4,500 / 500, so our numbers are close to, but not identical
    with, published ones.
  - Night is rare in FiveK (~3 % of the sample), so night evaluation relies
    on the unpaired set.
- [ ] Input pool (photos to be edited): FiveK *original* renders of
      landscapes, plus the owner's own landscape photos. Hold out 20 %.

**Target and losses.** The same hybrid as the A1.2 update:
- the **grade** is matched to the look-profile statistics (banded chroma
  per luminance range, black point, key, saturation), per regime;
- distribution losses against the gated landscape set cover what it
  shares; the gates make it much closer to the profile than the portrait
  set was;
- plus the identity anchor and distort-and-recover pseudo-pairs.

**Landscape-specific evaluation**
- Grade metrics **per region**: sky vs. ground, using the sky mask from
  A2.3. A look that turns the sky cyan but leaves the ground warm fails even
  if the global averages match.
- **Parameter spread** across night/day **and** urban/nature (four cells).
- **Baselines:** identity; a hand-built static Clean Cool preset;
  histogram matching.
- **Preference test** (≥ 5 people × 30 images) against the static preset.

**Gate.** Beat the static preset on per-region colour-statistics distance in
all four cells and win ≥ 60 % of preference trials.

**Deliverables**
- `tests/reports/pilotA_clean_cool_landscapes.md` (attributed figures only).
- The `clean_cool` style card.
- An average `.cube`.

#### A2.3 Phase 16 promoted: regional edits for landscapes  *(R, L — no longer conditional)*

Landscape editing is dominated by sky-vs-ground and luminance-range work,
so the regional tools move from "conditional" to **planned, straight after
Pilot A**. They are ordered by editability:

- [ ] **Graduated filter** (angle, position, feather): exposure, white
      balance and saturation offsets applied to the sky side. This is the
      single most common landscape adjustment; the parameters are predictable
      and exportable as numbers.
- [ ] **Sky mask** from a pretrained segmenter, refined with a guided
      filter at the horizon. Per-mask offsets for curves and colour.
  - Model selection is gated by licence: many ADE20K-trained checkpoints
    (e.g. NVIDIA SegFormer) are non-commercial. Candidates must be Apache,
    MIT or BSD licensed, as for Depth Anything V2 Small in A1.3.
- [ ] **Luminance range masks** (shadows / mids / highlights, smooth): the
      split tone becomes explicit and slider-editable.
- [ ] **Horizon halo audit**: manual review of 50 images at 100 % around
      skylines, tree lines and mountain ridges. Pass if ≥ 80 % show no
      halo.
- [ ] Head predicts the regional parameters jointly with the global
      ones.
- [ ] Export: global stage → `.cube`; regional stage → `EditParams` JSON
      plus a 16-bit mask PNG. Studio renders both.

Gate: a per-region grade-metric gain over global-only on the landscape
evaluation, with the halo audit passing.

#### A2.4 Phase 18 re-scoped: atmosphere and light for scenes

The Phase 18 building blocks from A1.3 (monocular depth from Depth Anything
V2 Small, guided upsampling) are kept. The first features become:

- [ ] **Depth-aware atmosphere (aerial perspective):** controls that add or
      reduce haze with distance. Parameters: haze amount, haze colour
      (cool by default for Clean Cool), depth falloff. The operation blends
      each pixel toward the haze colour by depth; it re-weights existing
      pixels and generates nothing.
- [ ] **Depth-aware local contrast:** a separate clarity strength for near
      and far regions, e.g. keeping distant mountains soft while adding
      crispness to the foreground.
- [ ] **Light shaping for scenes:** sky vs. ground exposure/warmth (shares
      the sky mask from A2.3) and an optional directional gradient for
      sun direction.
- [ ] **Night-city glow (optional):** a highlight bloom around light sources
      (threshold, radius, strength). Bokeh and synthetic depth of field
      are useful only for urban night scenes with a near foreground, so
      they move to the end of Phase 18.
- [ ] Deferred to the portrait track: subject matte and person-centred
      depth of field.

Evaluation: halo audit at depth edges (skylines, trees); a preference test
of grade + atmosphere vs. grade only; performance under 3 s per 12 MP on CPU.

#### A2.5 Studio (§9) changes

- **Sky panel:** a graduated-filter handle drawn on the canvas, sky-mask
  overlay with refine brush, and sky exposure / warmth / saturation.
- **Atmosphere panel:** haze amount and colour, depth falloff, near/far
  clarity, and a depth-overlay toggle.
- **Tone panel:** shadows / mids / highlights colour wheels, from the
  luminance range masks.
- Style strip defaults show landscape-relevant looks first.

#### A2.6 Other changes made by A2

- **§7 roadmap:** Pilot A re-targeted; Phase 16 no longer conditional
  and placed after Pilot A; Phase 18 re-scoped. New sequencing:
  **7 ∥ 8 → Pilot A (landscapes) → 16 (graduated filter, sky mask, range
  masks) → 9 → (10 ∥ 12) → 18 (atmosphere) → 11 ∥ 13 → 14 → 15 → 17**, with
  the portrait track afterwards.
- **§3 personas:** adds a *landscape and travel photographer*, who shoots
  cities and nature, wants a consistent look across a trip, and edits skies
  constantly.
- **§10 data:** adds the landscape style set and the FiveK landscape subset.
- **§15 Q3:** updated (landscapes first).
- **§14 non-goals:** *sky replacement* stays a non-goal. Sky *editing* via
  masks is in scope, because it only adjusts existing pixels.

| Risk (added by A2) | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Openly licensed landscapes also carry dated Flickr-era finishes | High | Medium | Hard gates plus explicit hand-review criteria for finish; add Wikimedia Commons "Quality/Featured pictures" and owner photos |
| Sky masks fail on complex skylines, trees and haze | Medium | Medium | Guided refinement; the graduated filter as a mask-free fallback; user brush |
| Too few night landscapes in FiveK for paired evaluation | High | Low | Night is evaluated on unpaired metrics; the owner can contribute night shots |

### A3 — The owner's own photos

*Adopted 2026-09-23. Status: active. Extends A2; A1.1 applies (the owner's
own data may be stored and trained on, but stays local).*

**Why.** The owner has started contributing photos: urban day and night
scenes in Japan, shot on iPhone. Some are unedited camera output and some
are already edited. The two kinds serve different purposes, and the
already-edited ones make the most valuable data type possible.

#### A3.1 Roles of owner photos

| Kind | Role | Value |
|---|---|---|
| **Unedited** (camera output) | *Inputs*: the photos the model learns to edit; also the realistic test set for Pilot A | High, since they are exactly the target domain (modern phone captures of Japanese cities and landscapes) |
| **Edited, original unavailable** | Unpaired examples of the **owner's own look** | Medium |
| **Edited + unedited original** | **Paired** (before, after) examples of the owner's look | **Highest**: this is the supervised setting where the architecture is strongest (A2 research: paired beats unpaired by more than 2 dB) |

The first two edited photos share the Clean Cool traits: crushed true
blacks, cool shadows (shadow b\* −11 and −8), and a faded, filmic finish. So
**the owner's own look may be the most natural first style**, taking over
from the photographer-inspired profile. It needs no stand-in data and raises
no licensing question.

#### A3.2 Getting pairs cheaply

Most phone and desktop editors are non-destructive, so the original of an
edited photo can still be retrieved:
- **Apple Photos:** *File → Export → Export Unmodified Original* (or "Revert
  to Original" on a duplicate).
- **Lightroom / Lightroom Mobile:** export the original, or the DNG/HEIC
  master.
- **VSCO, Snapseed, etc.:** the camera-roll original usually still exists.

Ask the owner for **originals of every edited photo**, and note which app
and preset were used. A consistent preset gives a cleaner training signal.

#### A3.3 Intake pipeline

- [x] `tools/ingest_owner_photos.py` does the following:
  - copies photos to `data/owner/originals/` (gitignored), named by content
    hash;
  - converts from the embedded ICC profile to sRGB. iPhone photos are
    **Display P3**, and statistics computed without conversion are wrong,
    especially saturation;
  - measures the look statistics;
  - maintains `data/owner/manifest.csv` with labels the owner confirms:
    `edited`, `edited_source` (suspected/confirmed), `scene`, `pair_of`,
    `notes`.
- [x] First batch of 5 ingested: 2 suspected edited, 3 suspected unedited,
      all urban.
- [ ] Owner confirms the labels and supplies originals for edited photos,
      linked via `pair_of`.
- **Metadata:** chat uploads strip EXIF (no camera, date or software), so
  whether a photo was edited must come from the owner. Location metadata is
  never read or stored.
- **Pipeline requirement brought forward:** colour management (ICC → sRGB
  working space) moves from Phase 12 into Phase 7, because every statistic
  and loss depends on it.

#### A3.4 Effect on Pilot A

- **Test inputs:** the owner's unedited photos become the primary
  *evaluation inputs*: held out, never trained on, and shown in the pilot
  report after the owner approves which photos may appear.
- **Owner-look track:** with **≥ 20 pairs**, add a parallel "owner look"
  track. Train *paired* on the owner's edits, few-shot as in Phase 10's
  protocol (b), and compare against the unpaired Clean Cool model on the
  owner's held-out photos. The success criterion becomes: *the owner prefers
  the model's edit to the camera output, and it is closer to their own
  edit than the static preset.*
- **Next style:** if the owner-look track wins, it becomes the first
  built-in style and Clean Cool becomes the second.

#### A3.5 Privacy

- Owner photos and their manifest never enter git, reports or public demos
  without explicit per-photo approval.
- Faces and licence plates in owner photos are not used for any identity
  task, as with the stand-in sets.

---

### A4 — Execution results and course corrections

*Adopted 2026-09-23 after running the plan end to end on a 4-core CPU.
Status: active. Precedence: A4 > A3 > A2 > A1 > earlier text.* Each phase
report is in `tests/reports/`; raw results are in `bench/results/`.

#### A4.1 Gate outcomes

| phase | gate | outcome | report |
|---|---|---|---|
| 7 learning curve | accuracy rises with data | **pass**: head 20.6 → 22.2 dB from 10 to 1,882 pairs; static preset flat at about 21.1; oracle ceiling 27.2 | `phase7_learning_curve.md` |
| 7b shrinkage (new) | fix small-n instability | **adopted**: worst seed at 25 pairs 18.8 → 20.8 dB; α = 1 from 100 pairs | same |
| 8 engineering | tests, CI, package | done: 15 tests, CI, `photostyle` package + CLI | — |
| Pilot A Clean Cool | head beats hand-made preset per cell, fidelity kept | **pass** (4/4 cells); visual caveat: day skies and saturated colour over-muted; v2 chroma-keep only partly fixes it | `pilotA_clean_cool_landscapes.md` |
| 16 regional | +0.5 dB over global | **fail** (+0.13 at 250, −0.01 at all; oracle headroom only +0.19): regional stays as **manual tools** | `phase16_regional.md` |
| 9 renderer | basis-LUT > curves by 0.3 dB | **fail** (all within 0.4 dB): keep **per-channel curves** | `phase9_renderers.md` |
| 10 conditioning | joint ≥ separate; 20-shot within 1 dB | **pass both**: joint +0.7 dB; 20-pair embedding beats a full separate head | `phase10_conditioning.md` |
| 11 unpaired | simplest loss within 0.5 dB of best | **pseudo-pairs only** at all n; SWD without a profile homogenises tones and is unstable | `phase11_unpaired.md` |
| 18 atmosphere | behaves as specified, fast enough | **pass** after two fixes (dehaze scaled by the dark-channel haze estimate; fast sky mask); depth 1 s, 12 MP edit 6–7 s | `phase18_atmosphere.md` |
| 12–15 engine, Studio, wizard, personalisation | E2E works | built; Studio E2E + WebGL golden test (max diff 1/255) | `docs/user_guide.md` |
| 17 release | owner approval | **waiting on the owner** (see A4.4) | — |

#### A4.2 What the results change

1. **The bottleneck is prediction, not rendering.**
   - The per-image oracle reaches 27.2 dB with the same curves renderer.
     The best learned model reaches 22.2 dB.
   - Richer renderers (Phase 9) and regional stages (Phase 16) add
     ≤ 0.2 dB.
   - Effort moves to **conditioning and data**: Phase 10's shared head,
     more pairs per style, a stronger or fine-tuned backbone. Renderer v2
     work stops.
2. **Styles are codes on a shared head** (Phase 10). A new style with
   about 20 pairs is an embedding fit, not a new model.
   - *Backlog:* train a joint base head on FiveK A–E landscapes.
   - *Backlog:* switch Studio's wizard and `photostyle learn --pairs` to
     embedding fits on that base.
3. **Pairs beat examples.** Unpaired learning (Phase 11) reaches about
   +0.3–0.9 dB over identity, and 0.3–0.7 dB below paired learning at the
   same n.
   - For the owner's look, the pairs route in A3.2 is the priority.
   - The encoder gives an instant preview from 5 edited photos.
4. **Sky handling needs a learned segmenter.** The heuristic mask
   (Phase 16 audit) confuses snow, blue flowers and calm water with sky.
   It also misses pale hazy skies, which is why Clean Cool v2 still greys
   them. The heuristic stays for manual tools only.
5. **Small data needs shrinkage.** `calibrate_shrinkage` is on in
   `learn_paired` and in the pack builder.

#### A4.3 Engineering fixes made during the run

| fix | detail |
|---|---|
| FiveK downloader | streams image columns in small batches (whole-column reads were OOM-killed) |
| box filter | separable (O(r) per pixel), and the sky mask runs on a proxy for large images: 12 MP from many minutes to 5 s |
| unpaired SWD | per image, not pooled over the batch (pooled SWD let the batch pair very dark and very bright outputs) |
| unpaired vignette | off by default |
| old checkpoints | load without the new shrinkage buffers |

#### A4.4 Decisions for the owner

These are collected at the end of the run; the defaults in brackets are
in effect until then.

1. **Which of your photos are already edited?** Four are suspected (see
   `data/owner/manifest.csv`, private). Supplying originals via "Export
   Unmodified Original" would give pairs. [default: treat the suspected
   ones as edited, exclude them from tests]
2. **Clean Cool day look:** keep the muted v1, use v2 (keeps more colour,
   slight pink in bright clouds), or make the look less muted?
   [default: v1, strength 0.7 suggested]
3. **First built-in style:** Clean Cool, or your own look once 20+ pairs
   exist? [default: Clean Cool until pairs exist]
4. **Sky segmenter licence:** add a learned sky/semantic segmenter, e.g.
   an Apache-2.0 or MIT model; the options need checking. [default: none;
   the heuristic is used for manual tools only]
5. **FiveK style pack:** the `fivek_c_landscape` pack is trained on
   research-licence data. Keep it local only, or remove it from the
   release? [default: local only, not published]
6. **PPR10K** (portrait data, research licence): acceptable for the later
   portrait phase? [default: not used]
7. **Release** (Phase 17): open-source the code? Public demo? [default:
   private branch, nothing published]
8. **Front-end stack:** keep the built FastAPI + vanilla JS + WebGL2
   Studio, or move to Svelte/React? [default: keep]
9. **Stock-photo API key (Unsplash or Pexels)** for bigger openly licensed
   style sets? [default: Openverse only, 200 requests/day]
10. **Preference tests** with people (the success metrics in §4 need
    them): who, and how many? [default: not run]

#### A4.5 Owner answers (2026-09-23)

| # | decision | answer | effect |
|---|---|---|---|
| 1 | edited photos | 2, 3, 5, 7, 8, 9 are edited; 1, 4, 6, 10 are unedited; more unedited photos to follow | manifest updated. The re-sent photo was an exact duplicate of photo 1. Originals of the edited ones would give owner-look pairs |
| 2 | Clean Cool day look | **D: v2 at 70 %** | pack rebuilt from v2 with `default_strength: 0.7` (packs can now set a default strength). v3, which adds the learned sky mask to v2, is being trained for comparison |
| 3 | first built-in style | **Clean Cool** | unchanged |
| 4 | learned sky segmenter | **yes** | `photostyle/sky.py`: UperNet-ConvNeXt-tiny (MIT; trained on ADE20K, which is research-use, so it is on the commercial checklist). Used by the atmosphere tools; audit in `tests/reports/sky_audit.md` |
| 5 | FiveK pack | personal project for now; **flag if it ever goes commercial** | pack stays local; see the commercial checklist below |
| 6 | PPR10K | undecided | not used (portraits are later anyway) |
| 7 | release | **open source, MIT** | `LICENSE` added and `pyproject.toml` updated. Research-licence data and weights stay out of the repo |
| 8 | front end | **most customisable + best UX** | recommendation: move Studio to Svelte (component UI), keep the FastAPI server and the WebGL renderer module. Planned as the next UI phase |
| 9 | stock-photo API key | undecided | Openverse only |
| 10 | preference tests | owner only, later | — |

**Commercial checklist (flag before any commercial use):**
- MIT-Adobe FiveK is research-only. This affects the `fivek_c_landscape`
  pack, every head trained on FiveK pairs or inputs (including Clean
  Cool's inputs), and the FiveK figures in reports.
- PPR10K is research-only (if ever used).
- Openverse seed images: CC BY / BY-SA need attribution (the manifests
  carry it). BY-SA may impose share-alike on derived datasets.
- The sky segmenter's weights are MIT, but it was trained on ADE20K
  (research-use images). Check before commercial use.
- Depth Anything V2 **Small** is Apache-2.0 and fine. Base, Large and
  Giant are non-commercial and excluded.

---

### A5 — The new-style pipeline, the shared base, and Studio v2

*Adopted 2026-09-23 on the owner's instruction: "use natural and cyberpunk
as placeholders, implement the rest of the plan, then streamline the
pipeline for creating a new style". Status: active. Precedence:
A5 > A4 > … .*

#### A5.1 Creating a style, end to end

One resumable pipeline, available as `photostyle style …` on the command
line and as **+ Create style → An idea** in Studio
(`photostyle/newstyle.py`; guide in `docs/user_guide.md`):

| step | what happens | owner input |
|---|---|---|
| 1. idea | name + a sentence describing the look (+ optional search queries) | the idea |
| 2. search | Openverse, CC0 / PDM / CC BY / CC BY-SA only. Letterbox crop, dedupe, colour/mono check, and a person filter (scenes, not portraits). Numbered contact sheets | — |
| 3. pick | "these have the look": the reference set becomes the picks plus the closest candidates by CIELAB colour statistics (nearest pick), so selection follows the look, not the subject | a few numbers |
| 4. review | drop any reference that doesn't belong (renders, captions, off-look); the set refills | optional numbers |
| 5. train | recipe `gentle` (pseudo-pairs), `strong` (+ per-image SWD + fidelity on a pool of openly licensed inputs), `instant` (the shared base's encoder, no training), or `paired` (your before/after edits; a code on the shared base) | recipe |
| 6. preview | before/after sheet on the owner's unedited photos (private) at 70 % and 100 % | look and judge |
| 7. pack | a style pack with default strength, a description, and `ATTRIBUTION.csv` of every reference | default strength |

Every project keeps its state in `data/styles/<name>/project.json`, and
its reference manifest in `data/manifests/<name>.csv` (committed).

#### A5.2 The shared style base (Phase 10 in production)

`tools/build_base.py` trains one `StyleHead` + `StyleEncoder` on FiveK
experts A–E (landscapes, up to 400 pairs each). A style can then be stored
as a **code on the base** (`CodedHead`):
- a code fitted on ≥ 5 pairs (`paired`);
- or read from example photos by the encoder (`instant`).

Test PSNR per expert: A 20.6, B 22.8, C 21.7, D 20.2, E 21.9 dB. The base is
FiveK-derived, so it and every coded pack are **personal-use only** (the
pack card says so). `gentle` and `strong` packs use only openly licensed
data.

#### A5.3 Studio v2

- Svelte 5 front end (`studio/web` → `studio/dist`, committed).
- A panel registry: reorder, collapse or hide panels.
- A Scene panel: haze, near/far clarity and sky light, on the original
  before the grade, carried into exports via `EditParams.scene`.
- The Create-style flow above.
- The WebGL golden test still passes (max difference 1/255). CI runs
  `svelte-check` and checks that the committed build is current.

#### A5.4 Placeholder styles

| style | references | recipe | result |
|---|---|---|---|
| `natural` | the owner's gallery row 1 (4 picks) + 36 closest, 5 dropped on review | `instant` (base encoder) | neutral, subtle clean-up. `gentle` was tried and rejected: pink cast on neutral greys |
| `cyberpunk` | 6 real neon/rain street photos picked (digital renders avoided) + closest, 5 dropped | `strong` (307 openly licensed inputs, 196 s) | teal shadows and water, magenta-pink on bright surfaces and skies, deeper blacks; default 80 %. Day photos take the look's colour but gain no neon (no generated content) |

#### A5.5 Limits met during the run

- **Openverse allows 200 anonymous requests/day.** One style costs about
  15–30 (3 queries × 2–3 pages + the input pool once). The pipeline keeps
  what it has when the limit hits, and the input pool reuses photos
  already downloaded. An API key raises the limit (decision below).
- **Search results include digital art.** "Cyberpunk" returns many
  renders. The person filter can't see that, so the review step matters.
  A photo-vs-render classifier is in the backlog.

#### A5.6 Decisions for the owner (revision round)

1. **Placeholders.**
   - Keep `natural` as the instant/base version? It is neutral, but
     personal-use only.
   - Or train an open-data version (`gentle` gave a pink cast)?
   - Is `cyberpunk` at 80 % the right strength?
2. **Default style order in Studio:** natural, cyberpunk, then Clean Cool?
   Or retire Clean Cool from the default packs?
3. **Your own look:** send the originals of edited photos 2, 3, 5, 7, 8 and
   9 (Apple Photos → *Export Unmodified Original*) and more unedited
   photos. With 20+ pairs, the `paired` recipe fits your look on the shared
   base.
4. **Search limit:** Openverse allows 200 requests/day, and one new style
   uses about 15–30. Get a free Openverse API key (higher limit) or an
   Unsplash/Pexels key?
5. **Photo-vs-render filter:** add an automatic filter to drop digital art
   from search results (needs a licence check for the model)? Or keep
   manual review?
6. **Repo tidy-up:** move the Phase 1–6 root scripts (`train.py`,
   `inference.py`, `generate_dataset.py`, `image_editor_ui.py`, `models/`,
   `data_generation/`) into `legacy/`?
7. **Release:**
   - Tag v0.2.0 and make a GitHub release?
   - Make the repository public (if it is not)?
   - Remove the v1 page (`/legacy`)?
8. **Studio UX:** anything to change in layout, theme or controls now that
   panels are customisable?
9. **PPR10K** (portrait data, research licence): still open, for the
   later portrait phase.

**Owner answers (2026-09-24):**

| # | answer | done |
|---|---|---|
| 1 | keep the placeholders as they are | — |
| 2 | order natural → cyberpunk → Clean Cool | packs carry an `order`; Studio and the CLI list them in that order |
| 3 | own look later | — |
| 4 | no API key for now | — |
| 5 | "how can you filter?" | measured, see below; awaiting a go |
| 6 | clean up | Phases 1–6 moved into `legacy/` (runs from there) |
| 7 | check if public | **the repository is public** (default branch `master`). Nothing private or research-only is committed (owner photos, packs, FiveK-derived weights). **Flag:** the pre-A1 figures `tests/reports/assets/mit5k_eval*.png` were made by a script with no FiveK licence filter, so they may show FiveK images under Adobe's non-MIT (research-only) licence. **Removed on 2026-09-24** at the owner's request (they remain in git history) |
| 8 | show me a demo | recorded Studio walkthrough (see chat) |

**Filtering digital art from search results (#5).**
- **Openverse metadata cannot do it:** `category` is empty for 95 % of
  results, and the 15 tagged "photograph" were exactly the AI renders.
- **Zero-shot CLIP works:** LAION CLIP ViT-B/32, MIT licence. Each photo
  is scored against "a photograph taken with a camera" vs. "digital art /
  3D render / video game screenshot / illustration / AI-generated concept
  art / map / collage".
- **Result on 93 hand-labelled cyberpunk candidates** (threshold 0.05):
  - 30/32 renders caught;
  - 7/61 real photos wrongly flagged (graffiti, an art installation,
    glossy tuned cars);
  - about 0.16 s per image, plus a one-time 605 MB download.
- **Proposal:** flag rather than delete. Likely renders are pre-dropped but
  shown greyed-out in the pick and review steps, so one click restores
  them.

#### A5.7 Studio redesign and hosting (2026-09-24)

Owner: "none of these UIs are adequate … change the font to a more modern
font, be ambitious"; "host it on GitHub Pages". The four switchable designs
were replaced by one:

- **Type:** Geist (UI), Geist Mono (numbers), Instrument Serif (display);
  all OFL and bundled, so it also works offline.
- **A room lit by the photo:** a blurred copy of the edit fills the
  background, and the accent colour is taken from the edit's most vivid
  pixels.
- **Looks** are listed with previews on your photo; hovering one previews it
  full size, and style changes tween. The look card shows strength and chips
  saying what the edit does. These are measured through the renderer and
  replace the server's "explain" text, whose midtone figure misread
  base-coded curves (e.g. "−75 %" for a mild edit).
- **Phones:** the looks become a row and the adjustments a bottom sheet.

**Hosting.** `.github/workflows/pages.yml` builds the same front end with
`VITE_STATIC=1`.

- The model runs in the browser: ResNet-18 through ONNX Runtime Web, with
  fp16-stored weights and fp32 maths (22 MB), and the head in JS.
- Predictions match PyTorch to 0.35/255 on average (p99 1.8/255).
- Photos are never uploaded.
- It has no scene tools, batch or training.

**Publishable packs only.**
- Packs are marked publishable when trained on openly licensed photos
  alone: `style train --open-only` or the `gentle` recipe.
- `cyberpunk` was retrained with `--open-only`, which dropped the owner's 4
  unedited photos from its input pool; it looks the same.
- The hosted `natural` is an open-data retrain in `webpacks/`, at 70 %. It
  is weaker than the local one: a slight cool cast on neutrals and lifted
  night blacks.
- The local `natural` (shared base, FiveK-derived) is unchanged and never
  published.

#### A5.8 New looks, natural removed, UI revision (2026-09-24)

Owner: "look on the internet and make a fujifilm style. remove natural
style. also cyberpunk isn't right, look up cyberpunk tutorials for references
and retrain." Then, on the UI: keep the current design and its translucent
panels, but the background must not change while editing, it should look
less AI-generated, and closer to the calmer "Workbench" demo.

- **`fujifilm`** (order 1, 80 %). Research: Classic Negative is modelled on
  Superia; Classic Chrome is muted with cyan-shifted blues and strong
  shadow contrast.
  - References: 274 openly licensed Fuji film scans from Openverse
    (Superia, C200, Fujicolor 200, Pro 400H, Classic Chrome / Negative
    queries), ranked against a target from that research.
  - Target: slightly lifted, cool-green shadows; warm highlights; muted
    saturation.
  - Selection: the top 46, after dropping a sprocket border and a light
    leak.
  - Training: `strong`, `--open-only`.
  - Result: cyan-leaning skies, olive greens, softly lifted green-black
    shadows, muted reds.
- **`cyberpunk`** (order 2, 90 %). Retraining on better references alone
  still gave a flat violet cast. The tutorials (TourBox, Spoon Graphics,
  Denny's Tips) agree on a recipe:
  - temperature to blue and tint to magenta;
  - red → magenta; green → cyan, desaturated; blue → cyan; purple →
    magenta;
  - split toning: blue shadows, pink highlights;
  - S-curve and darkened edges.
- **New `teacher` recipe.** The tutorial recipe above is transcribed in
  `photostyle/recipes.py`. It grades 300 open input photos, and the head
  is trained on those pairs (`--recipe teacher --open-only`).
  - Result: navy shadows, pink-magenta highlights and skies, reds →
    magenta.
  - Limit: greens move only partly to cyan, because a global matrix cannot
    shift one hue alone.
  - 36 hand-checked neon references (cyan/blue + magenta, little
    orange/green) chose and checked the look.
  - The old version is archived in `data/styles_archive/`.
- **`natural` removed.** The local and web packs are archived in
  `data/styles_archive/`. Its project folder stays as input-photo data for
  training.
- **UI.**
  - Kept: translucent panels, every control and piece of information.
  - Backdrop: a blurred copy of the original photo; it changes only when
    another photo is opened. The accent colour is fixed.
  - Layout: photos and looks in a left sidebar; a number box beside every
    slider; one typeface (Inter).
  - Removed: gradients, glows, serif flourishes, letter-spaced labels,
    grain, the tilted showcase card, entrance animations and marketing
    copy.
- **Open decision:** the app's name. "photostyle" was a working package
  name from Phase 7; the owner wants a better one.

#### A5.9 Looks follow tutorials (2026-09-24)

Owner: "each style should learn from online tutorials that you should
understand, not just your interpretation".

- `photostyle/develop.py` implements the Lightroom tools the tutorials use,
  with Lightroom's slider names, ranges and sign conventions: white balance,
  contrast, tone regions, fade, colour mixer, colour grading, calibration,
  channel curves, dehaze and vignette.
- `photostyle/recipes.py` holds each look as a table of settings. Every row
  records its tutorial and kind (numeric / direction / calibrated /
  conflict). Tables and links are in `docs/looks.md`.
- **Cyberpunk.** Four tutorials (TourBox, Spoon Graphics, Denny's Tips, Drew
  Deltz). Only "green saturation -100" and "red primary all the way left"
  are numeric; the rest are directions with chosen amounts. On the green
  primary the tutorials conflict; Denny's Lightroom-specific instruction is
  followed.
- **Fujifilm (Superia 400 / Classic Negative family).** Four sources
  (Legendary Presets, PresetLove, Scott Tucker, J.M. Peltier). The numeric
  values (WB 5000-5200 K, green hue +10, yellow saturation -12) are kept.
  Direction-only amounts were fitted to 46 Fuji film scans
  (`tools/calibrate_recipe.py`; mismatch 0.30 -> 0.09):
  - more contrast, whites and blacks;
  - blues and aquas -40;
  - lime shadow tint halved;
  - zeroed as unsupported by the scans: softer shadows, vibrance, vivid
    reds and greens, warm highlights.
- **Results.** Both looks are trained with `--recipe teacher --open-only`.
  Fujifilm is subtle, so it ships at 100 %. The earlier scan-trained Fuji
  pack, which is more strongly cyan, is archived in
  `data/styles_archive/fujifilm_scans_pack` for comparison.
- **History.** Commits were rewritten to the owner's identity. Assistant
  attribution trailers were removed, and no longer added.

#### A5.10 Fujifilm option D (2026-09-26)

The owner found the tutorial Fujifilm bland.
- **Demo photos.** A FiveK-trained edited-vs-unedited classifier (85 %
  cross-validated) rates 4 of 6 demo photos as unedited. Forest path is
  0.93, harbour 0.53. About 26 % of the input pool looks edited. Openverse
  strips the metadata that would confirm it.
- **The picked look.** The old natural pack's edit of "Sun on the landscape"
  cannot be reproduced by the Fuji tutorial steps (fit 3.9/255 vs 3.0 for
  identity).
- **Choice.** Of four options, the owner picked **D: the pack trained
  directly on the Fuji scans**, now live at 80 %. The tutorial recipe and
  the Classic Chrome recipe stay as candidates.

#### A5.11 Irodori and the twenty-look library (2026-09-26)

- **Name.** The project is now **Irodori** (彩り, "colouring"). The Python package stays
  `photostyle`, and `irodori` is a CLI alias.
- **Twenty looks from tutorials.** Each look is a recipe transcribed from public tutorials
  (`photostyle/recipe_library.py`). Every setting cites its source and records whether the
  tutorial gave a number or only a direction. The looks cover day/night landscape, day/night
  city, portrait, food & objects and seasons. `docs/looks.md` lists the full tables.
- **Training.** Each recipe grades up to 150 openly licensed photos of its own subject plus a
  general open sample (300 pairs). The head is trained on those pairs with open data only, so
  every look is publishable. Build them all with `tools/build_library.py`.
- **Hue-preserving loss.** Per-channel curves turned green-edged skies and food green in four
  looks. A chroma-direction loss fixed it:
  - At weight 1.0, the looks became much weaker than their recipes.
  - At **0.3**, hue jumps are ≤ 0.2 % on every look.
  - Mean difference from the recipe is 0.5–4.8/255 for 18 looks. It is 8.8 for moody_forest
    (−50 % saturation is only partly reproduced) and 10.4 for bright_food.
  - Checked by `tools/check_library.py`.
- **Examples.** Each look has an expandable before/after panel with these rules:
  - The photo is an openly licensed photo of the tutorial's ideal subject. It is picked by CLIP
    subject match, with penalties for watermarks, already-edited photos (FiveK classifier) and
    monochrome photos.
  - The panel links the tutorials. The tutorial authors' own before/after photos stay on their
    pages; they are linked, never copied.
  - Cyberpunk has an example too (`--extra cyberpunk`).

### A6 — Professional editor: slider-space looks, expert data, raw workflow

*Adopted 2026-11-14 on the owner's instruction: "i want to be able to make
professional edits with this app" and "i want the best possible result".
Status: plan approved in outline; each phase starts only on the owner's
explicit confirmation. Precedence: A6 > A5 > A4 > … .*

#### A6.1 Motivation

An audit of the hosted editor (2026-11-14) found that the controls do not do
what their labels say, and that the looks cannot adapt to a photo. The
measurements below use each look's mean parameters from the published weights
(`studio/web/pages/models/styles.json`), not individual photos.

| Control | Defect | Measurement |
|---|---|---|
| Curves | A point is blocked by its two neighbours; no combined RGB curve; straight segments | 9 fixed points, travel ≤ 32/255 |
| Curves with Strength | Editing a curve freezes the look's curve; Strength then changes colour only | from code |
| Strength | Scales internal parameters, not the picture | 50 % differs from the halfway image by up to 16/255 |
| Warmth | Adds an offset where white balance should scale channels | ±13/255; black gains 13 in red |
| Tint | Tooltip says right is green; the picture moves to magenta | grey changes by (+8, −8, +8) |
| Saturation | −100 removes half the colour; on Tri-X, +100 restores colour | chroma 0.016 → 0.194 |
| Vignette | Darkens only | range 0 to 60 |
| All edits | A look change erases adjustments and undo history | from code |

Three structural gaps sit beside these defects.

- **No basic tools.** Exposure, contrast, highlights, shadows, whites, blacks,
  per-colour control, crop, straighten and zoom are absent. Haze, clarity and
  sky tools run only on the local server.
- **Limited look model.** A look is $f(c) = M\,g(c) + b$: one monotone curve
  per channel ($g$), then a 3×3 matrix. Channels interact only linearly, so a
  look cannot treat one hue differently from another. Moody Forest and Bright
  Food sit 8.8 and 10.4/255 from their recipes for this reason
  (`tests/reports/library_fidelity.json`).
- **No adaptive signal in the data.** Each tutorial look was trained on photos
  graded by one fixed recipe. The targets carry no information about how an
  edit should change with the photo.

#### A6.2 Decisions (owner, 2026-11-14)

1. **Licences.** The repository is a personal project. Research-licensed
   datasets (MIT-Adobe FiveK, PPR10K) may be used for training, and weights
   trained on them may be published on the public site. This supersedes the
   open-data-only rule of A1 and A5 for model weights.
2. **Retained limits.** Dataset photos and tutorial authors' photos are not
   committed. The owner's photos stay private and uncommitted. Social media is
   not scraped. Example panels keep openly licensed photos.
3. **Look model.** Staged hybrid (A6.4): slider settings first, a residual
   colour table only for looks where measurement shows a visible remaining
   error, decided per look by the owner.
4. **Process.** Each phase ends with a test report and a visual comparison.
   The next phase starts on the owner's confirmation.

#### A6.3 Image pipeline

One pipeline serves the editor, the looks and training. The reference
implementation is differentiable PyTorch (`photostyle/pipeline.py`); the
WebGL2 implementation is tested against it.

**Working space.** Linear-light Rec. 2020 primaries, D65 white, 16-bit float
per channel. Linear light makes exposure and white balance physically
correct (they are multiplications of radiance). A wide gamut avoids clipping
colours that Display P3 phone photos and raw files contain. 16-bit float
prevents banding when shadows are raised. Lightroom and darktable make the
same class of choice (linear ProPhoto and linear Rec. 2020 respectively).

**Order of operations.** For a pixel with linear colour $c \in \mathbb{R}^3$
and slider vector $s$:

1. **White balance.** $c \leftarrow \mathrm{diag}(k_R, k_G, k_B)\,c$, with
   gains $k$ a function of temperature and tint, normalised so that luminance
   is unchanged. Black stays black, unlike the current additive offset.
2. **Exposure.** $c \leftarrow 2^{E} c$ for $E$ in stops.
3. **Tone.** Contrast, highlights, shadows, whites, blacks and the tone curve
   act on luminance $Y = w^\top c$ in a perceptual encoding $L = \psi(Y)$:
   $L' = t(L; s)$, then $c \leftarrow c\,\psi^{-1}(L')/Y$. Scaling $c$ by a
   luminance ratio preserves hue and relative chroma, which removes the hue
   flips ("green skies") that per-channel curves caused. Per-channel curves
   remain available as a separate, explicit control.
4. **Colour.** In Oklab, a perceptual space with near-uniform hue:
   - saturation and vibrance scale chroma $C$; at −100 chroma is zero;
   - eight hue bands with partition-of-unity weights $w_k(h)$ shift hue,
     chroma and lightness (HSL);
   - colour grading adds a tint weighted by shadow, midtone and highlight
     luminance masks;
   - the black-and-white mixer maps to grey with per-band weights.
5. **Residual colour table** (only for looks that have one): $c \leftarrow
   R(c)$ in display encoding, with $R$ a 3D lattice near the identity.
6. **Spatial finishing.** Local contrast, sharpening, noise reduction,
   vignette, grain, halation.
7. **Output.** Gamut mapping to sRGB or Display P3, encoding, dithering.

Raw files receive a default rendering before step 1 (camera colour matrix and
a fixed tone curve), analogous to a camera profile. Its form is chosen in
Phase 22.

**Composition of edits.** The picture is
$D\big(x;\; s_\text{auto} + \alpha\, s_\text{look} + s_\text{user}\big)$,
followed by $R_\alpha = \mathrm{id} + \alpha\,(R - \mathrm{id})$, where

- $s_\text{auto}$ is the per-photo correction predicted by the base model,
- $s_\text{look}$ is the look's slider vector,
- $s_\text{user}$ is the owner's adjustment, kept when the look changes,
- $\alpha$ is Strength. Scaling the look's settings is how a preset amount
  behaves in Lightroom, and it is linear in the displayed slider values.

The interface shows the summed value of each slider. Local adjustments reuse
the same pipeline with spatially varying sliders: $s(p) = s + \sum_j m_j(p)\,
s_j$ for masks $m_j$ and per-mask settings $s_j$.

**Curve editor.** A curve is a monotone cubic interpolant (PCHIP) through a
small number of freely placed points. PCHIP is used because it cannot
overshoot between points, so tones never invert.

#### A6.4 Look model

| Kind of look | Representation | Training |
|---|---|---|
| Tutorial or preset look | constant $s_\text{look}$ taken from the recipe table or the author's preset file | none |
| Film look | constant $s_\text{look}$, plus $R$ if needed | least-squares fit of $(s, R)$ to a film colour table |
| Camera look (e.g. Leica) | as film look | fit to raw / embedded-JPEG pairs (feasibility unproven) |
| Expert style | $s_\text{look} = h(\phi(x))$, adaptive | FiveK experts A–E |

Adaptation to the photo moves from the looks into the **base correction
model** $s_\text{auto} = h_0(\phi(x))$, where $\phi(x) \in \mathbb{R}^{1280}$
is the existing frozen descriptor (ResNet-18 features plus per-channel CDFs).
$h_0$ predicts only the correction sliders (white balance, exposure,
contrast, highlights, shadows, whites, blacks, vibrance). This follows
professional practice: normalise the photo, then apply the preset.

**Loss.** For pairs $(x, y)$ of input and expert edit,
$$\mathcal{L} = \mathbb{E}\big[\Delta E\big(D(x; h(\phi(x))),\, y\big)\big]
+ \lambda\,\lVert W s \rVert_1 ,$$
with $\Delta E$ the Euclidean distance in Oklab. The $\ell_1$ term is
required because the slider map is not injective: different settings (for
example exposure against whites against a curve point) give nearly the same
picture, so the image loss alone leaves $s$ undetermined. The penalty selects
the sparsest explanation, with weights $W$ favouring the primary sliders.
$\lambda$ is chosen on the validation split, not fixed in advance.

**Residual table rule.** After the slider-only fit, the remaining error of
each look is reported. A residual table is proposed for a look when its mean
held-out error exceeds $\Delta E_{00} = 2$. A difference of 1 is the
conventional just-noticeable difference; around 2 a difference is visible in
side-by-side viewing. The owner decides per look.

#### A6.5 Data

| Purpose | Source | Notes |
|---|---|---|
| Per-photo correction | MIT-Adobe FiveK: 5,000 raw photos, five expert edits each | research licence; standard train/test split kept for comparison with published work |
| Portraits | PPR10K: 11,161 raw portraits with expert retouches | non-commercial research licence |
| Film looks | RawTherapee Film Simulation Collection (colour tables per stock) | its Portra emulation is reported not to match real Portra closely; each stock is checked visually |
| Camera looks | raw.pixls.us raw files with embedded camera JPEGs | untested; previews may be too small or too compressed |
| Tutorial looks | authors' preset files where available, else the existing recipe tables | preset files give exact numbers |
| Robustness | synthetic pairs: open photos with exposure, white balance and contrast disturbed | augmentation for the base model |
| Owner's taste | the owner's raw files with finished edits, if supplied | private |

Constraints. The cloud container is ephemeral and its disk allowance is
fixed: the training files of A5 no longer exist in it. Every dataset is
therefore rebuilt by one idempotent command, raw files are converted to small
16-bit linear proxies and then deleted, and trained weights are committed as
soon as they pass review.

Input-domain risk. The FiveK experts worked from Adobe's raw rendering, which
differs from ours, and phone photos arrive already rendered. The base model
is trained on both kinds of input (our raw decode, and the same photo with a
camera-like default rendering) so that it serves both.

#### A6.6 Evaluation

- **Benchmark.** PSNR and $\Delta E_{00}$ on the FiveK test split against
  expert C, with baselines: identity, the current renderer, and per-image
  oracles (the best possible slider vector per photo, with and without the
  residual table). The oracles bound what each model class can reach.
  Published figures for image-adaptive colour-table methods are cited in the
  Phase 21 report.
- **Pipeline accuracy.** A synthetic chart (24 colour patches and grey ramps)
  checks invariants: neutral stays neutral under exposure, +1 stop doubles
  linear values, saturation −100 gives zero chroma, Strength 0 is the
  identity, curves are monotone.
- **Implementation agreement.** WebGL against PyTorch: at most 1 code value
  of 255 per channel (the existing golden-test standard) and mean
  $\Delta E_{00} \le 0.5$, half a just-noticeable difference.
- **Reference editor.** Slider responses are compared with darktable run
  headless, if it runs in the container. Lightroom cannot run here, so
  agreement with Lightroom's slider scale is unverified unless the owner
  supplies reference renders (A6.10).
- **Owner's judgement.** A fixed set of about 60 photos across the seven
  look categories, rated blind in A/B pairs. "Better" is defined by these
  ratings where they disagree with the metrics.
- **Performance.** A slider drag redraws within 16.7 ms on desktop (60 Hz)
  and 33 ms on a phone (30 Hz) at the 1600 px preview. These are targets to
  be measured, not results.

Every test report is written to `tests/reports/` in markdown and states what
was tested, why, the inputs and their rationale, and the runtime.

#### A6.7 Phases

Effort uses §7's scale (S, M, L). Phases 19 and 20 are independent and can
run together. Phases 23 to 25 can be reordered by the owner.

| Phase | Title | Effort | Depends on | Exit criterion |
|---|---|---|---|---|
| 19 | Editor foundations | L | – | Every control passes its invariant and agreement tests; edits survive look changes |
| 20 | Datasets and evaluation | M | – | Data report accepted; benchmark harness reproduces the baselines |
| 21 | Slider-space models | L | 19, 20 | Base model beats the current renderer on the benchmark and in the owner's ratings; all looks migrated |
| 22 | Raw input and export | M | 19 | A raw file opens, edits and exports at full resolution with its colour profile |
| 23 | Local adjustments | L | 19 | Gradient, radial, brush and range masks usable on a phone |
| 24 | Finishing and optics | L | 19 | Grain, halation and sharpening pass visual review; lens blur go/no-go recorded |
| 25 | Workflow and phone | M | 19 | Edits persist between visits; tested on the owner's phone |
| 26 | Verification and release | M | all | Accuracy suite and documentation complete |

#### Phase 19: Editor foundations

1. [completed] Pipeline specification in `docs/pipeline.md`: every operator's
   formula, range, default and position in the order, with the source of each
   constant.
2. [completed] Reference implementation `photostyle/pipeline.py`
   (differentiable PyTorch, fully type-annotated), reusing the definitions in
   `photostyle/develop.py` where they are kept.
3. [completed] WebGL2 implementation.
   - [completed] 32-bit float shader, linear working space, dithered output.
   - [pending] An 8-bit fallback path: not needed while WebGL2 is required (Phase 19 report).
4. [completed] Agreement and invariant tests (A6.6), with a report.
5. [completed] Edit layer.
   - $s_\text{user}$ persists across look changes.
   - Undo history covers look changes.
6. [completed] Panels.
   - Basic: temperature, tint, exposure, contrast, highlights, shadows,
     whites, blacks, vibrance, saturation.
   - Curves: combined RGB and per-channel, free points, PCHIP.
   - HSL (eight bands), colour grading (three ranges), black-and-white mixer.
   - Vignette in both directions with midpoint and feather.
7. [completed] Viewing tools: zoom and pan, clipping warnings, white-balance
   eyedropper, pixel readout, crop and straighten.
8. [completed] Transition: the 22 current looks keep working through the old
   renderer until Phase 21 replaces them.

Checkpoint: screenshots, the agreement report, and a preview build for the
owner to try before it is deployed to the public site.

#### Phase 20: Datasets and evaluation

9. [completed] Measure the disk allowance; fix proxy sizes and formats to fit;
   one idempotent rebuild command with tracked manifests.
10. [completed] (from the HuggingFace copy: LibRaw renders, not our raw path; Phase 20 report) FiveK: raw files and the five expert edits, decoded through our
    own raw path, with the standard split.
11. [completed] (360p sources and retouches a–c, 11,161 each, as 270 px proxies, read in place by tools/fetch_ppr10k.py over short windows between Drive quota refusals, 15–28 November; official split 8,875 / 2,286; raw files and masks not fetched) PPR10K: raw files, expert retouches and subject masks.
12. [completed] (film tables; tutorial preset files not found, the recipe tables are used) Film colour tables; preset files for the tutorial looks, parsed
    to slider vectors.
13. [completed] (no-go: Leica previews too poor; Fujifilm needs the owner's RAF files) Camera-look feasibility: raw files with embedded JPEGs for
    Leica and Fujifilm bodies; go/no-go recorded.
14. [completed] (60 FiveK test photos, 7 groups; Auto-correct 21, unedited 22, ties 17: no preference, p = 1.0; tests/reports/phase20_rating.md) Evaluation set (about 60 photos) and a blind A/B rating page.
15. [completed] Benchmark harness with the baselines and oracles of A6.6.
16. [completed] (go: darktable-cli 4.6.1 runs headless) Reference-editor feasibility (darktable headless).

Checkpoint: a data report with counts, sample sheets, disk use and the
baseline scores.

#### Phase 21: Slider-space models

17. [completed] (correction sliders; the colour and curve configurations hit the time limit) Oracle study: the error floor of the slider class against
    expert C, with and without the residual table; choice of the correction
    slider subset.
18. [completed] (0.4.0: conditioned joint model on FiveK expert C and PPR10K expert A, with a Portrait switch set by the user; +2.37 dB on PPR10K portraits, −0.16 dB on FiveK; shipped by the owner's decision of 29 November, "ok 3") Base correction model on FiveK expert C and PPR10K, with the
    synthetic augmentation; benchmark and rating results.
19. [completed] Tutorial looks migrated to constant slider vectors; examples
    re-rendered; fidelity to the recipe is exact by construction and is
    verified.
20. [completed] Film looks fitted to the colour tables. The current
    scan-trained Fujifilm is kept until the owner compares the two.
21. [completed] (every look below dE00 2: none needed) Residual report per look; the owner decides which looks get a
    residual table.
22. [completed] (expert styles A–E shipped; camera looks not built: task 13 was a no-go with public samples) Optional: expert styles A–E; camera looks if task 13 passed.
23. [completed] Export format version 3 for the site; in-browser inference
    updated.

Checkpoint: metrics table, side-by-side sheets per look, rating results.

#### Phase 22: Raw input and export

24. [completed] Raw decoding in the browser (a raw decoder compiled to
    WebAssembly; candidates evaluated for format coverage and size),
    including DNG and iPhone ProRAW.
25. [completed] Colour management (input profiles are converted to sRGB by the browser; raw files keep their gamut): input profiles, working space, sRGB and
    Display P3 output, profile embedded on export.
26. [completed] Export (without tiling: up to the GPU's texture size, 4096–16384 px): full resolution by tiles, JPEG quality, 16-bit PNG and
    TIFF, resize, output sharpening, metadata kept, settings sidecar.
27. [completed] Lightroom preset export of the slider part (approximate) and
    `.cube` export.
28. [completed] (tiled export above 16.7 MP or the texture limit; coarse means tiled at full resolution; 16-bit RGB buffers; canvas-free JPEG/PNG; tests/reports/phase22_25_editor.md) Memory limits on phones: maximum megapixels, tiling.

#### Phase 23: Local adjustments

29. [completed] Mask types: linear gradient, radial, brush, luminance range,
    colour range.
30. [completed] Per-mask settings through spatially varying sliders (A6.3).
31. [completed] (browser: + Sky and + Subject, SegFormer-B0 ADE20K 15 MB with guided-filter refinement; sky IoU 0.96-1.00 against the server's UperNet; tests/reports/phase22_25_editor.md) Learned masks for sky and subject in the browser (deferred: download budget, A6.10 question 4), within a
    download budget agreed with the owner; edge refinement by guided filter
    (ported from `photostyle/regional.py`).
32. [completed] Mask interface: overlay, feather, invert, intersect, touch.

#### Phase 24: Finishing and optics

33. [completed] Sharpening with an edge mask; basic luminance and colour noise
    reduction; local contrast (clarity, texture); dehaze.
34. [completed] Film texture: luminance-dependent grain scaled to output
    resolution; halation (a red-weighted glow around highlights).
35. [completed] Lens blur from an in-browser depth model, the analogue of Leica
    LUX's aperture mode: feasibility, download size, go/no-go.
36. [completed] Lens corrections and perspective. Spot removal is out of scope
    unless the owner asks for it.

#### Phase 25: Workflow and phone

37. [completed] Copy, paste and sync of settings; user presets; snapshots;
    history list.
38. [completed] Persistence of photos and edits in the browser; offline use;
    installable on the home screen.
39. [in-progress] Phone interface (built; the checklist in docs/phone_checklist.md waits on the owner's phone): touch gestures, saving to the photo library,
    a test checklist run by the owner on a physical device.
40. [completed] (Auto-correct off by default after the owner's blind ratings, by the owner's decision) One-click auto (Phase 21 base model, the Auto-correct layer); match to a reference photo.

#### Phase 26: Verification and release

41. [completed] (performance measured under SwiftShader only; real-device figures wait on the phone checklist) Accuracy suite and performance measurements, with reports.
42. [completed] Documentation: pipeline mathematics, user guide, looks, data;
    README index and directory diagram updated.
43. [completed] (A6 code clean; 125 legacy ty diagnostics reported, not fixed) Toolchain check against the project standard (`ruff`, `ty`,
    `detect-secrets`, pre-commit).

#### A6.8 Risks

| Risk | Mitigation |
|---|---|
| Container reset loses datasets | One-command rebuild; weights committed after review |
| Disk allowance too small for the raw files | Per-file download, proxy, delete; expert C first |
| Float render targets missing on some phones | 8-bit fallback path with dithering |
| Slider fit is ambiguous | $\ell_1$ preference with validated $\lambda$; oracle study first |
| Our sliders differ from Lightroom's scale | Preset files for exact numbers; owner's reference renders; stated as approximate otherwise |
| Download size grows (raw decoder, depth and mask models) | Lazy loading; a budget agreed before Phases 22 to 24 |
| Film tables do not match the real stocks | Visual check per stock; the owner chooses per look |
| No physical phone in the test environment | Owner-run checklist in Phase 25 |

#### A6.9 Out of scope

Library and catalogue management, spot healing and generative edits, layers
and compositing, video, and a native app. A browser editor can reach
professional quality for colour and tone, including raw files; it is not
expected to match Lightroom or Capture One on these.

#### A6.10 Open questions for the owner

1. Can you supply your own raw files with finished edits, and roughly how
   many? Fifty pairs would serve as an evaluation set and a measure of taste.
2. Do you have Lightroom? A small set of reference renders (a chart with each
   slider at fixed values) would let our sliders be calibrated to its scale.
3. Which phone and browser should Phase 25 target?
4. What download size is acceptable on a first visit, beyond the current
   27 MB?
5. After Phase 21, which of Phases 22 to 25 comes first?

### A7 — Telephoto lens blur

*Adopted 2026-11-27 on the owner's request: "i particularly want the depth of field effect of a high
zoom lens from far away". Approved in three steps; step 2 starts after the owner reviews step 1.
Precedence: A7 > A6 > … .*

The look of a lens $k$ times longer used from $k$ times farther away (subject framed the same) has
two parts. The blur becomes $c(u) = c_0\,k\,|u_f-u|/(u_f+(k-1)u)$ in inverse depth $u$: unchanged
near the focus, up to $k c_0$ far behind it. The background is enlarged by $kx/(x+k-1)$,
$x = u_f/u$ ("compression"), which a single photo can only fake by inventing the background hidden
behind the subject. Derivation and results: `tests/reports/a7_telephoto_proto.md`.

## Phase 27: Telephoto lens blur and tilt-shift
44. [completed] Python prototype of the telephoto blur and a 1.3× compression test on seven
    photos, with figures for the owner's review (`tools/telephoto_proto.py`).
    - [completed] Physical blur model with the pull-back factor $k$; cap 12 % of the long edge.
    - [completed] Depth refined with a guided filter; neighbourhood-maximum gather radius;
      samples from pre-shrunk copies.
    - [completed] Two-layer compression with a push-pull fill; invented share measured.
    - [completed] Owner's review: "build and add" (compression as a slider up to 1.3x), "also do
      tilt shift" (both the tilted focus plane and the classic band).
45. [completed] (tests/reports/a7_lens.md) Browser port and reference: the blur in `photostyle/pipeline.py` and
    `studio/web/src/lib/pipeline.js`; agreement and invariant tests; tiled export margins.
    - [completed] Tilted focus plane (Tilt, along the depth map's fitted plane) and the depth-free
      band (width, angle), at the owner's request.
    - [completed] Agreement: six lens cases within target (mean dE00 <= 0.01 without crop); 149/153
      overall, the four misses predating A7.
    - [completed] Old `lens_amount` edits are not converted: the old controls have no equivalent in
      the new model (noted in the report).
46. [completed] Interface (Aperture, Focus, Focal range, Telephoto, Tilt, Compression; Band mode),
    presets (Telephoto portrait, Miniature) instead of a look (a look cannot run the depth model),
    documentation (pipeline.md 2a, user guide) and report.
47. [pending] Real-device check: frame time and tiled-export memory with the lens on the owner's
    iPhone 14 Pro (added to the phone checklist).
