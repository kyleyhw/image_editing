# Phase 21 report: slider-space models

*2026-11-15. Plan amendment A6, Phase 21.*

## What was done

1. **Oracle study** (`tools/oracle_study.py`). For 64 FiveK training photos, the best slider
   values per photo were found by gradient descent on the Oklab distance to expert C's edit. This
   bounds what any model predicting those sliders can reach.
2. **Range probe.** The same fit with the slider limits lifted, on 32 photos, to see how far the
   experts' edits push each slider.
3. **Tone-slider scales revised** from the probe (below).
4. **Base correction model** (`photostyle/auto.py`, `tools/train_auto.py`). It predicts the ten
   correction sliders (temperature, tint, exposure, contrast, highlights, shadows, whites, blacks,
   vibrance, saturation) from the existing 1280-D descriptor (frozen ResNet-18 plus channel CDFs).
   - The loss is the mean Oklab distance to expert C plus $\lambda = 0.003$ × the L1 norm of the
     sliders.
   - Training renders through the differentiable pipeline at 128 px, on 3,499 training pairs; the
     500 validation photos selected the configuration and the 1,000 test photos were held out.
   - The model is the `auto_c` entry of `styles.json` and is applied in the browser as an
     *Auto-correct first* layer (off by default since the owner's blind ratings).
5. **Tutorial looks as slider settings** (`photostyle/slider_looks.py`). The 21 tutorial looks
   (20 plus Cyberpunk) are now exactly their recipe's slider values. They need no network, so
   `styles.json` shrank from 5.3 MB to 0.5 MB, and their example panels were re-rendered through
   the pipeline. Fujifilm, trained on film scans, keeps its learned head, as the plan says.
6. **Film looks fitted to film colour tables** (`tools/fit_film.py`; results below).

## Data correction during this phase

The Phase 20 data agent found that the FiveK expert edits are 8-bit **ProPhoto RGB** with an
embedded profile, and that a third of the originals needed rotating.

- My first loader read the experts as sRGB, which desaturated every target. The first oracle run
  and the first training run used those wrong targets; both were stopped and repeated with
  colour-managed decoding and resizing in linear light (`auto._read_linear`).
- The older FiveK tools (`tools/download_fivek_subset.py`, `download_fivek_landscapes.py`) had
  both faults, so the A5-era FiveK results (`mit5k_expert_c_report.md`) were measured on wrong
  pairs. Those models were local-only and never published.

## Results

### Oracle and the slider ranges (64 training photos, 96×128 px)

| | Oklab distance ×100 | PSNR | mean ΔE00 |
|---|---|---|---|
| Unedited (original against expert C) | 8.22 | 20.41 dB | 10.19 |
| Oracle, 10 correction sliders, original ranges | 2.43 | 28.79 dB | 3.66 |
| Oracle, limits lifted (32 photos) | 1.71 | — | — |

With the original ranges, the oracle hit the limit for whites on 97 % of photos, blacks on 80 %,
highlights on 47 % and shadows on 23 %. With the limits lifted, the experts needed medians of
whites −229, blacks −202, highlights −56 and shadows −52. That is a strong highlight shoulder and
shadow toe, the S-shaped curve raw converters apply by default and the FiveK originals lack.

**Decision.** Whites and blacks were made 3× stronger, and highlights and shadows 1.5× (the
`TONE_ROWS` in `photostyle/pipeline.py`). The experts' typical edits now fall within ±100, and the
sliders come closer to Lightroom's, whose whites and blacks are strong.

Side effect: tutorial looks keep their published slider numbers, so their whites and blacks act
more strongly than before.

The configurations that add the 24 HSL sliders and a free curve were not completed: both runs
were stopped at the 30-minute background limit.

### Base correction model

| | Validation (500) PSNR | ΔE00 | Test (1,000) PSNR | ΔE00 |
|---|---|---|---|---|
| Unedited | 20.49 dB | 9.81 | 20.39 dB | 9.95 |
| Head width 256, dropout 0.2, 30 epochs | 22.33 dB | 7.91 | — | — |
| **Head width 64, dropout 0.3, weight decay 1e-3, 12 epochs (shipped)** | **22.52 dB** | **7.81** | **22.37 dB** | **7.92** |

![Auto correction on test photos](assets/phase21_auto_test.jpg)

*Each row is a held-out test photo: the FiveK original (left), the model's correction (middle)
and expert C's edit (right). The corrections go in the expert's direction (lower whites, more
saturation, small exposure changes) but are milder: on the night harbour, the expert's cool
white balance is barely attempted.*

**Interpretation.**

- The model gains 2.0 dB and 2.0 ΔE00 on unseen photos. The oracle shows that up to about 8 dB
  is available to these sliders with perfect per-photo knowledge.
- Validation stopped improving after about 5 epochs while the training loss kept falling, and the
  smaller network did slightly better. The predicted slider medians are about a sixth of the
  oracle's; for example whites −38 against about −76 on the new scale. The model regresses toward
  a mild average edit, which is safe as a default but conservative.
- **Owner's ratings.** In a blind A/B test on 60 other test photos the owner had no preference
  between Auto-correct and the unedited photo (21–22, 17 ties; [rating report](phase20_rating.md)):
  the gain toward expert C is not a gain in the owner's eyes.
- What limits it is how much of each expert decision the frozen ImageNet descriptor can predict,
  not the slider set. Expected improvements, not tried here:
  - fine-tuning the backbone;
  - training at a higher resolution;
  - adding curve outputs;
  - training on all five experts.
- Published FiveK numbers are not comparable: they use Adobe's renders of the raw files as inputs,
  whereas this copy's originals are LibRaw renders (Phase 20 report).

### FiveK + PPR10K (task 18, 28 November) <a id="ppr10k"></a>

Once PPR10K had downloaded (Phase 20 report), the base model was retrained on FiveK expert C
(3,499 pairs) together with the PPR10K training split retouched by its expert A (8,875 portrait
pairs), with the shipped settings (head width 64, dropout 0.3, weight decay 1e-3, 12 epochs,
$\lambda$ = 0.003). It was scored on both test sets, each against its own expert, with the current
model (FiveK only) on the same photos (`tools/score_auto.py`). The intervals are 95 % bootstrap
intervals of the per-photo paired difference (2,000 resamples, seeded).

| Test set | Unedited | Current (FiveK) | FiveK + PPR10K | Difference (new − current) | New better on |
|---|---|---|---|---|---|
| FiveK, expert C (1,000) | 20.39 dB / ΔE00 9.95 | 22.37 dB / 7.92 | 22.10 dB / 8.13 | −0.27 dB [−0.42, −0.12]; ΔE00 +0.21 [+0.11, +0.32] | 45 % of photos |
| PPR10K, expert A (2,286) | 20.63 dB / ΔE00 9.74 | 20.92 dB / 8.70 | **23.29 dB / 6.88** | **+2.37 dB [2.21, 2.52]; ΔE00 −1.82 [−1.93, −1.71]** | 77 % of photos |

**Interpretation.**

- On portraits the current model hardly helps: +0.3 dB over the unedited photo. It learned
  landscapes and general scenes from FiveK. With PPR10K the gain on portraits is 2.7 dB over the
  unedited photo, more than on FiveK.
- On FiveK the combined model is worse by a small amount that the paired interval shows is real:
  0.27 dB, 0.21 ΔE00. Part of this is expected. The two training sets are retouched by different
  people (FiveK's expert C, PPR10K's expert A), and the model now predicts a compromise between
  them.
- **Decision rule.** The agreed rule was: ship only if FiveK is not worse and PPR10K improves. FiveK
  is worse, so the shipped model is unchanged. The new weights are kept locally
  (`data/models_tmp`, not committed) for the owner's decision. Auto-correct stays off by default.
- The training run itself stopped, without an error, after caching the PPR10K test pairs. The
  likely cause is memory: the scoring ran with the 3.6 GB of training pairs still loaded. The
  chunked `tools/score_auto.py` replaces that step.

#### Conditioned joint model (owner's request, 28 November)

The owner asked for a joint model that keeps each retoucher's style, rather than predicting a
compromise between them. Same data and settings, with one extra input: a portrait flag, 0 for the
FiveK pairs and 1 for the PPR10K pairs (`tools/train_auto.py --condition`). In use, the flag has
to come from the photo. The realistic routing sets it when people cover at least 10 % of the frame,
as measured by SegFormer-B0 (ADE20K), the model behind the editor's Subject mask
(`tools/person_share.py`). That flags 27 % of the FiveK test photos and 84 % of the PPR10K test
portraits. Paired differences against the current model, with 95 % bootstrap intervals:

| Test set | Flag | Conditioned | vs current | vs plain joint |
|---|---|---|---|---|
| FiveK (1,000) | true (0) | 22.22 dB / ΔE00 8.05 | −0.16 dB [−0.28, −0.03] | +0.12 dB [0.05, 0.19] |
| FiveK (1,000) | detector | 21.93 dB / 8.21 | −0.44 dB [−0.59, −0.28] | −0.17 dB [−0.26, −0.08] |
| PPR10K (2,286) | true (1) | 23.29 dB / 6.85 | +2.37 dB [2.22, 2.53] | +0.00 dB [−0.05, 0.05] |
| PPR10K (2,286) | detector | 23.15 dB / 6.97 | +2.23 dB [2.08, 2.39] | −0.13 dB [−0.20, −0.07] |

**Interpretation.**

- **True flag.** The flag does what it was meant to: half of the FiveK loss is recovered, and the
  portraits keep all their gain. The model has learned two styles.
- **Detector flag.** The FiveK photos with people in them are edited in PPR10K expert A's style.
  They are scored against FiveK expert C, so the loss on FiveK grows to 0.44 dB, worse than the
  plain joint model.
- **What this measures.** Neither expert is "correct" on those photos: the score measures agreement
  with one particular retoucher. Under realistic routing the plain joint model is the better
  compromise on these two test sets. The conditioned model wins only where the flag is known, for
  example if the user says the photo is a portrait.
- **Decision (29 November).** The owner chose the conditioned model with the flag set by the user:
  a *Portrait* switch next to Auto-correct, off by default. It shipped in 0.4.0 as
  `photostyle/models/auto_cp.pt`. The end-to-end test checks that the switch changes the prediction
  and that turning it off restores it.

### Expert styles <a id="expert-styles"></a>

*Added after the FiveK download of experts A, B, D and E finished (task 22).* One model per
retoucher predicts the ten correction sliders and the 24 colour-mixer sliders (34 outputs). The
configuration is the shipped Auto-correct one (head width 64, dropout 0.3, weight decay 1e-3,
12 epochs, λ = 0.003), not re-tuned per expert. Each model sees 3,499 training pairs; the scores are
on the 1,000 test photos against that expert's own edits.

| Expert | Unedited PSNR | Model PSNR | Unedited ΔE00 | Model ΔE00 |
|---|---|---|---|---|
| A | 20.78 dB | 21.99 dB | 9.60 | 8.04 |
| B | 22.80 dB | 24.70 dB | 8.47 | 6.62 |
| C | 20.39 dB | 22.43 dB | 9.95 | 7.88 |
| D | 19.85 dB | 22.06 dB | 11.02 | 8.37 |
| E | 18.95 dB | 22.87 dB | 12.15 | 8.02 |

**Interpretation.**

- Every model moves the photos toward its expert, by 1.2 dB (A) to 3.9 dB (E). The gain is
  largest where the expert departs most from the unedited photo (E, D): a strong, consistent style
  is easier to predict than a subtle one.
- For expert C, adding the colour mixer gains 0.06 dB over Auto-correct's ten sliders (22.43
  against 22.37 dB) at the same ΔE00. The experts' edits are mostly tone and white balance; the
  colour mixer adds expressiveness to the look rather than accuracy.
- The five models are the editor's **Expert styles** group (`expert_a` … `expert_e`, 0.35 MB of
  weights each before float16 encoding).

### Tutorial looks as slider settings

Rendering each recipe through the pipeline differs from the old `develop.py` renders by 2–18/255
(mean, on 27 photos). The two implementations scale the sliders differently, and neither is
calibrated against Lightroom. In a side-by-side review the slider versions look similar or more
natural (Moody Forest keeps its greens; Autumn and Bright Food are less overcooked). Bright & Airy,
Bright Food and CineStill are milder.

### Film looks <a id="film-fit"></a>

Twelve stocks from the RawTherapee Film Simulation Collection (CC BY-SA 4.0) were fitted as slider
settings: tone, white balance, vibrance, saturation, 8-band HSL, colour grading, calibration and
R, G, B point curves; the two black-and-white stocks use the B&W mix in place of colour.

The fit was gradient descent on the Oklab distance to the table's output, over 32 FiveK photos
as edited by expert C (well exposed, close to neutral). The error is measured on 16 other photos.

| Stock | Table against the unedited photo (ΔE00) | Fitted sliders against the table (ΔE00) |
|---|---|---|
| Kodak Portra 400 | 6.18 | 1.44 |
| Kodak Portra 160 | 5.77 | 1.07 |
| Kodak Ektar 100 | 3.04 | 1.14 |
| Kodak Kodachrome 64 | 6.57 | 1.46 |
| Kodak Ektachrome 100 VS | 7.31 | 1.59 |
| Fuji Velvia 50 | 5.63 | 1.69 |
| Fuji Provia 100F | 3.82 | 1.72 |
| Fuji Pro 400H | 5.44 | 1.25 |
| Fuji Superia 400 | 7.24 | 1.56 |
| Agfa Vista 200 | 5.11 | 1.30 |
| Kodak Tri-X 400 | 11.74 | 0.68 |
| Ilford HP5 Plus 400 | 11.88 | 0.79 |

![Film tables against fitted sliders](assets/phase21_film.jpg)

*Left: the film table applied to a photo. Right: the fitted slider look. They are hard to tell
apart.*

Every stock is below the residual-table threshold of ΔE00 2 (A6.4), so no residual colour table
is needed. The twelve are in the editor as the **Film stocks** group: ordinary slider looks that
can be edited like any other. Each is credited to the collection in its card.

## Not done

- **The colour and curve oracle configurations.** Stopped at the time limit.
- **Residual colour tables.** Not built: every fitted look is below the threshold, so none is
  needed.

## Runtime

| Step | Runtime |
|---|---|
| Loading and descriptors, first time | 1,211 s (cached afterwards) |
| Shipped training run | 393 s, after caching |
| Oracle, correction configuration | about 25 min |
| Range probe | about 15 min |
| Expert styles, per expert (two in parallel, loading included) | 1,970–2,100 s; C 322 s with cached pairs |
| FiveK + PPR10K training (PPR10K pairs and descriptors first time) | about 75 min |
| Scoring, PPR10K test (2,286) and FiveK test (1,000), three models each | 4 min |
| Conditioned joint model, training (pairs cached) | 2,023 s |
| Person share, FiveK test and PPR10K test (SegFormer-B0, CPU) | 428 s and about 15 min |
| Scoring, both test sets, true and detector flags | about 10 min |
