# A7 step 2 report: the lens in the editor

*2026-11-28. Plan amendment A7, tasks 45–46. Step 1 (the prototype) is in
[`a7_telephoto_proto.md`](a7_telephoto_proto.md); the mathematics in
[`docs/pipeline.md`](../../docs/pipeline.md#2a-lens-depth-of-field-telephoto-tilt-and-compression).*

## What was done

The editor's lens blur was rebuilt around the telephoto model of step 1 and extended, at the owner's
request ("build and add. also do tilt shift", and "Both" for the kind of tilt-shift):

1. **Reference** (`photostyle/pipeline.py`, section 2a): the blur
   $c(u) = c_0\,k\,\max(0, |u-u_f| - r u_f)/(u_f + (k-1)u)$ with **Aperture** ($c_0$), **Telephoto**
   ($k$ up to 6) and **Focal range** ($r$); **Tilt**, a focus plane linear in image position along the
   depth map's fitted plane; the **Band** mode without depth; **Compression** up to 1.3× (subject
   layer, push-pull fill, inverse warp). The gather takes 48 samples over each pixel's
   neighbourhood-maximum radius, reads colour from a pyramid level matched to the sample spacing,
   and handles occlusion by depth. The lens now works in the source frame, before the geometry.
2. **Browser** (`studio/web/src/lib/pipeline.js`): a lens-source stage of the main shader (linear
   colour and inverse depth into a half-float texture whose mipmap is the pyramid), a lens program
   for the blur-radius tiles, the reductions, the background fill and the warp, and the gather in the
   main pass. Tiled export carries the lens margin (cap plus pyramid footprint), uses 1024 px tiles
   with the lens on, and builds the compressed background once from a smooth copy of the photo.
3. **Interface**: the Lens panel with *By depth* and *Band* modes, Aperture, Focus depth, Focal range,
   Telephoto, Tilt and Compression; band width and angle; presets *Telephoto portrait* and
   *Miniature*; *Pick focus* now also places the tilt plane's pivot and the band.

**Why.** The owner asked for "the depth of field effect of a high zoom lens from far away", then for
tilt-shift. The former blur was capped at 2 % of the long edge with a linear ramp, so it could do
neither.

## Tests

### Invariants (reference, `tests/test_pipeline.py`)

| Test | Why | Inputs and why | Result |
|---|---|---|---|
| Telephoto limits | the formula's two limits and the unchanged depth of field | blur at $u = 0, 0.25, 0.49$ with focus 0.5: infinity, halfway and just off the focus; $k = 1$ and 4 | $k = 1$ equals the thin lens; $c(0) = 4 c_0$ at $k = 4$; near the focus the two agree within 7 % |
| Identities | nothing changes when nothing should | Aperture 0; a flat depth map exactly at the focus (with Telephoto 100) | max difference < 1e-6 and < 0.5/255 |
| Tilt plane | the fitted plane and its two directions | a vertical depth ramp 0.1–0.9 (a ground plane seen from above) on a random image; the top 12 rows, far from the focus row | fitted gradient (0, 0.8) as constructed; blur at the top: Tilt +100 < 0.01 < Tilt 0 < Tilt −100 |
| Band without depth | the band needs no depth map | random image, horizontal band through the centre | band rows unchanged (< 1e-6); top rows blurred (> 0.05) |
| Compression | the background is enlarged by the derived factor, the subject is not | a sine stripe background (u = 0) behind a near block | the background row matches the stripes at $64 + (x - 64)/1.3$ within 0.03; the subject unchanged (< 1e-6) |

All 70 unit tests pass (65 before A7, 5 new).

### Browser against reference (`tools/check_pipeline.py`)

The synthetic test image (grey ramp, hue wheel, patches, seeded noise) with a depth ramp from far
(left) to near (right): the plain blur, Telephoto, a reversed Tilt, the Band at 30° without depth,
Compression with Telephoto, and the blur under a crop and rotation.

| Case | Max (code values) | Mean | Mean ΔE00 | p99 ΔE00 |
|---|---|---|---|---|
| lens blur | 3 | 0.009 | 0.003 | 0.017 |
| lens telephoto | 3 | 0.010 | 0.005 | 0.158 |
| lens tilt | 2 | 0.013 | 0.005 | 0.190 |
| lens band | 3 | 0.011 | 0.005 | 0.168 |
| lens compression | 4 | 0.022 | 0.010 | 0.355 |
| lens + crop | 35 | 0.298 | 0.197 | 3.334 |

All six are within the spatial target (mean ΔE00 ≤ 0.5). The largest differences under a crop are
in the noise rows: the browser blurs at the rotated sampling point, the reference blurs on the pixel
grid and then rotates, and on pixel-level noise the two orders differ slightly.

The whole suite: **149 of 153** cases within target (147 of 151 at 0.3.0). The old lens blur, one of
the four misses at 0.3.0, now passes. The remaining misses are dehaze +60, colour noise reduction
+100 and halation +100 (unchanged since 0.3.0, on the noise rows only), and the random combination
"random 6". That case is new only because the lens sliders were taken out of the random draws, which
changed the sequence. The pre-A7 code gives the same result on it (max 3, mean 0.007), so it is not
a regression.

### The editor, end to end (`tools/check_lens.py`, `tools/check_editor.py`)

![Three photos, five columns: original, Telephoto portrait, with Compression 100, Miniature (tilt), Miniature band](assets/a7_lens_editor.jpg)

Rendered by the built editor in headless Chromium, with the depth model running in the page and the
focus picked on the woman's face, the path and the chalet. *Telephoto portrait* keeps the subject and
the ground just behind it and melts the far background: trees, buildings and mountains. *Compression*
enlarges the background slightly. Behind the woman the trees and building grow, and the mountains
loom larger. *Miniature* tilts the plane of focus against the scene. A narrow band along the ground
stays sharp, and the foreground and the distance both blur, the scale-model look; on the portrait
the tilted plane also blurs her lower body, as a real tilted lens would. The *band* keeps a straight
horizontal strip sharp whatever is in it.

| Check | Result |
|---|---|
| Lens settings on three photos, depth estimated in the page | ✓ no page errors |
| Export, telephoto + compression: one pass against tiles of 256 px | same size; mean difference 0.73 code values, 99th percentile 4 (JPEG; the one-pass export without lens differs from its tiled version by 1.19) |
| Whole editor (`check_editor.py`), desktop and phone viewports | every check passes, no page errors; exports, tiled export (16-bit PNG within 0.001), masks, raw, workflow and persistence as at 0.3.0 |

Render time per frame in the editor (SwiftShader, a CPU emulation of the GPU: only the ratios carry
over to a real device):

| Photo | Telephoto | + Compression | Miniature | Band |
|---|---|---|---|---|
| `portra_400` (1200 × 800) | 3.1 s | 4.8 s | 3.0 s | 2.9 s |
| `forest-path` (1600 × 1200) | 5.7 s | 8.1 s | 5.9 s | 5.4 s |
| `winter` (1200 × 800) | 2.9 s | 4.0 s | 2.8 s | 2.8 s |

The blur costs about as much as the rest of the pipeline with the detail passes (2.7 s for a 1600 ×
1067 preview in the 0.3.0 benchmark); compression adds about 40 %. On a phone these are to be
measured with the [phone checklist](../../docs/phone_checklist.md).

## Failures found and fixed

1. **Sharp pixels softened next to strong blur** (unit test, mean error 0.09 on the in-focus side).
   Two causes:
   - The disc's soft edge was as wide as the sample spacing, even for a pixel whose own disc was
     nearly zero.
   - Samples within half a pixel of a sharp pixel counted, and reading them between pixels averages
     neighbours.

   Fix: the soft edge is never wider than the disc, and discs under half a pixel are points.
2. **Band mode crashed in the reference.** The band's blur map had no batch dimension. It is now
   broadcast to the image.
3. **Band mode let blurred pixels spill into the band.** With no depth there is no "in front". The
   band now gathers only, so the band stays sharp.
4. **Test harness.**
   - The first screenshots were the split comparison with a look applied.
   - With no look, the editor's `params` stays empty, so waiting on it timed out.
   - The "original" column was captured before the new photo had rendered.

   All three were fixed in `tools/check_lens.py`.

## Limits and notes

- **Depth is relative.** The model's far end is treated as infinity, so the strength of the effect
  depends on the scene's depth range. In a room, the back wall is "infinity".
- **Compression invents background** next to the subject, up to 16 % of the frame at 1.3× (step 1).
  In tiled export the compressed background comes from a copy of the photo at most 2048 px on its
  long edge. It is blurred in any useful setting, but not identical to the one-pass export.
- **Edits saved with the old lens blur render differently.** The old controls have no exact
  equivalent in the new model, so they are not converted. *Blur amount* is now *Aperture*, with
  the same 2 % maximum at Telephoto 0.
- **Tiled export with the lens** uses 1024 px tiles, and each window carries a margin of up to 15 %
  of the long edge, so a 48 MP export holds a window of about 3,400 px square. Memory use on the
  iPhone is to be confirmed with the phone checklist.

## Runtime

| Run | Runtime |
|---|---|
| Unit tests (70) | 39 s |
| Agreement suite (153 cases) | 139 s |
| Lens end to end (`check_lens.py`) | 220 s |
| Editor end to end (`check_editor.py`) | 171 s |
