# A7 step 1 report: telephoto lens blur and compression, Python prototype

*2026-11-27. Plan amendment A7, step 1. Script: [`tools/telephoto_proto.py`](../../tools/telephoto_proto.py);
numbers: [`a7_telephoto_proto.json`](a7_telephoto_proto.json).*

## What was done

A prototype of the telephoto look, outside the editor's pipeline, rendered on seven unedited example
photos, so the owner can judge it before anything is ported to the browser.

1. **Telephoto blur.** The blur of a lens $k$ times longer used from $k$ times farther away, the
   subject framed the same and the f-number fixed. With inverse depth $u$ (focus $u_f$) and $c_0$ the
   as-shot blur of a point at infinity, the thin-lens blur disc becomes

   $$c(u) = c_0\,\frac{k\,|u_f - u|}{u_f + (k-1)\,u},$$

   unchanged near the focus and rising to $k c_0$ far behind it (derivation in the script's header).
2. **Compression.** The same pull-back enlarges a background point at relative distance
   $x = u_f/u$ by $kx/(x+k-1)$, up to $k$ at infinity. Tested at $k = 1.3$ as a two-layer warp: the
   subject (everything nearer than $0.6\,u_f$) stays put, and the background, filled in under the
   subject, is enlarged.
3. **Supporting pieces.** Depth Anything V2 Small's inverse depth, normalised so its far end (2nd
   percentile) is infinity and refined against the photo with a guided filter; a gather radius of each
   pixel's neighbourhood-maximum blur, so blurred foreground spills over sharp background; samples read
   from pre-shrunk copies of the image, matched to the sample spacing.

**Why.** The owner asked for "the depth of field effect of a high zoom lens from far away". The
current lens blur caps the disc at 2 % of the long edge and grows it linearly over half the depth
range, so it cannot reach the look; compression cannot be produced by a blur at all.

## Inputs

| Photo | Focus | Why chosen |
|---|---|---|
| `portra_400` | face | person in front of a detailed background (trees, buildings) |
| `tri_x` | ear | head and shoulders against a plain background |
| `moody_portrait` | right man's face | indoor, a cluttered background at moderate distance |
| `moody_food` | lemon | close-up, background a dark wall |
| `velvia` | near cliff | landscape with a near subject and a far sea |
| `forest-path` | path | continuous ground plane, no separate subject |
| `winter` | chalet | landscape, mid-ground subject |

All are unedited camera pictures already in the repository. $c_0$ = 2 % of the long edge (the
current blur's maximum), $k \in \{1, 2, 4, 6\}$.

## Results

![Seven photos, eight columns: original, inverse depth, current blur, telephoto k = 1, 2, 4, 6, and k = 4 with 1.3x compression](assets/a7_telephoto_grid.jpg)

Each row is one photo. The second column is the depth map (white = near) with the focus point
circled; the third is the editor's current lens blur at its maximum. From $k = 1$ to $k = 6$ the
subject keeps its sharpness and the near background stays nearly as it was, while the far
background dissolves: on the portraits the trees, buildings and office become smooth washes at
$k \ge 4$, which is the long-lens look. On the landscapes the same model gives a miniature
("tilt-shift") look instead, because the focus lies on the ground and the blur grows both in front
and behind.

![Subject edges at full size: original, k = 6, k = 4 with compression](assets/a7_telephoto_crops.jpg)

Full-size crops of the subject's outline. Hair and glasses stay sharp against the blurred background
with no halo. At $k = 6$ a faint mottling remains in the smoothest backgrounds (top middle): 48
samples are spread over discs up to 12 % of the long edge.

![Seven photos: original, 1.3x compression without blur, and the invented background outlined](assets/a7_compression.jpg)

Compression at 1.3×, without blur, and the area that had to be invented (outlined in red). On a
plain background (`tri_x`, `moody_food`) the result is clean. On detailed backgrounds the invented
band is a visible smear: grey-green around the woman in `portra_400`, a grey patch behind the man
in `moody_portrait`, and a seam where the forest path's ground meets the subject layer. The invented
share of the frame:

| Photo | Invented share |
|---|---|
| `portra_400` | 15.7 % |
| `moody_food` | 13.3 % |
| `moody_portrait` | 9.9 % |
| `tri_x` | 9.8 % |
| `winter` | 4.2 % |
| `velvia` | 2.7 % |
| `forest-path` | 1.6 % |

With the $k = 4$ blur on top (last column of the first figure), most of the band is hidden, but the
patches near the subject remain visible on `portra_400` and `moody_portrait`.

### Checks

| Check | Why | Result |
|---|---|---|
| $c_0 = 0$ | identity when the blur is off | max difference 0 |
| depth flat at the focus | nothing is out of focus | max difference 0 |
| $c(u{=}0)/c_0$ at $k = 1$ and $k = 4$ | the far-background limit $k c_0$ | 1 and 4 |
| $c$ at $u = 0.98\,u_f$, $k = 6$ over $k = 1$ | the blur near the focus does not depend on $k$ | 1.017 |
| 48 samples, pre-shrunk copies, against 768 samples (`portra_400` at 600 px, $k = 4$) | accuracy of the cheaper sampling | mean ΔE00 1.12 (48 full-size samples: 0.94) |

The two 48-sample variants differ from the dense reference by about the same amount; the pre-shrunk
copies trade a little accuracy for the absence of speckle at large radii.

**Failures found and fixed.** (1) The first focus points were placed by eye on a thumbnail and three
landed on the background; they were re-placed on a gridded view. (2) The first compression layer was
the depth slice within 10 % of the focus; faces and shirts lie outside it, were enlarged as
background and left ghost copies. The subject layer is now everything nearer than $0.6\,u_f$, whose
own enlargement at $k = 1.3$ would be at most 1.10.

## Conclusions

- The telephoto blur works on portraits and should go into the editor (step 2), with more samples or
  per-pixel rotation of the sample spiral to remove the mottling at large radii.
- Compression is acceptable only on plain backgrounds at 1.3×, as predicted: the background next to
  the subject has to be invented, up to 16 % of the frame. Real compression comes from the camera.

## Runtime

| Run | Runtime |
|---|---|
| Prototype, seven photos × six renders, compression figure and checks (CPU) | 165 s |
| Per render at 1200 px (CPU) | 2.1–8.0 s |
