"""Telephoto lens blur and background compression: Python prototype (plan amendment A7, step 1).

A photo is re-rendered as if shot with a lens k times longer from k times farther away, the subject
framed the same. With f-number N fixed, a thin lens focused at distance s blurs a point at distance
d into a disc of diameter c = (f / N) m |d - s| / d (m the magnification). After the pull-back, in
inverse depth u = 1 / d (u_f at the focus),

    c(u) = c0 * k * |u_f - u| / (u_f + (k - 1) u),

where c0 is the as-shot blur of a point at infinity: unchanged near the focus, rising to k * c0 far
behind it. The pull-back also enlarges a background point (image offset p from the centre) to

    p' = p * k x / (x + k - 1),   x = d / s = u_f / u,

which is the "compression" of a long lens. Depth is Depth Anything V2 Small's relative inverse
depth, normalised so that its far end (2nd percentile) is infinity (u = 0); the unknown scale cancels.

Blur: an occlusion-aware disc gather of LENS_TAPS samples (golden-angle spiral). The gather radius
is each pixel's neighbourhood-maximum blur, so blurred foreground spills over sharp background; each
sample is read from a pre-shrunk copy of the linear image whose pixel matches the spacing between
samples, so large discs are smooth rather than speckled.

Compression: two layers. The subject and anything nearer stay put; the background, filled under the
subject by push-pull interpolation, is warped by the inverse of p -> p' (fixed-point iteration),
then the two are composited and blurred.

    uv run python tools/telephoto_proto.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from photostyle.atmosphere import _load_model  # noqa: E402
from photostyle.colour_diff import ciede2000, srgb_to_lab  # noqa: E402
from photostyle.pipeline import srgb_decode, srgb_encode  # noqa: E402

Tensor = torch.Tensor

LENS_TAPS = 48            # as the current lens blur: the spiral covers the disc evenly
LENS_CAP = 0.12           # largest disc radius, share of the long edge (6 x the 2 % as-shot cap)
DEPTH_EDGE = 518          # Depth Anything V2's native input (37 x 14 px patches)
GF_RADIUS = 0.01          # guided-filter window, share of the long edge (as the learned masks)
GF_EPS = 1e-3             # guided-filter eps on luminance (edges above ~0.03 followed)
FAR_QUANTILE = 0.02       # depth normalisation: the farthest 2 % is "infinity"
U_MIN = 0.02              # smallest focus inverse depth (focusing at "infinity" is not meaningful)

# (photo, focus point as (x, y) fractions of the frame): subjects with background depth behind them
PHOTOS = [("examples/portra_400/before.jpg", (0.53, 0.37)), ("examples/tri_x/before.jpg", (0.28, 0.40)),
          ("examples/moody_portrait/before.jpg", (0.47, 0.42)), ("examples/moody_food/before.jpg", (0.55, 0.40)),
          ("examples/velvia/before.jpg", (0.10, 0.55)), ("../../../tests/fixtures/samples/forest-path.jpg", (0.36, 0.80)),
          ("examples/winter/before.jpg", (0.63, 0.67))]
SUBJECT_U = 0.6          # compression: depths nearer than this share of the focus inverse depth are the subject
FILL_GROW = 0.015         # the subject is grown by this share of the long edge before the background is filled
                          # under it, so its soft (depth-guided) edge is not copied outward as a ghost


# --------------------------------------------------------------------------- depth
def box(x: Tensor, r: int) -> Tensor:
    """Mean over a (2r+1)^2 window, the window clipped at the borders."""
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1) if r > 0 else x


def guided(g: Tensor, p: Tensor, r: int, eps: float) -> Tensor:
    """Guided filter (He, Sun and Tang 2010) of p with guide g, both (1, 1, H, W)."""
    mg, mp = box(g, r), box(p, r)
    a = (box(g * p, r) - mg * mp) / (box(g * g, r) - mg * mg + eps)
    b = mp - a * mg
    return box(a, r) * g + box(b, r)


@torch.no_grad()
def inverse_depth(img: Tensor) -> Tensor:
    """(1, 3, H, W) sRGB -> (1, 1, H, W) inverse depth, 0 at the far end, guided to the photo's edges."""
    _, _, H, W = img.shape
    s = DEPTH_EDGE / max(H, W)
    h, w = round(H * s / 14) * 14, round(W * s / 14) * 14
    x = F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    d = _load_model()(pixel_values=(x - mean) / std).predicted_depth[:, None]
    d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
    lo, hi = torch.quantile(d.flatten(), FAR_QUANTILE), torch.quantile(d.flatten(), 1 - FAR_QUANTILE)
    u = ((d - lo) / (hi - lo)).clamp_min(0)
    Y = (0.2126 * img[:, :1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:])
    return guided(Y, u, max(1, round(GF_RADIUS * max(H, W))), GF_EPS).clamp_min(0)


# --------------------------------------------------------------------------- blur
def coc(u: Tensor, uf: float, k: float, c0: float, rng: float) -> Tensor:
    """Blur disc radius (px) at inverse depth u: c0 k |u_f - u| / (u_f + (k-1) u), minus an in-focus
    band ``rng`` (in units of u_f), capped at LENS_CAP of the long edge (given through c0's scale)."""
    du = ((u - uf).abs() - rng * uf).clamp_min(0)
    return c0 * k * du / (uf + (k - 1) * u)


def pyramid(c: Tensor, levels: int) -> list[Tensor]:
    out = [c]
    for _ in range(levels - 1):
        out.append(F.avg_pool2d(out[-1], 2, ceil_mode=True))
    return out


def vogel(n: int) -> NDArray[np.float64]:
    k = np.arange(n) + 0.5
    r, a = np.sqrt(k / n), (np.arange(n)) * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def sample(t: Tensor, gx: Tensor, gy: Tensor) -> Tensor:
    """Bilinear read of t at pixel coordinates (gx, gy) of the level-0 frame (W0, H0 = gx/gy shape)."""
    H0, W0 = gx.shape[-2:]
    grid = torch.stack([gx / W0 * 2 - 1, gy / H0 * 2 - 1], -1)[None] if gx.dim() == 2 else torch.stack([gx / W0 * 2 - 1, gy / H0 * 2 - 1], -1)
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def lens_blur(c: Tensor, u: Tensor, uf: float, k: float, c0_frac: float, rng: float = 0.05,
              taps: int = LENS_TAPS, mip: bool = True) -> Tensor:
    """Telephoto depth of field of linear colour c (1, 3, H, W) with inverse depth u (1, 1, H, W).
    ``c0_frac`` is the as-shot blur at infinity, share of the long edge."""
    _, _, H, W = c.shape
    edge = max(H, W)
    cp = coc(u, uf, k, c0_frac * edge, rng).clamp_max(LENS_CAP * edge)
    rmax = float(cp.max())
    if rmax < 0.5:
        return c
    # gather radius: the largest disc within reach (tile max, then neighbour max)
    s = max(1, int(rmax // 8))
    tile = F.max_pool2d(cp, s, ceil_mode=True)
    n = math.ceil(rmax / s)
    R = F.max_pool2d(tile, 2 * n + 1, stride=1, padding=n)
    R = F.interpolate(R, scale_factor=s, mode="nearest")[..., :H, :W].clamp_min(0.5)
    spacing = R * math.sqrt(math.pi / taps)                 # one tap per pi R^2 / taps of disc area
    levels = max(1, int(math.log2(max(1.0, rmax * math.sqrt(math.pi / taps)))) + 2)
    pyr = pyramid(c, levels) if mip else [c]
    lod = torch.log2(spacing.clamp_min(1)).clamp(0, len(pyr) - 1) if mip else torch.zeros_like(R)
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5, torch.arange(W, dtype=torch.float32) + 0.5, indexing="ij")
    acc, wsum = c.clone(), torch.ones_like(cp)
    for ox, oy in vogel(taps):
        dist = math.hypot(ox, oy) * R
        gx, gy = xx + float(ox) * R[0, 0], yy + float(oy) * R[0, 0]
        cs = torch.zeros_like(c)
        for lv, t in enumerate(pyr):
            wl = (1 - (lod - lv).abs()).clamp_min(0)
            if float(wl.max()) > 0:
                cs = cs + wl * sample(t, gx, gy)
        us = sample(u, gx, gy)
        rs = coc(us, uf, k, c0_frac * edge, rng).clamp_max(LENS_CAP * edge)
        behind = (us < u).to(c)                              # farther than this pixel
        reach = behind * torch.minimum(rs, cp) + (1 - behind) * rs
        w = ((reach - dist) / spacing.clamp_min(1) + 0.5).clamp(0, 1)
        acc, wsum = acc + w * cs, wsum + w
    return acc / wsum


# --------------------------------------------------------------------------- compression
def push_pull(x: Tensor, w: Tensor) -> Tensor:
    """Fill x where the weight w (0-1) is low with a smooth interpolation of the rest (premultiplied
    pyramid: average down, then composite each level over the upsampled coarser one)."""
    xs, ws = [x * w], [w]
    while min(xs[-1].shape[-2:]) > 2:
        xs.append(F.avg_pool2d(xs[-1], 2, ceil_mode=True))
        ws.append(F.avg_pool2d(ws[-1], 2, ceil_mode=True))
    cur = xs[-1] / ws[-1].clamp_min(1e-6)
    for xl, wl in zip(reversed(xs[:-1]), reversed(ws[:-1])):
        up = F.interpolate(cur, size=xl.shape[-2:], mode="bilinear", align_corners=False)
        cur = xl + (1 - wl) * up
    return cur


def magnification(u: Tensor, uf: float, k: float) -> Tensor:
    x = uf / u.clamp_min(1e-4)
    return k * x / (x + k - 1)


@torch.no_grad()
def compress(c: Tensor, u: Tensor, uf: float, k: float) -> tuple[Tensor, Tensor, Tensor]:
    """Background enlarged as by a k-times pull-back; subject and nearer unchanged. Returns colour,
    inverse depth and the filled-in share of each pixel (1 = invented behind the subject)."""
    _, _, H, W = c.shape
    # the subject layer: everything nearer than SUBJECT_U * u_f (soft over 0.1 u_f below that); its own
    # magnification would be at most k x / (x + k - 1) at x = 1 / SUBJECT_U (1.10 at k = 1.3), so it stays put
    front = ((u - uf * (SUBJECT_U - 0.1)) / (0.1 * uf)).clamp(0, 1)
    back = 1 - front
    g = max(1, round(FILL_GROW * max(H, W)))
    keep = 1 - F.max_pool2d((front > 0).to(c), 2 * g + 1, stride=1, padding=g)
    cb, ub = push_pull(c, keep), push_pull(u, keep)
    hole = 1 - keep
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5, torch.arange(W, dtype=torch.float32) + 0.5, indexing="ij")
    qx, qy = xx - W / 2, yy - H / 2
    M = magnification(ub, uf, k)[0, 0]
    for _ in range(6):                                                    # p = q / M(u(p))
        px, py = qx / M, qy / M
        M = magnification(sample(ub, px + W / 2, py + H / 2), uf, k)[0, 0]
    gx, gy = qx / M + W / 2, qy / M + H / 2
    cw, uw, hw = sample(cb, gx, gy), sample(ub, gx, gy), sample(hole, gx, gy)
    return front * c + back * cw, front * u + back * uw, back * hw


# --------------------------------------------------------------------------- current editor blur
@torch.no_grad()
def current_blur(c: Tensor, near: Tensor, focus: float) -> Tensor:
    from photostyle.pipeline import lens_blur as LB
    return LB(c, near, {"lens_amount": 100, "lens_focus": focus, "lens_range": 20}, max(c.shape[-2:]))


# --------------------------------------------------------------------------- figures
def to_img(c: Tensor) -> Image.Image:
    return Image.fromarray((srgb_encode(c.clamp(0, 1))[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))


def depth_img(u: Tensor, fx: float, fy: float) -> Image.Image:
    v = (u / float(u.max())).clamp(0, 1)[0, 0].numpy()
    im = Image.fromarray((v * 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    x, y, r = fx * im.width, fy * im.height, max(6, im.width // 60)
    d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 60, 60), width=max(2, r // 3))
    return im


def sheet(rows: list[list[Image.Image]], labels: list[str], cell: int, out: Path) -> None:
    pad, top = 6, 26
    hs = [max(round(im.height * cell / im.width) for im in r) for r in rows]
    S = Image.new("RGB", (len(labels) * (cell + pad) + pad, top + sum(h + pad for h in hs)), "white")
    d = ImageDraw.Draw(S)
    for j, lab in enumerate(labels):
        d.text((pad + j * (cell + pad) + 4, 8), lab, fill="black")
    y = top
    for r, h in zip(rows, hs):
        for j, im in enumerate(r):
            S.paste(im.resize((cell, round(im.height * cell / im.width)), Image.Resampling.LANCZOS), (pad + j * (cell + pad), y))
        y += h + pad
    S.save(out, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c0", type=float, default=0.02, help="as-shot blur at infinity, share of the long edge")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rows, crows, log = [], [], []
    for rel, (fx, fy) in PHOTOS:
        name = Path(rel).parent.name if "examples" in rel else Path(rel).stem
        img = torch.from_numpy(np.asarray(Image.open(ROOT / "studio/web/public" / rel).convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None]
        _, _, H, W = img.shape
        u = inverse_depth(img)
        c = srgb_decode(img)
        x0, y0 = int(fx * W), int(fy * H)
        uf = max(U_MIN, float(u[0, 0, max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4].median()))
        near = (u / float(u.max())).clamp(0, 1)
        row = [to_img(c), depth_img(u, fx, fy), to_img(current_blur(c, near, float(near[0, 0, y0, x0])))]
        t1 = time.time()
        for k in (1, 2, 4, 6):
            row.append(to_img(lens_blur(c, u, uf, k, args.c0)))
        cc, uc, inv = compress(c, u, uf, 1.3)
        row.append(to_img(lens_blur(cc, uc, uf, 4, args.c0)))
        secs = (time.time() - t1) / 5
        rows.append(row)
        # compression on its own, with the invented band outlined in red
        ov = to_img(cc)
        m = (inv[0, 0] > 0.5).numpy()
        edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
        a = np.asarray(ov).copy()
        a[edge] = (255, 40, 40)
        crows.append([to_img(c), to_img(cc), Image.fromarray(a)])
        log.append({"photo": rel, "focus_u": round(uf, 3), "invented_share": round(float((inv > 0.5).float().mean()), 3),
                    "seconds_per_render": round(secs, 1)})
        print(log[-1], flush=True)
    sheet(rows, ["Original", "Inverse depth, focus", "Current blur (100)", "Telephoto k=1", "k=2", "k=4", "k=6",
                 "k=4 + compression 1.3x"], 300, args.out / "telephoto_grid.jpg")
    sheet(crows, ["Original", "Compression 1.3x (no blur)", "Invented background outlined"], 520, args.out / "compression.jpg")

    # checks: identity, the physical limits of the blur formula, and the pre-shrunk sampling against a dense gather
    img = torch.from_numpy(np.asarray(Image.open(ROOT / "studio/web/public" / PHOTOS[0][0]).convert("RGB").resize((600, 400)), np.float32) / 255).permute(2, 0, 1)[None]
    c, u = srgb_decode(img), inverse_depth(img)
    uf = max(U_MIN, float(u[0, 0, 168, 258]))
    checks = {
        "c0 = 0 is the identity (max abs)": float((lens_blur(c, u, uf, 4, 0.0) - c).abs().max()),
        "flat depth at the focus is the identity (max abs)": float((lens_blur(c, torch.full_like(u, uf), uf, 4, args.c0) - c).abs().max()),
        "k = 1: c(0) / c0 (expect 1)": float(coc(torch.zeros(1), 0.5, 1, 1.0, 0)[0]),
        "k = 4: c(0) / c0 (expect 4)": float(coc(torch.zeros(1), 0.5, 4, 1.0, 0)[0]),
        "near the focus, k = 6 over k = 1 (expect ~1)": float(coc(torch.tensor([0.49]), 0.5, 6, 1.0, 0)[0] / coc(torch.tensor([0.49]), 0.5, 1, 1.0, 0)[0]),
    }
    ref = lens_blur(c, u, uf, 4, args.c0, taps=768, mip=False)
    for name, out in (("48 taps, pre-shrunk", lens_blur(c, u, uf, 4, args.c0)), ("48 taps, full-size", lens_blur(c, u, uf, 4, args.c0, mip=False))):
        a, b = (srgb_encode(t.clamp(0, 1))[0].permute(1, 2, 0).numpy() for t in (out, ref))
        checks[f"{name} vs 768 taps: mean dE00"] = float(ciede2000(srgb_to_lab(a.astype(np.float64)), srgb_to_lab(b.astype(np.float64))).mean())
    for kk, v in checks.items():
        print(f"{kk}: {v:.4g}")
    out = {"photos": log, "checks": checks, "c0": args.c0, "runtime_s": round(time.time() - t0, 1)}
    (args.out / "telephoto_proto.json").write_text(json.dumps(out, indent=1))
    print(f"{out['runtime_s']} s")


if __name__ == "__main__":
    main()
