"""Score slider models (Auto-correct, expert styles) on a cached test split, in chunks.

tools/train_auto.py scores the extra (PPR10K) test split while the training pairs are still in
memory; on 15 GB that was killed after the 2,286 test pairs were cached. This loads only a cached
test split (data/cache/pairs_*.pt from train_auto.py) and scores each model, and the unedited
photo, in chunks of CHUNK.

    uv run python tools/score_auto.py --pairs data/cache/pairs_ppr10k_split_test_a_128_2286.pt \
        --models data/models_tmp photostyle/models/auto_c.pt --out tests/reports/phase21_auto_cp_ppr10k.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from photostyle import auto as A  # noqa: E402
from photostyle import pipeline as P  # noqa: E402
from photostyle.colour_diff import ciede2000, srgb_to_lab  # noqa: E402

CHUNK = 128          # pairs per chunk: 128 x 3 x 128 x 96 doubles and their Lab copies stay under 1 GB
SEED = 20261128      # bootstrap resampling, fixed so the intervals are the same on every run
BOOT = 2000          # bootstrap resamples: the 2.5/97.5 percentiles are stable to about 1 % at this count
TAU = 0.10           # portrait flag when people cover at least 10 % of the frame (27 % of the FiveK test photos)


def chunk_scores(out: torch.Tensor, y: torch.Tensor) -> tuple[list[float], list[float], list[float]]:
    a = out.clamp(0, 1).permute(0, 2, 3, 1).double().numpy()
    b = y.clamp(0, 1).permute(0, 2, 3, 1).double().numpy()
    de = ciede2000(srgb_to_lab(a), srgb_to_lab(b)).reshape(len(a), -1).mean(1)
    ps = [A.psnr(o, t) for o, t in zip(out, y)]
    dk = (A.oklab_distance(out, y) * 100).reshape(len(a), -1).mean(1)       # per-pixel distance, x 100 as train_auto
    return list(map(float, ps)), list(map(float, de)), [float(v) for v in dk]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flag", type=float, default=None, help="portrait flag for conditioned models (1281 inputs): a constant")
    ap.add_argument("--person", type=Path, default=None, help="or from tools/person_share.py output: flag = share >= --tau")
    ap.add_argument("--tau", type=float, default=TAU)
    args = ap.parse_args()
    t0 = time.time()
    d = torch.load(args.pairs)
    x, y, f = d["x"], d["y"], d["f"]
    res: dict = {"pairs": str(args.pairs), "n": len(x)}
    if args.person is not None:                # per photo, in the cached pairs' order (sorted file stems)
        pj = json.loads(args.person.read_text())
        if len(pj["order"]) != len(x):
            raise SystemExit(f"{args.person}: {len(pj['order'])} photos, the pairs have {len(x)}")
        fl = torch.tensor([float(pj["share"][k] >= args.tau) for k in pj["order"]])
        res["flag"] = f"person share >= {args.tau}: {float(fl.mean()):.3f} of photos"
    else:
        fl = torch.full((len(x),), float(args.flag if args.flag is not None else 0.0))
        res["flag"] = f"constant {args.flag}"
    print(res["flag"], flush=True)
    fc = torch.cat([f, fl[:, None].to(f.dtype)], 1)
    per: dict[str, dict[str, NDArray[np.float64]]] = {}
    for name, model in [("identity", None)] + [(str(m), A.SliderModel.load(m)) for m in args.models]:
        ps, de, dk = [], [], []
        s = (model.predict(fc if int(model.head.mu.numel()) == f.shape[1] + 1 else f) if model is not None
             else torch.empty(0))
        for i in range(0, len(x), CHUNK):
            xi, yi = x[i:i + CHUNK], y[i:i + CHUNK]
            with torch.no_grad():
                out = xi if model is None else P.render(xi, A.to_params(s[i:i + CHUNK], model.names))
            a, b, c = chunk_scores(out, yi)
            ps += a
            de += b
            dk += c
        per[name] = {"psnr": np.array(ps), "de00": np.array(de)}
        res[name] = {"psnr": float(np.mean(ps)), "de00": float(np.mean(de)), "dok": float(np.mean(dk))}
        print(name, res[name], flush=True)
    # paired difference, first model minus each other model, per photo: mean and a 95 % bootstrap interval
    rng = np.random.default_rng(SEED)
    first = str(args.models[0])
    for other in [str(m) for m in args.models[1:]] + ["identity"]:
        for k in ("psnr", "de00"):
            dlt = per[first][k] - per[other][k]
            boots = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(BOOT)])
            res[f"diff_{k}: {first} - {other}"] = {"mean": float(dlt.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                                   "share_better": float((dlt > 0).mean() if k == "psnr" else (dlt < 0).mean())}
            print(f"{k}: {first} - {other}", res[f"diff_{k}: {first} - {other}"], flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
