"""Share of each photo covered by people, as the editor's Subject mask sees it.

SegFormer-B0 fine-tuned on ADE20K (nvidia/segformer-b0-finetuned-ade-512-512, the model the editor
runs in the browser as Xenova's ONNX export), with the browser's preprocessing: the photo stretched
to 512 x 512, ImageNet normalisation; the share is the mean softmax probability of ADE20K class 12
("person") over the 128 x 128 output. Used to set the portrait flag of the conditioned Auto-correct
model the way the editor would.

    uv run python tools/person_share.py --split-root data/fivek --split test --expert c --out data/person_fivek_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.train_auto import DATA, split_files  # noqa: E402

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
PERSON = 12          # ADE20K "person" (as SEG_CLASSES.subject in studio/web/src/lib/browser.js)
EDGE = 512           # the model's input, as SEG_EDGE in the browser


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", type=Path, default=DATA)
    ap.add_argument("--split", default="test")
    ap.add_argument("--expert", default="c")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID, cache_dir=str(ROOT / "data/cache/hf_models")).eval()
    files = split_files(args.split, args.expert, None, args.split_root)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    shares: dict[str, float] = {}
    for i in range(0, len(files), 16):
        batch = [np.asarray(Image.open(f).convert("RGB").resize((EDGE, EDGE), Image.Resampling.BILINEAR), np.float32) / 255
                 for f in files[i:i + 16]]
        x = (torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2) - mean) / std
        with torch.no_grad():
            p = model(pixel_values=x).logits.softmax(1)[:, PERSON]
        for f, v in zip(files[i:i + 16], p.mean((1, 2)).tolist()):
            shares[f.stem] = round(float(v), 4)
        if i % 400 == 0:
            print(f"{i}/{len(files)}", flush=True)
    args.out.write_text(json.dumps({"model": MODEL_ID, "split": f"{args.split_root}/{args.split}", "expert": args.expert,
                                    "order": [f.stem for f in files], "share": shares, "runtime_s": round(time.time() - t0, 1)}))
    v = np.array(list(shares.values()))
    print(f"{len(v)} photos; share > 0.05: {(v > 0.05).mean():.3f}, > 0.10: {(v > 0.10).mean():.3f}, median {np.median(v):.3f}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
