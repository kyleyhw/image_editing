"""A7: the lens (telephoto, compression, tilt, band) in the built editor, on real photos.

The Pages build is served locally and driven in headless Chromium (WebGL2 on SwiftShader). For each
photo the depth model runs in the page, the focus is picked at a given point, and the editor renders
the lens presets: Telephoto portrait, the same with Compression 100, Miniature (tilted plane) and the
Miniature band. The editor's preview canvas is saved for each, into a figure for review. Then the
export path: a one-pass JPEG and a tiled JPEG (256 px tiles, forced) of the telephoto + compression
setting, which must agree. Reported: render time per setting, the tiled-export difference, page errors.

    uv run python tools/check_lens.py --out <dir>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import Page

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.check_editor import CHROMIUM, serve  # noqa: E402

EX = ROOT / "studio/web/public"
# (photo, focus point as source uv): a portrait against trees and buildings, a path, a village
PHOTOS = [("examples/portra_400/before.jpg", (0.53, 0.37)), ("../../../tests/fixtures/samples/forest-path.jpg", (0.36, 0.75)),
          ("examples/winter/before.jpg", (0.63, 0.67))]
SETTINGS = [("Telephoto portrait", "telephoto", {}), ("+ Compression 100", "telephoto", {"lens_compress": 100}),
            ("Miniature (tilt)", "miniature", {}), ("Miniature band", "band", {})]


def canvas_png(pg: Page) -> Image.Image:
    url = pg.evaluate("() => window.__studio.main.canvas.toDataURL('image/png')")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8815)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    serve(args.port)
    from playwright.sync_api import sync_playwright
    rows: list[list[Image.Image]] = []
    log: list[dict] = []
    res: dict = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if Path(CHROMIUM).exists() else None,
                               args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        ctx = b.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        pg = ctx.new_page()
        errs: list[str] = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
        pg.goto(f"http://127.0.0.1:{args.port}/image_editing/")
        pg.wait_for_function("window.__studio && window.__studio.S.model.ready", timeout=180_000)
        for k, (rel, (fx, fy)) in enumerate(PHOTOS):
            n0 = pg.evaluate("() => window.__studio.S.photos.length")
            pg.set_input_files("#upload", str(EX / rel))
            pg.wait_for_function(f"window.__studio.S.photos.length > {n0}", timeout=120_000)
            pg.wait_for_timeout(1500)
            # the lens alone: no look, the "after" view (not the split comparison)
            pg.evaluate("() => { window.__studio.setStyle(null); window.__studio.S.mode = 'after'; }")
            pg.wait_for_timeout(800)
            pg.evaluate("() => { window.__studio.render(); const g = window.__studio.main.gl; g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array(4)); }")
            row = [canvas_png(pg)]
            pg.evaluate("() => window.__studio.estimateDepth()")
            pg.wait_for_function("window.__studio.S.depth.ready || window.__studio.S.depth.error", timeout=300_000)
            if pg.evaluate("() => window.__studio.S.depth.error"):
                raise SystemExit("depth: " + pg.evaluate("() => window.__studio.S.depth.error"))
            pg.evaluate(f"() => window.__studio.focusAt({fx}, {fy})")
            for label, preset, extra in SETTINGS:
                pg.evaluate(f"() => window.__studio.lensPreset('{preset}')")
                for key, v in extra.items():
                    pg.evaluate(f"() => {{ window.__studio.setSlider('{key}', {v}); window.__studio.commit(); }}")
                t1 = time.time()
                pg.evaluate("() => window.__studio.render()")
                pg.evaluate("() => { const g = window.__studio.main.gl; const px = new Uint8Array(4); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); }")
                secs = time.time() - t1
                pg.wait_for_timeout(300)
                row.append(canvas_png(pg))
                log.append({"photo": rel, "setting": label, "render_s": round(secs, 2),
                            "focus": pg.evaluate("() => window.__studio.S.p.lens_focus")})
                print(log[-1], flush=True)
            rows.append(row)
            if k == 0:
                # export: one pass against tiles, telephoto + compression
                pg.evaluate("() => window.__studio.lensPreset('telephoto')")
                pg.evaluate("() => { window.__studio.setSlider('lens_compress', 100); window.__studio.commit(); }")
                outs = {}
                for name, opts in (("one", "{ fmt: 'jpg' }"), ("tiled", "{ fmt: 'jpg', tile: 256 }")):
                    with pg.expect_download(timeout=300_000) as dl:
                        pg.evaluate(f"() => window.__studio.exportCurrent({opts})")
                    f = args.out / f"lens_{name}.jpg"
                    dl.value.save_as(f)
                    outs[name] = np.asarray(Image.open(f).convert("RGB"), np.float64)
                same = outs["one"].shape == outs["tiled"].shape
                d = np.abs(outs["one"] - outs["tiled"]) if same else None
                res["tiled_same_size"] = same
                res["tiled_mean_diff"] = round(float(d.mean()), 3) if d is not None else None
                res["tiled_p99_diff"] = round(float(np.percentile(d, 99)), 1) if d is not None else None
                print(res, flush=True)
        b.close()
    labels = ["Original"] + [s[0] for s in SETTINGS]
    cell, pad, top = 320, 6, 24
    hs = [round(r[0].height * cell / r[0].width) for r in rows]
    S = Image.new("RGB", (len(labels) * (cell + pad) + pad, top + sum(h + pad for h in hs)), "white")
    d = ImageDraw.Draw(S)
    for j, lab in enumerate(labels):
        d.text((pad + j * (cell + pad) + 4, 7), lab, fill="black")
    y = top
    for r, h in zip(rows, hs):
        for j, im in enumerate(r):
            S.paste(im.resize((cell, h), Image.Resampling.LANCZOS), (pad + j * (cell + pad), y))
        y += h + pad
    S.save(args.out / "lens_editor.jpg", quality=88)
    out = {"renders": log, **res, "page_errors": errs, "runtime_s": round(time.time() - t0, 1)}
    (ROOT / "tests/reports/a7_lens_editor.json").write_text(json.dumps(out, indent=1))
    print(f"page errors: {errs or 'none'}; {out['runtime_s']} s")


if __name__ == "__main__":
    main()
