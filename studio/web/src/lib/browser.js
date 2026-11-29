// Browser-only backend (GitHub Pages build): the photostyle predictor, ported.
//   descriptor = 3 x 256 per-channel CDFs of the 512 px proxy + ResNet-18 pooled features
//                (proxy resized to a 224 px short side), as photostyle.features.FeatureExtractor;
//   head       = the style's MLP (Linear -> LayerNorm -> GELU -> Linear, shrinkage), in JS;
//   ood        = RMS z-score against the style's training features / its 95th percentile.
// Models come from tools/export_web.py. Photos stay in memory on this device.
import * as ort from "onnxruntime-web/wasm";
import { downloadBlob } from "./api.js";
import { bakeCube, bitmapSource, CANVAS_AREA_LIMIT, needsTiles, outputSize, renderPixels, renderTiled } from "./pipeline.js";
import { encode8, encodePNG16, encodeTIFF16, lightroomXMP } from "./export.js";
import { decodeRaw, displayCanvas, isRaw, linearRGBA, rawSource } from "./raw.js";
import * as store from "./store.js";

const BASE = import.meta.env.BASE_URL;
ort.env.wasm.numThreads = 1;              // GitHub Pages is not cross-origin isolated

const PREDICT_EDGE = 512, SHORT_SIDE = 224, PREVIEW_EDGE = 1600, THUMB_EDGE = 320;

const bytes = (b64) => {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return u;
};
function half(h) {                              // IEEE 754 binary16 -> number
  const e = (h >> 10) & 31, f = h & 1023, sg = h >> 15 ? -1 : 1;
  if (e === 0) return sg * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : sg * Infinity;
  return sg * 2 ** (e - 15) * (1 + f / 1024);
}
let DTYPE = "float32";
const f32 = (b64) => {
  const u = bytes(b64);
  if (DTYPE !== "float16") return new Float32Array(u.buffer);
  const h = new Uint16Array(u.buffer), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) out[i] = half(h[i]);
  return out;
};

let session = null, modelReady = null, styles = [], models = {}, depthSession = null, segSession = null;
// Learned masks (Phase 23 task 31): SegFormer-B0 fine-tuned on ADE20K (150 scene classes), ONNX
// export by Xenova; 15 MB fp32, downloaded once on first use. Weights: NVIDIA Source Code License
// (non-commercial research use). Preprocessing as its preprocessor_config.json: 512 x 512, ImageNet
// mean and standard deviation; the output is class logits at 1/4 resolution (128 x 128).
const SEG_URL = "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/main/onnx/model.onnx";
const SEG_EDGE = 512;
/** ADE20K class ids (config.json id2label) behind each learned mask. */
export const SEG_CLASSES = { sky: [2], subject: [12] };      // 2 sky, 12 person
const DEPTH_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx";
const DEPTH_EDGE = 518;                          // the model's native input (37 x 14 px patches)
const HEAD_KEYS = ["mu", "sigma", "w1", "b1", "ln_w", "ln_b", "w2", "b2", "theta_mean"];
const decodeHead = (h) => ({ ...h, ...Object.fromEntries(HEAD_KEYS.map((k) => [k, f32(h[k])])) });
const photos = new Map();
let seq = 0;

async function fetchProgress(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = Number(r.headers.get("content-length")) || 0, reader = r.body.getReader(), parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); loaded += value.length; onProgress?.(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function canvasOf(src, w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
  x.drawImage(src, 0, 0, w, h);
  return c;
}
const fit = (w, h, edge) => { const s = Math.min(1, edge / Math.max(w, h)); return [Math.round(w * s), Math.round(h * s)]; };
const toURL = (c, q = 0.92) => new Promise((res) => c.toBlob((b) => res(URL.createObjectURL(b)), "image/jpeg", q));

function features(p) {
  p.featP ??= computeFeatures(p);
  return p.featP;
}

async function computeFeatures(p) {
  await modelReady;
  const [pw, ph] = fit(p.bitmap.width, p.bitmap.height, PREDICT_EDGE);
  const proxy = canvasOf(p.bitmap, pw, ph);
  const px = proxy.getContext("2d").getImageData(0, 0, pw, ph).data;
  const f = new Float32Array(1280), n = pw * ph;
  for (let c = 0; c < 3; c++) {                     // torch.histc(bins=256, 0..1), then cumsum / N
    const h = new Float64Array(256);
    for (let i = c; i < px.length; i += 4) h[Math.min(255, Math.floor((px[i] * 256) / 255))]++;
    let acc = 0;
    for (let b = 0; b < 256; b++) { acc += h[b]; f[c * 256 + b] = acc / n; }
  }
  const s = SHORT_SIDE / Math.min(pw, ph), rw = Math.max(1, Math.round(pw * s)), rh = Math.max(1, Math.round(ph * s));
  const small = canvasOf(proxy, rw, rh).getContext("2d").getImageData(0, 0, rw, rh).data;
  const x = new Float32Array(3 * rw * rh);
  for (let i = 0, j = 0; j < rw * rh; i += 4, j++) {
    x[j] = small[i] / 255; x[rw * rh + j] = small[i + 1] / 255; x[2 * rw * rh + j] = small[i + 2] / 255;
  }
  const out = await session.run({ x: new ort.Tensor("float32", x, [1, 3, rh, rw]) });
  f.set(out.f.data, 768);
  return f;
}

function erf(x) {                                   // Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

function head(st, f, withOod = true) {
  const H = st.head, D = f.length, z = new Float32Array(D);
  for (let i = 0; i < D; i++) z[i] = (f[i] - H.mu[i]) / H.sigma[i];
  const h = new Float64Array(H.hidden);
  for (let j = 0; j < H.hidden; j++) {
    let a = H.b1[j];
    const row = j * D;
    for (let i = 0; i < D; i++) a += H.w1[row + i] * z[i];
    h[j] = a;
  }
  let m = 0, v = 0;
  for (const a of h) m += a / H.hidden;
  for (const a of h) v += (a - m) ** 2 / H.hidden;
  for (let j = 0; j < H.hidden; j++) {
    const y = ((h[j] - m) / Math.sqrt(v + 1e-5)) * H.ln_w[j] + H.ln_b[j];
    h[j] = 0.5 * y * (1 + erf(y / Math.SQRT2));
  }
  const theta = [];
  for (let k = 0; k < H.out; k++) {
    let a = H.b2[k];
    for (let j = 0; j < H.hidden; j++) a += H.w2[k * H.hidden + j] * h[j];
    theta.push(H.theta_mean[k] + H.alpha * (a - H.theta_mean[k]));
  }
  if (!withOod || !st.ood) return { theta, ood: 0 };
  let zz = 0;
  for (let i = 0; i < D; i++) zz += ((f[i] - st.ood.mean[i]) / st.ood.std[i]) ** 2;
  return { theta, ood: Math.sqrt(zz / D) / st.ood.ref };
}

export const browser = {
  kind: "browser",
  caps: { scene: false, batch: false, create: false, remember: false, persist: true, depth: true, seg: true },
  formats: [["jpg", "JPEG"], ["png", "PNG"], ["png16", "PNG 16-bit"], ["tif16", "TIFF 16-bit"], ["cube", ".cube LUT"],
            ["xmp", "Lightroom preset"], ["json", "Settings (JSON)"]],
  accept: "image/*",
  async init(onModel) {
    const data = await (await fetch(`${BASE}models/styles.json`)).json();
    DTYPE = data.dtype || "float32";
    // version 3: tutorial looks are slider settings (no head); others keep a head (A6.4)
    styles = data.styles.map((s) => (s.head ? { ...s, head: decodeHead(s.head), ood: { mean: f32(s.ood.mean), std: f32(s.ood.std), ref: s.ood.ref } } : s));
    models = Object.fromEntries(Object.entries(data.models || {}).map(([k, m]) => [k, { ...m, head: decodeHead(m.head) }]));
    this.caps = { ...this.caps, auto: !!models.auto_c };
    modelReady = (async () => {
      const bytes = await fetchProgress(`${BASE}models/rn18.onnx`, (l, t) => onModel?.({ loaded: l, total: t, ready: false }));
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      onModel?.({ loaded: bytes.length, total: bytes.length, ready: true });
    })();
    modelReady.catch((e) => onModel?.({ error: String(e) }));
  },
  styles: async () => styles.map((s) => ({ ...s.card, attribution: s.attribution })),
  photos: async () => [...photos.values()].map(({ id, name }) => ({ id, name })),
  /** Photos kept from earlier visits (IndexedDB, this device only). */
  async restore() {
    const kept = await store.loadPhotos();
    if (kept.length) await this.upload(kept.map((r) => new File([r.blob], r.name, { type: r.blob.type })), { ids: kept.map((r) => r.id), keep: false });
    return kept.length;
  },
  async remove(id) { photos.delete(id); await store.deletePhoto(id); },
  async upload(files, { ids = null, keep = true } = {}) {
    const added = [];
    for (const [k, file] of [...files].entries()) {
      let bitmap, raw = null, lin = null;
      try {
        if (isRaw(file)) {                       // raw: linear Rec. 2020 float preview, full data kept for export
          raw = await decodeRaw(file);
          lin = linearRGBA(raw);
          bitmap = displayCanvas(lin);
        } else bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch (e) { console.warn(`${file.name}: ${e}`); continue; }
      const id = ids?.[k] ?? `p${++seq}`;
      const num = Number(String(id).slice(1)); if (Number.isFinite(num)) seq = Math.max(seq, num);
      if (keep) store.savePhoto(id, file.name, file, Date.now() + k);
      const preview = await toURL(canvasOf(bitmap, ...fit(bitmap.width, bitmap.height, PREVIEW_EDGE)));
      const thumb = await toURL(canvasOf(bitmap, ...fit(bitmap.width, bitmap.height, THUMB_EDGE)), 0.85);
      photos.set(id, { id, name: file.name, bitmap, preview, thumb, featP: null, raw, lin, exif: raw ? null : await readExif(file) });
      added.push({ id, name: file.name, raw: !!raw });
    }
    return added;
  },
  async addSample(s) {
    const blob = await (await fetch(`${BASE}samples/${s.file}`)).blob();
    return this.upload([new File([blob], s.file, { type: "image/jpeg" })]);
  },
  photoURL: (id, edge) => (edge <= THUMB_EDGE ? photos.get(id)?.thumb : photos.get(id)?.preview),
  /** The texture source for editing: linear float data for raw files, else null (use the preview). */
  source: (id) => photos.get(id)?.lin ?? null,
  isRaw: (id) => !!photos.get(id)?.raw,
  /** Full-resolution size, for pixel-sized effects in the preview. */
  fullSize: (id) => { const p = photos.get(id); return p?.raw ? [p.raw.width, p.raw.height] : [p?.bitmap.width, p?.bitmap.height]; },
  async predict(id, style) {
    const p = photos.get(id), st = styles.find((s) => s.card.name === style);
    // Expert styles: a slider model predicts the look's settings for this photo; from there on the
    // look is an ordinary slider look.
    if (st.card.kind === "model") return { style, kind: "sliders", sliders: await this.sliders(id, st.card.model),
                                           strength: st.card.default_strength ?? 1, version: 3 };
    if (!st.head) return { style, kind: "sliders", sliders: st.sliders, strength: st.card.default_strength ?? 1, version: 3 };
    const { theta, ood } = head(st, await features(p));
    return { style, renderer: st.card.renderer, knots: st.card.knots, theta,
             strength: st.card.default_strength ?? 1, ood_score: ood, version: 1 };
  },
  /** Relative depth of a photo (1 = nearest), from Depth Anything V2 Small (Apache-2.0, 27 MB
   * quantised ONNX, downloaded once on first use and cached by the browser). */
  async depth(id, onProgress) {
    const p = photos.get(id);
    if (p.depth) return p.depth;
    depthSession ??= (async () => {
      const bytes = await fetchProgress(DEPTH_URL, (l, t) => onProgress?.(l, t));
      return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    })();
    const sess = await depthSession, N = DEPTH_EDGE;
    const c = canvasOf(p.bitmap, N, N), d = c.getContext("2d").getImageData(0, 0, N, N).data, x = new Float32Array(3 * N * N);
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    for (let i = 0; i < N * N; i++) for (let k = 0; k < 3; k++) x[k * N * N + i] = (d[4 * i + k] / 255 - mean[k]) / std[k];
    const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, N, N]) });
    const y = out[sess.outputNames[0]].data;
    let lo = Infinity, hi = -Infinity;
    for (const v of y) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const data = Float32Array.from(y, (v) => (v - lo) / Math.max(hi - lo, 1e-6));
    p.depth = { data, width: N, height: N };
    return p.depth;
  },
  /** Probability of a learned-mask class (SEG_CLASSES) at each pixel of a photo: {data, width,
   * height} at the model's 128 x 128 output, top row first. Logits are cached per photo. */
  async segment(id, kind, onProgress) {
    const p = photos.get(id);
    if (!p.seg) {
      segSession ??= (async () => {
        const bytes = await fetchProgress(SEG_URL, (l, t) => onProgress?.(l, t));
        return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      })();
      const sess = await segSession, N = SEG_EDGE;
      const d = canvasOf(p.bitmap, N, N).getContext("2d").getImageData(0, 0, N, N).data, x = new Float32Array(3 * N * N);
      const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
      for (let i = 0; i < N * N; i++) for (let k = 0; k < 3; k++) x[k * N * N + i] = (d[4 * i + k] / 255 - mean[k]) / std[k];
      const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, N, N]) });
      const t = out[sess.outputNames[0]];
      p.seg = { data: t.data, C: t.dims[1], H: t.dims[2], W: t.dims[3] };
    }
    const { data, C, H, W } = p.seg, n = H * W, prob = new Float32Array(n), want = SEG_CLASSES[kind];
    for (let i = 0; i < n; i++) {                   // softmax over the classes, summed over the wanted ones
      let mx = -Infinity;
      for (let c = 0; c < C; c++) mx = Math.max(mx, data[c * n + i]);
      let z = 0, w = 0;
      for (let c = 0; c < C; c++) { const e = Math.exp(data[c * n + i] - mx); z += e; if (want.includes(c)) w += e; }
      prob[i] = w / z;
    }
    return { data: prob, width: W, height: H };
  },
  /** A slider model's prediction for a photo: {slider: value} (the base correction is "auto_c"). */
  /** Slider predictions of a model for a photo. A conditioned model (one input more than the 1280-D
   * descriptor: Auto-correct "auto_cp") takes ``flags`` appended, e.g. [1] for a portrait. */
  async sliders(id, model = "auto_c", flags = []) {
    const m = models[model]; if (!m) return null;
    const f = await features(photos.get(id)), extra = m.head.mu.length - f.length;
    const x = extra > 0 ? Float32Array.from([...f, ...Array.from({ length: extra }, (_, i) => flags[i] ?? 0)]) : f;
    const { theta } = head({ head: m.head, ood: null }, x, false);
    const out = {};
    m.names.forEach((n, i) => { const v = theta[i] * m.units[i]; if (Math.abs(v) > 1e-3) out[n] = v; });
    return out;
  },
  async export(id, params, eff, opts) {
    const { fmt = "jpg", quality = 92, edge = 0, space = "srgb", metadata = true, share = false } = opts;
    const save = (blob, name) => (share && navigator.canShare?.({ files: [new File([blob], name, { type: blob.type })] })
      ? navigator.share({ files: [new File([blob], name, { type: blob.type })] }) : saveFile(blob, name));
    const p = photos.get(id), stem = `${p.name.replace(/\.[^.]+$/, "")}${params.style ? "_" + params.style : "_edit"}`;
    if (fmt === "cube") return save(new Blob([bakeCube(eff, 33, `Irodori ${params.style ?? "edit"}`)], { type: "text/plain" }), `${stem}.cube`);
    if (fmt === "json") return save(new Blob([JSON.stringify(params, null, 1)], { type: "application/json" }), `${stem}.json`);
    if (fmt === "xmp") return save(new Blob([lightroomXMP(eff.p, stem)], { type: "application/rdf+xml" }), `${stem}.xmp`);
    const [W, H] = this.fullSize(id), float = fmt === "png16" || fmt === "tif16";
    let [w, h] = outputSize(W, H, eff.p?.crop);
    if (edge && Math.max(w, h) > edge) { const s = edge / Math.max(w, h); w = Math.round(w * s); h = Math.round(h * s); }
    // large photos (a 48 MP iPhone ProRAW, say) are rendered in tiles: beyond the canvas area or GPU
    // texture limit, one full-size render would fail or exhaust a phone's memory (pipeline.renderTiled)
    const tiled = opts.tile || needsTiles(W, H, w, h, maxTexture());
    let note = null, sp = space;
    if (!float && sp === "p3" && w * h > CANVAS_AREA_LIMIT) { sp = "srgb"; note = "Exported in sRGB: Display P3 JPEG and PNG are limited to 16.7 megapixels here; use PNG 16-bit for P3 at full size."; }
    const px = tiled
      ? renderTiled(p.raw ? rawSource(p.raw) : bitmapSource(p.bitmap), eff, { edge, space: sp, float, fullEdge: Math.max(W, H), tile: opts.tile || undefined })
      : renderPixels(p.raw ? (lim) => linearRGBA(p.raw, lim) : p.bitmap, eff, { edge, space: sp, float, fullEdge: Math.max(W, H) });
    if (fmt === "png16") await save(await encodePNG16(px, sp), `${stem}.png`);
    else if (fmt === "tif16") await save(encodeTIFF16(px), `${stem}.tif`);
    else {
      const type = fmt === "png" ? "image/png" : "image/jpeg";
      await save(await encode8(px, { type, quality: quality / 100, space: sp, exif: metadata ? p.exif : null }), `${stem}.${fmt === "png" ? "png" : "jpg"}`);
    }
    return note;
  },
};

let maxTex = 0;
/** The GPU's texture size limit (asked once). */
function maxTexture() {
  if (!maxTex) {
    const gl = document.createElement("canvas").getContext("webgl2");
    maxTex = gl ? gl.getParameter(gl.MAX_TEXTURE_SIZE) : 4096;
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
  return maxTex;
}

function saveFile(blob, name) {
  return downloadBlob({ headers: new Headers({ "content-disposition": `attachment; filename="${name}"` }), blob: async () => blob }, name);
}

/** The EXIF (APP1) segment of a JPEG, or null: copied into exported JPEGs. */
async function readExif(file) {
  if (!/jpe?g$/i.test(file.type || file.name)) return null;
  const b = new Uint8Array(await file.slice(0, 256 * 1024).arrayBuffer());
  if (b[0] !== 0xff || b[1] !== 0xd8) return null;
  for (let i = 2; i + 4 < b.length;) {
    if (b[i] !== 0xff) return null;
    const m = b[i + 1], len = (b[i + 2] << 8) | b[i + 3];
    if (m === 0xe1 && String.fromCharCode(...b.slice(i + 4, i + 8)) === "Exif") return b.slice(i, i + 2 + len);
    if (m === 0xda) return null;
    i += 2 + len;
  }
  return null;
}
