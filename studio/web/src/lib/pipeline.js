// Irodori's image pipeline in WebGL2: a port of photostyle/pipeline.py (the reference), tested
// against it by tools/check_pipeline.py. Every constant comes from pipeline_spec.json, written by
// `python -m photostyle.pipeline`. One fragment shader does the whole pipeline per pixel in 32-bit
// float; the only 8-bit steps are the input texture and the canvas, and the output is dithered.
//
//   geometry -> [legacy look] -> linear Rec. 2020 -> white balance -> exposure -> tone (luminance,
//   hue-preserving) -> point curves -> colour in Oklab -> vignette -> sRGB, gamut clip, encode.
import SPEC from "./pipeline_spec.json";

export { SPEC };
export const SLIDERS = SPEC.sliders;
export const DEFAULTS = Object.fromEntries(SLIDERS.map((s) => [s.name, s.default]));
export const BANDS = SPEC.bands;
const K = SPEC.k;
const CURVE_PTS = 16;                          // maximum points per point curve (uniform budget)

// ------------------------------------------------------------------ CPU side: sliders -> uniforms
const get = (p, k) => (p?.[k] ?? DEFAULTS[k] ?? 0);

function mat3(a) { return [a.slice(0, 3), a.slice(3, 6), a.slice(6, 9)]; }
const M = Object.fromEntries(Object.entries(SPEC.m).map(([k, v]) => [k, v.length === 9 ? mat3(v) : v]));
const mulv = (m, v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

function planckXY(kelvin) {                    // Kim et al. 2002, as pipeline.planck_xy
  const t = Math.min(25000, Math.max(1667, kelvin)), i = 1e3 / t;
  const x = t <= 4000 ? -0.2661239 * i ** 3 - 0.2343589 * i ** 2 + 0.8776956 * i + 0.17991
                      : -3.0258469 * i ** 3 + 2.1070379 * i ** 2 + 0.2226347 * i + 0.24039;
  const y = t <= 2222 ? -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683
          : t <= 4000 ? -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
                      : 3.081758 * x ** 3 - 5.8733867 * x ** 2 + 3.75112997 * x - 0.37001483;
  return [x, y];
}
const XYZ_TO_W = (() => {                       // inverse of w_to_xyz
  const a = M.w_to_xyz, [[p, q, r], [s, t, u], [v, w, x]] = a;
  const det = p * (t * x - u * w) - q * (s * x - u * v) + r * (s * w - t * v);
  return [[(t * x - u * w) / det, (r * w - q * x) / det, (q * u - r * t) / det],
          [(u * v - s * x) / det, (p * x - r * v) / det, (r * s - p * u) / det],
          [(s * w - t * v) / det, (q * v - p * w) / det, (p * t - q * s) / det]];
})();
function whiteW(kelvin) { const [x, y] = planckXY(kelvin); return mulv(XYZ_TO_W, [x / y, 1, (1 - x - y) / y]); }

/** White-balance gains, as pipeline.wb_gains. */
export function wbGains(temp, tint) {
  const mired = 1e6 / SPEC.wb.ref_k - SPEC.wb.mired_per_unit * temp;
  const ref = whiteW(SPEC.wb.ref_k), src = whiteW(1e6 / mired);
  const g = ref.map((v, i) => v / src[i]);
  g[1] *= 2 ** (-SPEC.wb.tint_stops * tint / 100);
  const y = g[0] * M.luma[0] + g[1] * M.luma[1] + g[2] * M.luma[2];
  return g.map((v) => v / y);
}

/** Fritsch-Carlson slopes, as pipeline.pchip. */
export function pchipSlopes(xs, ys) {
  const n = xs.length, h = [], d = [];
  for (let i = 0; i < n - 1; i++) { h.push(xs[i + 1] - xs[i]); d.push((ys[i + 1] - ys[i]) / h[i]); }
  const m = [d[0]];
  for (let i = 1; i < n - 1; i++) {
    const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
    m.push(d[i - 1] * d[i] > 0 ? (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]) : 0);
  }
  m.push(d[n - 2]);
  return m;
}
/** Evaluate PCHIP on the CPU (curve editor drawing); linear beyond the ends, as the reference. */
export function pchipEval(xs, ys, m, t) {
  const n = xs.length;
  let i = 0; while (i < n - 2 && t > xs[i + 1]) i++;
  const h = xs[i + 1] - xs[i], u = (t - xs[i]) / h;
  if (u < 0) return ys[i] + (t - xs[i]) * m[i];
  if (u > 1) return ys[i + 1] + (t - xs[i + 1]) * m[i + 1];
  return (2 * u ** 3 - 3 * u ** 2 + 1) * ys[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i]
       + (-2 * u ** 3 + 3 * u ** 2) * ys[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1];
}

export function tonePoints(p, monotone = true) {
  const T = SPEC.tone, y = T.x.slice();
  for (const [k, row] of Object.entries(T.rows)) { const v = get(p, k) / 100; row.forEach((r, i) => (y[i] += v * r)); }
  y[y.length - 1] -= T.recovery * Math.max(0, -get(p, "highlights") / 100);
  if (monotone) for (let i = 1; i < y.length; i++) y[i] = Math.max(y[i], y[i - 1] + T.mono_eps);
  return y;
}

/** Control points of a point curve, or null for the identity (as pipeline.curve_points). */
export function curvePoints(curves, key) {
  const pts = curves?.[key];
  if (!pts || pts.length < 2) return null;
  const s = pts.map(([a, b]) => [+a, +b]).sort((u, v) => u[0] - v[0]);
  if (s.length === 2 && s[0][0] === 0 && s[0][1] === 0 && s[1][0] === 1 && s[1][1] === 1) return null;
  return s;
}

function bandGeometry() {
  const c = SPEC.band_oklab.map((d) => (d * Math.PI) / 180), tau = 2 * Math.PI, mod = (v) => ((v % tau) + tau) % tau;
  return c.map((ci, k) => [ci, mod(ci - c[(k + 7) % 8]), mod(c[(k + 1) % 8] - ci)]);
}
const BAND_GEO = bandGeometry();

/** Unit Oklab (a, b) of a colour-wheel hue in HSV degrees, as pipeline._grade_dir. */
export function gradeDir(hueDeg) {
  const anch = [...SPEC.band_hsv, 360], ok = [...SPEC.band_oklab, SPEC.band_oklab[0] + 360].map((d) => (d * Math.PI) / 180);
  const hd = ((hueDeg % 360) + 360) % 360;
  let i = 0; while (i < 7 && hd > anch[i + 1]) i++;
  const u = (hd - anch[i]) / (anch[i + 1] - anch[i]), a = ok[i] + u * (ok[i + 1] - ok[i]);
  return [Math.cos(a), Math.sin(a)];
}

function calMatrix(p) {
  const r = get(p, "cal_red_hue") / 100, g = get(p, "cal_green_hue") / 100, b = get(p, "cal_blue_hue") / 100;
  const sr = 1 + get(p, "cal_red_sat") / 100, sg = 1 + get(p, "cal_green_sat") / 100, sb = 1 + get(p, "cal_blue_sat") / 100;
  const k = K.cal_shift, P = (v) => Math.max(0, v);
  const m = [[1, k * P(-g), k * P(b)], [k * P(r), 1, k * P(-b)], [k * P(-r), k * P(g), 1]];
  const on = [r, g, b, sr - 1, sg - 1, sb - 1].some((v) => v !== 0);
  return { on, m: m.map((row) => [row[0] * sr, row[1] * sg, row[2] * sb]) };
}

const GEO = { x: 0, y: 0, w: 1, h: 1, angle: 0, vertical: 0, horizontal: 0, distortion: 0, scale: 100 };
const mm3 = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
/** Output uv -> centred source coordinates in half-long-edge units (pipeline.geometry_affine). */
export function geometryAffine(W, H, crop) {
  const c = { ...GEO, ...(crop || {}) }, th = (c.angle * Math.PI) / 180, n = Math.max(W, H) / 2, s = 100 / Math.max(c.scale, 1);
  const toPx = [[c.w * W, 0, c.x * W], [0, c.h * H, c.y * H], [0, 0, 1]];
  const centre = [[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1]];
  const rot = [[Math.cos(th), -Math.sin(th), 0], [Math.sin(th), Math.cos(th), 0], [0, 0, 1]];
  return mm3([[s / n, 0, 0], [0, s / n, 0], [0, 0, 1]], mm3(rot, mm3(centre, toPx)));
}
function geoTerms(W, H, crop) {
  const c = { ...GEO, ...(crop || {}) }, G = SPEC.geometry, n = Math.max(W, H) / 2;
  return { kh: (G.perspective_k * c.horizontal) / 100, kv: (G.perspective_k * c.vertical) / 100, kd: (G.distortion_k * c.distortion) / 100,
           rmax2: (W * W + H * H) / (4 * n * n), nx: n / W, ny: n / H };
}
/** Source uv of output uv: affine, then perspective, then lens correction (pipeline.geometry_map). */
export function geometryMap(W, H, crop, u, v) {
  const A = geometryAffine(W, H, crop), t = geoTerms(W, H, crop);
  let x = A[0][0] * u + A[0][1] * v + A[0][2], y = A[1][0] * u + A[1][1] * v + A[1][2];
  const w = 1 + t.kh * x + t.kv * y; x /= w; y /= w;
  const k = 1 - (t.kd * (x * x + y * y)) / t.rmax2;
  return [0.5 + x * k * t.nx, 0.5 + y * k * t.ny];
}
/** Output uv of a source uv (Newton's method on geometryMap; used for on-photo handles). */
export function geometryInverse(W, H, crop, su, sv) {
  let u = 0.5, v = 0.5;
  for (let i = 0; i < 20; i++) {
    const [a, b] = geometryMap(W, H, crop, u, v), e = 1e-4;
    const [au, bu] = geometryMap(W, H, crop, u + e, v), [av, bv] = geometryMap(W, H, crop, u, v + e);
    const J = [[(au - a) / e, (av - a) / e], [(bu - b) / e, (bv - b) / e]], det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    if (Math.abs(det) < 1e-12) break;
    const da = su - a, db = sv - b;
    u += (J[1][1] * da - J[0][1] * db) / det; v += (-J[1][0] * da + J[0][0] * db) / det;
    if (Math.abs(da) + Math.abs(db) < 1e-7) break;
  }
  return [u, v];
}
/** The affine part as a map to source uv (exact without perspective or distortion). */
export function geometryMatrix(W, H, crop) {
  const n = Math.max(W, H) / 2;
  return mm3([[n / W, 0, 0.5], [0, n / H, 0.5], [0, 0, 1]], geometryAffine(W, H, crop));
}
export const outputSize = (W, H, crop) => [Math.max(1, Math.round((crop?.w ?? 1) * W)), Math.max(1, Math.round((crop?.h ?? 1) * H))];

/** Largest centred crop scale that keeps the corners inside a frame rotated by ``angle``. */
export function straightenScale(W, H, angle) {
  const t = Math.abs((angle * Math.PI) / 180), c = Math.cos(t), s = Math.sin(t);
  return Math.min(W / (W * c + H * s), H / (W * s + H * c));
}

// ------------------------------------------------------------------ shader
const VS = `#version 300 es
in vec2 pos; out vec2 uv;
void main() { uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5); gl_Position = vec4(pos, 0.0, 1.0); }`;

// ------------------------------------------------------------------ lens blur (pipeline.py 2a, A7)
const fl = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));    // a GLSL float literal
const LS = SPEC.lens;
/** Blur radius (pixels) at inverse depth u and source uv q (pipeline.coc); compression's subject
 * layer and magnification. lensA: (c0, cap, u_f, range), lensB: (k, T gx, T gy, band),
 * lensC: (x0, y0, nx, ny), lensD: (band half-width, W, H, long edge), lensE: (tile, top level,
 * sqrt(pi / taps), compression k). */
const LENS_GLSL = `
uniform vec4 lensA; uniform vec4 lensB; uniform vec4 lensC; uniform vec4 lensD; uniform vec4 lensE;
float lensCoc(float u, vec2 q) {
  if (lensB.w > 0.5) {
    float d = abs(lensC.z * (q.x - lensC.x) * lensD.y + lensC.w * (q.y - lensC.y) * lensD.z) / lensD.w;
    return min(lensA.x * ${fl(LS.band_gain)} * max(d - lensD.x, 0.0), lensA.y);
  }
  float uf = max(lensA.z + lensB.y * (q.x - lensC.x) + lensB.z * (q.y - lensC.y), ${fl(LS.u_min)});
  float du = max(abs(u - uf) - lensA.w * uf, 0.0);
  return min(lensA.x * lensB.x * du / (uf + (lensB.x - 1.0) * u), lensA.y);
}
float lensFront(float u) { return clamp((u - lensA.z * (${fl(LS.subject_u)} - 0.1)) / (0.1 * lensA.z), 0.0, 1.0); }
float lensMag(float u) { float x = lensA.z / max(u, 1e-4); return lensE.w * x / (x + lensE.w - 1.0); }
`;

const FS = `#version 300 es
precision highp float;
const float TONE_REC = ${SPEC.tone.recovery};
uniform sampler2D img; uniform sampler2D orig;
uniform int mode; uniform float split; uniform mat3 geo; uniform vec4 geoP; uniform vec2 geoN; uniform int clipWarn; uniform float dither; uniform int linIn;
uniform int lookOn; uniform vec4 lk[13]; uniform int K; uniform mat3 lM; uniform vec3 lBias; uniform float lVig;
uniform mat3 srgbToW, wToSrgb, wToLms, lmsToW, lmsToLab, labToLms, wToOut; uniform vec3 luma, srgbY, outY;
uniform vec3 wb; uniform float expo; uniform vec4 tone[8];
uniform vec4 cp[${4 * CURVE_PTS}]; uniform ivec4 cn;
uniform int calOn; uniform mat3 calM; uniform float shadowTint;
uniform float sat, vib; uniform vec4 band[8]; uniform vec4 hsl[8]; uniform int bwOn;
uniform vec4 grade[4]; uniform vec2 gradeBal; uniform int colourOn;
uniform vec4 vig; uniform float vigRound; uniform vec2 frame;
uniform vec4 kc; uniform vec4 kc2; uniform vec4 kc3;
uniform int nMasks; uniform vec4 mkA[4]; uniform vec4 mkB[4]; uniform vec4 mkC[4]; uniform vec4 mkR[4]; uniform vec4 mkWB[4];
uniform vec4 mkT0[4]; uniform vec4 mkT1[4]; uniform vec4 mkS[4]; uniform vec4 mkH; uniform float hiG; uniform int toneLocal; uniform vec2 srcSize; uniform int showMask;
uniform sampler2D br0; uniform sampler2D br1; uniform sampler2D br2; uniform sampler2D br3;
uniform int lensOn; uniform int showDepth; uniform sampler2D depthTex;
uniform sampler2D lensTex; uniform sampler2D lensRt; uniform vec2 lensWin;   // lens source (mipmapped), gather radius per tile, window size
${LENS_GLSL}
uniform int stage; uniform int spatialOn; uniform sampler2D tPx; uniform sampler2D tMid; uniform sampler2D tBig;
uniform vec4 det; uniform vec4 det2; uniform vec4 haze; uniform vec3 halTint; uniform vec4 grain; uniform float outH;
// tiled rendering (export): tileUV places this canvas in the full output (uv offset, uv size), tileOff in output
// pixels; srcWin is the part of the source the img texture holds (source uv offset, size). Defaults: everything.
uniform vec4 tileUV; uniform vec2 tileOff; uniform vec4 srcWin;
in vec2 uv; out vec4 o;
vec2 winUV(vec2 q) { return (q - srcWin.xy) / srcWin.zw; }

float knot(int i) { return lk[i / 4][i % 4]; }
float lcurve(int ch, float x) {
  float t = clamp(x, 0.0, 1.0) * float(K - 1); int i = min(int(floor(t)), K - 2); float u = t - float(i);
  float a = knot(ch * K + i), b = knot(ch * K + i + 1); return a + u * (b - a);
}
float dec(float x) { return x <= 0.04045 ? x / 12.92 : pow((max(x, 0.04045) + 0.055) / 1.055, 2.4); }
float enc(float y) { y = max(y, 0.0); return y <= 0.0031308 ? 12.92 * y : 1.055 * pow(max(y, 0.0031308), 1.0 / 2.4) - 0.055; }
vec3 dec3(vec3 x) { return vec3(dec(x.r), dec(x.g), dec(x.b)); }
vec3 enc3(vec3 y) { return vec3(enc(y.r), enc(y.g), enc(y.b)); }
float hermite(vec4 a, vec4 b, float t) {          // a, b = (x, y, slope, -) of a segment's ends
  float h = b.x - a.x, u = (t - a.x) / h;
  if (u < 0.0) return a.y + (t - a.x) * a.z;
  if (u > 1.0) return b.y + (t - b.x) * b.z;
  return (2.0*u*u*u - 3.0*u*u + 1.0) * a.y + (u*u*u - 2.0*u*u + u) * h * a.z
       + (-2.0*u*u*u + 3.0*u*u) * b.y + (u*u*u - u*u) * h * b.z;
}
float toneEval(float t) {
  int i = 0; for (int k = 0; k < 6; k++) { if (t > tone[k + 1].x) i = k + 1; }
  return hermite(tone[i], tone[i + 1], t);
}
float curveEval(int c, int n, float t) {          // flat beyond the end points, + (t - 1) above 1
  int off = c * ${CURVE_PTS};
  float x0 = cp[off].x, xn = cp[off + n - 1].x, tc = clamp(t, x0, xn);
  int i = 0; for (int k = 0; k < ${CURVE_PTS - 2}; k++) { if (k + 1 < n - 1 && tc > cp[off + k + 1].x) i = k + 1; }
  float v = hermite(cp[off + i], cp[off + i + 1], tc);
  return t > 1.0 ? v + (t - 1.0) : v;
}
vec3 cbrt3(vec3 v) { return sign(v) * pow(abs(v) + 1e-30, vec3(1.0 / 3.0)); }
float smooth01(float x) { x = clamp(x, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }
float bandW(int k, float h) {
  vec4 b = band[k];
  float d = mod(h - b.x + 3.14159265358979, 6.28318530717959) - 3.14159265358979;
  float t = d < 0.0 ? -d / b.y : d / b.z;
  return t < 1.0 ? pow(cos(clamp(t, 0.0, 1.0) * 1.5707963267949), 2.0) : 0.0;
}
uint pcg(uint v) { uint st = v * 747796405u + 2891336453u; uint w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u; return (w >> 22u) ^ w; }
float hv(float a, float b, uint seed) {
  uint k = (uint(int(a)) & 0xFFFFu) | ((uint(int(b)) & 0xFFFFu) << 16u);
  return float(pcg(k ^ seed)) / 4294967295.0 * 2.0 - 1.0;
}
float vnoise(vec2 q, float cell, uint seed) {
  vec2 u = q / cell, i = floor(u), f = u - i; f = f * f * (3.0 - 2.0 * f);
  return hv(i.x, i.y, seed) * (1.0 - f.x) * (1.0 - f.y) + hv(i.x + 1.0, i.y, seed) * f.x * (1.0 - f.y)
       + hv(i.x, i.y + 1.0, seed) * (1.0 - f.x) * f.y + hv(i.x + 1.0, i.y + 1.0, seed) * f.x * f.y;
}
vec3 toLab(vec3 c) { return lmsToLab * cbrt3(wToLms * c); }
vec3 fromLab(vec3 l) { vec3 m = labToLms * l; return lmsToW * (m * m * m); }
float brushAt(int j, vec2 q) {
  if (j == 0) return texture(br0, q).r; if (j == 1) return texture(br1, q).r; if (j == 2) return texture(br2, q).r; return texture(br3, q).r;
}
float sm1(float t) { t = clamp(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
// mask j at source uv q (as pipeline.mask_shape * mask_range, inverted if asked)
float maskAt(int j, vec2 q, float L, float h, float C) {
  vec4 a = mkA[j], b = mkB[j], cc = mkC[j], r = mkR[j];
  float m = 1.0;
  if (a.x == 1.0) {                                  // linear: full at (x0, y0), none at (x1, y1)
    vec2 d = (b.zw - b.xy) * srcSize, pq = (q - b.xy) * srcSize;
    m = 1.0 - sm1(dot(pq, d) / max(dot(d, d), 1e-9));
  } else if (a.x == 2.0) {                           // radial
    vec2 pq = (q - b.xy) * srcSize; float ca = cos(cc.x), sa = sin(cc.x);
    float u = (pq.x * ca + pq.y * sa) / max(b.z * srcSize.x, 1e-6), v = (-pq.x * sa + pq.y * ca) / max(b.w * srcSize.y, 1e-6);
    float f = max(a.z, 0.01); m = 1.0 - sm1((sqrt(u * u + v * v) - (1.0 - f)) / f);
  } else if (a.x == 3.0) m = brushAt(int(a.w), q);
  if (cc.y > 0.5) { float fe = max(r.z, 1e-3); m *= sm1((L - r.x + fe) / fe) * sm1((r.y + fe - L) / fe); }
  if (cc.z > 0.5) { float d = abs(mod(h - r.w + 3.14159265358979, 6.28318530717959) - 3.14159265358979), wd = cc.w;
                    m *= (1.0 - sm1((d - wd) / (0.5 * wd))) * sm1(C / 0.03); }
  return a.y > 0.5 ? 1.0 - m : m;
}
vec3 inputAt(vec2 q) {                              // source colour entering the pipeline: look, linear, WB, exposure
  vec3 x = texture(img, winUV(q)).rgb;
  if (linIn == 1 && lookOn == 0) return x * wb * expo;
  if (linIn == 1) x = enc3(clamp(wToSrgb * x, 0.0, 1.0));
  if (lookOn == 1) {
    vec3 e = vec3(lcurve(0, x.r), lcurve(1, x.g), lcurve(2, x.b));
    e = lM * e + lBias; vec2 pp = q * 2.0 - 1.0;
    x = clamp(e * clamp(1.0 - lVig * dot(pp, pp) / 2.0, 0.0, 1.0), 0.0, 1.0);
  }
  return srgbToW * dec3(clamp(x, 0.0, 1.0)) * wb * expo;
}
/** Depth of field at source uv s (pipeline.lens_blur): LENS taps on a golden-angle spiral scaled to the
 * tile's gather radius R, colour from the pyramid level matching the tap spacing, occlusion by depth. */
vec3 lensGather(vec2 s) {
  vec2 w = winUV(s);
  vec4 c0 = textureLod(lensTex, vec2(w.x, 1.0 - w.y), 0.0);
  float cp = lensCoc(c0.a, s);
  ivec2 ts = textureSize(lensRt, 0), t = min(ivec2(floor(w * lensWin)) / int(lensE.x), ts - 1);
  float R = max(texelFetch(lensRt, ivec2(t.x, ts.y - 1 - t.y), 0).r, 0.5);
  float sp = R * lensE.z, lod = clamp(log2(max(sp, 1.0)), 0.0, lensE.y);
  vec3 acc = c0.rgb; float wsum = 1.0;
  for (int k = 0; k < ${LS.taps.length}; k++) {
    float r = sqrt((float(k) + 0.5) / ${LS.taps.length}.0), a = float(k) * 2.39996322972865;
    vec2 o = vec2(r * cos(a), r * sin(a)) * R, q = s + o / lensD.yz, wq = winUV(q), tq = vec2(wq.x, 1.0 - wq.y);
    float us = textureLod(lensTex, tq, 0.0).a, rs = lensCoc(us, q), dist = r * R;
    float reach = (lensB.w > 0.5 || us < c0.a) ? min(rs, cp) : rs;
    if (reach < 0.5) continue;
    float wt = clamp((reach - dist) / max(min(sp, reach), 1.0) + 0.5, 0.0, 1.0);
    if (wt > 0.0) { acc += wt * textureLod(lensTex, tq, lod).rgb; wsum += wt; }
  }
  return acc / wsum;
}
float rnd(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main() {
  vec2 guv = tileUV.xy + uv * tileUV.zw;            // output uv in the full frame
  vec2 suv = srcWin.xy + uv * srcWin.zw;            // stage 1 renders the source window itself
  if (stage == 0) {                                 // crop, straighten, scale, perspective, lens (pipeline.geometry_map)
    vec3 q = geo * vec3(guv, 1.0); q.xy /= 1.0 + geoP.x * q.x + geoP.y * q.y;
    q.xy *= 1.0 - geoP.z * dot(q.xy, q.xy) / geoP.w;
    suv = 0.5 + q.xy * geoN;
  }
  bool inside = all(greaterThanEqual(suv, vec2(0.0))) && all(lessThanEqual(suv, vec2(1.0)));
  vec3 x = inside ? texture(img, winUV(suv)).rgb : vec3(0.0);
  if (stage != 2 && (mode == 1 || (mode == 0 && guv.x < split))) {
    vec3 b = inside ? texture(orig, winUV(suv)).rgb : vec3(0.0);
    if (linIn == 1) b = enc3(clamp(wToSrgb * b, 0.0, 1.0));
    o = vec4(b, 1.0); return;
  }
  vec3 lin0 = x;                                    // linear Rec. 2020 when the source is a raw decode
  if (linIn == 1) x = enc3(clamp(wToSrgb * x, 0.0, 1.0));

  if (lookOn == 1) {                                // the Phase-A5 look, in display space
    vec3 e = vec3(lcurve(0, x.r), lcurve(1, x.g), lcurve(2, x.b));
    e = lM * e + lBias;
    vec2 p = suv * 2.0 - 1.0;
    e *= clamp(1.0 - lVig * dot(p, p) / 2.0, 0.0, 1.0);
    x = clamp(e, 0.0, 1.0);
  }
  vec3 c = (linIn == 1 && lookOn == 0) ? lin0 : srgbToW * dec3(clamp(x, 0.0, 1.0));
  c *= wb * expo;
  if (stage == 2) { o = vec4(c, texture(depthTex, suv).r); return; }   // the lens source: linear colour, inverse depth
  if (lensOn == 1 && inside) c = lensGather(suv);   // depth of field, from the lens source (built by lensPrep)
  float mk[4] = float[4](0.0, 0.0, 0.0, 0.0);
  if (nMasks > 0) {
    float Lm = enc(dot(luma, c)); vec3 lb = toLab(c); float hm = atan(lb.z, lb.y), Cm = length(lb.yz);
    for (int j = 0; j < 4; j++) { if (j >= nMasks) break; mk[j] = maskAt(j, suv, Lm, hm, Cm);
      c *= exp(mk[j] * mkWB[j].rgb) * exp2(mk[j] * mkWB[j].a); }
  }
  if (stage == 1) { o = vec4(c, enc(dot(luma, c))); return; }
  vec4 mS = vec4(0.0); for (int j = 0; j < 4; j++) mS += mk[j] * mkS[j];     // local saturation, clarity, texture, dehaze (summed)

  float dL = 0.0;
  if (spatialOn == 1) {                             // detail and dehaze from the local means (pipeline.py 3a)
    vec2 fuv = vec2(suv.x, 1.0 - suv.y);             // render targets store the image top at t = 1
    vec2 wq = winUV(suv);                           // the 1-px means cover the source window only
    float Lpx = texture(tPx, vec2(wq.x, 1.0 - wq.y)).r; vec4 mid = texture(tMid, fuv); vec4 big = texture(tBig, fuv);
    float A = haze.x, amt = haze.y + mS.w;
    if (amt > 0.0) { float t = 1.0 - haze.z * amt * clamp(big.g / A, 0.0, 1.0); c = (c - A * (1.0 - t)) / max(t, haze.w); }
    else if (amt < 0.0) { float v = -amt * kc3.x; c = c * (1.0 - v) + min(A, kc3.y) * v; }
    if (det2.z > 0.0) { vec3 l = toLab(c), lm = toLab(mid.rgb); c = fromLab(vec3(l.x, mix(l.yz, lm.yz, det2.z))); }
    float L0 = enc(dot(luma, c)), L0c = clamp(L0, 0.0, 1.0);
    dL = (det.x + kc3.w * mS.y) * (L0 - big.r) * 4.0 * L0c * (1.0 - L0c) + (det.y + det2.w * mS.z) * (L0 - mid.a);
    float tau = det.w, e = abs(L0 - mid.a), msk = clamp((e - tau + 0.01) / 0.02, 0.0, 1.0);
    dL += det.z * (L0 - Lpx) * msk;
    float nd = (L0 - Lpx) / kc2.w; dL -= det2.x * exp(-nd * nd) * (L0 - Lpx);
  }

  // tone: curve on perceptual luminance; colour scaled by the luminance ratio
  float Y = dot(luma, c), Lt = max(enc(Y) + dL, 0.0), Lp;
  if (toneLocal == 1) {                             // per-pixel ordinates (pipeline.apply_tone with masks)
    float ys[8], ms[8];
    for (int i = 0; i < 8; i++) {
      float v = tone[i].w;
      for (int j = 0; j < 4; j++) v += mk[j] * (i < 4 ? mkT0[j][i] : mkT1[j][i - 4]);
      if (i == 7) {                                 // highlight recovery acts on the summed highlights value
        float hp = hiG + mk[0] * mkH.x + mk[1] * mkH.y + mk[2] * mkH.z + mk[3] * mkH.w;
        v += TONE_REC * (max(0.0, -hiG) - max(0.0, -hp));
      }
      ys[i] = i == 0 ? v : max(v, ys[i - 1] + ${SPEC.tone.mono_eps});
    }
    float d[7];
    for (int i = 0; i < 7; i++) d[i] = (ys[i + 1] - ys[i]) / (tone[i + 1].x - tone[i].x);
    ms[0] = d[0]; ms[7] = d[6];
    for (int i = 1; i < 7; i++) {
      float h0 = tone[i].x - tone[i - 1].x, h1 = tone[i + 1].x - tone[i].x, w1 = 2.0 * h1 + h0, w2 = h1 + 2.0 * h0;
      ms[i] = d[i - 1] * d[i] > 0.0 ? (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]) : 0.0;
    }
    int k = 0; for (int i = 0; i < 6; i++) { if (Lt > tone[i + 1].x) k = i + 1; }
    Lp = hermite(vec4(tone[k].x, ys[k], ms[k], 0.0), vec4(tone[k + 1].x, ys[k + 1], ms[k + 1], 0.0), Lt);
  } else Lp = toneEval(Lt);
  float Yp = dec(max(Lp, 0.0));
  float kr = Yp / max(Y, kc.x);
  c = kr * c + (Yp - kr * Y);

  if (cn.x + cn.y + cn.z + cn.w > 0) {
    vec3 e = enc3(c);
    if (cn.x > 0) e = vec3(curveEval(0, cn.x, e.r), curveEval(0, cn.x, e.g), curveEval(0, cn.x, e.b));
    if (cn.y > 0) e.r = curveEval(1, cn.y, e.r);
    if (cn.z > 0) e.g = curveEval(2, cn.z, e.g);
    if (cn.w > 0) e.b = curveEval(3, cn.w, e.b);
    c = dec3(e);
  }

  if (colourOn == 1) {
    if (calOn == 1) { float Yc = dot(luma, c); c = Yc + calM * (c - Yc); }
    vec3 lab = lmsToLab * cbrt3(wToLms * c);
    float L = lab.x, C = sqrt(lab.y * lab.y + lab.z * lab.z + 1e-12), h = atan(lab.z, lab.y);
    float cw = smooth01(C / kc.y);
    float dh = 0.0, ds = 0.0, dl = 0.0, mix = 0.0;
    for (int k = 0; k < 8; k++) { float w = bandW(k, h); dh += w * hsl[k].x; ds += w * hsl[k].y; dl += w * hsl[k].z; mix += w * band[k].w; }
    float vw = 1.0 - clamp(C / kc.z, 0.0, 1.0);
    C *= max(1.0 + sat, 0.0) * max(1.0 + vib * vw * vw, 0.0);
    C *= max(1.0 + ds, 0.0);
    for (int j = 0; j < 4; j++) { if (j >= nMasks) break; C *= max(1.0 + mk[j] * mkS[j].x, 0.0); }
    h += radians(dh * kc.w) * cw;
    L *= 1.0 + dl * kc2.x * cw;
    if (bwOn == 1) { L *= 1.0 + mix * kc2.y * cw; C = 0.0; }
    float a = C * cos(h), b = C * sin(h);
    float pL = clamp(L + gradeBal.x, 0.0, 1.0), ex = 2.0 / gradeBal.y;
    float ws = pow(1.0 - pL, ex), wh = pow(pL, ex), wm = max(1.0 - ws - wh, 0.0);
    float wr[4] = float[4](ws, wm, wh, 1.0);
    for (int r = 0; r < 4; r++) { a += wr[r] * grade[r].x; b += wr[r] * grade[r].y; L += wr[r] * grade[r].z; }
    a += pow(clamp(1.0 - L, 0.0, 1.0), 2.0) * shadowTint;
    vec3 lms = labToLms * vec3(L, a, b);
    c = lmsToW * (lms * lms * lms);
  }

  if (spatialOn == 1 && det2.y > 0.0) c += kc3.z * det2.y * texture(tBig, vec2(suv.x, 1.0 - suv.y)).b * halTint;     // halation

  if (vig.x != 0.0) {                               // exposure-like vignette, as pipeline.vignette_mask
    vec2 q = guv * 2.0 - 1.0; float asp = frame.x / frame.y, rn = vigRound;
    float sx = 1.0 + max(rn, 0.0) * (asp - 1.0), pw = 2.0 * pow(2.0, -min(rn, 0.0) * 1.5);
    float r = pow((pow(abs(q.x * sx), pw) + pow(abs(q.y), pw)) / (pow(sx, pw) + 1.0), 1.0 / pw);
    float m0 = clamp(vig.y, 0.01, 1.0), f = clamp(vig.z, 0.01, 1.0);
    float lo = m0 * (1.0 - f), hi = m0 + (1.0 - m0) * f;
    c *= pow(2.0, vig.x * kc2.z * smooth01((r - lo) / (hi - lo)));
  }

  vec3 s = wToOut * c;
  bool over = any(greaterThan(s, vec3(1.0 + 1e-4))), under = any(lessThan(s, vec3(-1e-4)));
  float Ys = clamp(dot(outY, s), 0.0, 1.0); vec3 d = s - Ys; float t = 1.0;
  for (int i = 0; i < 3; i++) {
    if (d[i] > 1e-9) t = min(t, (1.0 - Ys) / d[i]); else if (d[i] < -1e-9) t = min(t, -Ys / d[i]);
  }
  vec3 outc = enc3(clamp(Ys + max(t, 0.0) * d, 0.0, 1.0));
  if (clipWarn == 1) { if (dot(outY, s) > 1.0) outc = vec3(1.0, 0.15, 0.15); else if (dot(outY, s) <= 0.0) outc = vec3(0.15, 0.35, 1.0); }
  else if (clipWarn == 2 && (over || under)) outc = vec3(1.0, 0.0, 1.0);
  if (grain.x > 0.0) {                              // film grain, as pipeline.apply_grain
    vec2 q = tileOff + vec2(gl_FragCoord.x, outH - gl_FragCoord.y);
    float n = (1.0 - 0.5 * grain.z) * vnoise(q, grain.y, 17u) + 0.5 * grain.z * vnoise(q, grain.y * 0.5, 91u);
    vec3 lin = dec3(outc); float Yg = dot(outY, lin), Lg = enc(Yg), wmid = clamp(1.0 - (2.0 * Lg - 1.0) * (2.0 * Lg - 1.0), 0.0, 1.0);
    float Yn = dec(clamp(Lg + grain.w * grain.x * wmid * n, 0.0, 1.0)), kg = Yn / max(Yg, kc.x);
    outc = enc3(clamp(kg * lin + (Yn - kg * Yg), 0.0, 1.0));
  }
  if (showMask >= 0) outc = mix(outc, vec3(1.0, 0.2, 0.25), 0.55 * mk[showMask]);
  if (showDepth == 1) { float dd = texture(depthTex, suv).r; outc = vec3(dd); if (lensOn == 1 && lensCoc(dd, suv) < 0.5) outc = mix(outc, vec3(0.3, 1.0, 0.4), 0.45); }
  outc += dither * (rnd(gl_FragCoord.xy) - rnd(gl_FragCoord.yx + 17.0)) / 255.0;
  o = vec4(outc, 1.0);
}`;

const BVS = VS;
const BFS = `#version 300 es
precision highp float;
uniform sampler2D src; uniform int mode; uniform vec2 dir; uniform float w[25]; uniform int n; uniform vec4 thr;
uniform vec4 sub;                                   // the part of src read (texture coords offset, size); tiled export
in vec2 uv; out vec4 o;
vec4 pick(vec2 p) {
  vec4 b = texture(src, p);
  if (mode == 1) return vec4(b.a, 0.0, 0.0, 0.0);                                     // px: L
  if (mode == 2) { float h = clamp((b.a - thr.x) / (1.0 - thr.x), 0.0, 1.0); return vec4(b.a, min(b.r, min(b.g, b.b)), h * h, 0.0); }   // big: L, dark, highlight
  return b;
}
void main() {
  vec2 q = sub.xy + vec2(uv.x, 1.0 - uv.y) * sub.zw;
  if (n == 0) { o = pick(q); return; }                                              // copy / downsample
  vec4 acc = w[0] * texture(src, q);
  for (int i = 1; i < 25; i++) { if (i >= n) break; vec2 d = dir * float(i); acc += w[i] * (texture(src, q + d) + texture(src, q - d)); }
  o = acc;
}`;

/** Lens passes (pipeline.py 2a). Textures are stored image-top-up, as every render target here; the
 * 2x reductions group image rows (0, 1), (2, 3), ... from the top, as the reference does. Modes:
 * 0 blur radius, 1 2x max, 2 neighbour max (radius g), 3 subject layer, 4 1-D max (radius g, along
 * dir), 5 premultiply by the background weight, 6 2x mean, 7 unpremultiply, 8 push-pull up step,
 * 9 inverse warp, 10 composite, 11 pyramid level (bilinear). ``sel``: 0 colour (rgb, w), 1 depth (u, w). */
const LFS = `#version 300 es
precision highp float;
uniform sampler2D A; uniform sampler2D Bt; uniform int mode; uniform int sel; uniform int g; uniform ivec2 dir;
uniform ivec2 dst; uniform vec4 srcWin;
${LENS_GLSL}
in vec2 uv; out vec4 o;
ivec2 px() { return ivec2(gl_FragCoord.xy); }
vec2 gUV(ivec2 t, ivec2 n) { return srcWin.xy + vec2((float(t.x) + 0.5) / float(n.x), (float(n.y - 1 - t.y) + 0.5) / float(n.y)) * srcWin.zw; }
vec4 at(sampler2D T, ivec2 t) { return texelFetch(T, clamp(t, ivec2(0), textureSize(T, 0) - 1), 0); }
// the source texel of image row 2 rd + dy, column 2 i + dx (clamped), for a 2x reduction
ivec2 half2(ivec2 d, int dx, int dy) {
  ivec2 n = textureSize(A, 0); int rd = dst.y - 1 - d.y;
  return ivec2(min(2 * d.x + dx, n.x - 1), n.y - 1 - min(2 * rd + dy, n.y - 1));
}
void main() {
  ivec2 p = px();
  if (mode == 0) { o = vec4(lensCoc(at(A, p).a, gUV(p, textureSize(A, 0))), 0.0, 0.0, 1.0); return; }
  if (mode == 1) { float m = 0.0; for (int k = 0; k < 4; k++) m = max(m, at(A, half2(p, k % 2, k / 2)).r); o = vec4(m, 0.0, 0.0, 1.0); return; }
  if (mode == 2) {
    ivec2 n = textureSize(A, 0); float m = 0.0;
    for (int y = -g; y <= g; y++) for (int x = -g; x <= g; x++) { ivec2 q = p + ivec2(x, y); if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, n))) m = max(m, texelFetch(A, q, 0).r); }
    o = vec4(m, 0.0, 0.0, 1.0); return;
  }
  if (mode == 3) { o = vec4(lensFront(at(A, p).a) > 0.0 ? 1.0 : 0.0, 0.0, 0.0, 1.0); return; }
  if (mode == 4) {
    ivec2 n = textureSize(A, 0); float m = 0.0;
    for (int k = -g; k <= g; k++) { ivec2 q = p + k * dir; if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, n))) m = max(m, texelFetch(A, q, 0).r); }
    o = vec4(m, 0.0, 0.0, 1.0); return;
  }
  if (mode == 5) { vec4 x = at(A, p); float w = 1.0 - at(Bt, p).r; o = sel == 0 ? vec4(x.rgb * w, w) : vec4(x.a * w, w, 0.0, 1.0); return; }
  if (mode == 6) { vec4 m = vec4(0.0); for (int k = 0; k < 4; k++) m += at(A, half2(p, k % 2, k / 2)); o = 0.25 * m; return; }
  if (mode == 7) { vec4 x = at(A, p); o = sel == 0 ? vec4(x.rgb / max(x.a, 1e-6), 1.0) : vec4(x.r / max(x.g, 1e-6), 0.0, 0.0, 1.0); return; }
  if (mode == 8) {
    vec4 x = at(A, p), up = texture(Bt, (vec2(p) + 0.5) / vec2(dst));
    o = sel == 0 ? vec4(x.rgb + (1.0 - x.a) * up.rgb, 1.0) : vec4(x.r + (1.0 - x.g) * up.r, 0.0, 0.0, 1.0); return;
  }
  if (mode == 9) {                                  // background enlarged about the centre: p = c + (q - c) / M(u(p))
    vec2 q = uv, tq = vec2(q.x, 1.0 - q.y); float M = lensMag(texture(Bt, tq).r);
    for (int k = 0; k < ${LS.warp_iters}; k++) { vec2 s = 0.5 + (q - 0.5) / M; M = lensMag(texture(Bt, vec2(s.x, 1.0 - s.y)).r); }
    vec2 s = 0.5 + (q - 0.5) / M, ts = vec2(s.x, 1.0 - s.y);
    o = vec4(texture(A, ts).rgb, texture(Bt, ts).r); return;
  }
  if (mode == 10) {                                 // subject layer over the enlarged background (global uv)
    vec4 x = at(A, p); vec2 q = gUV(p, textureSize(A, 0)); vec4 b = texture(Bt, vec2(q.x, 1.0 - q.y)); float f = lensFront(x.a);
    o = vec4(f * x.rgb + (1.0 - f) * b.rgb, f * x.a + (1.0 - f) * b.a); return;
  }
  o = texture(A, (vec2(p) + 0.5) / vec2(dst));       // 11: the next pyramid level (A limited to the level above)
}`;

function target(gl, w, h, fmt) {
  const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, fmt.internal, w, h, 0, gl.RGBA, fmt.type, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { t, fb, w, h };
}

/** The local means (pipeline.local_means) on the GPU: a prep pass (linear colour + L in source
 * space), then Gaussian blurs; mid at 1/2 and big at 1/8 resolution after 2x box downsamples.
 * ``which``: "all", "coarse" (mid and big only: tiled export computes them once from a downsampled
 * whole image) or "px" (the 1-px means only, for one source window). Targets are sized to the
 * uploaded texture (R.texSize), which is the whole source except in tiled export. */
function spatial(R, e, which = "all") {
  const { gl } = R, [W, H] = R.texSize ?? R.src;
  const half = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
  const fmt = half ? { internal: gl.RGBA16F, type: gl.HALF_FLOAT } : { internal: gl.RGBA8, type: gl.UNSIGNED_BYTE };
  const free = (o) => o && Object.values(o).flat().forEach((t) => { if (t?.t) { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb); } });
  const key = `${W}x${H}`;
  if (!R.spB || R.spB.key !== key) { free(R.spB && { b: R.spB.base, p: R.spB.px }); R.spB = { key, base: target(gl, W, H, fmt), px: [target(gl, W, H, fmt), target(gl, W, H, fmt)] }; }
  if (which !== "px" && (!R.spC || R.spC.key !== key)) {
    const d = (k) => [Math.max(1, Math.round(W / k)), Math.max(1, Math.round(H / k))];
    free(R.spC && { m: R.spC.mid, d: [R.spC.d4], b: R.spC.big });
    R.spC = { key, mid: [target(gl, ...d(2), fmt), target(gl, ...d(2), fmt)], d4: target(gl, ...d(4), fmt), big: [target(gl, ...d(8), fmt), target(gl, ...d(8), fmt)] };
  }
  const sp = { ...R.spB, ...(R.spC ?? {}) }, B = R.blur;
  // prep: the main program at stage 1, in source space
  gl.useProgram(R.prog);
  gl.bindFramebuffer(gl.FRAMEBUFFER, sp.base.fb); gl.viewport(0, 0, W, H);
  gl.uniform1i(R.u("stage"), 1);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.uniform1i(R.u("stage"), 0);
  gl.useProgram(B.prog);
  const run = (src, dst, mode, sigma, dirx, diry) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb); gl.viewport(0, 0, dst.w, dst.h);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(B.u("src"), 6);
    gl.uniform1i(B.u("mode"), mode); gl.uniform4f(B.u("sub"), 0, 0, 1, 1);
    if (sigma > 0.3) {
      const r = Math.min(24, Math.ceil(3 * sigma)), w = [];
      for (let i = 0; i <= r; i++) w.push(Math.exp(-0.5 * (i / sigma) ** 2));
      const sum = w[0] + 2 * w.slice(1).reduce((a, b) => a + b, 0);
      const wf = new Float32Array(25); w.forEach((v, i) => (wf[i] = v / sum));
      gl.uniform1fv(B.u("w"), wf); gl.uniform1i(B.u("n"), r + 1);
      gl.uniform2f(B.u("dir"), dirx / src.w, diry / src.h);
    } else gl.uniform1i(B.u("n"), 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  gl.uniform4f(B.u("thr"), SPEC.detail.halation_thr, 0, 0, 0);
  const D = SPEC.detail, edge = Math.max(W, H), pxs = e.pxScale ?? 1;
  if (which !== "coarse") {
    // px: L at sigma_px (in this image's pixels)
    run(sp.base, sp.px[1], 1, 0, 0, 0);
    run(sp.px[1], sp.px[0], 0, D.sigma_px * pxs, 1, 0); run(sp.px[0], sp.px[1], 0, D.sigma_px * pxs, 0, 1);
  }
  if (which !== "px") {
    // mid: [rgb, L] at 1/2 resolution
    run(sp.base, sp.mid[1], 0, 0, 0, 0);
    // the 2x and 8x box downsamples already blur by sqrt((k^2 - 1) / 12) full-resolution pixels; the
    // Gaussian adds the rest, so the total matches the reference's single full-resolution Gaussian
    const rest = (sigma, k) => Math.sqrt(Math.max(0, sigma * sigma - (k * k - 1) / 12)) / k;
    const sm = rest(D.sigma_mid * edge, 2);
    run(sp.mid[1], sp.mid[0], 0, sm, 1, 0); run(sp.mid[0], sp.mid[1], 0, sm, 0, 1);
    // big: [L, dark, highlight] at 1/8 resolution (2x box steps)
    run(sp.base, sp.mid[0], 2, 0, 0, 0); run(sp.mid[0], sp.d4, 0, 0, 0, 0); run(sp.d4, sp.big[1], 0, 0, 0, 0);
    const sb = rest(D.sigma_big * edge, 8);
    run(sp.big[1], sp.big[0], 0, sb, 1, 0); run(sp.big[0], sp.big[1], 0, sb, 0, 1);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.useProgram(R.prog);
  const bind = which === "px" ? [[2, "tPx", sp.px[1]]] : which === "coarse" ? [[3, "tMid", sp.mid[1]], [4, "tBig", sp.big[1]]]
    : [[2, "tPx", sp.px[1]], [3, "tMid", sp.mid[1]], [4, "tBig", sp.big[1]]];
  for (const [unit, name, tex] of bind) {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex.t); gl.uniform1i(R.u(name), unit);
  }
}

/** 99th percentile of linear luminance of the source after exposure (dehaze's atmospheric light),
 * from every k-th pixel at full preview resolution (no averaging, which would pull in the extremes). */
function hazeLight(R, expo) {
  if (R.q99 == null) {
    const img = R.srcImg, Y = [];
    if (img?.data instanceof Float32Array) {
      const n = img.data.length / 4, step = Math.max(1, Math.floor(n / 65536));
      for (let i = 0; i < n; i += step) Y.push(M.luma[0] * img.data[4 * i] + M.luma[1] * img.data[4 * i + 1] + M.luma[2] * img.data[4 * i + 2]);
    } else if (img) {
      const W = img.width ?? img.naturalWidth, H = img.height ?? img.naturalHeight, c = document.createElement("canvas");
      c.width = W; c.height = H; const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(img, 0, 0);
      const d = x.getImageData(0, 0, W, H).data, n = W * H, step = Math.max(1, Math.floor(n / 65536));
      const dl = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4), sy = SPEC.m.srgb_y;
      for (let i = 0; i < n; i += step) Y.push(sy[0] * dl(d[4 * i] / 255) + sy[1] * dl(d[4 * i + 1] / 255) + sy[2] * dl(d[4 * i + 2] / 255));
    }
    Y.sort((a, b) => a - b);
    R.q99 = Y.length ? Y[Math.floor(0.99 * (Y.length - 1))] : 1;
  }
  return Math.max(1e-3, R.q99 * expo);
}

const MASK_TYPES = { all: 0, linear: 1, radial: 2, brush: 3 };
const TONE_KEYS = ["contrast", "highlights", "shadows", "whites", "blacks"];
let blankTex = null;
/** Mask uniforms (as pipeline.mask_shape / mask_range / local_field) and brush textures. */
function setMasks(R, masks, brushes, showMask) {
  const { gl, u } = R, n = masks.length, A = [], Bv = [], C = [], Rr = [], WB = [], T0 = [], T1 = [], Sv = [], H = [0, 0, 0, 0];
  masks.forEach((m, j) => {
    const sl = m.sliders || {}, rg = m.range || {}, t = m.type || "all";
    A.push(MASK_TYPES[t] ?? 0, m.invert ? 1 : 0, (m.feather ?? 50) / 100, j);
    Bv.push(...(t === "linear" ? [m.x0, m.y0, m.x1, m.y1] : t === "radial" ? [m.cx, m.cy, m.rx, m.ry] : [0, 0, 0, 0]));
    C.push(((m.angle ?? 0) * Math.PI) / 180, rg.lum ? 1 : 0, rg.hue != null ? 1 : 0, ((rg.hue_width ?? 30) * Math.PI) / 180);
    Rr.push(rg.lum?.[0] ?? 0, rg.lum?.[1] ?? 1, (rg.feather ?? 10) / 100, ((rg.hue ?? 0) * Math.PI) / 180);
    const g = (sl.temp || sl.tint) ? wbGains(sl.temp || 0, sl.tint || 0) : [1, 1, 1];
    WB.push(Math.log(g[0]), Math.log(g[1]), Math.log(g[2]), sl.exposure || 0);
    const dy = SPEC.tone.x.map(() => 0);
    for (const k of TONE_KEYS) { const v = (sl[k] || 0) / 100; SPEC.tone.rows[k].forEach((r, i) => (dy[i] += v * r)); }
    T0.push(...dy.slice(0, 4)); T1.push(...dy.slice(4, 8));
    Sv.push((K.sat_gain * (sl.saturation || 0)) / 100, (sl.clarity || 0) / 100, (sl.texture || 0) / 100, (sl.dehaze || 0) / 100);
    H[j] = (sl.highlights || 0) / 100;
  });
  const pad = (a) => { const f = new Float32Array(16); f.set(a); return f; };
  gl.uniform1i(u("nMasks"), n);
  for (const [name, a] of [["mkA", A], ["mkB", Bv], ["mkC", C], ["mkR", Rr], ["mkWB", WB], ["mkT0", T0], ["mkT1", T1], ["mkS", Sv]]) gl.uniform4fv(u(name), pad(a));
  gl.uniform4fv(u("mkH"), new Float32Array(H)); gl.uniform1f(u("hiG"), get(R.lastP, "highlights") / 100);
  gl.uniform1i(u("toneLocal"), masks.some((m) => TONE_KEYS.some((k) => m.sliders?.[k])) ? 1 : 0);
  gl.uniform2f(u("srcSize"), R.src[0], R.src[1]); gl.uniform1i(u("showMask"), showMask < n ? showMask : -1);
  const blankT = blank(gl);
  R.brushTex ??= [null, null, null, null]; R.brushVer ??= [-1, -1, -1, -1];
  for (let j = 0; j < 4; j++) {
    const b = masks[j]?.type === "brush" ? brushes[j] : null;
    gl.activeTexture(gl.TEXTURE8 + j);
    if (b?.canvas) {
      if (!R.brushTex[j]) R.brushTex[j] = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, R.brushTex[j]);
      if (R.brushVer[j] !== b.version) {
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, b.canvas);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
        R.brushVer[j] = b.version;
      }
    } else gl.bindTexture(gl.TEXTURE_2D, blankT);
    gl.uniform1i(u(`br${j}`), 8 + j);
  }
}

const SPATIAL_KEYS = ["texture", "clarity", "dehaze", "sharpen", "nr_luma", "nr_colour", "halation"];

// ------------------------------------------------------------------ lens preparation (A7)
/** Plane fit of the depth map (pipeline.depth_plane): gradient of u = a + gx (x - 1/2) + gy (y - 1/2)
 * over the pixels nearer than fit_min, by the normal equations. */
function depthPlane(d) {
  const S = new Float64Array(9), b = new Float64Array(3);
  for (let y = 0; y < d.height; y++) for (let x = 0; x < d.width; x++) {
    const u = d.data[y * d.width + x];
    if (!(u > LS.fit_min)) continue;
    const r = [1, (x + 0.5) / d.width - 0.5, (y + 0.5) / d.height - 0.5];
    for (let i = 0; i < 3; i++) { b[i] += r[i] * u; for (let j = 0; j < 3; j++) S[3 * i + j] += r[i] * r[j]; }
  }
  if (S[0] < 3) return [0, 0];
  const det3 = (m) => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  const D = det3(S);
  if (Math.abs(D) < 1e-12) return [0, 0];
  const col = (k) => { const m = Array.from(S); for (let i = 0; i < 3; i++) m[3 * i + k] = b[i]; return det3(m) / D; };   // Cramer's rule
  return [col(1), col(2)];
}

/** The lens settings (pipeline.lens_settings) for a W x H source. */
export function lensSettings(p, W, H, depth) {
  const edge = Math.max(W, H), T = get(p, "lens_tilt") / 100, th = (get(p, "lens_angle") * Math.PI) / 180;
  let g = [0, 0];
  if (depth && T !== 0) { if (depth.__fit === undefined) depth.__fit = depthPlane(depth); g = depth.__fit; }
  return { c0: LS.r * (get(p, "lens_amount") / 100) * edge, cap: LS.cap * edge, uf: Math.max(LS.u_min, get(p, "lens_focus")),
           rng: (get(p, "lens_range") / 100) * LS.range, k: 1 + (LS.tele_k * get(p, "lens_tele")) / 100,
           gx: T * g[0], gy: T * g[1], x0: get(p, "lens_x"), y0: get(p, "lens_y"), band: get(p, "lens_mode") > 0.5,
           nx: Math.sin(th), ny: Math.cos(th), hw: (get(p, "lens_width") / 100) * LS.band_width,
           kc: 1 + (LS.comp_max * get(p, "lens_compress")) / 100, W, H, edge };
}
/** Pyramid levels the gather reads (pipeline.lens_levels) and the tile size and reach (lens_tile). */
const lensLevels = (L, W, H) => Math.max(1, Math.min(Math.floor(Math.log2(Math.max(1, L.cap * Math.sqrt(Math.PI / LS.taps.length)))) + 2, Math.floor(Math.log2(Math.max(1, Math.min(W, H)))) + 1));
const lensTile = (L) => { const s = 2 ** Math.floor(Math.log2(Math.max(1, L.cap / 8))); return [s, Math.ceil(L.cap / s)]; };

function lensUniforms(gl, u, L) {
  const [s] = lensTile(L);
  gl.uniform4f(u("lensA"), L.c0, L.cap, L.uf, L.rng); gl.uniform4f(u("lensB"), L.k, L.gx, L.gy, L.band ? 1 : 0);
  gl.uniform4f(u("lensC"), L.x0, L.y0, L.nx, L.ny); gl.uniform4f(u("lensD"), L.hw, L.W, L.H, L.edge);
  gl.uniform4f(u("lensE"), s, lensLevels(L, ...(L.tex ?? [L.W, L.H])) - 1, Math.sqrt(Math.PI / LS.taps.length), L.kc);
}

function lensProgram(R) {
  if (R.lp) return R.lp;
  const { gl } = R, sh = (t, src) => { const x = gl.createShader(t); gl.shaderSource(x, src); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
  const pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, LFS)); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
  const loc = gl.getAttribLocation(pr, "pos"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const c = {};
  R.lp = { prog: pr, u: (n) => (n in c ? c[n] : (c[n] = gl.getUniformLocation(pr, n))) };
  return R.lp;
}

/** Run one lens pass into ``dst`` ({fb, w, h} or a texture level), reading A (unit 6) and Bt (unit 7). */
function lensPass(R, mode, dst, A, Bt = null, extra = {}) {
  const { gl } = R, P = R.lp;
  gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb); gl.viewport(0, 0, dst.w, dst.h);
  gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, A); gl.uniform1i(P.u("A"), 6);
  gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, Bt ?? A); gl.uniform1i(P.u("Bt"), 7);
  gl.uniform1i(P.u("mode"), mode); gl.uniform2i(P.u("dst"), dst.w, dst.h);
  gl.uniform1i(P.u("sel"), extra.sel ?? 0); gl.uniform1i(P.u("g"), extra.g ?? 0); gl.uniform2i(P.u("dir"), ...(extra.dir ?? [1, 0]));
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function lensFormat(gl) {
  const half = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
  return half ? { internal: gl.RGBA16F, type: gl.HALF_FLOAT } : { internal: gl.RGBA8, type: gl.UNSIGNED_BYTE };
}

/** The background layer of compression (pipeline.lens_background), from a lens source ``src``
 * ({t, w, h}: linear colour, inverse depth in alpha) of the whole image: the subject grown, the rest
 * filled under it (push-pull), then enlarged about the centre. Returns a target {t, fb, w, h}. */
function lensBackground(R, src, L) {
  const { gl } = R, fmt = lensFormat(gl), P = lensProgram(R), W = src.w, H = src.h;
  const tmp = [], T = (w, h) => { const t = target(gl, w, h, fmt); tmp.push(t); return t; };
  gl.useProgram(P.prog); lensUniforms(gl, P.u, L); gl.uniform4f(P.u("srcWin"), 0, 0, 1, 1);
  const g = Math.max(1, Math.round(LS.fill_grow * Math.max(W, H)));
  const f = T(W, H), m1 = T(W, H), m2 = T(W, H);
  lensPass(R, 3, f, src.t);
  lensPass(R, 4, m1, f.t, null, { g, dir: [1, 0] }); lensPass(R, 4, m2, m1.t, null, { g, dir: [0, 1] });   // grown subject (1 - keep)
  const fill = (sel) => {
    const xs = [T(W, H)]; lensPass(R, 5, xs[0], src.t, m2.t, { sel });
    while (Math.min(xs[xs.length - 1].w, xs[xs.length - 1].h) > 2) {
      const a = xs[xs.length - 1], b = T(Math.ceil(a.w / 2), Math.ceil(a.h / 2)); lensPass(R, 6, b, a.t); xs.push(b);
    }
    let top = xs[xs.length - 1], cur = T(top.w, top.h); lensPass(R, 7, cur, top.t, null, { sel });
    for (let l = xs.length - 2; l >= 0; l--) { const nx = T(xs[l].w, xs[l].h); lensPass(R, 8, nx, xs[l].t, cur.t, { sel }); cur = nx; }
    return cur;
  };
  const cb = fill(0), ub = fill(1);
  const out = target(gl, W, H, fmt);
  lensPass(R, 9, out, cb.t, ub.t);
  tmp.forEach((t) => { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb); });
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(R.prog);
  return out;
}

/**
 * Build the lens source of the uploaded window (R.texSize, R.win) for the main pass: the main
 * program at stage 2 (linear colour after white balance and exposure, inverse depth in alpha), the
 * compressed background composited (from R.bg when tiled export fixed it for the whole photo), the
 * pyramid levels, and the gather radius per tile (blur radius, 2x max reductions, neighbour max).
 * Uniforms of the main program must be set (draw()).
 */
function lensPrep(R, L) {
  const { gl } = R, [W, H] = R.texSize ?? R.src, fmt = lensFormat(gl), nl = lensLevels(L, W, H), [s, n] = lensTile(L);
  const key = `${W}x${H}x${nl}x${fmt.internal}`;
  if (!R.lens || R.lens.key !== key) {
    if (R.lens) { gl.deleteTexture(R.lens.tex); gl.deleteFramebuffer(R.lens.fb); R.lens.tmp && (gl.deleteTexture(R.lens.tmp.t), gl.deleteFramebuffer(R.lens.tmp.fb)); }
    const tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, nl, fmt.internal, W, H);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    R.lens = { key, tex, fb: gl.createFramebuffer(), tmp: null };
  }
  const lv = (l) => {                                 // a texture level as a render target
    gl.bindFramebuffer(gl.FRAMEBUFFER, R.lens.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, R.lens.tex, l);
    return { fb: R.lens.fb, w: Math.max(1, W >> l), h: Math.max(1, H >> l) };
  };
  const comp = !L.band && L.kc > 1;
  // 1. stage 2 of the main program (the lens texture unbound from its own sampler while written)
  gl.useProgram(R.prog);
  gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, blank(gl)); gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, blank(gl));
  if (comp && !R.lens.tmp) R.lens.tmp = target(gl, W, H, fmt);
  const s0 = comp ? R.lens.tmp : lv(0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, s0.fb); gl.viewport(0, 0, W, H);
  gl.uniform1i(R.u("stage"), 2); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.uniform1i(R.u("stage"), 0);
  const P = lensProgram(R);
  // 2. compression: the background layer (whole image; fixed in advance by tiled export), composited
  if (comp) {
    const own = !R.bgFixed;
    const bg = own ? lensBackground(R, { ...R.lens.tmp, w: W, h: H }, L) : R.bg;
    gl.useProgram(P.prog); lensUniforms(gl, P.u, L); gl.uniform4f(P.u("srcWin"), ...(R.win ?? [0, 0, 1, 1]));
    lensPass(R, 10, lv(0), R.lens.tmp.t, bg.t);
    if (own) { gl.deleteTexture(bg.t); gl.deleteFramebuffer(bg.fb); }
  }
  gl.useProgram(P.prog); lensUniforms(gl, P.u, L); gl.uniform4f(P.u("srcWin"), ...(R.win ?? [0, 0, 1, 1]));
  // 3. pyramid: level l from level l - 1 (bilinear at the new texel centres), sampling limited to l - 1
  gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, R.lens.tex);
  for (let l = 1; l < nl; l++) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, l - 1); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, l - 1);
    lensPass(R, 11, lv(l), R.lens.tex);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, R.lens.tex);
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, 0); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, nl - 1);
  // 4. gather radius: blur radius per pixel, max over s x s tiles (2x steps), then over (2n + 1)^2 tiles
  const tmp = [], T = (w, h) => { const t = target(gl, w, h, fmt); tmp.push(t); return t; };
  let cur = T(W, H);
  lensPass(R, 0, cur, R.lens.tex);
  for (let k = 0; k < Math.log2(s); k++) { const nx = T(Math.ceil(cur.w / 2), Math.ceil(cur.h / 2)); lensPass(R, 1, nx, cur.t); cur = nx; }
  if (R.lensRt && (R.lensRt.w !== cur.w || R.lensRt.h !== cur.h)) { gl.deleteTexture(R.lensRt.t); gl.deleteFramebuffer(R.lensRt.fb); R.lensRt = null; }
  R.lensRt ??= target(gl, cur.w, cur.h, fmt);
  lensPass(R, 2, R.lensRt, cur.t, null, { g: n });
  tmp.forEach((t) => { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb); });
  // 5. bind for the main program
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(R.prog);
  lensUniforms(gl, R.u, { ...L, tex: [W, H] });
  gl.uniform2f(R.u("lensWin"), W, H);
  gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, R.lens.tex); gl.uniform1i(R.u("lensTex"), 13);
  gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, R.lensRt.t); gl.uniform1i(R.u("lensRt"), 14);
}

/** A 1 x 1 black texture (no depth map, unused samplers). */
function blank(gl) {
  if (!blankTex) blankTex = new WeakMap();
  let b = blankTex.get(gl);
  if (!b) {
    b = gl.createTexture(); gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, b);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255])); blankTex.set(gl, b);
  }
  return b;
}

export function makeGL(canvas) {
  const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, premultipliedAlpha: false });
  if (!gl) throw new Error("WebGL2 is not available in this browser.");
  const sh = (t, s) => {
    const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x);
    if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x));
    return x;
  };
  const pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
  gl.useProgram(pr);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(pr, "pos"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const tex = gl.createTexture(), origTex = gl.createTexture(), cache = {};
  const u = (n) => (n in cache ? cache[n] : (cache[n] = gl.getUniformLocation(pr, n)));
  gl.uniform1i(u("img"), 0); gl.uniform1i(u("orig"), 1);
  const R = { gl, tex, origTex, u, canvas, src: [1, 1] };
  for (const [name, key] of [["srgbToW", "srgb_to_w"], ["wToSrgb", "w_to_srgb"], ["wToLms", "w_to_lms"], ["lmsToW", "lms_to_w"],
                             ["lmsToLab", "lms_to_lab"], ["labToLms", "lab_to_lms"]]) {
    gl.uniformMatrix3fv(u(name), true, new Float32Array(SPEC.m[key]));
  }
  gl.uniform3fv(u("luma"), new Float32Array(SPEC.m.luma)); gl.uniform3fv(u("srgbY"), new Float32Array(SPEC.m.srgb_y));
  gl.uniform4fv(u("band"), new Float32Array(BAND_GEO.flatMap((g) => [...g, 0])));
  R.prog = pr;
  const bp = gl.createProgram();
  gl.attachShader(bp, sh(gl.VERTEX_SHADER, BVS)); gl.attachShader(bp, sh(gl.FRAGMENT_SHADER, BFS)); gl.linkProgram(bp);
  if (!gl.getProgramParameter(bp, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(bp));
  const bl = gl.getAttribLocation(bp, "pos"); gl.enableVertexAttribArray(bl); gl.vertexAttribPointer(bl, 2, gl.FLOAT, false, 0, 0);
  const bc = {};
  R.blur = { prog: bp, u: (n) => (n in bc ? bc[n] : (bc[n] = gl.getUniformLocation(bp, n))) };
  gl.useProgram(pr);
  return R;
}

/** Upload the image; with ``asOriginal`` (default) also as the "before" texture. ``img`` may be an
 * image, canvas or bitmap (8-bit), or {data: Float32Array RGBA, width, height} (16/32-bit sources). */
export function setImage(R, img, asOriginal = true) {
  upload(R, R.tex, 0, img);
  if (asOriginal) upload(R, R.origTex, 1, img);
  R.src = [img.width ?? img.naturalWidth, img.height ?? img.naturalHeight];
  R.texSize = R.src; R.win = [0, 0, 1, 1];
  R.linear = !!img.linear;
  if (asOriginal) { R.srcImg = img; R.q99 = null; }
}

function upload(R, tex, unit, img) {
  const { gl } = R;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  if (img.data instanceof Float32Array) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, img.width, img.height, 0, gl.RGBA, gl.FLOAT, img.data);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  }
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) {
    gl.texParameteri(gl.TEXTURE_2D, k, v);
  }
}

/**
 * Draw. ``e`` = { p: slider dict (+ curves, crop), look: legacy look {knots, dM, bias, vig} | null,
 * K: knots of the legacy look }. ``opts``: { mode: 0 split | 1 before | 2 after, split, clipWarn: 0 | 1
 * luminance | 2 gamut, dither (code values, default 1) }. The canvas must already have the output size.
 */
export function draw(R, e, opts = {}) {
  const { gl, u } = R, p = e.p || {};
  gl.useProgram(R.prog);
  R.lastP = p;
  const { mode = 2, split = 0.5, clipWarn = 0, dither = 1, space = "srgb" } = opts;   // also: pxScale, fb
  gl.uniformMatrix3fv(u("wToOut"), true, new Float32Array(space === "p3" ? SPEC.m.w_to_p3 : SPEC.m.w_to_srgb));
  gl.uniform3fv(u("outY"), new Float32Array(space === "p3" ? SPEC.m.p3_y : SPEC.m.srgb_y));
  gl.viewport(0, 0, R.canvas.width, R.canvas.height);
  gl.uniform1i(u("mode"), mode); gl.uniform1f(u("split"), split);
  gl.uniform1i(u("clipWarn"), clipWarn); gl.uniform1f(u("dither"), dither); gl.uniform1i(u("linIn"), R.linear ? 1 : 0);
  gl.uniformMatrix3fv(u("geo"), true, new Float32Array(geometryAffine(R.src[0], R.src[1], p.crop).flat()));
  const gt = geoTerms(R.src[0], R.src[1], p.crop);
  gl.uniform4f(u("geoP"), gt.kh, gt.kv, gt.kd, gt.rmax2); gl.uniform2f(u("geoN"), gt.nx, gt.ny);
  const tl = opts.tile;                               // {x, y, W, H}: this canvas at (x, y) of a W x H output
  gl.uniform2f(u("frame"), tl ? tl.W : R.canvas.width, tl ? tl.H : R.canvas.height);
  gl.uniform4f(u("tileUV"), tl ? tl.x / tl.W : 0, tl ? tl.y / tl.H : 0, tl ? R.canvas.width / tl.W : 1, tl ? R.canvas.height / tl.H : 1);
  gl.uniform2f(u("tileOff"), tl ? tl.x : 0, tl ? tl.y : 0);
  gl.uniform4f(u("srcWin"), ...(R.win ?? [0, 0, 1, 1]));

  const lk = e.look;
  gl.uniform1i(u("lookOn"), lk ? 1 : 0);
  if (lk) {
    const flat = new Float32Array(52); lk.knots.flat().forEach((v, i) => (flat[i] = v));
    gl.uniform4fv(u("lk"), flat); gl.uniform1i(u("K"), e.K);
    const Mm = [1 + lk.dM[0], lk.dM[1], lk.dM[2], lk.dM[3], 1 + lk.dM[4], lk.dM[5], lk.dM[6], lk.dM[7], 1 + lk.dM[8]];
    gl.uniformMatrix3fv(u("lM"), true, new Float32Array(Mm));
    gl.uniform3fv(u("lBias"), new Float32Array(lk.bias)); gl.uniform1f(u("lVig"), lk.vig);
  }

  gl.uniform3fv(u("wb"), new Float32Array(wbGains(get(p, "temp"), get(p, "tint"))));
  gl.uniform1f(u("expo"), 2 ** get(p, "exposure"));
  const tx = SPEC.tone.x, ty = tonePoints(p), tm = pchipSlopes(tx, ty), raw = tonePoints(p, false);
  gl.uniform4fv(u("tone"), new Float32Array(tx.flatMap((x, i) => [x, ty[i], tm[i], raw[i]])));   // w: before the monotone fix

  const cpv = new Float32Array(4 * 4 * CURVE_PTS), cn = [0, 0, 0, 0];
  ["rgb", "r", "g", "b"].forEach((key, c) => {
    const pts = curvePoints(p.curves, key);
    if (!pts) return;
    const xs = pts.map((q) => q[0]).slice(0, CURVE_PTS), ys = pts.map((q) => q[1]).slice(0, CURVE_PTS), m = pchipSlopes(xs, ys);
    xs.forEach((x, i) => cpv.set([x, ys[i], m[i], 0], 4 * (c * CURVE_PTS + i)));
    cn[c] = xs.length;
  });
  gl.uniform4fv(u("cp"), cpv); gl.uniform4i(u("cn"), ...cn);

  const cal = calMatrix(p);
  gl.uniform1i(u("calOn"), cal.on ? 1 : 0); gl.uniformMatrix3fv(u("calM"), true, new Float32Array(cal.m.flat()));
  gl.uniform1f(u("shadowTint"), (get(p, "cal_shadow_tint") / 100) * K.cal_shadow);
  gl.uniform1f(u("sat"), (K.sat_gain * get(p, "saturation")) / 100); gl.uniform1f(u("vib"), get(p, "vibrance") / 100);
  gl.uniform4fv(u("hsl"), new Float32Array(BANDS.flatMap((b) => [get(p, `hsl_hue_${b}`) / 100, get(p, `hsl_sat_${b}`) / 100, get(p, `hsl_lum_${b}`) / 100, 0])));
  const band = new Float32Array(BAND_GEO.flatMap((g, k) => [...g, get(p, `bw_${BANDS[k]}`) / 100]));
  gl.uniform4fv(u("band"), band);
  const bw = get(p, "bw") > 0.5;
  gl.uniform1i(u("bwOn"), bw ? 1 : 0);
  gl.uniform4fv(u("grade"), new Float32Array(SPEC.grade_ranges.flatMap((r) => {
    const s = get(p, `grade_${r}_sat`) / 100, [da, db] = gradeDir(get(p, `grade_${r}_hue`));
    return [s * K.grade_c * da, s * K.grade_c * db, (get(p, `grade_${r}_lum`) / 100) * K.grade_l, 0];
  })));
  gl.uniform2f(u("gradeBal"), get(p, "grade_balance") / 200, 0.5 + get(p, "grade_blending") / 100);
  // the colour stage is skipped when every colour slider is at its default (exact identity, cheaper)
  const colourKeys = SLIDERS.filter((s) => /^(hsl_|grade_|bw|cal_|vibrance|saturation)/.test(s.name));
  gl.uniform1i(u("colourOn"), colourKeys.some((s) => get(p, s.name) !== s.default) || (p.masks || []).some((m) => m.sliders?.saturation) ? 1 : 0);
  gl.uniform4f(u("vig"), get(p, "vig_amount") / 100, get(p, "vig_midpoint") / 100, get(p, "vig_feather") / 100, 0);
  gl.uniform1f(u("vigRound"), get(p, "vig_roundness") / 100);
  gl.uniform4f(u("kc"), K.eps_y, K.chroma_full, K.vib_c0, K.hsl_hue_deg);
  const D = SPEC.detail;
  gl.uniform4f(u("kc2"), K.hsl_lum, K.bw_mix, K.vig_stops, D.nr_sigma);
  gl.uniform4f(u("kc3"), D.dehaze_veil, D.veil_max, D.halation_k, D.clarity);
  const masks = (p.masks || []).slice(0, SPEC.masks.max);
  const ml = (k) => masks.some((m) => m.sliders?.[k]);
  setMasks(R, masks, e.brushes || [], opts.showMask ?? -1);
  const on = SPATIAL_KEYS.some((k) => get(p, k) !== 0) || ml("clarity") || ml("texture") || ml("dehaze");
  gl.uniform1i(u("spatialOn"), on ? 1 : 0); gl.uniform1i(u("stage"), 0);
  const g100 = (k) => get(p, k) / 100;
  gl.uniform4f(u("det"), D.clarity * g100("clarity"), D.texture * g100("texture"), D.sharpen * g100("sharpen"), D.sharpen_tau * g100("sharpen_masking"));
  gl.uniform4f(u("det2"), g100("nr_luma"), g100("halation"), g100("nr_colour"), D.texture);
  gl.uniform3fv(u("halTint"), new Float32Array(D.halation_tint));
  gl.uniform4f(u("haze"), on ? hazeLight(R, 2 ** get(p, "exposure")) : 1, g100("dehaze"), D.dehaze_w, D.dehaze_t0);
  const pxs = opts.pxScale ?? 1;
  gl.uniform4f(u("grain"), g100("grain"), (1 + 3 * g100("grain_size")) * pxs, g100("grain_roughness"), D.grain);
  gl.uniform1f(u("outH"), R.canvas.height);
  const lensOn = get(p, "lens_amount") > 0 && (!!e.depth || get(p, "lens_mode") > 0.5);
  gl.uniform1i(u("lensOn"), lensOn ? 1 : 0); gl.uniform1i(u("showDepth"), opts.showDepth ? 1 : 0);
  if (e.depth && R.depthSrc !== e.depth) {          // depth map: {data: Float32Array, width, height}, nearest = 1
    R.depthTex ??= gl.createTexture();
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, R.depthTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, e.depth.width, e.depth.height, 0, gl.RED, gl.FLOAT, e.depth.data);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    R.depthSrc = e.depth;
  }
  gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, e.depth ? R.depthTex : blank(gl)); gl.uniform1i(u("depthTex"), 12);
  R.lensL = lensOn ? lensSettings(p, R.src[0], R.src[1], e.depth) : null;
  if (lensOn) { lensUniforms(gl, u, R.lensL); if (opts.lensPrep !== false) lensPrep(R, R.lensL); }
  else { for (const k of [13, 14]) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, blank(gl)); } gl.uniform1i(u("lensTex"), 13); gl.uniform1i(u("lensRt"), 14); }
  if (on && opts.spatial !== "none") spatial(R, { ...e, pxScale: pxs }, opts.spatial ?? "all");
  if (opts.noDraw) return on;
  gl.bindFramebuffer(gl.FRAMEBUFFER, opts.fb ?? null);
  gl.viewport(0, 0, R.canvas.width, R.canvas.height);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

/** Output pixels per full-resolution source pixel (pixel-sized effects keep their size). */
export function pixelScale(outW, src, fullEdge, crop) {
  const fullW = fullEdge ? (fullEdge * src[0]) / Math.max(src[0], src[1]) : src[0];
  return Math.min(1, outW / ((crop?.w ?? 1) * fullW));
}

/** Does this slider dict change anything? (The default edit is the identity.) */
export const isDefault = (p) => SLIDERS.every((s) => get(p, s.name) === s.default)
  && !["rgb", "r", "g", "b"].some((k) => curvePoints(p?.curves, k)) && !p?.crop;

/** A 3D LUT (.cube, red fastest, as photostyle.export.write_cube) of the colour part of an edit:
 * the lattice is drawn through the same shader (no crop, no vignette), read back as float where the
 * browser can render to float (EXT_color_buffer_float), else 8-bit. */
export function bakeCube(e, size = 33, title = "Irodori") {
  const c = document.createElement("canvas");
  c.width = size * size; c.height = size;
  const R = makeGL(c), { gl } = R, n = size * size * size, data = new Float32Array(4 * n);
  for (let b = 0; b < size; b++) for (let g = 0; g < size; g++) for (let r = 0; r < size; r++) {
    const i = 4 * (b * size * size + g * size + r);
    data[i] = r / (size - 1); data[i + 1] = g / (size - 1); data[i + 2] = b / (size - 1); data[i + 3] = 1;
  }
  setImage(R, { data, width: size * size, height: size });
  const p = Object.fromEntries(Object.entries(e.p || {}).filter(([k]) => k !== "crop" && k !== "vig_amount"
    && k !== "grain" && !SPATIAL_KEYS.includes(k)));            // a LUT holds the per-pixel colour part only
  let out, fb = null, float = !!gl.getExtension("EXT_color_buffer_float");
  if (float) {
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, c.width, c.height, 0, gl.RGBA, gl.FLOAT, null);
    fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    float = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    if (!float) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); fb = null; }
  }
  draw(R, { ...e, p }, { mode: 2, dither: 0, fb });
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  if (float) { out = new Float32Array(4 * n); gl.readPixels(0, 0, c.width, c.height, gl.RGBA, gl.FLOAT, out); }
  else { const u8 = new Uint8Array(4 * n); gl.readPixels(0, 0, c.width, c.height, gl.RGBA, gl.UNSIGNED_BYTE, u8); out = Float32Array.from(u8, (v) => v / 255); }
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  const lines = [`TITLE "${title}"`, `LUT_3D_SIZE ${size}`, "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"];
  for (let b = 0; b < size; b++) {
    const row = size - 1 - b;                    // framebuffer rows run bottom-up
    for (let g = 0; g < size; g++) for (let r = 0; r < size; r++) {
      const i = 4 * (row * size * size + g * size + r);
      lines.push(`${out[i].toFixed(6)} ${out[i + 1].toFixed(6)} ${out[i + 2].toFixed(6)}`);
    }
  }
  return lines.join("\n") + "\n";
}

/**
 * Render an edit for export. ``src`` is an image/bitmap/canvas, a float source, or a function
 * (maxEdge) -> source (so a raw file is expanded only up to the GPU's texture limit). Returns the
 * pixels: 8-bit RGBA (dithered) or, with ``float``, 32-bit RGBA in display encoding, top row first.
 */
export function renderPixels(src, e, { edge = 0, space = "srgb", float = false, fullEdge = 0 } = {}) {
  const c = document.createElement("canvas"), R = makeGL(c), { gl } = R;
  const lim = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  let img = typeof src === "function" ? src(lim) : src;
  const W = img.width ?? img.naturalWidth, H = img.height ?? img.naturalHeight;
  if (!img.data && Math.max(W, H) > lim) {
    const s = lim / Math.max(W, H), cv = document.createElement("canvas");
    cv.width = Math.round(W * s); cv.height = Math.round(H * s); cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height); img = cv;
  }
  setImage(R, img);
  let [w, h] = outputSize(R.src[0], R.src[1], e.p?.crop);
  if (edge && Math.max(w, h) > edge) { const s = edge / Math.max(w, h); w = Math.max(1, Math.round(w * s)); h = Math.max(1, Math.round(h * s)); }
  c.width = w; c.height = h;
  let fb = null;
  if (float) {
    if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("16-bit export needs float rendering, which this browser does not offer.");
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
    fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  }
  draw(R, e, { mode: 2, dither: float ? 0 : 1, space, fb, pxScale: pixelScale(w, R.src, fullEdge, e.p?.crop) });
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  const px = float ? new Float32Array(4 * w * h) : new Uint8Array(4 * w * h);
  gl.readPixels(0, 0, w, h, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, px);
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  const row = 4 * w, out = float ? new Float32Array(px.length) : new Uint8ClampedArray(px.length);
  for (let y = 0; y < h; y++) out.set(px.subarray((h - 1 - y) * row, (h - y) * row), y * row);   // bottom-up -> top-down
  return { data: out, width: w, height: h };
}
// ------------------------------------------------------------------ tiled export (Phase 22 task 28)
/** Largest canvas iOS Safari will draw or encode: 4096 x 4096 = 16,777,216 px (its documented
 * canvas area limit). Exports above it are rendered in tiles and encoded without a canvas. */
export const CANVAS_AREA_LIMIT = 4096 * 4096;
/** Output tile edge: 2048 px tiles keep each tile's textures to tens of MB (a 2048^2 RGBA16F
 * texture is 32 MB) on phones, and are few enough (12 for 48 MP) that the per-tile overhead is small. */
export const TILE = 2048;
/** The dehaze light (99th percentile of luminance) comes from a point-sampled copy of the whole
 * photo at this size: 4 million samples estimate a percentile far more finely than it varies. */
const COARSE_EDGE = 2048;

/** An image/bitmap as an export source: windows of it at a scale, drawn through a canvas. */
export function bitmapSource(img) {
  const W = img.width ?? img.naturalWidth, H = img.height ?? img.naturalHeight;
  const draw = (sx, sy, sw, sh, w, h) => {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(img, sx, sy, sw, sh, 0, 0, w, h); return c;
  };
  return {
    width: W, height: H,
    /** [x, y, w, h] in pixels of the image scaled by ``s`` */
    region: ([x, y, w, h], s) => draw(x / s, y / s, w / s, h / s, w, h),
    /** the whole image at most ``edge`` px; ``nearest``: point-sampled (no averaging) */
    proxy: (edge, nearest = false) => {
      const s = Math.min(1, edge / Math.max(W, H)), w = Math.max(1, Math.round(W * s)), h = Math.max(1, Math.round(H * s));
      if (!nearest) return draw(0, 0, W, H, w, h);
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const x = c.getContext("2d"); x.imageSmoothingEnabled = false; x.drawImage(img, 0, 0, W, H, 0, 0, w, h); return c;
    },
  };
}

/**
 * The coarse local means (mid, big) of a large photo, from full-resolution pixels, tile by tile.
 * As in spatial(): the prep pass renders each source tile at full resolution; its core (the tile
 * without the margin the lens blur needs) is reduced 2x into its place in a shared mid texture
 * ([rgb, L], 1/kM resolution) and, through the dark-channel / highlight-excess extraction at 1/2
 * resolution, to 1/8 into a shared big texture. Gaussian blurs of the shared textures follow. The
 * extraction is nonlinear, so computing it from a downsampled copy instead would lose small bright
 * lights (halation) and dark detail (dehaze). Tiles are multiples of 8 px so that the 2x steps align.
 */
function coarseTiled(R, e, source, sc, Ws, Hs, lensR) {
  const { gl } = R, B = R.blur, D = SPEC.detail;
  const half = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
  const fmt = half ? { internal: gl.RGBA16F, type: gl.HALF_FLOAT } : { internal: gl.RGBA8, type: gl.UNSIGNED_BYTE };
  // mid at 1/2 like the one-pass path, or at 1/4 above 24 MP (sigma_mid is still 8+ px there) to keep
  // the two shared mid textures under about 100 MB on a phone
  const kM = Ws * Hs > 24e6 ? 4 : 2, T = 2048, halo = Math.ceil(lensR) + 2;
  const dim = (k) => [Math.ceil(Ws / k), Math.ceil(Hs / k)];
  const mid = [target(gl, ...dim(kM), fmt), target(gl, ...dim(kM), fmt)], big = [target(gl, ...dim(8), fmt), target(gl, ...dim(8), fmt)];
  /** @type {Record<string, any>} */
  const tmp = {};                                    // tile scratch targets, by role and size
  const scratch = (role, w, h) => (tmp[`${role}${w}x${h}`] ??= target(gl, w, h, fmt));
  // src -> dst, reading the sub-rectangle [x, y, w, h] of src (pixels, top-down) into the sub-rectangle
  // [X, Y, W, H] of dst (pixels, top-down), with the blur program's copy/extract modes
  /** @param {any} src @param {number[]} from @param {any} dst @param {number[]} to @param {number} mode */
  const put = (src, from, dst, to, mode) => {
    const [x, y, w, h] = from, [X, Y, W, Hh] = to;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb); gl.viewport(X, dst.h - Y - Hh, W, Hh);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(B.u("src"), 6);
    gl.uniform1i(B.u("mode"), mode); gl.uniform1i(B.u("n"), 0);
    gl.uniform4f(B.u("sub"), x / src.w, 1 - (y + h) / src.h, w / src.w, h / src.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  for (let y0 = 0; y0 < Hs; y0 += T) for (let x0 = 0; x0 < Ws; x0 += T) {
    const cw = Math.min(T, Ws - x0), ch = Math.min(T, Hs - y0);
    const X0 = Math.max(0, x0 - halo), Y0 = Math.max(0, y0 - halo), X1 = Math.min(Ws, x0 + cw + halo), Y1 = Math.min(Hs, y0 + ch + halo);
    const win = source.region([X0, Y0, X1 - X0, Y1 - Y0], sc);
    upload(R, R.tex, 0, win);
    R.linear = !!win.linear; R.texSize = [X1 - X0, Y1 - Y0]; R.win = [X0 / Ws, Y0 / Hs, (X1 - X0) / Ws, (Y1 - Y0) / Hs];
    // prep (stage 1) for this window, with every uniform as draw() set it (and its lens source)
    gl.useProgram(R.prog); gl.uniform4f(R.u("srcWin"), ...R.win);
    if (R.lensL) { lensPrep(R, R.lensL); gl.useProgram(R.prog); }
    const base = scratch("base", X1 - X0, Y1 - Y0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, base.fb); gl.viewport(0, 0, base.w, base.h);
    gl.uniform1i(R.u("stage"), 1); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.uniform1i(R.u("stage"), 0);
    gl.useProgram(B.prog); gl.uniform4f(B.u("thr"), D.halation_thr, 0, 0, 0);   // uniforms go to the program in use
    const core = [x0 - X0, y0 - Y0, cw, ch], h2 = [Math.ceil(cw / 2), Math.ceil(ch / 2)], h4 = [Math.ceil(cw / 4), Math.ceil(ch / 4)];
    if (kM === 2) put(base, core, mid[1], [x0 / 2, y0 / 2, ...h2], 0);
    else { const t2 = scratch("mid", ...h2); put(base, core, t2, [0, 0, ...h2], 0); put(t2, [0, 0, ...h2], mid[1], [x0 / 4, y0 / 4, ...h4], 0); }
    const e2 = scratch("big2", ...h2), e4 = scratch("big4", ...h4);
    put(base, core, e2, [0, 0, ...h2], 2); put(e2, [0, 0, ...h2], e4, [0, 0, ...h4], 0);
    put(e4, [0, 0, ...h4], big[1], [x0 / 8, y0 / 8, Math.ceil(cw / 8), Math.ceil(ch / 8)], 0);
  }
  Object.values(tmp).forEach((t) => { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb); });
  // the Gaussians on the shared textures (as spatial(): the box steps' own blur is subtracted)
  const blur = (a, b, sigma) => {
    gl.uniform1i(B.u("mode"), 0); gl.uniform4f(B.u("sub"), 0, 0, 1, 1);
    if (sigma <= 0.3) return;
    const r = Math.min(24, Math.ceil(3 * sigma)), w = [];
    for (let i = 0; i <= r; i++) w.push(Math.exp(-0.5 * (i / sigma) ** 2));
    const sum = w[0] + 2 * w.slice(1).reduce((u, v) => u + v, 0), wf = new Float32Array(25);
    w.forEach((v, i) => (wf[i] = v / sum)); gl.uniform1fv(B.u("w"), wf); gl.uniform1i(B.u("n"), r + 1);
    for (const [src, dst, dx, dy] of [[a, b, 1, 0], [b, a, 0, 1]]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb); gl.viewport(0, 0, dst.w, dst.h);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(B.u("src"), 6);
      gl.uniform2f(B.u("dir"), dx / src.w, dy / src.h); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  };
  const rest = (sigma, k) => Math.sqrt(Math.max(0, sigma * sigma - (k * k - 1) / 12)) / k, edge = Math.max(Ws, Hs);
  blur(mid[1], mid[0], rest(D.sigma_mid * edge, kM));
  blur(big[1], big[0], rest(D.sigma_big * edge, 8));
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(R.prog);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, mid[1].t); gl.uniform1i(R.u("tMid"), 3);
  gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, big[1].t); gl.uniform1i(R.u("tBig"), 4);
  return [...mid, ...big];
}

/**
 * Render an edit in tiles (export of photos larger than the GPU or the canvas allows). ``source`` is
 * {width, height, region([x, y, w, h], scale), proxy(edge)} (bitmapSource, raw.rawSource). Each
 * output tile is drawn from the source window it maps to (through the crop and geometry), widened
 * by the reach of the 1-px detail means and of the lens blur; the coarse means are computed once,
 * tile by tile at full resolution (coarseTiled), and the dehaze light from a point-sampled copy. Returns 8-bit RGBA, or with
 * ``float`` 16-bit RGB (Uint16Array, 3 channels), top row first.
 */
export function renderTiled(source, e, { edge = 0, space = "srgb", float = false, fullEdge = 0, tile = TILE, onProgress = null } = {}) {
  const p = e.p || {}, crop = p.crop;
  const [w0, h0] = outputSize(source.width, source.height, crop);
  const sc = edge && Math.max(w0, h0) > edge ? edge / Math.max(w0, h0) : 1;     // source scale = output scale
  const Ws = Math.max(1, Math.round(source.width * sc)), Hs = Math.max(1, Math.round(source.height * sc));
  const [w, h] = outputSize(Ws, Hs, crop);
  const c = document.createElement("canvas"), R = makeGL(c), { gl } = R;
  if (float && !gl.getExtension("EXT_color_buffer_float")) throw new Error("16-bit export needs float rendering, which this browser does not offer.");
  const pxs = pixelScale(w, [Ws, Hs], fullEdge || Math.max(source.width, source.height), crop);
  // the whole photo, small and point-sampled (not averaged, as the 99th percentile needs): the dehaze light
  const proxy = source.proxy(Math.min(COARSE_EDGE, Math.max(Ws, Hs)), true);
  setImage(R, proxy);
  R.src = [Ws, Hs]; R.texSize = [proxy.width, proxy.height];
  c.width = 1; c.height = 1;
  const spatialOn = draw(R, e, { mode: 2, space, pxScale: pxs, spatial: "none", noDraw: true, lensPrep: false });   // sets every uniform
  // lens: a tap reaches cap px plus its pyramid footprint (the tap spacing, sqrt(pi / taps) cap); the
  // compressed background is made once from a smooth copy of the whole photo (as the preview's)
  const lensR = R.lensL ? Math.ceil(R.lensL.cap * (1 + Math.sqrt(Math.PI / LS.taps.length))) + 2 : 0;
  if (R.lensL && !R.lensL.band && R.lensL.kc > 1) {
    const sm = source.proxy(Math.min(COARSE_EDGE, Math.max(Ws, Hs)));
    upload(R, R.tex, 0, sm); R.linear = !!sm.linear; R.texSize = [sm.width, sm.height]; R.win = [0, 0, 1, 1];
    gl.useProgram(R.prog); gl.uniform4f(R.u("srcWin"), 0, 0, 1, 1); gl.uniform1i(R.u("linIn"), R.linear ? 1 : 0);
    const L0 = R.lensL, fmt = lensFormat(gl), t0 = target(gl, sm.width, sm.height, fmt);
    gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, blank(gl));
    gl.bindFramebuffer(gl.FRAMEBUFFER, t0.fb); gl.viewport(0, 0, t0.w, t0.h);
    gl.uniform1i(R.u("stage"), 2); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.uniform1i(R.u("stage"), 0);
    R.bg = lensBackground(R, t0, L0); R.bgFixed = true;
    gl.deleteTexture(t0.t); gl.deleteFramebuffer(t0.fb);
  }
  const coarse = spatialOn ? coarseTiled(R, e, source, sc, Ws, Hs, lensR) : [];
  // reach of one output pixel into the source: 3 sigma of the 1-px means, the lens-blur radius, bilinear taps
  const halo = (spatialOn ? Math.ceil(3 * SPEC.detail.sigma_px * pxs) + 2 : 0) + Math.ceil(lensR) + 2;
  const out = float ? new Uint16Array(3 * w * h) : new Uint8ClampedArray(4 * w * h);
  // with the lens on, each window carries a margin of up to 15 % of the long edge, so the tiles are
  // halved to keep a window's textures (the source, the lens pyramid) to a few hundred MB
  if (R.lensL) tile = Math.min(tile, TILE / 2);
  const nx = Math.ceil(w / tile), ny = Math.ceil(h / tile);
  let fbT = null, fb = null;
  for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) {
    const ox = tx * tile, oy = ty * tile, tw = Math.min(tile, w - ox), th = Math.min(tile, h - oy);
    // source window: the tile's border mapped through the geometry (16 points a side), widened by the halo
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k <= 16; k++) for (const [u, v] of [[ox + (tw * k) / 16, oy], [ox + (tw * k) / 16, oy + th], [ox, oy + (th * k) / 16], [ox + tw, oy + (th * k) / 16]]) {
      const [su, sv] = geometryMap(Ws, Hs, crop, u / w, v / h);
      x0 = Math.min(x0, su * Ws); x1 = Math.max(x1, su * Ws); y0 = Math.min(y0, sv * Hs); y1 = Math.max(y1, sv * Hs);
    }
    const X0 = Math.max(0, Math.min(Ws - 1, Math.floor(x0) - halo)), Y0 = Math.max(0, Math.min(Hs - 1, Math.floor(y0) - halo));
    const X1 = Math.min(Ws, Math.max(X0 + 1, Math.ceil(x1) + halo)), Y1 = Math.min(Hs, Math.max(Y0 + 1, Math.ceil(y1) + halo));
    const win = source.region([X0, Y0, X1 - X0, Y1 - Y0], sc);
    upload(R, R.tex, 0, win);
    R.linear = !!win.linear; R.texSize = [X1 - X0, Y1 - Y0]; R.win = [X0 / Ws, Y0 / Hs, (X1 - X0) / Ws, (Y1 - Y0) / Hs];
    if (c.width !== tw || c.height !== th) {
      c.width = tw; c.height = th;
      if (float) {
        if (fbT) { gl.deleteTexture(fbT); gl.deleteFramebuffer(fb); }
        fbT = gl.createTexture(); gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, fbT);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, tw, th, 0, gl.RGBA, gl.FLOAT, null);
        fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fbT, 0);
      }
    }
    draw(R, e, { mode: 2, dither: float ? 0 : 1, space, fb, pxScale: pxs, spatial: "px", tile: { x: ox, y: oy, W: w, H: h } });
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    const px = float ? new Float32Array(4 * tw * th) : new Uint8Array(4 * tw * th);
    gl.readPixels(0, 0, tw, th, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, px);
    for (let y = 0; y < th; y++) {                 // bottom-up tile rows -> top-down output rows
      const src = (th - 1 - y) * 4 * tw, row = oy + y;
      if (float) for (let x = 0; x < tw; x++) for (let k = 0; k < 3; k++) out[3 * (row * w + ox + x) + k] = Math.max(0, Math.min(65535, Math.round(px[src + 4 * x + k] * 65535)));
      else out.set(px.subarray(src, src + 4 * tw), 4 * (row * w + ox));
    }
    onProgress?.((ty * nx + tx + 1) / (nx * ny));
  }
  coarse.forEach((t) => { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb); });
  if (R.bg) { gl.deleteTexture(R.bg.t); gl.deleteFramebuffer(R.bg.fb); R.bg = null; R.bgFixed = false; }
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return float ? { data: out, width: w, height: h, channels: 3 } : { data: out, width: w, height: h };
}

/** Should this export be tiled? Yes when the source or the output exceeds the canvas area limit or
 * the GPU's texture size (``force`` for tests). */
export function needsTiles(srcW, srcH, outW, outH, maxTex) {
  return Math.max(srcW, srcH) > maxTex || srcW * srcH > CANVAS_AREA_LIMIT || outW * outH > CANVAS_AREA_LIMIT;
}
// ------------------------------------------------------------------ edit layers (as photostyle.slider_looks)
const SAMPLES = 16;
const clampTo = (k, v) => { const s = SLIDERS.find((q) => q.name === k); return s ? Math.min(s.max, Math.max(s.min, v)) : v; };
function evalPts(pts, t) {
  const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
  if (xs.length === 2) return ys[0] + ((Math.min(xs[1], Math.max(xs[0], t)) - xs[0]) / (xs[1] - xs[0])) * (ys[1] - ys[0]);
  return Math.min(1, Math.max(0, pchipEval(xs, ys, pchipSlopes(xs, ys), Math.min(xs[xs.length - 1], Math.max(xs[0], t)))));
}
/** outer(inner(x)) sampled at 16 points. */
export function composeCurve(inner, outer) {
  if (!inner) return outer; if (!outer) return inner;
  const out = []; let prev = -1;
  for (let i = 0; i < SAMPLES; i++) { const t = i / (SAMPLES - 1); prev = Math.max(prev, evalPts(outer, evalPts(inner, t))); out.push([t, prev]); }
  return out;
}
/** A slider look at strength ``a``: values scale toward their defaults, curves toward the diagonal. */
export function scaleLook(p, a) {
  const out = {};
  for (const [k, v] of Object.entries(p || {})) {
    if (k === "curves") out[k] = Object.fromEntries(Object.entries(v).map(([c, pts]) => [c, pts.map(([x, y]) => [x, x + a * (y - x)])]));
    else if (k === "bw" || (k.startsWith("grade_") && k.endsWith("_hue"))) out[k] = v;
    else { const d = DEFAULTS[k] ?? 0; out[k] = d + a * (v - d); }
  }
  return out;
}
/** Sum edit layers in order (auto, look, user), as slider_looks.combine. */
export function combine(...layers) {
  const out = {};
  for (const layer of layers) {
    if (!layer) continue;
    for (const [k, v] of Object.entries(layer)) {
      if (k === "curves") { out.curves ??= {}; for (const [c, pts] of Object.entries(v)) out.curves[c] = composeCurve(out.curves[c], pts); }
      else if (k === "crop" || k === "masks") out[k] = v;              // belong to the photo: the last layer's
      else if (k === "bw") out.bw = Math.max(out.bw ?? 0, v);
      else if (k.startsWith("grade_") && k.endsWith("_hue")) { if (layer[k.replace("_hue", "_sat")]) out[k] = v; }
      else { const d = DEFAULTS[k] ?? 0; out[k] = clampTo(k, (out[k] ?? d) + (v - d)); }
    }
  }
  return out;
}
