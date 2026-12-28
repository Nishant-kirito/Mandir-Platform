/** Finds and reads the words in a photo, off the main thread. Models: PaddleOCR PP-OCRv5 (scripts/fetch-sign-reader.mjs). */
import * as ort from "onnxruntime-web/wasm";
import { apply, squareToQuad, type Pt } from "./geometry";
import type { TextLine } from "./reader";
import { contours, signedArea, type Raster } from "./trace";

ort.env.wasm.numThreads = 1; // more would need special server headers
ort.env.wasm.wasmPaths = { wasm: new URL("onnxruntime-web/ort-wasm-simd-threaded.wasm", import.meta.url).href };
ort.env.logLevel = "error";

const files = (name: string) => `${self.location.origin}/sign-reader/${name}`;
const load = async (url: string) => { const r = await fetch(url); if (!r.ok) throw new Error("The text reader could not be loaded."); return r; };
const model = async (name: string) => ort.InferenceSession.create(new Uint8Array(await (await load(files(`${name}.onnx`))).arrayBuffer()));
let finder: Promise<ort.InferenceSession> | null = null;
const LETTER = new RegExp("[\\p{L}\\p{N}]", "u");
type Script = "latin" | "devanagari";
const readers: Partial<Record<Script, Promise<{ session: ort.InferenceSession; chars: string[] }>>> = {};
const reader = (s: Script) => (readers[s] ??= Promise.all([model(s), load(files(`${s}.json`)).then((r) => r.json())]).then(([session, list]) => ({ session, chars: ["", ...list, " "] })));

/** Average of the source area under each output pixel when shrinking, smooth when enlarging. RGBA in, planar BGR out. */
function resample(src: Raster, quad: Pt[], w: number, h: number, total: number, norm: (v: number, c: number) => number): Float32Array {
  const out = new Float32Array(3 * h * total), m = squareToQuad(quad), { data, width, height } = src;
  const n = Math.min(4, Math.max(1, Math.ceil(Math.hypot(quad[3].x - quad[0].x, quad[3].y - quad[0].y) / h)));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sum = [0, 0, 0];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const p = apply(m, { x: (x + (i + 0.5) / n) / w, y: (y + (j + 0.5) / n) / h });
      const fx = Math.min(width - 1.001, Math.max(0, p.x - 0.5)), fy = Math.min(height - 1.001, Math.max(0, p.y - 0.5));
      const ix = Math.floor(fx), iy = Math.floor(fy), u = fx - ix, v = fy - iy, a = (iy * width + ix) * 4, b = a + width * 4;
      for (let c = 0; c < 3; c++) sum[c] += (data[a + c] * (1 - u) + data[a + 4 + c] * u) * (1 - v) + (data[b + c] * (1 - u) + data[b + 4 + c] * u) * v;
    }
    for (let c = 0; c < 3; c++) out[c * h * total + y * total + x] = norm(sum[2 - c] / (n * n), c);
  }
  return out;
}

function hull(points: Pt[]): Pt[] {
  const ps = points.slice().sort((a, b) => a.x - b.x || a.y - b.y), half = (list: Pt[]) => {
    const h: Pt[] = [];
    for (const p of list) {
      while (h.length > 1 && (h[h.length - 1].x - h[h.length - 2].x) * (p.y - h[h.length - 2].y) - (h[h.length - 1].y - h[h.length - 2].y) * (p.x - h[h.length - 2].x) <= 0) h.pop();
      h.push(p);
    }
    return h.slice(0, -1);
  };
  return [...half(ps), ...half(ps.slice().reverse())];
}

/** The smallest rectangle round some points, grown a little (the finder marks only the core of each word), longest side first. */
function rectangle(points: Pt[], area: number): Pt[] | null {
  const h = hull(points);
  let best: { size: number; c: number; s: number; u0: number; u1: number; v0: number; v1: number } | null = null;
  h.forEach((p, i) => {
    const q = h[(i + 1) % h.length], len = Math.hypot(q.x - p.x, q.y - p.y);
    if (!len) return;
    const c = (q.x - p.x) / len, s = (q.y - p.y) / len, u = h.map((k) => k.x * c + k.y * s), v = h.map((k) => -k.x * s + k.y * c);
    const r = { c, s, u0: Math.min(...u), u1: Math.max(...u), v0: Math.min(...v), v1: Math.max(...v) }, size = (r.u1 - r.u0) * (r.v1 - r.v0);
    if (!best || size < best.size) best = { ...r, size };
  });
  if (!best) return null;
  let { c, s, u0, u1, v0, v1 } = best as { c: number; s: number; u0: number; u1: number; v0: number; v1: number };
  const grow = (Math.max(area, (u1 - u0) * (v1 - v0)) * 1.5) / (2 * (u1 - u0 + v1 - v0));
  u0 -= grow; v0 -= grow; u1 += grow; v1 += grow;
  const at = (u: number, v: number) => ({ x: u * c - v * s, y: u * s + v * c });
  let q = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)];
  if (u1 - u0 < v1 - v0) q = [q[1], q[2], q[3], q[0]];
  return q[1].x < q[0].x ? [q[2], q[3], q[0], q[1]] : q;
}

async function findWords(photo: Raster, side: number): Promise<Pt[][]> {
  finder ??= model("find");
  const session = await finder, k = side / Math.max(photo.width, photo.height), size = (v: number) => Math.max(32, Math.round((v * k) / 32) * 32);
  const w = size(photo.width), h = size(photo.height), mean = [0.485, 0.456, 0.406], dev = [0.229, 0.224, 0.225];
  const whole = [{ x: 0, y: 0 }, { x: photo.width, y: 0 }, { x: photo.width, y: photo.height }, { x: 0, y: photo.height }];
  const input = resample(photo, whole, w, h, w, (v, c) => (v / 255 - mean[c]) / dev[c]);
  const map = (await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, h, w]) }))[session.outputNames[0]].data as Float32Array;
  const out: Pt[][] = [];
  for (const loop of contours(map.map((v) => v + 0.2), w, h)) { // outlines where the map crosses 0.3
    const area = -signedArea(loop);
    if (area < 25) continue;
    const q = rectangle(loop, area);
    if (q) out.push(q.map((p) => ({ x: (p.x / w) * photo.width, y: (p.y / h) * photo.height })));
  }
  return out;
}

async function readLine(photo: Raster, q: Pt[], script: Script): Promise<{ text: string; score: number }> {
  const { session, chars } = await reader(script), H = 48;
  const w = Math.min(1600, Math.max(8, Math.round((H * Math.hypot(q[1].x - q[0].x, q[1].y - q[0].y)) / Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y)))), total = Math.max(320, w);
  const input = resample(photo, q, w, H, total, (v) => v / 127.5 - 1), out = (await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, H, total]) }))[session.outputNames[0]];
  const [, steps, classes] = out.dims as number[], p = out.data as Float32Array;
  let text = "", sum = 0, n = 0, last = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let c = 1; c < classes; c++) if (p[t * classes + c] > p[t * classes + best]) best = c;
    if (best && best !== last) { text += chars[best] ?? ""; sum += p[t * classes + best]; n++; }
    last = best;
  }
  return { text: text.trim(), score: n ? sum / n : 0 };
}

async function read(photo: Raster): Promise<TextLine[]> {
  // Two sizes: huge lettering is found best in a small picture, fine print in a larger one.
  const boxes = [...(await findWords(photo, 640)), ...(await findWords(photo, 960))], found: TextLine[] = [];
  for (const q of boxes) {
    const len = Math.hypot(q[1].x - q[0].x, q[1].y - q[0].y), tall = Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y);
    if (tall < 8) continue;
    // The box does not say which way up the words are, so let the reader decide.
    let best: TextLine | null = null;
    for (const turn of len < tall * 1.5 ? [0, 2, 1, 3] : [0, 2]) {
      const quad = q.map((_, i) => q[(i + turn) % 4]);
      for (const script of ["latin", "devanagari"] as Script[]) {
        if (script === "devanagari" && best && best.score > 0.9) continue;
        const r = await readLine(photo, quad, script);
        if (r.text && (!best || r.score > best.score + (turn ? 0.08 : script === "devanagari" ? 0.03 : 0))) best = { quad, ...r };
      }
      if (best && best.score > 0.93) break;
    }
    if (best && best.score > 0.6 && LETTER.test(best.text)) found.push(best);
  }
  const area = (l: TextLine) => Math.abs(signedArea(l.quad)), worth = (l: TextLine) => l.score * Math.sqrt(area(l));
  const box = (l: TextLine) => ({ x0: Math.min(...l.quad.map((p) => p.x)), x1: Math.max(...l.quad.map((p) => p.x)), y0: Math.min(...l.quad.map((p) => p.y)), y1: Math.max(...l.quad.map((p) => p.y)) });
  const inside = (p: Pt, q: Pt[]) => { const s = q.map((a, i) => { const b = q[(i + 1) % 4]; return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }); return s.every((v) => v >= 0) || s.every((v) => v <= 0); };
  const covered = (a: TextLine, b: TextLine) => { // share of the smaller line that lies in the other
    const [small, big] = area(a) < area(b) ? [a, b] : [b, a], m = squareToQuad(small.quad);
    if (box(small).x0 > box(big).x1 || box(big).x0 > box(small).x1) return 0;
    let hit = 0;
    for (let i = 0; i < 100; i++) if (inside(apply(m, { x: ((i % 10) + 0.5) / 10, y: (Math.floor(i / 10) + 0.5) / 10 }), big.quad)) hit++;
    return hit / 100;
  };
  const kept: TextLine[] = [];
  for (const l of found.sort((a, b) => worth(b) - worth(a))) if (kept.every((k) => covered(k, l) < 0.4)) kept.push(l);
  // Large words are found one by one; join neighbours on the same line and read them together, which also recovers a small "&".
  for (let i = 0; i < kept.length; i++) for (let j = 0; j < kept.length; j++) {
    const quad = i === j ? null : joined(kept[i].quad, kept[j].quad);
    if (!quad) continue;
    const parts = [kept[i], kept[j]], script: Script = /[\u0900-\u097f]/.test(parts[0].text + parts[1].text) ? "devanagari" : "latin", r = await readLine(photo, quad, script);
    if (r.score < Math.min(parts[0].score, parts[1].score) - 0.08 || r.text.length < parts[0].text.length + parts[1].text.length) continue;
    const whole = { quad, ...r };
    const rest = kept.filter((k) => !parts.includes(k) && covered(k, whole) < 0.4);
    kept.length = 0;
    kept.push(whole, ...rest);
    i = -1;
    break;
  }
  return kept.sort((a, b) => worth(b) - worth(a));
}

/** One box round two that follow each other on a line, or null if they do not. */
function joined(a: Pt[], b: Pt[]): Pt[] | null {
  const len = Math.hypot(a[1].x - a[0].x, a[1].y - a[0].y), tall = Math.hypot(a[3].x - a[0].x, a[3].y - a[0].y), c = (a[1].x - a[0].x) / len, s = (a[1].y - a[0].y) / len;
  const flat = (p: Pt) => ({ x: (p.x - a[0].x) * c + (p.y - a[0].y) * s, y: -(p.x - a[0].x) * s + (p.y - a[0].y) * c }), o = b.map(flat), high = Math.hypot(b[3].x - b[0].x, b[3].y - b[0].y);
  const x0 = Math.min(...o.map((p) => p.x)), x1 = Math.max(...o.map((p) => p.x)), y0 = Math.min(0, ...o.map((p) => p.y)), y1 = Math.max(tall, ...o.map((p) => p.y)), gap = x0 - len;
  if (o[1].x < o[0].x || gap < -0.6 * tall || gap > 1.3 * tall || x0 < 0.3 * len || high < 0.6 * tall || high > 1.6 * tall || y1 - y0 > 1.45 * Math.max(tall, high)) return null;
  const back = (x: number, y: number) => ({ x: a[0].x + x * c - y * s, y: a[0].y + x * s + y * c });
  return [back(0, y0), back(Math.max(len, x1), y0), back(Math.max(len, x1), y1), back(0, y1)];
}

let queue: Promise<unknown> = Promise.resolve();
self.onmessage = (e: MessageEvent<{ id: number; photo: Raster }>) => {
  const { id, photo } = e.data;
  queue = queue.then(() => read(photo)).then((lines) => self.postMessage({ id, lines }), (err) => self.postMessage({ id, error: String(err?.message ?? err) }));
};
