/** Works out how far an uploaded design is turned, so it can be straightened before it is rebuilt. Pure functions. */
import { isUsableQuad, type Pt } from "./geometry";
import type { Raster } from "./trace";

const DEG = Math.PI / 180;

/** Picks about one pixel in `every`, scattered: regular steps would form lines of their own and mislead the angle. */
export const sampled = (x: number, y: number, every: number) => ((Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(x + y, 83492791)) >>> 8) % every === 0;

/** How sharply the shapes line up in rows when viewed at this angle: high when text sits level. */
function sharpness(ps: Pt[], deg: number, size: number): number {
  const s = Math.sin(deg * DEG), c = Math.cos(deg * DEG), bins = new Float32Array(512), k = 250 / size;
  for (const p of ps) { const v = (-p.x * s + p.y * c) * k + 256, i = Math.floor(v); if (i >= 0 && i < 511) { bins[i] += 1 - (v - i); bins[i + 1] += v - i; } }
  let e = 0;
  for (let i = 1; i < 512; i++) e += (bins[i] - bins[i - 1]) ** 2;
  return e;
}

function extent(ps: Pt[], deg: number) {
  const s = Math.sin(deg * DEG), c = Math.cos(deg * DEG);
  const u = ps.map((p) => p.x * c + p.y * s).sort((a, b) => a - b), v = ps.map((p) => -p.x * s + p.y * c).sort((a, b) => a - b);
  const cut = Math.floor(ps.length * 0.001);
  return { u0: u[cut], u1: u[u.length - 1 - cut], v0: v[cut], v1: v[v.length - 1 - cut] };
}

/** For flowing script: the direction in which the lettering is most tightly packed into a line. 0 if the shape is not line-like. */
function longAxis(ps: Pt[]): number {
  const spread = (d: number) => { const s = Math.sin(d * DEG), c = Math.cos(d * DEG); return ps.reduce((sum, p) => sum + Math.abs(-p.x * s + p.y * c), 0); };
  let best = 0, least = Infinity, most = 0;
  for (let d = -89; d <= 90; d++) { const v = spread(d); if (v < least) { least = v; best = d; } most = Math.max(most, v); }
  return most > least * 2.5 && Math.abs(best) > 4 ? best : 0; // small leans are often part of the style
}

/** Degrees clockwise the design is turned, in (-90, 90]. 0 when it is level or there is no clear answer. Upside down cannot be told. */
export function tiltOf(points: Pt[], quarterTurns = true): number {
  if (points.length < 60) return 0;
  const cx = points.reduce((s, p) => s + p.x, 0) / points.length, cy = points.reduce((s, p) => s + p.y, 0) / points.length;
  // Pixels sit on a grid that itself lines up at 0, 45 and 90 degrees; scatter them within their pixel so only the design counts.
  let seed = 7;
  const jitter = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  const ps = points.map((p) => ({ x: p.x - cx + jitter() * 1.5, y: p.y - cy + jitter() * 1.5 }));
  const size = Math.max(...ps.map((p) => Math.hypot(p.x, p.y))) || 1;
  // Rows or upright strokes: either lines up at the right angle.
  const score = (d: number) => Math.max(sharpness(ps, d, size), sharpness(ps, d + 90, size));
  const scan: { d: number; e: number }[] = [];
  for (let d = -45; d < 45; d += 1) scan.push({ d, e: score(d) });
  let best = scan.reduce((a, b) => (b.e > a.e ? b : a));
  const typical = scan.map((s) => s.e).sort((a, b) => a - b)[scan.length >> 1];
  if (best.e < typical * 1.35) return quarterTurns ? longAxis(ps) : 0; // no straight rows: script lettering, or a round shape
  for (const step of [0.5, 0.25, 0.1]) for (const d of [best.d - step, best.d + step]) { const e = score(d); if (e > best.e) best = { d, e }; }
  if (!quarterTurns) return best.d;
  // Lettering runs along the longer side. An already level design is only turned when it is clearly a line on its side.
  const x = extent(ps, best.d), long = (x.v1 - x.v0) / (x.u1 - x.u0 || 1);
  if (long > (Math.abs(best.d) < 2 ? 2.5 : 1.15)) return best.d > 0 ? best.d - 90 : best.d + 90;
  return best.d;
}

export function shrink(r: Raster, side: number): { raster: Raster; scale: number } {
  const s = Math.min(1, side / Math.max(r.width, r.height)), width = Math.max(8, Math.round(r.width * s)), height = Math.max(8, Math.round(r.height * s));
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (Math.min(r.height - 1, Math.floor((y + 0.5) / s)) * r.width + Math.min(r.width - 1, Math.floor((x + 0.5) / s))) * 4, o = (y * width + x) * 4;
    for (let c = 0; c < 4; c++) data[o + c] = r.data[i + c];
  }
  return { raster: { data, width, height }, scale: r.width / width };
}

export type Framing = { corners: Pt[]; tilt: number; /** The plain colour around the design. */ paper: string; /** True when the frame follows a four-sided board. */ board: boolean };

const hexOf = (c: number[]) => `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;

/** The corners of a solid four-sided board (TL, TR, BR, BL), just inside its edge; null if the shapes do not fill one. */
function boardCorners(ps: Pt[]): Pt[] | null {
  const far = (f: (p: Pt) => number) => ps.reduce((a, b) => (f(b) > f(a) ? b : a));
  const xs = ps.map((p) => p.x).reduce((a, b) => [Math.min(a[0], b), Math.max(a[1], b)], [Infinity, -Infinity]);
  const ys = ps.map((p) => p.y).reduce((a, b) => [Math.min(a[0], b), Math.max(a[1], b)], [Infinity, -Infinity]);
  const w = xs[1] - xs[0] || 1, h = ys[1] - ys[0] || 1; // compared in a square, so long boards work too
  const q = [far((p) => -p.x / w - p.y / h), far((p) => p.x / w - p.y / h), far((p) => p.x / w + p.y / h), far((p) => -p.x / w + p.y / h)];
  const area = Math.abs(q.reduce((s, p, i) => { const n = q[(i + 1) % 4]; return s + p.x * n.y - n.x * p.y; }, 0)) / 2;
  const fill = ps.length / area;
  if (!(fill > 0.8 && fill < 1.04) || !isUsableQuad(q)) return null;
  const within = (p: Pt) => q.every((c, i) => { const n = q[(i + 1) % 4]; return (n.x - c.x) * (p.y - c.y) - (n.y - c.y) * (p.x - c.x) > -1.5 * Math.hypot(n.x - c.x, n.y - c.y); });
  if (ps.filter(within).length < ps.length * 0.985) return null; // shapes stick out: lettering, not a board
  const cx = q.reduce((s, p) => s + p.x, 0) / 4, cy = q.reduce((s, p) => s + p.y, 0) / 4, trim = 0.985;
  return q.map((p) => ({ x: cx + (p.x - cx) * trim, y: cy + (p.y - cy) * trim }));
}

/** If the picture is a design on a plain background, the frame that fits it, turned to match. Null for a photo of a scene. */
export function frameDesign(photo: Raster): Framing | null {
  const { raster, scale } = shrink(photo, 700), { width: w, height: h, data } = raster, rim: number[] = [];
  for (let x = 0; x < w; x++) for (const y of [1, h - 2]) rim.push(y * w + x);
  for (let y = 0; y < h; y++) for (const x of [1, w - 2]) rim.push(y * w + x);
  const plain = [0, 1, 2].map((c) => rim.map((i) => data[i * 4 + c]).sort((x, y) => x - y)[rim.length >> 1]);
  const off = (i: number) => Math.hypot(data[i * 4] - plain[0], data[i * 4 + 1] - plain[1], data[i * 4 + 2] - plain[2]);
  if (rim.filter((i) => off(i) < 40).length < rim.length * 0.93) return null; // not one plain colour all round
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < mask.length; i++) mask[i] = off(i) < 60 ? 1 : 0;
  const all: Pt[] = [];
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = y * w + x;
    if (!mask[i] && !mask[i - 1] && !mask[i + 1] && !mask[i - w] && !mask[i + w]) all.push({ x: x + 0.5, y: y + 0.5 }); // single-px noise ignored
  }
  if (all.length < 150) return null;
  const board = boardCorners(all);
  if (board) return { tilt: 0, board: true, paper: hexOf(plain), corners: board.map((p) => ({ x: p.x * scale, y: p.y * scale })) };
  if (all.length > w * h * 0.7) return null;
  const every = Math.max(1, Math.floor(all.length / 9000)), ps = all.filter((p) => sampled(Math.floor(p.x), Math.floor(p.y), every));
  const tilt = tiltOf(ps), e = extent(ps, tilt), pad = 0.12 * Math.min(e.u1 - e.u0, e.v1 - e.v0) + 6;
  const s = Math.sin(tilt * DEG), c = Math.cos(tilt * DEG);
  const back = (u: number, v: number): Pt => ({ x: (u * c - v * s) * scale, y: (u * s + v * c) * scale });
  return {
    tilt, board: false, paper: hexOf(plain),
    corners: [back(e.u0 - pad, e.v0 - pad), back(e.u1 + pad, e.v0 - pad), back(e.u1 + pad, e.v1 + pad), back(e.u0 - pad, e.v1 + pad)],
  };
}

/** Same corners with a different one called top left: turns the result a quarter turn. */
export const quarterTurn = (q: Pt[], way: 1 | -1): Pt[] => q.map((_, i) => q[(i + way + 4) % 4]);

/** Corners turned about their centre. */
export function turnFrame(q: Pt[], deg: number): Pt[] {
  const cx = q.reduce((s, p) => s + p.x, 0) / 4, cy = q.reduce((s, p) => s + p.y, 0) / 4, s = Math.sin(deg * DEG), c = Math.cos(deg * DEG);
  return q.map((p) => ({ x: cx + (p.x - cx) * c - (p.y - cy) * s, y: cy + (p.x - cx) * s + (p.y - cy) * c }));
}
