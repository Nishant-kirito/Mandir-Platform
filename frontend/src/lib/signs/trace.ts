/** Rebuilds a sign's shapes from a photo of it: flatten, find its colours, outline each coloured shape. Pure functions. */
import { outlinePath } from "./curvefit";
import { apply, squareToQuad, type Pt } from "./geometry";

export type Raster = { data: Uint8ClampedArray; width: number; height: number };
export type PaletteColor = { id: number; hex: string; lab: number[]; /** Share of the area, 0-1. */ share: number; /** Reaches the edge of the marked area, so probably the board. */ background: boolean };
export type Piece = { id: string; colorId: number; d: string; area: number; box: { x0: number; y0: number; x1: number; y1: number } };

/** The marked area seen face-on. `aspect` is its true height / width. */
export function flatten(photo: Raster, corners: Pt[], aspect: number, longSide?: number): Raster {
  const side = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
  const seen = Math.max(side(corners[0], corners[1]), side(corners[3], corners[2]), side(corners[0], corners[3]) / aspect, side(corners[1], corners[2]) / aspect);
  const long = longSide ?? Math.min(1400, Math.max(700, seen * 1.5 * Math.max(1, aspect)));
  const width = Math.max(8, Math.round(aspect > 1 ? long / aspect : long)), height = Math.max(8, Math.round(width * aspect));
  const m = squareToQuad(corners), out = new Uint8ClampedArray(width * height * 4), { data, width: pw, height: ph } = photo;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = apply(m, { x: (x + 0.5) / width, y: (y + 0.5) / height });
    const fx = Math.min(pw - 1.001, Math.max(0, p.x - 0.5)), fy = Math.min(ph - 1.001, Math.max(0, p.y - 0.5));
    const ix = Math.floor(fx), iy = Math.floor(fy), u = fx - ix, v = fy - iy, i = (iy * pw + ix) * 4, j = i + pw * 4, o = (y * width + x) * 4;
    for (let c = 0; c < 3; c++) out[o + c] = (data[i + c] * (1 - u) + data[i + 4 + c] * u) * (1 - v) + (data[j + c] * (1 - u) + data[j + 4 + c] * u) * v;
    out[o + 3] = 255;
  }
  return { data: out, width, height };
}

// ---- colour. Lightness counts less than hue, so shading across a board does not split it into several colours.
const L_WEIGHT = 0.6;
const LINEAR = Array.from({ length: 256 }, (_, v) => (v <= 10 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
const cube = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);

function toLab(r: Raster): Float32Array {
  const n = r.width * r.height, out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const R = LINEAR[r.data[i * 4]], G = LINEAR[r.data[i * 4 + 1]], B = LINEAR[r.data[i * 4 + 2]];
    const x = cube((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.9505), y = cube(0.2126 * R + 0.7152 * G + 0.0722 * B), z = cube((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.089);
    out[i * 3] = (116 * y - 16) * L_WEIGHT; out[i * 3 + 1] = 500 * (x - y); out[i * 3 + 2] = 200 * (y - z);
  }
  return out;
}
const gap = (a: ArrayLike<number>, i: number, b: ArrayLike<number>) => Math.hypot(a[i] - b[0], a[i + 1] - b[1], a[i + 2] - b[2]);
const MERGE = 13;

export type Analysis = { raster: Raster; lab: Float32Array; palette: PaletteColor[] };

/** Even out lighting that falls off across the board, judged from the background colour. Returns null if there is little to fix. */
function relight({ raster, lab, palette }: Analysis): Raster | null {
  const { data, width: w, height: h } = raster, bg = palette.reduce((a, b) => (b.share > a.share ? b : a));
  const lum = (i: number) => 0.3 * data[i * 4] + 0.59 * data[i * 4 + 1] + 0.11 * data[i * 4 + 2];
  // Least squares plane: brightness = c0 + c1 x + c2 y over background pixels.
  const m = [0, 0, 0, 0, 0, 0], r = [0, 0, 0];
  for (let y = 3; y < h - 3; y += 4) for (let x = 3; x < w - 3; x += 4) {
    const i = y * w + x;
    if (gap(lab, i * 3, bg.lab) > MERGE) continue;
    const u = x / w - 0.5, v = y / h - 0.5, l = lum(i);
    m[0]++; m[1] += u; m[2] += v; m[3] += u * u; m[4] += u * v; m[5] += v * v;
    r[0] += l; r[1] += u * l; r[2] += v * l;
  }
  const det = (a: number[]) => a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
  const M = [m[0], m[1], m[2], m[1], m[3], m[4], m[2], m[4], m[5]], D = det(M);
  if (m[0] < 200 || !D) return null;
  const c = [0, 1, 2].map((k) => det(M.map((v, i) => (i % 3 === k ? r[(i - k) / 3] : v))) / D);
  if (c[0] < 40 || Math.abs(c[1]) + Math.abs(c[2]) < 0.04 * c[0]) return null; // dark boards say too little about the light
  const out = new Uint8ClampedArray(data);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = c[0] / Math.max(0.4 * c[0], c[0] + c[1] * (x / w - 0.5) + c[2] * (y / h - 0.5)), o = (y * w + x) * 4;
    out[o] = data[o] * k; out[o + 1] = data[o + 1] * k; out[o + 2] = data[o + 2] * k;
  }
  return { data: out, width: w, height: h };
}

export function analyse(raster: Raster, maxColors = 6): Analysis {
  const first = findColours(raster, maxColors), even = relight(first);
  return even ? findColours(even, maxColors) : first;
}

/** The sign's main colours. Only flat areas are sampled: edge pixels are blends and would show up as false colours. */
function findColours(raster: Raster, maxColors: number): Analysis {
  const { width: w, height: h, data } = raster, lab = toLab(raster);
  const step = Math.max(1, Math.round(Math.sqrt((w * h) / 24000))), flat: number[] = [], all: number[] = [];
  for (let y = 2; y < h - 2; y += step) for (let x = 2; x < w - 2; x += step) {
    const i = y * w + x, here = [lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]];
    all.push(i);
    if (Math.max(gap(lab, (i - 2) * 3, here), gap(lab, (i + 2) * 3, here), gap(lab, (i - 2 * w) * 3, here), gap(lab, (i + 2 * w) * 3, here)) < 9) flat.push(i);
  }
  const px = flat.length > all.length * 0.15 ? flat : all;
  const colour = (i: number) => [lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]];
  // Start from the average, then repeatedly add the colour worst served so far (ignoring the odd outlier).
  let centres = [0, 1, 2].map((c) => px.reduce((s, i) => s + lab[i * 3 + c], 0) / px.length);
  let set = [centres];
  const settle = () => {
    for (let round = 0; round < 8; round++) {
      const sum = set.map(() => [0, 0, 0, 0]);
      for (const i of px) {
        let best = 0, bd = Infinity;
        set.forEach((c, k) => { const d = gap(lab, i * 3, c); if (d < bd) { bd = d; best = k; } });
        for (let c = 0; c < 3; c++) sum[best][c] += lab[i * 3 + c];
        sum[best][3]++;
      }
      set = set.map((c, k) => (sum[k][3] ? [0, 1, 2].map((j) => sum[k][j] / sum[k][3]) : c));
    }
  };
  while (set.length < maxColors + 2) {
    const far = px.map((i) => ({ i, d: Math.min(...set.map((c) => gap(lab, i * 3, c))) })).sort((a, b) => b.d - a.d);
    const pick = far[Math.floor(px.length * 0.004)];
    if (!pick || pick.d < MERGE) break;
    set.push(colour(pick.i));
    settle();
  }
  const count = () => {
    const members: number[][] = set.map(() => []);
    for (const i of px) {
      let best = 0, bd = Infinity;
      set.forEach((c, k) => { const d = gap(lab, i * 3, c); if (d < bd) { bd = d; best = k; } });
      members[best].push(i);
    }
    return members;
  };
  for (;;) { // drop rare colours, join near-identical ones
    const members = count();
    const rare = set.length > 1 ? members.findIndex((m) => m.length < px.length * 0.003) : -1;
    if (rare >= 0) { set.splice(rare, 1); continue; }
    let pair: number[] | null = null, close = MERGE;
    set.forEach((a, i) => set.forEach((b, j) => { if (j > i && gap(a, 0, b) < close) { close = gap(a, 0, b); pair = [i, j]; } }));
    if (!pair && set.length > maxColors) set.forEach((a, i) => set.forEach((b, j) => { if (j > i && (pair === null || gap(a, 0, b) < close)) { close = gap(a, 0, b); pair = [i, j]; } }));
    if (!pair) break;
    const [i, j] = pair as number[], ni = members[i].length, nj = members[j].length;
    set[i] = set[i].map((v, c) => (v * ni + set[j][c] * nj) / (ni + nj));
    set.splice(j, 1);
  }
  const members = count(), edge = set.map(() => 0);
  let edges = 0;
  const visit = (i: number) => {
    let best = 0, bd = Infinity;
    set.forEach((c, k) => { const d = gap(lab, i * 3, c); if (d < bd) { bd = d; best = k; } });
    edge[best]++; edges++;
  };
  for (let x = 0; x < w; x += 3) { visit(2 * w + x); visit((h - 3) * w + x); }
  for (let y = 0; y < h; y += 3) { visit(y * w + 2); visit(y * w + w - 3); }
  const top = edge.indexOf(Math.max(...edge));
  const palette = set.map((c, id) => {
    const mid = [0, 1, 2].map((ch) => { const v = members[id].map((i) => data[i * 4 + ch]).sort((a, b) => a - b); return v[v.length >> 1] ?? 0; });
    return { id, lab: c, share: members[id].length / px.length, background: id === top || edge[id] > 0.15 * edges, hex: `#${mid.map((v) => v.toString(16).padStart(2, "0")).join("")}` };
  });
  return { raster, lab, palette };
}

/** 1 where a pixel is closest to a background colour. */
export function backgroundMask({ lab, palette, raster }: Analysis): Uint8Array {
  const out = new Uint8Array(raster.width * raster.height);
  for (let i = 0; i < out.length; i++) {
    let best = palette[0], bd = Infinity;
    for (const c of palette) { const d = gap(lab, i * 3, c.lab); if (d < bd) { bd = d; best = c; } }
    out[i] = best.background ? 1 : 0;
  }
  return out;
}

// ---- shapes

function soften(src: Float32Array, w: number, h: number, r: number): Float32Array {
  if (r <= 0) return src;
  const size = 2 * r + 1, tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let k = -r; k <= r; k++) s += src[y * w + Math.min(w - 1, Math.max(0, x + k))]; tmp[y * w + x] = s / size; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let k = -r; k <= r; k++) s += tmp[Math.min(h - 1, Math.max(0, y + k)) * w + x]; out[y * w + x] = s / size; }
  return out;
}

// Marching squares, shape on the left of travel. Edges: 0 top, 1 right, 2 bottom, 3 left. Cell bits: TL 8, TR 4, BR 2, BL 1.
const CASES: number[][] = [[], [2, 3], [1, 2], [1, 3], [0, 1], [0, 1, 2, 3], [0, 2], [0, 3], [3, 0], [2, 0], [3, 0, 1, 2], [1, 0], [3, 1], [2, 1], [3, 2], []];

/** Closed outlines where the field crosses 0.5, in px (pixel centres at +0.5). */
export function contours(field: Float32Array, w: number, h: number): Pt[][] {
  const W = w + 2, H = h + 2; // an empty border closes shapes that touch the edge
  const at = (x: number, y: number) => (x < 1 || y < 1 || x > w || y > h ? 0 : field[(y - 1) * w + x - 1]);
  const next = new Int32Array(W * H * 2).fill(-1);
  const edge = (x: number, y: number, e: number) => (e === 0 ? (y * W + x) * 2 : e === 2 ? ((y + 1) * W + x) * 2 : e === 3 ? (y * W + x) * 2 + 1 : (y * W + x + 1) * 2 + 1);
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const c = CASES[(at(x, y) > 0.5 ? 8 : 0) + (at(x + 1, y) > 0.5 ? 4 : 0) + (at(x + 1, y + 1) > 0.5 ? 2 : 0) + (at(x, y + 1) > 0.5 ? 1 : 0)];
    for (let k = 0; k < c.length; k += 2) next[edge(x, y, c[k])] = edge(x, y, c[k + 1]);
  }
  const where = (e: number): Pt => {
    const cell = e >> 1, x = cell % W, y = (cell - x) / W, vertical = e & 1, a = at(x, y), b = vertical ? at(x, y + 1) : at(x + 1, y);
    const t = Math.min(0.99, Math.max(0.01, (0.5 - a) / (b - a)));
    return { x: x - 0.5 + (vertical ? 0 : t), y: y - 0.5 + (vertical ? t : 0) };
  };
  const loops: Pt[][] = [];
  for (let s = 0; s < next.length; s++) {
    if (next[s] < 0) continue;
    const loop: Pt[] = [];
    for (let e = s; next[e] >= 0; ) { loop.push(where(e)); const n = next[e]; next[e] = -1; e = n; }
    if (loop.length > 2) loops.push(loop);
  }
  return loops;
}

export const signedArea = (l: Pt[]) => l.reduce((s, p, i) => { const q = l[(i + 1) % l.length]; return s + p.x * q.y - q.x * p.y; }, 0) / 2;

function inside(p: Pt, l: Pt[]): boolean {
  let hit = false;
  for (let i = 0, j = l.length - 1; i < l.length; j = i++) if (l[i].y > p.y !== l[j].y > p.y && p.x < ((l[j].x - l[i].x) * (p.y - l[i].y)) / (l[j].y - l[i].y) + l[i].x) hit = !hit;
  return hit;
}

export type TraceOptions = { /** 0 (every detail) to 4 (very smooth). */ smooth: number; /** Shapes smaller than this many px² are left out. */ minArea: number };

/** Too small to be more than a stray pixel or two, in px². */
const GRAIN = 4;
const bounds = (pts: Pt[]) => pts.reduce((b, p) => ({ x0: Math.min(b.x0, p.x), y0: Math.min(b.y0, p.y), x1: Math.max(b.x1, p.x), y1: Math.max(b.y1, p.y) }), { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity });

/** Outlines of everything above 0.5 in a field, as separate shapes with holes. */
export function outlineField(raw: Float32Array, w: number, h: number, colorId: number, { smooth, minArea }: TraceOptions): { pieces: Piece[]; skipped: Piece["box"][] } {
  const out: Piece[] = [], skipped: Piece["box"][] = [], field = soften(raw, w, h, 1 + Math.round(smooth / 2));
  const loops = contours(field, w, h).map((pts) => ({ pts, area: signedArea(pts) }));
  const outers = loops.filter((l) => -l.area >= minArea).map((l) => ({ ...l, holes: [] as Pt[][] })).sort((a, b) => b.area - a.area); // smallest first
  for (const hole of loops) if (hole.area >= minArea * 0.5) outers.find((o) => -o.area > hole.area && inside(hole.pts[0], o.pts))?.holes.push(hole.pts);
  for (const l of loops) if (l.area < 0 ? -l.area >= GRAIN && -l.area < minArea : l.area >= GRAIN && l.area < minArea * 0.5) skipped.push(bounds(l.pts));
  const tol = 0.45 + smooth * 0.35;
  outers.forEach((o, k) => {
    out.push({
      id: `${colorId}-${k}`, colorId, area: -o.area - o.holes.reduce((s, l) => s + signedArea(l), 0),
      box: bounds(o.pts),
      d: [o.pts, ...o.holes].map((l) => outlinePath(l, tol)).join(""),
    });
  });
  return { pieces: out, skipped };
}

/** Separate shapes of the wanted colours, each with its holes, as smooth SVG paths. `skipped` is where marks were left out for being small: they may be noise, or the dot of an i. */
export function tracePieces({ raster, palette }: Analysis, wanted: number[], { smooth, minArea }: TraceOptions): { pieces: Piece[]; skipped: Piece["box"][] } {
  const { width: w, height: h } = raster, out: Piece[] = [], skipped: Piece["box"][] = [];
  for (const colorId of wanted) {
    const own = palette.find((c) => c.id === colorId)!, others = palette.filter((c) => c.id !== colorId);
    const field = new Float32Array(w * h);
    // Compared in plain RGB, where a blurred edge blends evenly from one colour to the other, so the edge is not moved.
    const plain = (hex: string) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));
    const ownRgb = plain(own.hex), otherRgb = others.map((c) => plain(c.hex));
    for (let i = 0; i < field.length; i++) {
      const d = gap(raster.data, i * 4, ownRgb);
      let o = Infinity;
      for (const c of otherRgb) o = Math.min(o, gap(raster.data, i * 4, c));
      field[i] = o === Infinity ? 1 : o / (o + d || 1); // 0.5 halfway between two colours: places the edge between pixels
    }
    const t = outlineField(field, w, h, colorId, { smooth, minArea });
    out.push(...t.pieces);
    skipped.push(...t.skipped);
  }
  return { pieces: out, skipped };
}
