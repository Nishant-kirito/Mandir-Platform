/** Fits known words, set in real fonts, over a photo of a sign. Browser only.
 *
 *  Glow, shadows and walls are not letter-shaped. So rather than tracing whatever stands out, each font's letters are laid over the
 *  photo and moved until just inside their edges differs as much as possible from just outside. That gives the font, the camera's
 *  angle and which pixels are letter faces, whatever the lighting. */
import { makeCanvas, setFont, textMetrics } from "./artwork";
import { missingCharacters, registerLibrary, signFont, type SignFont } from "./fonts";
import { apply, isUsableQuad, squareToQuad, wallModel, type Pt } from "./geometry";
import { sampled } from "./orient";
import { flatten, type Raster } from "./trace";
import type { Box } from "./types";

/** How far each pixel is above or below its surroundings (about -2 to 2), for lightness and for two colour directions. */
export type Relief = { width: number; height: number; maps: Float32Array[]; soft: Float32Array[] };
export type Fit = { font: SignFont; text: string; /** Corners of the letters' visible box. */ quad: Pt[]; contrast: number; /** Share of edge samples on the right side, 0.5-1. */ match: number; aspect: number; /** How far each letter sits from where the font puts it, in letter heights. */ shifts: number[] };
export type LineFit = { /** What it says, with lost spaces put back. */ words: string; best: Fit; ranked: Fit[]; channel: number; /** 1 when the letters are lighter than their surroundings, -1 darker. */ sign: 1 | -1 };

function blur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length), n = 2 * r + 1;
  const run = (from: Float32Array, to: Float32Array, lines: number, len: number, line: number, step: number) => {
    for (let l = 0; l < lines; l++) {
      const at = (i: number) => from[l * line + Math.min(len - 1, Math.max(0, i)) * step];
      let s = 0;
      for (let i = -r; i <= r; i++) s += at(i);
      for (let i = 0; i < len; i++) { to[l * line + i * step] = s / n; s += at(i + r + 1) - at(i - r); }
    }
  };
  run(src, tmp, h, w, w, 1);
  run(tmp, out, w, h, 1, w);
  return out;
}

export function relief({ data, width: w, height: h }: Raster, letterHeight: number): Relief {
  const n = w * h, planes = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    planes[0][i] = 0.3 * r + 0.59 * g + 0.11 * b; planes[1][i] = r - g; planes[2][i] = (r + g) / 2 - b;
  }
  const win = Math.max(3, Math.round(letterHeight * 0.25)), maps = planes.map((raw) => {
    const p = blur(raw, w, h, Math.max(0, Math.round(letterHeight * 0.012))), m = blur(p, w, h, win), sq = blur(p.map((v) => v * v), w, h, win), out = new Float32Array(n);
    let all = 0;
    for (let i = 0; i < n; i++) all += Math.max(0, sq[i] - m[i] * m[i]);
    const floor = Math.max(6, 0.5 * Math.sqrt(all / n)); // calm areas are not blown up into noise
    for (let i = 0; i < n; i++) out[i] = Math.max(-2, Math.min(2, (p[i] - m[i]) / Math.max(floor, Math.sqrt(Math.max(0, sq[i] - m[i] * m[i])))));
    return out;
  });
  return { width: w, height: h, maps, soft: maps.map((m) => blur(m, w, h, Math.max(1, Math.round(letterHeight * 0.04)))) };
}

type Points = { x: Float32Array; y: Float32Array; /** Which letter each point belongs to. */ letter: Uint8Array };
type Glyphs = { font: SignFont; text: string; ink: Points; paper: Points; aspect: number; letters: number; /** Middle of each letter, and its share of the ink. */ middle: number[]; share: number[] };

/** Units that can move apart: letters, or whole words in scripts whose letters join. */
const units = (text: string) => (/^[\u0000-\u024f\s]*$/.test(text) ? Array.from(text) : text.split(/(?<=\s)/));
/** Where each unit starts, as a share of the visible width. Ends with 1. */
function edges(ctx: CanvasRenderingContext2D, text: string, left: number, width: number): number[] {
  let before = "";
  const out = units(text).map((u) => { const at = (ctx.measureText(before).width + left) / width; before += u; return at; });
  out[0] = 0;
  return [...out, 1];
}

/** Points just inside and just outside the letters' edges, as fractions of their visible box. */
async function glyphs(font: SignFont, text: string): Promise<Glyphs | null> {
  try { await document.fonts.load(`${font.weight} 200px ${font.family}`, text); } catch { return null; }
  const H = 72, pad = 6, m = textMetrics({ id: "", kind: "text", text, fontId: font.id, heightMm: H, cx: 0, cy: 0, color: "#000000" });
  if (!m.w || m.w > 4000) return null;
  const { canvas, ctx } = makeCanvas(m.w + 2 * pad, H + 2 * pad), w = canvas.width, h = canvas.height;
  setFont(ctx, font, m.fontMm);
  ctx.fillText(text, pad + m.ox, pad + m.oy);
  const at = edges(ctx, text, m.ox, m.w), letters = Math.min(250, at.length - 1);
  const d = ctx.getImageData(0, 0, w, h).data, a = new Float32Array(w * h);
  for (let i = 0; i < a.length; i++) a[i] = d[i * 4 + 3] / 255;
  const near = blur(a, w, h, 4), ink: Pt[] = [], paper: Pt[] = []; // strictly between 0 and 1 only within 4 px of an edge
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, p = { x: (x + 0.5 - pad) / m.w, y: (y + 0.5 - pad) / H };
    if (a[i] > 0.95 && near[i] < 0.999) ink.push(p); else if (a[i] < 0.05 && near[i] > 0.02) paper.push(p);
  }
  if (ink.length < 20) return null;
  const pick = (all: Pt[]): Points => {
    const every = Math.max(1, Math.round(all.length / 900)), ps = all.filter((p) => sampled(Math.round(p.x * 5000), Math.round(p.y * 5000), every));
    return { x: Float32Array.from(ps, (p) => p.x), y: Float32Array.from(ps, (p) => p.y), letter: Uint8Array.from(ps, (p) => { let k = 0; while (k < letters - 1 && p.x >= at[k + 1]) k++; return k; }) };
  };
  const inkPoints = pick(ink), share = new Array(letters).fill(0) as number[];
  inkPoints.letter.forEach((k) => { share[k] += 1 / inkPoints.x.length; });
  return { font, text, ink: inkPoints, paper: pick(paper), aspect: m.w / H, letters, share, middle: at.slice(0, letters).map((v, k) => (v + at[k + 1]) / 2) };
}

/** Sum and count of the map under each letter's points. `shift` is per letter, as a share of the box width. */
function under(map: Float32Array, w: number, h: number, m: number[], ps: Points, letters: number, shift: ArrayLike<number>): number[] {
  const sum = new Array(letters).fill(0) as number[], n = new Array(letters).fill(0) as number[];
  for (let i = 0; i < ps.x.length; i++) {
    const l = ps.letter[i], px = ps.x[i] + shift[l], py = ps.y[i];
    const k = m[6] * px + m[7] * py + m[8], fx = Math.min(w - 1.001, Math.max(0, (m[0] * px + m[1] * py + m[2]) / k - 0.5)), fy = Math.min(h - 1.001, Math.max(0, (m[3] * px + m[4] * py + m[5]) / k - 0.5));
    const ix = Math.floor(fx), iy = Math.floor(fy), u = fx - ix, v = fy - iy, o = iy * w + ix;
    sum[l] += (map[o] * (1 - u) + map[o + 1] * u) * (1 - v) + (map[o + w] * (1 - u) + map[o + w + 1] * u) * v;
    n[l]++;
  }
  return sum.map((s, l) => (n[l] ? s / n[l] : 0));
}
/** Difference between inside and outside, letter by letter. */
function byLetter(r: Relief, map: Float32Array, q: Pt[], g: Glyphs, shift: ArrayLike<number>): number[] {
  const m = squareToQuad(q), i = under(map, r.width, r.height, m, g.ink, g.letters, shift), o = under(map, r.width, r.height, m, g.paper, g.letters, shift);
  return i.map((v, l) => v - o[l]);
}
const contrast = (r: Relief, map: Float32Array, q: Pt[], g: Glyphs, shift: ArrayLike<number>) => byLetter(r, map, q, g, shift).reduce((s, v, l) => s + v * g.share[l], 0);

const LOOSE = 6; // how strongly neighbouring letters are held together
/** The best sideways place for every letter, neighbours moving together where they can. Shifts are shares of the box width. */
function slide(r: Relief, map: Float32Array, sign: number, q: Pt[], g: Glyphs, from: number[], reach: number, step: number): { shift: number[]; c: number } {
  const n = Math.round(reach / step), states = 2 * n + 1, K = g.letters, toBox = 1 / g.aspect;
  const gain = Array.from({ length: states }, (_, s) => byLetter(r, map, q, g, from.map((f) => f + (s - n) * step * toBox)));
  const total = Array.from({ length: K }, () => new Float64Array(states)), back = Array.from({ length: K }, () => new Int32Array(states));
  const place = (k: number, s: number) => from[k] / toBox + (s - n) * step;
  for (let k = 0; k < K; k++) for (let s = 0; s < states; s++) {
    let best = k ? -Infinity : 0;
    if (k) for (let p = 0; p < states; p++) { const pull = place(k, s) - place(k - 1, p), v = total[k - 1][p] - (LOOSE / K) * pull * pull; if (v > best) { best = v; back[k][s] = p; } }
    total[k][s] = best + sign * gain[s][k] * g.share[k];
  }
  let s = 0;
  for (let i = 1; i < states; i++) if (total[K - 1][i] > total[K - 1][s]) s = i;
  const c = total[K - 1][s], shift = new Array(K).fill(0) as number[];
  for (let k = K - 1; k >= 0; k--) { shift[k] = place(k, s) * toBox; s = back[k][s]; }
  return { shift, c };
}

/** Move what all letters share (a sideways move and a stretch) from the shifts into the box. */
function absorb(q: Pt[], g: Glyphs, shift: number[]): { q: Pt[]; shift: number[] } {
  let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  g.middle.forEach((x, k) => { const w = g.share[k]; sw += w; sx += w * x; sy += w * shift[k]; sxx += w * x * x; sxy += w * x * shift[k]; });
  const den = sw * sxx - sx * sx, slope = den > 1e-6 ? (sw * sxy - sx * sy) / den : 0, base = (sy - slope * sx) / (sw || 1), m = squareToQuad(q);
  const x0 = base, x1 = 1 + base + slope, t = [[x0, 0], [x1, 0], [x1, 1], [x0, 1]].map(([x, y]) => { const p = apply(m, { x, y }); return { x: p.x, y: p.y }; });
  if (!isUsableQuad(t)) return { q, shift };
  return { q: t, shift: shift.map((v, k) => (v - base - slope * g.middle[k]) / (1 + slope)) };
}

/** Ways the box can move: [corner, along the line, down the letters] for each corner, in letter heights. */
const EDGES = [[[-1, 0], [0, 0], [0, 0], [-1, 0]], [[0, 0], [1, 0], [1, 0], [0, 0]], [[0, 1], [0, 1], [0, 0], [0, 0]], [[0, 0], [0, 0], [0, 1], [0, 1]], [[1, 0], [1, 0], [1, 0], [1, 0]], [[0, 1], [0, 1], [0, 1], [0, 1]]];
const ANGLES = [[[1, 0], [1, 0], [-1, 0], [-1, 0]], [[0, -1], [0, 1], [0, 1], [0, -1]], [[0, -1], [0, 1], [0, -1], [0, 1]], [[-1, 0], [1, 0], [-1, 0], [1, 0]]];

function settle(r: Relief, channel: number, sign: number, start: Pt[], g: Glyphs, shift: number[], steps: number[], moves: number[][][]): Pt[] {
  let q = start, size = 1;
  for (const step of steps) {
    const map = step >= 0.04 ? r.soft[channel] : r.maps[channel];
    let c = sign * contrast(r, map, q, g, shift);
    for (let round = 0; round < 5; round++) {
      let moved = false;
      for (const move of moves) for (const way of [size, -size]) {
        const tall = Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y), long = Math.hypot(q[1].x - q[0].x, q[1].y - q[0].y);
        const a = { x: (q[1].x - q[0].x) / long, y: (q[1].y - q[0].y) / long }, b = { x: (q[3].x - q[0].x) / tall, y: (q[3].y - q[0].y) / tall }, k = way * step * tall;
        const t = q.map((p, i) => ({ x: p.x + k * (move[i][0] * a.x + move[i][1] * b.x), y: p.y + k * (move[i][0] * a.y + move[i][1] * b.y) }));
        if (!isUsableQuad(t)) continue;
        const v = sign * contrast(r, map, t, g, shift);
        if (v > c + 1e-4) { q = t; c = v; moved = true; size = way > 0 ? 1 : -1; }
      }
      if (!moved) break;
    }
  }
  return q;
}

/** Box and letters settled in turn, coarse to fine. The score is lower the more the letters had to be pulled about. */
function align(r: Relief, channel: number, sign: number, start: { q: Pt[]; shift: number[] }, g: Glyphs, passes: { reach: number; step: number; steps: number[] }[], moves: number[][][]): { q: Pt[]; shift: number[]; c: number } {
  let { q, shift } = start;
  for (const p of passes) {
    ({ q, shift } = absorb(q, g, slide(r, p.step > 0.025 ? r.soft[channel] : r.maps[channel], sign, q, g, shift, p.reach, p.step).shift));
    q = settle(r, channel, sign, q, g, shift, p.steps, moves);
  }
  const spread = Math.sqrt(shift.reduce((s, v, k) => s + g.share[k] * (v * g.aspect) ** 2, 0));
  return { q, shift, c: sign * contrast(r, r.maps[channel], q, g, shift) - 1.2 * spread };
}
const still = (g: Glyphs) => new Array(g.letters).fill(0) as number[];

const some = (p: Points, every: number): Points => { const pick = (_: number, i: number) => i % every === 0; return { x: p.x.filter(pick), y: p.y.filter(pick), letter: p.letter.filter(pick) }; };

/** Good places to start from: the word finder's box is loose, and level even when the lettering tapers. Best few of a coarse grid. */
function starts(r: Relief, channel: number, sign: number, box: Pt[], g: Glyphs, free: boolean): { q: Pt[]; shift: number[] }[] {
  const tall = Math.hypot(box[3].x - box[0].x, box[3].y - box[0].y), long = Math.hypot(box[1].x - box[0].x, box[1].y - box[0].y);
  const a = { x: (box[1].x - box[0].x) / long, y: (box[1].y - box[0].y) / long }, b = { x: (box[3].x - box[0].x) / tall, y: (box[3].y - box[0].y) / tall };
  const found: { q: Pt[]; shift: number[]; c: number }[] = [], insets = [0, 0.1, 0.2, 0.3], tapers = free ? [-0.24, -0.12, 0, 0.12, 0.24] : [0], leans = free ? [-0.24, -0.12, 0, 0.12, 0.24] : [0];
  const few: Glyphs = { ...g, ink: some(g.ink, 4), paper: some(g.paper, 4) }, none = still(g);
  for (const top of insets) for (const foot of insets) for (const taper of tapers) for (const lean of leans) {
    const tl = top + Math.max(0, -taper), tr = top + Math.max(0, taper), bl = foot + Math.max(0, -taper), br = foot + Math.max(0, taper), side = 0.12;
    if (Math.max(tl + bl, tr + br) > 0.7) continue;
    const q = [[side + lean / 2, tl], [-side + lean / 2, tr], [-side - lean / 2, -br], [side - lean / 2, -bl]].map(([u, v], i) => ({ x: box[i].x + tall * (u * a.x + v * b.x), y: box[i].y + tall * (u * a.y + v * b.y) }));
    if (isUsableQuad(q)) found.push({ q, ...slide(r, r.soft[channel], sign, q, few, none, 0.32, 0.08) });
  }
  return found.sort((x, y) => y.c - x.c).slice(0, 5).map(({ q, shift }) => absorb(q, g, shift));
}

const SEEDS = ["montserrat", "jost", "didact-gothic", "playfair-display", "oswald", "lobster", "questrial", "roboto-slab", "forum", "hind", "rozha-one"];

/** The reader drops spaces: "CalvinKlein". Put one back between two whole words if the photo shows a wider gap there. */
function spaced(text: string, shifts: number[]): string {
  const at = /^(\S*[a-z]{4,})([A-Z][a-z]{3,})/.exec(text);
  return at && (shifts[at[1].length] ?? 0) - (shifts[at[1].length - 1] ?? 0) > 0.05 ? text.slice(0, at[1].length) + " " + text.slice(at[1].length) : text;
}

type Lead = { q: Pt[]; shift: number[]; c: number; g: Glyphs; channel: number; sign: 1 | -1 };
/** The best few that differ in position or in what they take for the letters. */
function distinct(all: Lead[], count: number): Lead[] {
  const out: Lead[] = [];
  for (const l of all.slice().sort((a, b) => b.c - a.c)) {
    const tall = Math.hypot(l.q[3].x - l.q[0].x, l.q[3].y - l.q[0].y);
    if (out.every((o) => o.channel !== l.channel || o.sign !== l.sign || o.q.some((p, i) => Math.hypot(p.x - l.q[i].x, p.y - l.q[i].y) > tall * 0.12))) out.push(l);
    if (out.length === count) break;
  }
  return out;
}

/** `free` lets the box lean and taper, for a photo taken at an angle. `aspect` is the box's expected width / height, if known. */
export async function fitWords(r: Relief, box: Pt[], text: string, fonts: SignFont[], { free, exact, aspect, cancelled }: { free: boolean; /** The text was typed, so leave it alone. */ exact?: boolean; aspect?: (q: Pt[]) => number; cancelled: () => boolean }): Promise<LineFit | null> {
  registerLibrary();
  const able = fonts.filter((f) => !missingCharacters(f, text).length), moves = free ? [...EDGES, ...ANGLES] : EDGES;
  const pause = () => new Promise((done) => setTimeout(done, 0));
  const shape = (q: Pt[], g: Glyphs) => { const seen = aspect?.(q); return seen ? Math.exp(-(free ? 0.25 : 0.5) * Math.max(0, Math.abs(Math.log(g.aspect / seen)) - 0.05)) : 1; };
  const lead = (l: { q: Pt[]; shift: number[]; c: number }, g: Glyphs, channel: number, sign: 1 | -1): Lead => ({ ...l, c: l.c * shape(l.q, g) * (channel ? 0.92 : 1), g, channel, sign });
  const seeds = SEEDS.map(signFont).filter((f) => able.includes(f));
  if (seeds.length < 5) seeds.push(...able.filter((f) => !seeds.includes(f)).slice(0, 6));

  // 1. A few very different fonts from many starting places, for letters lighter, darker or differently coloured than their surroundings.
  let pool: Lead[] = [];
  for (const [n, font] of Array.from(seeds.entries())) {
    if (cancelled()) return null;
    const g = await glyphs(font, text);
    if (!g) continue;
    for (const channel of n < 2 ? [0, 1, 2] : [0]) for (const sign of [1, -1] as const) {
      for (const from of starts(r, channel, sign, box, g, free)) pool.push(lead(align(r, channel, sign, from, g, [{ reach: 0.12, step: 0.03, steps: [0.06, 0.03] }], moves), g, channel, sign));
      await pause();
    }
  }
  // 2. The most promising of those with a wider spread of fonts, then 3. the winners with every font.
  const cache: Record<string, Glyphs | null> = {};
  const widen = async (leads: Lead[], list: SignFont[], light: boolean) => {
    const out: Lead[] = [];
    for (let i = 0; i < list.length; i += 12) {
      if (cancelled()) return out;
      await Promise.all(list.slice(i, i + 12).map(async (f) => { if (!(f.id in cache)) cache[f.id] = await glyphs(f, text); }));
      for (const f of list.slice(i, i + 12)) {
        const g = cache[f.id];
        if (g) for (const l of leads) out.push(lead(align(r, l.channel, l.sign, { q: l.q, shift: still(g) }, g, light ? [{ reach: 0.2, step: 0.04, steps: [0.03] }] : [{ reach: 0.2, step: 0.04, steps: [0.04, 0.02] }, { reach: 0.06, step: 0.02, steps: [0.02] }], light ? EDGES : moves), g, l.channel, l.sign));
      }
      await pause();
    }
    return out;
  };
  const sample = [...seeds, ...able.filter((f, i) => i % Math.ceil(able.length / 24) === 0 && !seeds.includes(f))];
  pool = [...pool, ...(await widen(distinct(pool, 6), sample, false))];
  const rough = await widen(distinct(pool, 2), able, true), best: Record<string, Lead> = {};
  for (const l of [...pool, ...rough]) if (!best[l.g.font.id] || l.c > best[l.g.font.id].c) best[l.g.font.id] = l;

  const done: (Lead & { match: number })[] = [];
  for (const l of Object.values(best).sort((a, b) => b.c - a.c).slice(0, 24)) {
    if (cancelled()) return null;
    const { g, channel, sign } = l, map = r.maps[channel];
    const end = lead(align(r, channel, sign, l, g, [{ reach: 0.08, step: 0.02, steps: [0.03, 0.015] }, { reach: 0.03, step: 0.01, steps: [0.0075, 0.004] }], moves), g, channel, sign), m = squareToQuad(end.q);
    const right = (ps: Points, way: number) => {
      let n = 0;
      for (let i = 0; i < ps.x.length; i++) { const o = apply(m, { x: ps.x[i] + end.shift[ps.letter[i]], y: ps.y[i] }), x = Math.min(r.width - 1, Math.max(0, Math.floor(o.x))), y = Math.min(r.height - 1, Math.max(0, Math.floor(o.y))); if (way * map[y * r.width + x] > 0) n++; }
      return n / ps.x.length;
    };
    // One wrong letter shape (a different kind of "a") should count, not be averaged away, so the poorest letters weigh extra.
    const each = byLetter(r, map, end.q, g, end.shift).map((v, k) => ({ v: v * sign, w: g.share[k] })).filter((l) => l.w > 0).sort((a, b) => a.v - b.v);
    const poor = each.slice(0, Math.ceil(each.length / 4)), low = poor.reduce((t, l) => t + l.v, 0) / poor.length;
    end.c = 0.75 * end.c + 0.25 * low;
    done.push({ ...end, match: (right(g.ink, sign) + right(g.paper, -sign)) / 2 });
    await pause();
  }
  done.sort((a, b) => b.c - a.c);
  if (!done.length) return null;
  const { channel, sign } = done[0];
  const ranked = done.filter((l) => l.channel === channel && l.sign === sign).map((l): Fit => ({ font: l.g.font, text, quad: l.q, contrast: l.c, match: l.match, aspect: l.g.aspect, shifts: l.shift.map((v) => v * l.g.aspect) }));
  return { best: ranked[0], ranked, channel, sign, words: exact ? text : spaced(text, ranked[0].shifts) };
}

/** How much of each pixel the fitted letters cover (0-1), with each letter where the photo has it. `grow` thickens them, in letter heights. */
export function letterMask(w: number, h: number, fit: Fit, grow = 0): Float32Array {
  const { canvas, ctx } = makeCanvas(w, h), b = boxOf(fit.quad), tall = b.y1 - b.y0, wide = b.x1 - b.x0, id = fit.font.id;
  const m = textMetrics({ id: "", kind: "text", text: fit.text, fontId: id, heightMm: tall, cx: 0, cy: 0, color: "#000000" }), at = (setFont(ctx, fit.font, m.fontMm), edges(ctx, fit.text, m.ox, m.w)), room = (0.03 + grow) * tall;
  fit.shifts.forEach((shift, k) => {
    ctx.save();
    ctx.translate(b.x0 + shift * tall, b.y0);
    ctx.scale(wide / m.w, 1);
    ctx.beginPath();
    ctx.rect(at[k] * m.w - (k ? 0.02 * tall : room), -room, (at[k + 1] - at[k]) * m.w + 0.02 * tall + (k === fit.shifts.length - 1 ? room : 0), tall + 2 * room);
    ctx.clip();
    ctx.fillText(fit.text, m.ox, m.oy);
    if (grow) { ctx.lineWidth = 2 * grow * tall; ctx.lineJoin = "round"; ctx.strokeText(fit.text, m.ox, m.oy); }
    ctx.restore();
  });
  const d = ctx.getImageData(0, 0, canvas.width, canvas.height).data, out = new Float32Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4 + 3] / 255;
  return out;
}
export const boxOf = (q: Pt[]): Box => ({ x0: Math.min(...q.map((p) => p.x)), y0: Math.min(...q.map((p) => p.y)), x1: Math.max(...q.map((p) => p.x)), y1: Math.max(...q.map((p) => p.y)) });

/** The real letter faces in the photo as a field to outline (inside above 0.5). Only looks where some well-fitting font has a letter. */
export function faceField(raster: Raster, line: LineFit): Float32Array {
  const { width: w, height: h } = raster, b = boxOf(line.best.quad), map = relief(raster, b.y1 - b.y0).maps[line.channel], out = new Float32Array(w * h);
  // Being darker (or lighter) than the surroundings is not enough: bare wall between two glows is too. It must also be about as dark as the faces.
  const plane = new Float32Array(w * h), sure = letterMask(w, h, line.best), d = raster.data, tall = b.y1 - b.y0;
  for (let i = 0; i < plane.length; i++) { const r = d[i * 4], g = d[i * 4 + 1], bl = d[i * 4 + 2]; plane[i] = line.channel === 0 ? 0.3 * r + 0.59 * g + 0.11 * bl : line.channel === 1 ? r - g : (r + g) / 2 - bl; }
  const rim = blur(sure, w, h, Math.max(1, Math.round(tall * 0.05))), at = (test: (i: number) => boolean, part: number) => { const v: number[] = []; for (let i = 0; i < plane.length; i += 3) if (test(i)) v.push(plane[i] * line.sign); return v.sort((x, y) => x - y)[Math.floor(v.length * part)] ?? 0; };
  const face = at((i) => sure[i] > 0.98, 0.7), around = at((i) => sure[i] < 0.02 && rim[i] > 0.02, 0.5), gap = Math.max(12, face - around);
  for (const fit of line.ranked.slice(0, 5)) letterMask(w, h, fit, 0.03).forEach((v, i) => {
    if (v > 0.5) out[i] = Math.max(0, Math.min(1, 0.5 + Math.min(0.25 * line.sign * map[i], (line.sign * plane[i] - face) / gap + 0.4)));
  });
  return out;
}

export type Look = { face: string; /** Colour of the light behind the letters, or null if there is none. */ glow: string | null };

/** The colour of the letter faces, and whether light spills from behind them. */
export function lookOf(raster: Raster, { best, sign }: LineFit): Look {
  const { data, width: w, height: h } = raster, b = boxOf(best.quad), tall = b.y1 - b.y0, a = letterMask(w, h, best);
  const rim = blur(a, w, h, Math.max(1, Math.round(tall * 0.05))), wide = blur(blur(a, w, h, Math.max(2, Math.round(tall * 0.2))), w, h, Math.max(2, Math.round(tall * 0.1)));
  const inside: number[] = [], near: number[] = [], far: number[] = [], lum = (i: number) => 0.3 * data[i * 4] + 0.59 * data[i * 4 + 1] + 0.11 * data[i * 4 + 2];
  for (let i = 0; i < a.length; i += 3) {
    if (a[i] > 0.98) inside.push(i); else if (a[i] < 0.02 && rim[i] > 0.02) near.push(i); else if (wide[i] < 1e-4) far.push(i);
  }
  const middle = (is: number[]) => `#${[0, 1, 2].map((c) => (is.map((i) => data[i * 4 + c]).sort((x, y) => x - y)[is.length >> 1] ?? 0).toString(16).padStart(2, "0")).join("")}`;
  const mean = (is: number[]) => is.reduce((t, i) => t + lum(i), 0) / (is.length || 1);
  // The fit is never perfect and thin strokes are blurred, so judge by the samples furthest from the surroundings.
  const face = inside.sort((x, y) => sign * (lum(y) - lum(x))).slice(0, Math.ceil(inside.length * 0.25));
  const lit = sign < 0 && far.length > 50 && mean(near) - mean(far) > 22 && mean(near) - mean(face) > 30;
  return { face: middle(face), glow: lit ? middle(near) : null };
}

/** Fits one line of words anywhere in a picture. `quad` is a loose box round them. The result is in the picture's px. */
export async function fitLine(picture: Raster, quad: Pt[], text: string, fonts: SignFont[], { free, exact, cancelled }: { free: boolean; exact?: boolean; cancelled: () => boolean }): Promise<LineFit | null> {
  const len = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y), w = len(quad[0], quad[1]), h = len(quad[0], quad[3]), m = squareToQuad(quad), mx = (0.5 * h) / w;
  const around = [[-mx, -0.5], [1 + mx, -0.5], [1 + mx, 1.5], [-mx, 1.5]].map(([x, y]) => { const p = apply(m, { x, y }); return { x: p.x, y: p.y }; });
  const crop = flatten(picture, around, (2 * h) / (w + h), Math.min(1600, Math.max(2, (w + h) / h) * 170)), H = crop.height / 2, back = squareToQuad(around);
  const out = (p: Pt) => { const o = apply(back, { x: p.x / crop.width, y: p.y / crop.height }); return { x: o.x, y: o.y }; };
  const box = [{ x: H * 0.5, y: H * 0.5 }, { x: crop.width - H * 0.5, y: H * 0.5 }, { x: crop.width - H * 0.5, y: H * 1.5 }, { x: H * 0.5, y: H * 1.5 }];
  const seen = (q: Pt[]) => {
    if (!free) return len(q[0], q[1]) / len(q[0], q[3]);
    const wall = wallModel(q.map(out), picture, 1000);
    return wall ? 1000 / wall.heightMm : 0;
  };
  const fit = await fitWords(relief(crop, H * 0.7), box, text, fonts, { free, exact, aspect: seen, cancelled });
  if (!fit) return null;
  const ranked = fit.ranked.map((f) => ({ ...f, quad: f.quad.map(out) }));
  return { ...fit, ranked, best: ranked[0] };
}
