/** Turns a traced pixel outline into clean straight lines and smooth curves with sharp corners. Pure functions. */
import type { Pt } from "./geometry";

const sub = (a: Pt, b: Pt): Pt => ({ x: a.x - b.x, y: a.y - b.y });
const add = (a: Pt, b: Pt, s = 1): Pt => ({ x: a.x + b.x * s, y: a.y + b.y * s });
const dot = (a: Pt, b: Pt) => a.x * b.x + a.y * b.y;
const unit = (a: Pt): Pt => { const l = Math.hypot(a.x, a.y) || 1; return { x: a.x / l, y: a.y / l }; };
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

/** Points one px apart round a closed outline. */
export function resample(loop: Pt[]): Pt[] {
  let total = 0;
  loop.forEach((p, i) => { total += dist(p, loop[(i + 1) % loop.length]); });
  const n = Math.max(8, Math.round(total)), step = total / n, out: Pt[] = [];
  let need = 0;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length], l = dist(a, b);
    while (need <= l && out.length < n) { out.push(add(a, sub(b, a), l ? need / l : 0)); need += step; }
    need -= l;
  }
  return out;
}

/** Best straight line through points: centre and direction, plus how far the worst point is from it. */
function line(ps: Pt[]) {
  const c = { x: ps.reduce((s, p) => s + p.x, 0) / ps.length, y: ps.reduce((s, p) => s + p.y, 0) / ps.length };
  let xx = 0, xy = 0, yy = 0;
  ps.forEach((p) => { const d = sub(p, c); xx += d.x * d.x; xy += d.x * d.y; yy += d.y * d.y; });
  const t = Math.atan2(2 * xy, xx - yy) / 2, d = { x: Math.cos(t), y: Math.sin(t) };
  return { c, d, off: Math.max(...ps.map((p) => Math.abs((p.x - c.x) * d.y - (p.y - c.y) * d.x))) };
}

const CORNER_TURN = 0.8; // rad: gentler turns are treated as curves
/** How far along the outline to look each side of a corner, in px: further on big shapes, whose corners a photo rounds more. */
const reachOf = (n: number) => Math.max(3, Math.min(7, Math.round(n / 50)));

/** Corners of a resampled outline, moved back out to where the two sides meet (blur rounds them off). */
function corners(ps: Pt[]): { i: number; p: Pt }[] {
  const n = ps.length, REACH = reachOf(n), at = (i: number) => ps[((i % n) + n) % n];
  if (n < 6 * REACH) return [];
  const turn = ps.map((p, i) => {
    const a = unit(sub(p, at(i - REACH))), b = unit(sub(at(i + REACH), p));
    return Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  });
  const out: { i: number; p: Pt }[] = [];
  for (let i = 0; i < n; i++) {
    if (turn[i] < CORNER_TURN) continue;
    let best = true;
    for (let k = -REACH; k <= REACH && best; k++) if (k && (turn[(i + k + n) % n] > turn[i] || (turn[(i + k + n) % n] === turn[i] && k < 0))) best = false;
    if (!best) continue;
    const reach = [0, 1, 2, 3, 4, 5].map((k) => k + REACH - 1);
    const a = line(reach.map((k) => at(i - k))), b = line(reach.map((k) => at(i + k)));
    const cross = a.d.x * b.d.y - a.d.y * b.d.x;
    let p = ps[i];
    if (a.off < 0.5 && b.off < 0.5 && Math.abs(cross) > 0.3) {
      const w = sub(b.c, a.c), meet = add(a.c, a.d, (w.x * b.d.y - w.y * b.d.x) / cross);
      if (dist(meet, p) < REACH) p = meet;
    }
    out.push({ i, p });
  }
  return out;
}

type Cubic = [Pt, Pt, Pt, Pt];
const bez = (c: Cubic, t: number): Pt => {
  const s = 1 - t, b = [s * s * s, 3 * s * s * t, 3 * s * t * t, t * t * t];
  return { x: b[0] * c[0].x + b[1] * c[1].x + b[2] * c[2].x + b[3] * c[3].x, y: b[0] * c[0].y + b[1] * c[1].y + b[2] * c[2].y + b[3] * c[3].y };
};

/** Least-squares cubic with fixed end directions (Schneider, "An algorithm for automatically fitting digitized curves"). */
function solve(ps: Pt[], u: number[], t0: Pt, t1: Pt): Cubic {
  const a = ps[0], d = ps[ps.length - 1];
  let c00 = 0, c01 = 0, c11 = 0, x0 = 0, x1 = 0;
  ps.forEach((p, i) => {
    const t = u[i], s = 1 - t, b1 = 3 * s * s * t, b2 = 3 * s * t * t;
    const A = { x: t0.x * b1, y: t0.y * b1 }, B = { x: t1.x * b2, y: t1.y * b2 };
    const rest = sub(p, add(add({ x: 0, y: 0 }, a, s * s * s + b1), d, b2 + t * t * t));
    c00 += dot(A, A); c01 += dot(A, B); c11 += dot(B, B); x0 += dot(A, rest); x1 += dot(B, rest);
  });
  const det = c00 * c11 - c01 * c01, chord = dist(a, d);
  let l = det ? (x0 * c11 - x1 * c01) / det : 0, r = det ? (c00 * x1 - c01 * x0) / det : 0;
  if (!(l > 1e-3 * chord && r > 1e-3 * chord && l < 4 * chord && r < 4 * chord)) l = r = chord / 3;
  return [a, add(a, t0, l), add(d, t1, r), d];
}

function refine(c: Cubic, p: Pt, t: number): number {
  const d1 = [0, 1, 2].map((i) => ({ x: 3 * (c[i + 1].x - c[i].x), y: 3 * (c[i + 1].y - c[i].y) }));
  const d2 = [0, 1].map((i) => ({ x: 2 * (d1[i + 1].x - d1[i].x), y: 2 * (d1[i + 1].y - d1[i].y) }));
  const s = 1 - t, q = sub(bez(c, t), p);
  const v = { x: s * s * d1[0].x + 2 * s * t * d1[1].x + t * t * d1[2].x, y: s * s * d1[0].y + 2 * s * t * d1[1].y + t * t * d1[2].y };
  const a = { x: s * d2[0].x + t * d2[1].x, y: s * d2[0].y + t * d2[1].y };
  const den = dot(v, v) + dot(q, a);
  return den ? Math.max(0, Math.min(1, t - dot(q, v) / den)) : t;
}

function fit(ps: Pt[], t0: Pt, t1: Pt, tol: number, out: Cubic[], depth = 0): void {
  if (ps.length < 4) {
    const c = dist(ps[0], ps[ps.length - 1]) / 3;
    out.push([ps[0], add(ps[0], t0, c), add(ps[ps.length - 1], t1, c), ps[ps.length - 1]]);
    return;
  }
  const u = [0];
  for (let i = 1; i < ps.length; i++) u.push(u[i - 1] + dist(ps[i], ps[i - 1]));
  const total = u[u.length - 1] || 1;
  for (let i = 0; i < u.length; i++) u[i] /= total;
  let worst = 0, at = ps.length >> 1, c = solve(ps, u, t0, t1);
  for (let round = 0; round < 5; round++) {
    worst = 0;
    for (let i = 1; i < ps.length - 1; i++) { const e = dist(bez(c, u[i]), ps[i]); if (e > worst) { worst = e; at = i; } }
    if (worst < tol) { out.push(c); return; }
    if (worst > tol * 5) break;
    for (let i = 1; i < ps.length - 1; i++) u[i] = refine(c, ps[i], u[i]);
    c = solve(ps, u, t0, t1);
  }
  if (depth > 14) { out.push(c); return; }
  at = Math.max(2, Math.min(ps.length - 3, at));
  const k = Math.min(3, at, ps.length - 1 - at), mid = unit(sub(ps[at - k], ps[at + k]));
  fit(ps.slice(0, at + 1), t0, mid, tol, out, depth + 1);
  fit(ps.slice(at), { x: -mid.x, y: -mid.y }, t1, tol, out, depth + 1);
}

const n2 = (v: number) => String(Math.round(v * 100) / 100);
const pt = (p: Pt) => `${n2(p.x)} ${n2(p.y)}`;

/** Closed SVG path for a traced outline. `tol` is the largest allowed deviation in px. */
export function outlinePath(loop: Pt[], tol: number): string {
  const ps = resample(loop), n = ps.length, cs = corners(ps), trim = reachOf(n) - 1;
  const runs: { pts: Pt[]; smooth?: Pt }[] = [];
  if (!cs.length) {
    const dir = unit(sub(ps[Math.min(3, n - 1)], ps[(n - 3 + n) % n])); // no corner: one smooth closed curve
    runs.push({ pts: [...ps, ps[0]], smooth: dir });
  } else cs.forEach((c, j) => {
    const next = cs[(j + 1) % cs.length], span = ((next.i - c.i + n - 1) % n) + 1;
    const pts = [c.p];
    for (let k = trim; k <= span - trim; k++) pts.push(ps[(c.i + k) % n]);
    pts.push(next.p);
    runs.push({ pts });
  });
  let d = `M${pt(runs[0].pts[0])}`;
  for (const { pts, smooth } of runs) {
    const a = pts[0], b = pts[pts.length - 1], dir = unit(sub(b, a));
    const off = smooth || dist(a, b) < 1 ? Infinity : // back where it started: a whole shape, not a line
      Math.max(...pts.map((p) => Math.abs((p.x - a.x) * dir.y - (p.y - a.y) * dir.x)));
    if (off < Math.max(0.6, tol)) { d += `L${pt(b)}`; continue; }
    const k = Math.min(3, pts.length - 1), out: Cubic[] = [];
    fit(pts, smooth ?? unit(sub(pts[k], a)), smooth ? { x: -smooth.x, y: -smooth.y } : unit(sub(pts[pts.length - 1 - k], b)), tol, out);
    for (const c of out) d += `C${pt(c[1])} ${pt(c[2])} ${pt(c[3])}`;
  }
  return `${d}Z`;
}
