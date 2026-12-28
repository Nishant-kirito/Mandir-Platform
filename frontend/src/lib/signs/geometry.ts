/** Wall geometry: where a flat wall sits in a photo, so a sign can be placed on it in real millimetres.
 *
 *  Wall coordinates are mm from the marked rectangle's top-left corner, x right and y down. `depth` is mm off the wall,
 *  towards the viewer. */
export type Pt = { x: number; y: number };
/** Row-major 3x3 matrix. */
export type Mat3 = number[];

export type WallModel = {
  widthMm: number;
  heightMm: number;
  /** Wall mm -> photo px for the plane `depth` mm in front of the wall. */
  at: (depth: number) => Mat3;
};

/** Phone main cameras are close to this (26-28 mm equivalent); used when the photo itself does not reveal it. */
const DEFAULT_FOCAL = 0.75;
/** Below this much perspective in either direction, the focal length cannot be read from four hand-placed corners. */
const MIN_PERSPECTIVE = 0.08;

export function apply(m: Mat3, p: Pt): Pt & { w: number } {
  const w = m[6] * p.x + m[7] * p.y + m[8];
  return { x: (m[0] * p.x + m[1] * p.y + m[2]) / w, y: (m[3] * p.x + m[4] * p.y + m[5]) / w, w };
}

export function invert(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((v) => v / det);
}

/** Corners must go round the shape (TL, TR, BR, BL) without crossing, and not be almost in a line. */
export function isUsableQuad(q: Pt[]): boolean {
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    const len = Math.hypot(b.x - a.x, b.y - a.y) * Math.hypot(c.x - b.x, c.y - b.y);
    if (!(cross > 0.05 * len) || len < 25) return false;
  }
  return true;
}

/** Unit square (0,0)-(1,1) -> quad (TL, TR, BR, BL). */
export function squareToQuad(q: Pt[]): Mat3 {
  const [p0, p1, p2, p3] = q;
  const dx1 = p1.x - p2.x, dx2 = p3.x - p2.x, sx = p0.x - p1.x + p2.x - p3.x;
  const dy1 = p1.y - p2.y, dy2 = p3.y - p2.y, sy = p0.y - p1.y + p2.y - p3.y;
  const den = dx1 * dy2 - dx2 * dy1;
  const g = (sx * dy2 - dx2 * sy) / den;
  const h = (dx1 * sy - sx * dy1) / den;
  return [p1.x - p0.x + g * p1.x, p3.x - p0.x + h * p3.x, p0.x, p1.y - p0.y + g * p1.y, p3.y - p0.y + h * p3.y, p0.y, g, h, 1];
}

const norm = (v: number[]) => Math.hypot(v[0], v[1], v[2]);

function focalLength(m: Mat3, longSide: number): number {
  const fallback = DEFAULT_FOCAL * longSide;
  if (Math.abs(m[6]) < MIN_PERSPECTIVE || Math.abs(m[7]) < MIN_PERSPECTIVE) return fallback;
  const f = Math.sqrt(-(m[0] * m[1] + m[3] * m[4]) / (m[6] * m[7])); // the wall's two directions are perpendicular
  return f > 0.5 * longSide && f < 2 * longSide ? f : fallback;
}

/** The wall from four marked corners and its real width. The height is estimated from the perspective unless given. */
export function wallModel(corners: Pt[], image: { width: number; height: number }, widthMm: number, heightMm?: number | null): WallModel | null {
  if (!isUsableQuad(corners) || !(widthMm > 0)) return null;
  const cx = image.width / 2, cy = image.height / 2;
  const m = squareToQuad(corners.map((p) => ({ x: p.x - cx, y: p.y - cy })));
  const f = focalLength(m, Math.max(image.width, image.height));
  const col = (i: number, s: number) => [(m[i] / f) * s, (m[i + 3] / f) * s, m[i + 6] * s];

  const estimated = (widthMm * norm(col(1, 1))) / norm(col(0, 1));
  const H = heightMm && heightMm > 0 ? heightMm : estimated;
  const a = col(0, 1 / widthMm), b = col(1, 1 / H), c = col(2, 1);
  const perMm = (norm(a) + norm(b)) / 2;
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; // points into the wall
  const k = perMm / norm(n);

  const at = (depth: number): Mat3 => {
    const t = [c[0] - depth * k * n[0], c[1] - depth * k * n[1], c[2] - depth * k * n[2]];
    const row = (r: number, centre: number) => [a, b, t].map((v) => f * v[r] + centre * v[2]);
    return [...row(0, cx), ...row(1, cy), a[2], b[2], t[2]];
  };
  return { widthMm, heightMm: H, at };
}

/** Photo px per wall mm around a wall point. */
export function pxPerMm(m: Mat3, p: Pt): number {
  const o = apply(m, p), x = apply(m, { x: p.x + 10, y: p.y }), y = apply(m, { x: p.x, y: p.y + 10 });
  return Math.max(Math.hypot(x.x - o.x, x.y - o.y), Math.hypot(y.x - o.x, y.y - o.y)) / 10;
}
