/** From a photo of a scene to a face-on view of its sign, using the words themselves to judge the camera's angle. */
import type { SignFont } from "./fonts";
import { fitLine, type LineFit } from "./fit";
import { apply, invert, squareToQuad, type Pt } from "./geometry";
import type { TextLine } from "./reader";
import type { Raster } from "./trace";

const len = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
export const through = (m: number[], q: Pt[], w = 1, h = 1): Pt[] => q.map((p) => { const o = apply(m, p); return { x: o.x * w, y: o.y * h }; });

/** Words that belong to the sign: not a watermark tucked into the picture's corner, nor another sign further off. */
export function belongs(line: TextLine, main: TextLine, photo: Raster): boolean {
  if (line === main) return true;
  const tall = len(main.quad[0], main.quad[3]), own = len(line.quad[0], line.quad[3]);
  const l = Math.min(...line.quad.map((p) => p.x)), r = Math.max(...line.quad.map((p) => p.x)), t = Math.min(...line.quad.map((p) => p.y)), b = Math.max(...line.quad.map((p) => p.y));
  const side = Math.min(l, photo.width - r) < photo.width * 0.05, end = Math.min(t, photo.height - b) < photo.height * 0.05;
  if (side && end && own * len(line.quad[0], line.quad[1]) < 0.35 * tall * len(main.quad[0], main.quad[1])) return false;
  const m = invert(squareToQuad(main.quad)), c = apply(m, { x: (l + r) / 2, y: (t + b) / 2 });
  return c.x > -0.4 && c.x < 1.4 && c.y > -2 && c.y < 3;
}

export type Located = { corners: Pt[]; /** Height / width of the framed area in real life. */ aspect: number; fit: LineFit };

/** Fits the main words in perspective and frames everything that belongs with them. Null if the letters could not be matched. */
export async function locate(photo: Raster, lines: TextLine[], fonts: SignFont[], cancelled: () => boolean): Promise<Located | null> {
  const main = lines[0], fit = await fitLine(photo, main.quad, main.text, fonts, { free: true, cancelled });
  if (!fit || fit.best.match < 0.68) return null;
  const { quad, aspect } = fit.best, m = squareToQuad(quad), inv = invert(m), box = { u0: 0, u1: 1, v0: 0, v1: 1 };
  for (const l of lines) if (l !== main && belongs(l, main, photo)) for (const p of l.quad) {
    const o = apply(inv, p);
    if (Math.abs(o.x - 0.5) < 2 && Math.abs(o.y - 0.5) < 4) { box.u0 = Math.min(box.u0, o.x); box.u1 = Math.max(box.u1, o.x); box.v0 = Math.min(box.v0, o.y); box.v1 = Math.max(box.v1, o.y); }
  }
  const frame = (pad: number) => through(m, [{ x: box.u0 - pad / aspect, y: box.v0 - pad }, { x: box.u1 + pad / aspect, y: box.v0 - pad }, { x: box.u1 + pad / aspect, y: box.v1 + pad }, { x: box.u0 - pad / aspect, y: box.v1 + pad }]);
  const fits = (q: Pt[]) => q.every((p) => p.x >= 0 && p.y >= 0 && p.x <= photo.width && p.y <= photo.height);
  const pad = [0.4, 0.3, 0.2, 0.14].find((p) => fits(frame(p))) ?? 0.1;
  return { corners: frame(pad), aspect: (box.v1 - box.v0 + 2 * pad) / ((box.u1 - box.u0) * aspect + 2 * pad), fit };
}

/** Quarter turns (0-3) that bring words marked in a frame upright. */
export function quarterTurns(corners: Pt[], line: TextLine): number {
  const [a, b] = through(invert(squareToQuad(corners)), line.quad, len(corners[0], corners[1]), len(corners[0], corners[3])), deg = (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
  return ((Math.round(deg / 90) % 4) + 4) % 4;
}
