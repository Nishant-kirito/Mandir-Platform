/** Draws the sign into the photo with real geometry: every layer of the letters (back edge to face) is projected through the
 *  wall's camera, so perspective and visible letter sides are consistent with the stated sizes. No generative step. */
import { drawArtwork, elementBox, makeCanvas, unionBox } from "./artwork";
import { apply, invert, pxPerMm, type Mat3, type WallModel } from "./geometry";
import { SIGN_KINDS, type Box, type SignElement, type SignStyle } from "./types";

const MAX_TEXTURE = 2400;
const MAX_SLICES = 24;
const NIGHT = [0.24, 0.27, 0.36];

export type Photo = { canvas: HTMLCanvasElement; width: number; height: number; data: Uint8ClampedArray };

export function photoFrom(canvas: HTMLCanvasElement): Photo {
  const { width, height } = canvas;
  return { canvas, width, height, data: canvas.getContext("2d")!.getImageData(0, 0, width, height).data };
}

const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** One pass of a sliding-window blur along rows (step 1) or columns (step = width). */
function blurLine(src: Float32Array, dst: Float32Array, lines: number, lineStep: number, n: number, step: number, r: number) {
  const size = 2 * r + 1;
  for (let l = 0; l < lines; l++) {
    const base = l * lineStep;
    let sum = 0;
    for (let i = 0; i <= r && i < n; i++) sum += src[base + i * step];
    for (let i = 0; i < n; i++) {
      dst[base + i * step] = sum / size;
      if (i + r + 1 < n) sum += src[base + (i + r + 1) * step];
      if (i - r >= 0) sum -= src[base + (i - r) * step];
    }
  }
}

function blur(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const r = Math.max(1, Math.round(radius));
  let a = src.slice(), b = new Float32Array(src.length);
  for (let k = 0; k < 3; k++) {
    blurLine(a, b, h, w, w, 1, r);
    blurLine(b, a, w, 1, h, w, r);
  }
  return a;
}

type Mask = { data: Float32Array; w: number; h: number; ppm: number };

function sampleMask(m: Mask, x: number, y: number): number {
  const fx = x * m.ppm - 0.5, fy = y * m.ppm - 0.5, ix = Math.floor(fx), iy = Math.floor(fy);
  if (ix < 0 || iy < 0 || ix >= m.w - 1 || iy >= m.h - 1) return 0;
  const u = fx - ix, v = fy - iy, i = iy * m.w + ix;
  return (m.data[i] * (1 - u) + m.data[i + 1] * u) * (1 - v) + (m.data[i + m.w] * (1 - u) + m.data[i + m.w + 1] * u) * v;
}

/** Photo area touched by the wall area `area` at the given planes; the whole photo if it reaches the horizon. */
function photoRegion(planes: Mat3[], area: Box, width: number, height: number): Box {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const m of planes) for (const c of [[area.x0, area.y0], [area.x1, area.y0], [area.x1, area.y1], [area.x0, area.y1]]) {
    const p = apply(m, { x: c[0], y: c[1] });
    if (!(p.w > 0)) return { x0: 0, y0: 0, x1: width, y1: height };
    x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y);
  }
  return {
    x0: Math.max(0, Math.floor(x0)), y0: Math.max(0, Math.floor(y0)),
    x1: Math.min(width, Math.ceil(x1) + 1), y1: Math.min(height, Math.ceil(y1) + 1),
  };
}

export function renderMockup(photo: Photo, wall: WallModel, elements: SignElement[], style: SignStyle, night: boolean): ImageData {
  const { width, height } = photo;
  const out = new ImageData(new Uint8ClampedArray(photo.data), width, height);
  const px = out.data;
  if (night) for (let i = 0; i < px.length; i += 4) {
    px[i] *= NIGHT[0]; px[i + 1] *= NIGHT[1]; px[i + 2] *= NIGHT[2];
  }
  const sign = unionBox(elements.map(elementBox));
  if (!sign) return out;

  const kind = SIGN_KINDS[style.kind];
  const back = kind.standoffMm, front = kind.standoffMm + style.depthMm;
  const lit = night && kind.lit;
  const tallest = Math.max(...elements.map((e) => e.heightMm));
  const spread = style.kind === "halo" ? 110 : Math.max(60, tallest * 0.35); // how far light reaches across the wall
  const margin = Math.max(front * 1.6, lit ? spread * 2.2 : 0) + 20;
  const area: Box = { x0: sign.x0 - margin, y0: sign.y0 - margin, x1: sign.x1 + margin, y1: sign.y1 + margin };
  const aw = area.x1 - area.x0, ah = area.y1 - area.y0;

  // Flat artwork, a little sharper than the photo shows it (at its nearest end).
  const wallPlane = wall.at(0), facePlane = wall.at(front);
  const scale = Math.max(pxPerMm(facePlane, { x: sign.x0, y: sign.y0 }), pxPerMm(facePlane, { x: sign.x1, y: sign.y1 }));
  const ppm = Math.min(scale * 1.4, MAX_TEXTURE / Math.max(aw, ah));
  const { canvas, ctx } = makeCanvas(Math.ceil(aw * ppm), Math.ceil(ah * ppm));
  drawArtwork(ctx, elements, area, ppm);
  const tw = canvas.width, th = canvas.height;
  const tex = ctx.getImageData(0, 0, tw, th).data;
  for (let i = 0; i < tex.length; i += 4) { // premultiplied, so edges do not pick up black
    const a = tex[i + 3] / 255;
    tex[i] *= a; tex[i + 1] *= a; tex[i + 2] *= a;
  }

  // Blurred outline on the wall: a shadow by day, light by night.
  const step = Math.max(1, Math.ceil(Math.max(tw, th) / 600));
  const mw = Math.ceil(tw / step), mh = Math.ceil(th / step), mppm = ppm / step;
  const small = new Float32Array(mw * mh);
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) small[Math.floor(y / step) * mw + Math.floor(x / step)] += tex[(y * tw + x) * 4 + 3] / 255 / (step * step);
  const mask = (mm: number): Mask => ({ data: blur(small, mw, mh, (mm * mppm) / 2), w: mw, h: mh, ppm: mppm });
  const near = mask(night ? (style.kind === "halo" ? 35 : spread * 0.4) : Math.max(8, front * 0.35));
  const wide = lit ? mask(spread) : null;

  // Letter layers, front to back. One per visible px of side so the sides look solid.
  const centre = { x: (sign.x0 + sign.x1) / 2, y: (sign.y0 + sign.y1) / 2 };
  let shift = 0;
  for (const c of [centre, { x: sign.x0, y: sign.y0 }, { x: sign.x1, y: sign.y1 }]) {
    const f = apply(facePlane, c), b = apply(wall.at(back), c);
    shift = Math.max(shift, Math.hypot(f.x - b.x, f.y - b.y));
  }
  const slices = Math.min(MAX_SLICES, Math.max(1, Math.ceil(shift)));
  const layers: Mat3[] = [invert(facePlane)];
  for (let s = 1; s <= slices; s++) layers.push(invert(wall.at(front - ((front - back) * s) / slices)));
  const wallInv = invert(wallPlane);

  const led = rgb(style.ledColor);
  const side = rgb(style.sideColor).map((v) => v * (night ? 0.22 : 0.8));
  const glow = style.kind === "halo" ? 1.5 : 0.75;
  const r = photoRegion([wallPlane, facePlane], area, width, height);
  const acc = [0, 0, 0];

  for (let y = r.y0; y < r.y1; y++) for (let x = r.x0; x < r.x1; x++) {
    let alpha = 0;
    acc[0] = acc[1] = acc[2] = 0;
    for (let l = 0; l < layers.length && alpha < 0.996; l++) {
      const m = layers[l];
      const w = m[6] * (x + 0.5) + m[7] * (y + 0.5) + m[8];
      const fx = ((m[0] * (x + 0.5) + m[1] * (y + 0.5) + m[2]) / w - area.x0) * ppm - 0.5;
      const fy = ((m[3] * (x + 0.5) + m[4] * (y + 0.5) + m[5]) / w - area.y0) * ppm - 0.5;
      const ix = Math.floor(fx), iy = Math.floor(fy);
      if (!(ix >= 0 && iy >= 0 && ix < tw - 1 && iy < th - 1)) continue;
      const u = fx - ix, v = fy - iy, i = (iy * tw + ix) * 4, j = i + tw * 4;
      const w00 = (1 - u) * (1 - v), w10 = u * (1 - v), w01 = (1 - u) * v, w11 = u * v;
      const a = (tex[i + 3] * w00 + tex[i + 7] * w10 + tex[j + 3] * w01 + tex[j + 7] * w11) / 255;
      if (a <= 0.004) continue;
      const left = 1 - alpha;
      for (let c = 0; c < 3; c++) {
        if (l > 0) { acc[c] += left * a * side[c]; continue; }
        let col = tex[i + c] * w00 + tex[i + 4 + c] * w10 + tex[j + c] * w01 + tex[j + 4 + c] * w11;
        if (night) col = lit && style.kind === "frontlit" ? (col * led[c]) / 255 * 1.05 + 10 * a : col * 0.24;
        acc[c] += left * col;
      }
      alpha += left * a;
    }

    const o = (y * width + x) * 4;
    const ww = wallInv[6] * (x + 0.5) + wallInv[7] * (y + 0.5) + wallInv[8];
    const wx = (wallInv[0] * (x + 0.5) + wallInv[1] * (y + 0.5) + wallInv[2]) / ww - area.x0;
    const wy = (wallInv[3] * (x + 0.5) + wallInv[4] * (y + 0.5) + wallInv[5]) / ww - area.y0;
    if (wide) {
      const g = (sampleMask(near, wx, wy) * 0.65 + sampleMask(wide, wx, wy) * 0.6) * glow;
      if (g > 0.002) for (let c = 0; c < 3; c++) px[o + c] += g * (led[c] / 255) * (photo.data[o + c] * 0.8 + 28); // lights the real wall texture
    } else if (!night) {
      const s = 1 - 0.5 * sampleMask(near, wx - front * 0.3, wy - front * 0.7);
      if (s < 0.999) for (let c = 0; c < 3; c++) px[o + c] *= s;
    }
    if (alpha > 0) for (let c = 0; c < 3; c++) px[o + c] = px[o + c] * (1 - alpha) + acc[c];
  }
  return out;
}

export function toCanvas(image: ImageData): HTMLCanvasElement {
  const { canvas, ctx } = makeCanvas(image.width, image.height);
  ctx.putImageData(image, 0, 0);
  return canvas;
}
