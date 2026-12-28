/** Measuring and drawing the sign's flat artwork (letters and logos), and loading images. Browser only. */
import { registerLibrary, signFont, type SignFont } from "./fonts";
import type { Pt } from "./geometry";
import { sampled, tiltOf } from "./orient";
import type { Box, LogoElement, SignElement, TextElement } from "./types";

const REF_PX = 200;

export function makeCanvas(w: number, h: number) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(w));
  canvas.height = Math.max(1, Math.round(h));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("This browser cannot draw the mockup.");
  return { canvas, ctx };
}

/** Full kerning, including across spaces, so the mockup, the drawing and the workshop outlines space letters identically. */
export function setFont(ctx: CanvasRenderingContext2D, font: SignFont, px: number): void {
  ctx.font = `${font.weight} ${px}px ${font.family}`;
  ctx.fontKerning = "normal";
}

let measurer: CanvasRenderingContext2D | null = null;

/** Text placement: font size (mm) and where the baseline origin sits relative to the visible box's top-left. */
export function textMetrics(el: TextElement): { w: number; h: number; fontMm: number; ox: number; oy: number } {
  measurer = measurer ?? makeCanvas(1, 1).ctx;
  const font = signFont(el.fontId);
  setFont(measurer, font, REF_PX);
  const m = measurer.measureText(el.text);
  const w = m.actualBoundingBoxLeft + m.actualBoundingBoxRight, h = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent;
  if (!(w > 0) || !(h > 0)) return { w: 0, h: 0, fontMm: 0, ox: 0, oy: 0 };
  const s = el.heightMm / h;
  return { w: w * s, h: el.heightMm, fontMm: REF_PX * s, ox: m.actualBoundingBoxLeft * s, oy: m.actualBoundingBoxAscent * s };
}

export function elementBox(el: SignElement): Box {
  const w = el.kind === "text" ? textMetrics(el).w : (el.heightMm * el.crop.w) / el.crop.h;
  const h = el.kind === "text" && w === 0 ? 0 : el.heightMm;
  return { x0: el.cx - w / 2, y0: el.cy - h / 2, x1: el.cx + w / 2, y1: el.cy + h / 2 };
}

export function unionBox(boxes: Box[]): Box | null {
  const real = boxes.filter((b) => b.x1 > b.x0 && b.y1 > b.y0);
  if (!real.length) return null;
  return {
    x0: Math.min(...real.map((b) => b.x0)), y0: Math.min(...real.map((b) => b.y0)),
    x1: Math.max(...real.map((b) => b.x1)), y1: Math.max(...real.map((b) => b.y1)),
  };
}

/** Load the exact glyphs in use (Hindi letters come in a separate file from Latin ones). */
export async function loadFonts(elements: SignElement[]): Promise<void> {
  registerLibrary();
  await Promise.all(elements.map((el) => {
    if (el.kind !== "text" || !el.text) return null;
    const font = signFont(el.fontId);
    return document.fonts.load(`${font.weight} ${REF_PX}px ${font.family}`, el.text);
  }));
}

export function logoCanvas(el: LogoElement, heightPx: number): HTMLCanvasElement {
  const { canvas, ctx } = makeCanvas((heightPx * el.crop.w) / el.crop.h, heightPx);
  ctx.drawImage(el.image, el.crop.x, el.crop.y, el.crop.w, el.crop.h, 0, 0, canvas.width, canvas.height);
  if (el.tint) {
    ctx.globalCompositeOperation = "source-in";
    ctx.fillStyle = el.tint;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  return canvas;
}

/** Draw the sign face-on; `area` is the part of the wall the canvas covers. */
export function drawArtwork(ctx: CanvasRenderingContext2D, elements: SignElement[], area: Box, ppm: number): void {
  for (const el of elements) {
    const box = elementBox(el);
    if (box.x1 <= box.x0) continue;
    const x = (box.x0 - area.x0) * ppm, y = (box.y0 - area.y0) * ppm;
    if (el.kind === "text") {
      const font = signFont(el.fontId), m = textMetrics(el);
      setFont(ctx, font, m.fontMm * ppm);
      ctx.fillStyle = el.color;
      ctx.fillText(el.text, x + m.ox * ppm, y + m.oy * ppm);
    } else {
      ctx.drawImage(logoCanvas(el, Math.max(1, el.heightMm * ppm)), x, y, (box.x1 - box.x0) * ppm, (box.y1 - box.y0) * ppm);
    }
  }
}

// ---- files

const readAs = (file: File, how: "text" | "url") =>
  new Promise<string>((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(new Error("Could not read that file."));
    if (how === "text") r.readAsText(file);
    else r.readAsDataURL(file);
  });

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("That image could not be opened. Use a JPG, PNG or WebP file."));
    img.src = src;
  });
}

const MAX_PHOTO_SIDE = 2000;

/** Put a see-through picture on whichever plain colour stands out most from it, so its shapes can be found. */
function onPlainBackground(ctx: CanvasRenderingContext2D, w: number, h: number) {
  const { data } = ctx.getImageData(0, 0, w, h), step = 4 * Math.max(1, Math.floor((w * h) / 20000));
  let clear = 0;
  const used: number[][] = [];
  for (let i = 0; i < data.length; i += step) { if (data[i + 3] < 200) clear++; else used.push([data[i], data[i + 1], data[i + 2]]); }
  if (!clear) return;
  let best = "#ffffff", gap = -1;
  for (const c of [[255, 255, 255], [32, 32, 32], [0, 150, 90], [200, 60, 160]]) {
    const d = used.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])).sort((a, b) => a - b)[Math.floor(used.length * 0.02)] ?? 999;
    if (d > gap + 40) { gap = d; best = `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`; }
  }
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = best;
  ctx.fillRect(0, 0, w, h);
  ctx.globalCompositeOperation = "source-over";
}

export async function loadPhoto(file: File): Promise<HTMLCanvasElement> {
  const img = await loadImage(await readAs(file, "url"));
  const s = Math.min(1, MAX_PHOTO_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
  const { canvas, ctx } = makeCanvas(img.naturalWidth * s, img.naturalHeight * s);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  onPlainBackground(ctx, canvas.width, canvas.height);
  return canvas;
}

export const isSvgFile = (file: File) => file.type === "image/svg+xml" || /\.svg$/i.test(file.name);

const sizeOf = (svg: Element) => (svg.getAttribute("viewBox") ?? "").trim().split(/[\s,]+/).map(Number);

/** Checks and cleans an uploaded SVG: a known size, and nothing in it that can run or load other files. */
function cleanSvg(source: string): { svg: string; note: string | null } {
  const doc = new DOMParser().parseFromString(source, "image/svg+xml"), svg = doc.documentElement;
  if (svg.nodeName.toLowerCase() !== "svg" || doc.querySelector("parsererror")) throw new Error("That SVG file could not be read.");
  const shapes = svg.querySelectorAll("path,polygon,polyline,rect,circle,ellipse").length;
  if (svg.querySelector("image") && !shapes) throw new Error("That SVG only contains a picture, not shapes. Upload the picture itself as PNG or JPG and it can be rebuilt.");
  const note = svg.querySelector("image") ? "This SVG contains a picture, which was left out because it cannot be cut."
    : svg.querySelector("text") ? "This SVG contains live text, which may show in the wrong font and is left out of the workshop files. Convert it to curves and upload again." : null;
  Array.from(svg.querySelectorAll("script,foreignObject,image,animate,animateTransform,animateMotion,set,iframe")).forEach((e) => e.remove());
  Array.from(svg.querySelectorAll("style")).forEach((e) => { e.textContent = (e.textContent ?? "").replace(/@import[^;]*;?/gi, "").replace(/url\(\s*['"]?(?!#)[^)]*\)/gi, "none"); });
  [svg, ...Array.from(svg.querySelectorAll("*"))].forEach((e) => Array.from(e.attributes).forEach((a) => {
    if (/^on/i.test(a.name) || (/href$/i.test(a.name) && !a.value.trim().startsWith("#")) || /url\(\s*['"]?(?!#)[a-z/]/i.test(a.value)) e.removeAttribute(a.name);
  }));
  const vb = sizeOf(svg), w = parseFloat(svg.getAttribute("width") ?? ""), h = parseFloat(svg.getAttribute("height") ?? "");
  if (!(vb.length === 4 && vb[2] > 0 && vb[3] > 0)) {
    if (!(w > 0 && h > 0)) throw new Error("That SVG has no size. Export it again with a page size or viewBox.");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  }
  return { svg: new XMLSerializer().serializeToString(doc), note };
}

/** The drawing turned about its centre, on a page big enough to hold it. */
function turned(source: string, deg: number): string {
  const doc = new DOMParser().parseFromString(source, "image/svg+xml"), svg = doc.documentElement, [x, y, w, h] = sizeOf(svg);
  const r = Math.hypot(w, h), cx = x + w / 2, cy = y + h / 2, page = deg ? [cx - r / 2, cy - r / 2, r, r] : [x, y, w, h];
  if (deg) {
    const g = doc.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("transform", `rotate(${deg} ${cx} ${cy})`);
    while (svg.firstChild) g.appendChild(svg.firstChild);
    svg.appendChild(g);
    svg.setAttribute("viewBox", page.join(" "));
  }
  const s = 2000 / Math.max(page[2], page[3]); // a definite, large size: drawn sharp, and Firefox needs one
  svg.setAttribute("width", String(page[2] * s));
  svg.setAttribute("height", String(page[3] * s));
  return new XMLSerializer().serializeToString(doc);
}

type LogoArt = Pick<LogoElement, "name" | "image" | "crop" | "svg" | "original" | "turn">;

/** Draws an SVG shown through <img> (so nothing in it can run) and finds the part that is actually filled. */
async function logoArt(name: string, original: string, turn: number): Promise<{ art: LogoArt; ink: Pt[]; solid: boolean }> {
  const svg = turned(original, turn), image = await loadImage(`data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`);
  const s = Math.min(1, 1200 / Math.max(image.naturalWidth, image.naturalHeight));
  const { canvas, ctx } = makeCanvas(image.naturalWidth * s, image.naturalHeight * s);
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height), ink: Pt[] = [];
  let x0 = width, y0 = height, x1 = -1, y1 = -1, filled = 0;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    if (data[(y * width + x) * 4 + 3] < 128) continue;
    filled++;
    if (sampled(x, y, 7)) ink.push({ x, y });
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  if (x1 < 0) throw new Error("That logo looks empty.");
  const kx = image.naturalWidth / width, ky = image.naturalHeight / height;
  const crop = { x: x0 * kx, y: y0 * ky, w: (x1 - x0 + 1) * kx, h: (y1 - y0 + 1) * ky };
  return { art: { name, image, crop, svg, original, turn }, ink, solid: filled > 0.98 * (x1 - x0 + 1) * (y1 - y0 + 1) };
}

/** Load a vector logo, straightening it if it was drawn at an angle. */
export async function loadLogo(file: File, straighten = true): Promise<{ art: LogoArt; notes: string[] }> {
  const { svg, note } = cleanSvg(await readAs(file, "text"));
  let made = await logoArt(file.name, svg, 0);
  const notes = note ? [note] : [], tilt = straighten ? tiltOf(made.ink) : 0;
  if (Math.abs(tilt) > 2) {
    made = await logoArt(file.name, svg, -tilt);
    notes.push(`This logo was turned by ${Math.round(Math.abs(tilt))}°, so it has been straightened. Change its angle below if it was meant to slope.`);
  }
  if (made.solid) notes.push("This logo has a solid background, so it will look like a flat panel. For separate letters, use one without a background.");
  return { art: made.art, notes };
}

export const turnLogo = async (el: LogoElement, deg: number): Promise<LogoArt> => (await logoArt(el.name, el.original, deg)).art;
