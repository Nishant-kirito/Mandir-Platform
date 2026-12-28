/** Workshop files: the whole sign as real-size outlines (mm), text turned into shapes and overlapping strokes joined. Browser only.
 *  The heavy libraries load the first time a file is prepared. */
import { drawArtwork, elementBox, makeCanvas, textMetrics, unionBox } from "./artwork";
import { fontFile, signFont, type SignFont } from "./fonts";
import type { Box, LogoElement, SignElement, TextElement } from "./types";

/** `d` is in mm from the sign's top-left corner. `loops` are the same outlines as closed polylines. */
export type Outline = { layer: string; color: string; d: string; loops: [number, number][][] };
export type Production = { widthMm: number; heightMm: number; outlines: Outline[]; loops: number; cutLengthMm: number; warnings: string[]; /** Share of the design that differs from the outlines. */ mismatch: number };

const CURVE_TOLERANCE_MM = 0.05;
const MISMATCH_LIMIT = 0.02;

type Paper = typeof import("paper");
type PathItem = InstanceType<Paper["CompoundPath"]> | InstanceType<Paper["Path"]>;
type Hb = typeof import("harfbuzzjs");
let tools: Promise<{ paper: Paper; hb: Hb }> | null = null;
const load = () => (tools ??= Promise.all([import("paper/dist/paper-core"), import("harfbuzzjs")]).then(([p, hb]) => {
  const paper = ((p as unknown as { default?: Paper }).default ?? p) as unknown as Paper;
  paper.setup(new paper.Size(10, 10));
  return { paper, hb };
}).catch((e) => { tools = null; throw e; }));

const hbFonts: Record<string, Promise<{ font: InstanceType<Hb["Font"]>; upem: number }>> = {};
function hbFont(hb: Hb, font: SignFont, subset: string) {
  const key = `${font.id}/${subset}`;
  hbFonts[key] ??= fontFile(font, subset).then((bytes) => {
    const face = new hb.Face(new hb.Blob(bytes));
    return { font: new hb.Font(face), upem: face.upem };
  });
  hbFonts[key].catch(() => { delete hbFonts[key]; });
  return hbFonts[key];
}

/** Text split where the font's file changes (Hindi and Latin letters are in separate files), as the browser does. */
function runsOf(font: SignFont, text: string): { subset: string; text: string }[] {
  const out: { subset: string; text: string }[] = [];
  for (const ch of Array.from(text)) {
    const cp = ch.codePointAt(0)!, last = out[out.length - 1];
    const subset = last && font.covers(cp, last.subset) ? last.subset : font.subsets.find((s) => font.covers(cp, s)) ?? last?.subset ?? font.subsets[0];
    if (last && last.subset === subset) last.text += ch;
    else out.push({ subset, text: ch });
  }
  return out;
}

async function textShape(paper: Paper, hb: Hb, el: TextElement): Promise<PathItem | null> {
  const font = signFont(el.fontId);
  let pen = 0, whole: PathItem | null = null; // in ems of 1000, where joining shapes is most reliable
  for (const run of runsOf(font, el.text)) {
    const { font: f, upem } = await hbFont(hb, font, run.subset), k = 1000 / upem;
    const buffer = new hb.Buffer();
    buffer.addText(run.text);
    buffer.guessSegmentProperties();
    hb.shape(f, buffer);
    for (const g of buffer.getGlyphInfosAndPositions()) {
      const d = f.glyphToPath(g.codepoint);
      if (d) {
        const glyph = new paper.CompoundPath({ pathData: d, fillRule: "nonzero", insert: false });
        glyph.transform(new paper.Matrix(k, 0, 0, -k, pen + (g.xOffset ?? 0) * k, -(g.yOffset ?? 0) * k));
        const clean = glyph.unite(undefined as unknown as PathItem, { insert: false }) as PathItem; // strokes that cross within one letter
        whole = whole ? (whole.unite(clean, { insert: false }) as PathItem) : clean;
      }
      pen += (g.xAdvance ?? 0) * k;
    }
  }
  if (!whole) return null;
  const m = textMetrics(el), b = elementBox(el), s = m.fontMm / 1000;
  whole.transform(new paper.Matrix(s, 0, 0, s, b.x0 + m.ox, b.y0 + m.oy));
  return whole;
}

function logoShapes(paper: Paper, el: LogoElement, warnings: string[]): { color: string; item: PathItem }[] {
  // A rectangle covering the whole page shows how the imported drawing maps onto the picture used in the mockup.
  const page = /viewBox="([^"]+)"/.exec(el.svg)![1].trim().split(/[\s,]+/), at = el.svg.indexOf(">", el.svg.indexOf("<svg")) + 1;
  const marked = `${el.svg.slice(0, at)}<rect id="page-marker" x="${page[0]}" y="${page[1]}" width="${page[2]}" height="${page[3]}" style="fill:#000;stroke:none"/>${el.svg.slice(at)}`;
  const root = paper.project.importSVG(marked, { insert: false, expandShapes: true }) as InstanceType<Paper["Item"]>;
  const found: { color: string; item: PathItem }[] = [];
  let strokes = 0, sheet = new paper.Rectangle(0, 0, 1, 1);
  const visit = (item: InstanceType<Paper["Item"]>) => {
    if (item.name === "page-marker") { sheet = item.bounds.clone(); return; }
    if (!item.visible || item.opacity === 0 || item.clipMask) return;
    if (item instanceof paper.Path || item instanceof paper.CompoundPath) {
      if (item.strokeColor && item.strokeWidth > 0) strokes++;
      if (!item.fillColor) return;
      const color = el.tint ?? item.fillColor.toCSS(true), clean = item.unite(undefined as unknown as PathItem, { insert: false }) as PathItem;
      const same = found[found.length - 1]?.color === color ? found[found.length - 1] : null; // same colour, touching: one piece
      if (same) same.item = same.item.unite(clean, { insert: false }) as PathItem;
      else found.push({ color, item: clean });
    } else item.children?.slice().forEach(visit);
  };
  visit(root);
  if (strokes) warnings.push(`${el.name}: ${strokes} drawn line(s) have no solid shape and are not in the file. In CorelDRAW, use Convert Outline to Object, then upload it again.`);
  if (!found.length) return found;
  const bounds = found.map((f) => f.item.bounds).reduce((a, b) => a.unite(b)), box = elementBox(el);
  const w = box.x1 - box.x0, h = box.y1 - box.y0;
  let sx = (w * el.image.naturalWidth) / (sheet.width * el.crop.w), sy = (h * el.image.naturalHeight) / (sheet.height * el.crop.h);
  let tx = box.x0 - (el.crop.x / el.crop.w) * w - sheet.x * sx, ty = box.y0 - (el.crop.y / el.crop.h) * h - sheet.y * sy;
  const near = (a: number, b: number) => Math.abs(a - b) < 0.005 * Math.max(w, h);
  if (near(bounds.left * sx + tx, box.x0) && near(bounds.right * sx + tx, box.x1) && near(bounds.top * sy + ty, box.y0) && near(bounds.bottom * sy + ty, box.y1)) {
    // Same extent up to the mockup's pixel size: use the exact vector edges, so the stated size is met exactly.
    sx = w / bounds.width; sy = h / bounds.height; tx = box.x0 - bounds.x * sx; ty = box.y0 - bounds.y * sy;
  }
  const m = new paper.Matrix(sx, 0, 0, sy, tx, ty);
  found.forEach((f) => f.item.transform(m));
  return found;
}

/** Compares the outlines with the artwork the customer approved, ignoring edge softness. */
function difference(elements: SignElement[], outlines: Outline[], box: Box): number {
  const w = box.x1 - box.x0, h = box.y1 - box.y0, k = Math.min(1400 / w, 1400 / h), size = [Math.ceil(w * k) + 8, Math.ceil(h * k) + 8];
  const area = { ...box, x0: box.x0 - 4 / k, y0: box.y0 - 4 / k };
  const a = makeCanvas(size[0], size[1]), b = makeCanvas(size[0], size[1]);
  drawArtwork(a.ctx, elements, area, k);
  b.ctx.translate(4, 4);
  b.ctx.scale(k, k);
  outlines.forEach((o) => b.ctx.fill(new Path2D(o.d), "evenodd"));
  const da = a.ctx.getImageData(0, 0, a.canvas.width, a.canvas.height).data, db = b.ctx.getImageData(0, 0, a.canvas.width, a.canvas.height).data;
  let off = 0, ink = 0;
  for (let i = 3; i < da.length; i += 4) { ink += da[i]; off += Math.max(0, Math.abs(da[i] - db[i]) - 64); }
  return ink ? off / ink : 0;
}

export async function prepareProduction(elements: SignElement[]): Promise<Production | null> {
  const box = unionBox(elements.map(elementBox));
  if (!box) return null;
  const { paper, hb } = await load();
  const warnings: string[] = [], outlines: Outline[] = [];
  let loops = 0, cutLengthMm = 0;
  const add = (kind: string, color: string, item: PathItem) => {
    item.translate(new paper.Point(-box.x0, -box.y0));
    const flat = item.clone({ insert: false }) as PathItem;
    flat.flatten(CURVE_TOLERANCE_MM);
    const parts = (flat instanceof paper.CompoundPath ? flat.children : [flat]) as InstanceType<Paper["Path"]>[];
    const lines = parts.filter((p) => p.segments.length > 2 && Math.abs(p.area) > 0.01)
      .map((p) => p.segments.map((s) => [s.point.x, s.point.y] as [number, number]));
    if (!lines.length) return;
    loops += lines.length;
    cutLengthMm += item.length;
    outlines.push({ layer: `${kind}_${color.replace("#", "").toUpperCase()}`, color, d: item.pathData, loops: lines });
  };
  for (const el of elements) {
    if (el.kind === "text") {
      const item = await textShape(paper, hb, el);
      if (item) add("TEXT", el.color, item);
    } else logoShapes(paper, el, warnings).forEach((s) => add("LOGO", s.color, s.item));
  }
  if (!outlines.length) return { widthMm: 0, heightMm: 0, outlines, loops, cutLengthMm, warnings: [...warnings, "There are no solid shapes to cut."], mismatch: 1 };
  const mismatch = difference(elements, outlines, box);
  if (mismatch > MISMATCH_LIMIT) warnings.unshift(`These outlines differ from the proof by about ${Math.round(mismatch * 100)}%. Compare them carefully before using this file.`);
  return { widthMm: box.x1 - box.x0, heightMm: box.y1 - box.y0, outlines, loops, cutLengthMm, warnings, mismatch };
}

const n = (v: number) => String(Math.round(v * 1000) / 1000);

export function productionSvg(p: Production): string {
  const w = n(p.widthMm), h = n(p.heightMm);
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${w}mm" height="${h}mm" viewBox="0 0 ${w} ${h}">\n${p.outlines
    .map((o, i) => `<g id="${o.layer}_${i + 1}"><path fill="${o.color}" fill-rule="evenodd" d="${o.d}"/></g>`).join("\n")}\n</svg>\n`;
}

/** AutoCAD R12, which practically every CAM and laser program opens. Millimetres, origin at the bottom left. */
export function productionDxf(p: Production): string {
  const out: (string | number)[] = [];
  const put = (...pairs: (string | number)[]) => out.push(...pairs);
  const layers = Array.from(new Set(p.outlines.map((o) => o.layer)));
  put(0, "SECTION", 2, "HEADER", 9, "$ACADVER", 1, "AC1009", 9, "$INSUNITS", 70, 4, 9, "$MEASUREMENT", 70, 1,
    9, "$EXTMIN", 10, 0, 20, 0, 30, 0, 9, "$EXTMAX", 10, n(p.widthMm), 20, n(p.heightMm), 30, 0, 0, "ENDSEC");
  put(0, "SECTION", 2, "TABLES", 0, "TABLE", 2, "LTYPE", 70, 1, 0, "LTYPE", 2, "CONTINUOUS", 70, 0, 3, "Solid line", 72, 65, 73, 0, 40, 0, 0, "ENDTAB", 0, "TABLE", 2, "LAYER", 70, layers.length);
  layers.forEach((l, i) => put(0, "LAYER", 2, l, 70, 0, 62, (i % 6) + 1, 6, "CONTINUOUS"));
  put(0, "ENDTAB", 0, "ENDSEC", 0, "SECTION", 2, "ENTITIES");
  for (const o of p.outlines) for (const loop of o.loops) {
    put(0, "POLYLINE", 8, o.layer, 66, 1, 70, 1, 10, 0, 20, 0, 30, 0);
    for (const [x, y] of loop) put(0, "VERTEX", 8, o.layer, 10, n(x), 20, n(p.heightMm - y), 30, 0);
    put(0, "SEQEND", 8, o.layer);
  }
  put(0, "ENDSEC", 0, "EOF");
  return `${out.join("\r\n")}\r\n`;
}
