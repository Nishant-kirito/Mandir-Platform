/** The sign fonts: a self-hosted library (scripts/fetch-sign-fonts.mjs) plus fonts the user uploads. Files load only when used. */
import catalog from "./font-catalog.json";

export type FontStyle = "bold" | "clean" | "serif" | "script" | "display" | "indian" | "custom";
export type SignFont = { id: string; name: string; style: FontStyle; family: string; weight: number; subsets: string[]; covers: (codePoint: number, subset?: string) => boolean; /** The file itself, for uploaded fonts. */ data?: ArrayBuffer };

export const STYLES: { value: FontStyle | "all"; label: string }[] = [
  { value: "all", label: "All" }, { value: "custom", label: "Yours" }, { value: "bold", label: "Bold" }, { value: "clean", label: "Clean" }, { value: "serif", label: "Serif" },
  { value: "script", label: "Script" }, { value: "display", label: "Display" }, { value: "indian", label: "Indian" },
];

const RANGES = catalog.ranges as Record<string, string>;
const parsed: Record<string, number[][]> = {};
Object.keys(RANGES).forEach((s) => {
  parsed[s] = RANGES[s].split(",").map((r) => { const [a, b] = r.replace("U+", "").split("-"); return [parseInt(a, 16), parseInt(b ?? a, 16)]; });
});

export const LIBRARY: SignFont[] = (catalog.fonts as { id: string; name: string; style: string; weight: number; subsets: string[] }[]).map((f) => ({
  ...f, style: f.style as FontStyle, family: `"sign-${f.id}"`,
  covers: (cp, only) => f.subsets.some((s) => (!only || s === only) && parsed[s].some(([a, b]) => cp >= a && cp <= b)),
}));
const byId: Record<string, SignFont> = {};
LIBRARY.forEach((f) => { byId[f.id] = f; });

export const signFont = (id: string): SignFont => byId[id] ?? LIBRARY[0];

let registered = false;
/** Tell the browser where each font lives. Nothing is downloaded until a font is drawn. */
export function registerLibrary(): void {
  if (registered || typeof document === "undefined") return;
  registered = true;
  for (const f of LIBRARY) for (const s of f.subsets)
    document.fonts.add(new FontFace(`sign-${f.id}`, `url(/sign-fonts/${f.id}-${s}.woff2) format("woff2")`, { weight: String(f.weight), unicodeRange: RANGES[s], display: "swap" }));
}

/** Characters of `text` the font has no letters for (the browser would quietly borrow them from another font). */
export function missingCharacters(font: SignFont, text: string): string[] {
  return Array.from(new Set(Array.from(text))).filter((ch) => !/[\s\u200b-\u200d]/.test(ch) && !font.covers(ch.codePointAt(0)!));
}

/** Which characters a TTF/OTF contains, from its cmap table; null if the table is in a form we do not read. */
export function fontCoverage(buffer: ArrayBuffer): ((cp: number) => boolean) | null {
  const v = new DataView(buffer), tables = v.getUint16(4);
  let cmap = -1;
  for (let i = 0; i < tables; i++) if (v.getUint32(12 + i * 16) === 0x636d6170) cmap = v.getUint32(12 + i * 16 + 8);
  if (cmap < 0) return null;
  let best = -1, format = 0;
  for (let i = 0; i < v.getUint16(cmap + 2); i++) {
    const platform = v.getUint16(cmap + 4 + i * 8), at = cmap + v.getUint32(cmap + 8 + i * 8), f = v.getUint16(at);
    if ((platform === 0 || platform === 3) && (f === 12 || (f === 4 && format !== 12))) { best = at; format = f; }
  }
  if (best < 0) return null;
  const ranges: number[][] = [];
  if (format === 12) for (let i = 0; i < v.getUint32(best + 12); i++) ranges.push([v.getUint32(best + 16 + i * 12), v.getUint32(best + 20 + i * 12)]);
  else {
    const n = v.getUint16(best + 6) / 2;
    for (let i = 0; i < n; i++) ranges.push([v.getUint16(best + 16 + n * 2 + i * 2), v.getUint16(best + 14 + i * 2)]);
  }
  return (cp) => cp !== 0xffff && ranges.some(([a, b]) => cp >= a && cp <= b);
}

/** The font as TTF/OTF bytes, for turning text into outlines. */
export async function fontFile(font: SignFont, subset: string): Promise<ArrayBuffer> {
  if (font.data) return font.data;
  const [{ default: decompress }, res] = await Promise.all([import("woff2-encoder/decompress"), fetch(`/sign-fonts/${font.id}-${subset}.woff2`)]);
  if (!res.ok) throw new Error(`Font file for ${font.name} is missing.`);
  const bytes = await decompress(await res.arrayBuffer());
  return bytes.slice().buffer as ArrayBuffer;
}

let uploads = 0;
/** Use a font file from this computer. It stays in this browser tab. */
export async function addCustomFont(file: File): Promise<SignFont> {
  const buffer = await file.arrayBuffer();
  const magic = buffer.byteLength > 12 ? new DataView(buffer).getUint32(0) : 0;
  if (![0x00010000, 0x4f54544f, 0x74727565].includes(magic)) throw new Error("Use a TTF or OTF font file. Other formats need converting first.");
  let covers: ((cp: number) => boolean) | null = null;
  try { covers = fontCoverage(buffer); } catch { /* damaged table: the browser decides below whether the font is usable */ }
  const id = `custom-${++uploads}`;
  try {
    document.fonts.add(await new FontFace(`sign-${id}`, buffer, { weight: "400" }).load());
  } catch {
    throw new Error(`“${file.name}” could not be opened as a font.`);
  }
  const font: SignFont = { id, name: file.name.replace(/\.[^.]+$/, ""), style: "custom", family: `"sign-${id}"`, weight: 400, subsets: ["file"], covers: covers ? (cp) => covers!(cp) : () => true, data: buffer.slice(0) };
  byId[id] = font;
  return font;
}
