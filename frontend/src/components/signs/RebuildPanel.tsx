"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { Alert, Button, Card, Spinner, Toggle } from "@/components/ui";
import { loadPhoto, makeCanvas, textMetrics, unionBox } from "@/lib/signs/artwork";
import { LIBRARY, signFont, type SignFont } from "@/lib/signs/fonts";
import { boxOf, faceField, fitLine, lookOf, type LineFit } from "@/lib/signs/fit";
import { apply, invert, squareToQuad, wallModel, type Pt } from "@/lib/signs/geometry";
import { matchFonts, type Match } from "@/lib/signs/match";
import { frameDesign, quarterTurn, sampled, tiltOf, turnFrame } from "@/lib/signs/orient";
import { readText, type TextLine } from "@/lib/signs/reader";
import { belongs, locate, quarterTurns, through } from "@/lib/signs/recognise";
import { photoFrom, toCanvas, type Photo } from "@/lib/signs/render";
import { analyse, backgroundMask, flatten, outlineField, tracePieces, type Analysis, type Piece } from "@/lib/signs/trace";
import type { Box, SignStyle } from "@/lib/signs/types";
import { MeasureField } from "./MeasureField";
import { SignStage } from "./SignStage";
import { WordsCard, type Word } from "./WordsCard";

/** Rebuilt text, placed in the flattened photo's px. */
export type RebuiltText = { text: string; fontId: string; color: string; box: Box };
export type Rebuilt = { svg: string | null; svgBox: Box | null; texts: RebuiltText[]; /** Colour of the light behind the letters, if the photo shows a halo-lit sign. */ glow: string | null };

const NO_STYLE: SignStyle = { kind: "flat", depthMm: 1, sideColor: "#000000", ledColor: "#ffffff" };
const none = () => undefined;
const MAX_PIECES = 400;
const MAX_RINGS = 40;
const WORD = 1000; // colour ids from here on belong to words

const svgFile = (pieces: Piece[], colour: (id: number) => string, box: Box) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${box.x0} ${box.y0} ${box.x1 - box.x0} ${box.y1 - box.y0}">${pieces.map((p) => `<path fill="${colour(p.colorId)}" fill-rule="evenodd" d="${p.d}"/>`).join("")}</svg>`;

export function RebuildPanel({ custom, file: given, onDone, onCancel }: { custom: SignFont[]; /** Already chosen, e.g. a PNG logo. */ file?: File | null; onDone: (r: Rebuilt) => void; onCancel: () => void }) {
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [corners, setCorners] = useState<Pt[]>([]);
  const [realW, setRealW] = useState<number | null>(null);
  const [realH, setRealH] = useState<number | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [wanted, setWanted] = useState<number[]>([]);
  const [recolour, setRecolour] = useState<Record<number, string>>({});
  const [smooth, setSmooth] = useState(1);
  const [speck, setSpeck] = useState(1);
  const [removed, setRemoved] = useState<string[]>([]);
  const [texts, setTexts] = useState<(RebuiltText & { pieces: string[] })[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [retype, setRetype] = useState("");
  const [matches, setMatches] = useState<Match[] | null>(null);
  const [matching, setMatching] = useState(false);
  const [showPhoto, setShowPhoto] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [band, setBand] = useState<{ a: Pt; b: Pt } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const run = useRef(0);
  const [framed, setFramed] = useState<string | null>(null);
  const [lean, setLean] = useState(0);
  const [stage, setStage] = useState<string | null>(null); // what is being worked on
  const [lines, setLines] = useState<TextLine[]>([]);
  const [scene, setScene] = useState(false);
  const [aspect, setAspect] = useState<number | null>(null); // from the lettering, while the frame is the automatic one
  const [words, setWords] = useState<Word[]>([]);
  const [wordsOnly, setWordsOnly] = useState(false);
  const [glow, setGlow] = useState<string | null>(null);
  const job = useRef(0);
  useEffect(() => { if (given) void open(given); // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [given]);
  useEffect(() => () => { run.current = -1; job.current = -1e9; }, []);

  const open = async (file?: File) => {
    if (!file) return;
    const mine = ++job.current, stale = () => job.current !== mine;
    setError(null);
    setWords([]); setLines([]); setAspect(null); setGlow(null); setAnalysis(null); setWordsOnly(false);
    let shown: Photo, frame: Pt[];
    try {
      const c = await loadPhoto(file), w = c.width, h = c.height, first = photoFrom(c), design = frameDesign(first);
      if (design) {
        // A turned frame can stick out of the picture; add plain margin so all of it can be seen and dragged.
        const xs = design.corners.map((p) => p.x), ys = design.corners.map((p) => p.y), room = Math.max(w, h) * 0.02;
        const l = Math.ceil(Math.max(0, room - Math.min(...xs))), t = Math.ceil(Math.max(0, room - Math.min(...ys)));
        const r = Math.ceil(Math.max(0, Math.max(...xs) + room - w)), b = Math.ceil(Math.max(0, Math.max(...ys) + room - h));
        const { canvas, ctx } = makeCanvas(w + l + r, h + t + b);
        ctx.fillStyle = design.paper;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(c, l, t);
        shown = photoFrom(canvas);
        frame = design.corners.map((p) => ({ x: p.x + l, y: p.y + t }));
        const by = Math.round(Math.abs(design.tilt));
        setFramed(design.board ? "A board was found and its corners marked, so its angle will be straightened. Check that they sit on the board’s corners." : by >= 1 ? `This design is turned by about ${by}°, so the frame has been turned to straighten it. If it comes out upside down or sideways, use the Turn buttons.` : "The design was found and framed for you. Adjust the corners if anything is cut off.");
      } else {
        shown = first;
        frame = [{ x: w * 0.1, y: h * 0.1 }, { x: w * 0.9, y: h * 0.1 }, { x: w * 0.9, y: h * 0.9 }, { x: w * 0.1, y: h * 0.9 }];
        setFramed(null);
      }
      setPhoto(shown);
      setCorners(frame);
      setScene(!design);
      setStage("Reading the words…");
      let read: TextLine[] = [];
      try { read = await readText(shown); } catch { if (!stale()) setFramed("The words could not be read automatically. You can still frame the sign and trace its shapes."); }
      if (stale()) return;
      setLines(read);
      if (!read.length) { setStage(null); return; }
      if (design) { // already framed; the words tell which way up it goes
        for (let n = quarterTurns(frame, read[0]); n > 0; n--) frame = quarterTurn(frame, -1);
        setCorners(frame);
        setStage(null);
        return;
      }
      setStage(`Reads “${read[0].text}”. Matching the letters…`);
      const found = await locate(shown, read, [...custom, ...LIBRARY], stale);
      if (stale()) return;
      setStage(null);
      if (!found) { setFramed(`The photo reads “${read[0].text}”, but its letters could not be lined up. Drag the corners around the sign.`); return; }
      setCorners(found.corners);
      setAspect(found.aspect);
      find(found.corners, { photo: shown, lines: read, scene: true, aspect: found.aspect, main: found.fit });
    } catch (e) {
      if (stale()) return;
      setStage(null);
      setError(e instanceof Error ? e.message : "That photo could not be opened.");
    }
  };
  const moveCorners = (q: Pt[]) => { setAspect(null); setCorners(q); };
  const resetEdits = () => { run.current++; setRemoved([]); setTexts([]); setSelected([]); setMatches(null); setMatching(false); setRetype(""); };
  const aspectOf = (q: Pt[]) => (realW && realH ? realH / realW : aspect ?? (photo ? wallModel(q, photo, 1000)?.heightMm ?? 0 : 0) / 1000);
  /** Straighten the framed part, find its colours and set its words. `known` is what `open` has just worked out. */
  const find = (q: Pt[] = corners, known?: { photo: Photo; lines: TextLine[]; scene: boolean; aspect: number; main: LineFit }) => {
    const source = known?.photo ?? photo, read = known?.lines ?? lines, tall = known?.aspect ?? aspectOf(q);
    if (!source) return;
    if (!(tall > 0.03 && tall < 30)) { setError("Those corners make a very thin strip. Move them apart and try again."); return; }
    setError(null);
    const a = analyse(flatten(source, q, tall));
    const { width: fw, height: fh } = a.raster, back = backgroundMask(a), ink: Pt[] = [];
    for (let y = 2; y < fh - 2; y++) for (let x = 2; x < fw - 2; x++) if (!back[y * fw + x] && sampled(x, y, 9)) ink.push({ x, y });
    const still = tiltOf(ink, false);
    setLean(Math.abs(still) >= 0.8 && Math.abs(still) <= 25 ? still : 0);
    resetEdits();
    setAnalysis(a);
    setRecolour({});
    setWanted(a.palette.filter((c) => !c.background).map((c) => c.id));
    const inv = invert(squareToQuad(q)), flat = (p: Pt[]) => through(inv, p, fw, fh), wild = known?.scene ?? scene, mine = ++job.current;
    const listed = (from: TextLine[], flat: (p: Pt[]) => Pt[]) => from.map((l, i): Word => {
      const around = flat(l.quad), fit = i === 0 && known ? { ...known.main, ranked: known.main.ranked.map((f) => ({ ...f, quad: flat(f.quad) })) } : null;
      const mid = around.reduce((m, p) => ({ x: m.x + p.x / 4, y: m.y + p.y / 4 }), { x: 0, y: 0 }), inFrame = mid.x > 0 && mid.x < fw && mid.y > 0 && mid.y < fh;
      const word: Word = { id: i, text: l.text, sure: l.score, on: inFrame && (!wild || belongs(l, from[0], source)), busy: !fit && wild, tried: false, around, fit: null, fontId: "", box: null, color: "#000000", clean: wild };
      return fit ? { ...word, ...fitted(a, { ...fit, best: fit.ranked[0] }) } : word;
    }).filter((w) => w.around.every((p) => Number.isFinite(p.x + p.y)) && boxOf(w.around).x1 > 0 && boxOf(w.around).x0 < fw && boxOf(w.around).y1 > 0 && boxOf(w.around).y0 < fh);
    const show = async (list: Word[]) => {
      setWords(list);
      setWordsOnly(wild && list.some((w) => w.on));
      for (const w of list) if (w.on && w.clean && !w.fit) await refit(a, w, w.text, false, mine);
    };
    // Turned designs read better once straight, so theirs are read again.
    if (wild || !read.length) void show(listed(read, flat));
    else {
      setWords(listed(read, flat));
      setWordsOnly(false);
      void readText(a.raster).catch(() => []).then((again: TextLine[]) => { if (job.current === mine) return show(again.length ? listed(again, (p) => p) : listed(read, flat)); });
    }
  };

  const fitted = (a: Analysis, fit: LineFit): Partial<Word> => {
    const look = lookOf(a.raster, fit);
    if (look.glow) setGlow(look.glow);
    return { fit, text: fit.words, fontId: fit.best.font.id, box: boxOf(fit.best.quad), color: look.face, busy: false };
  };
  const change = (id: number, w: Partial<Word>) => setWords((all) => all.map((x) => (x.id === id ? { ...x, ...w } : x)));
  /** Finds the fonts for one line in the straightened photo. */
  const refit = async (a: Analysis, w: Word, text: string, typed: boolean, mine: number) => {
    change(w.id, { text, busy: true, tried: true });
    const fit = await fitLine(a.raster, w.around, text, [...custom, ...LIBRARY], { free: false, exact: typed, cancelled: () => job.current !== mine }).catch(() => null);
    if (job.current !== mine) return;
    // Wording that was changed on purpose no longer lines up with the photo; what was found from the original words still holds.
    if (typed && w.fit && (!fit || fit.best.contrast < w.fit.best.contrast)) { change(w.id, { busy: false }); return; }
    change(w.id, fit && fit.best.match > 0.66 ? { ...fitted(a, fit), ...(typed ? { color: w.color } : {}) } : { fit: null, box: null, busy: false });
  };
  const changeWord = (id: number, c: Partial<Word>) => {
    const w = words.find((x) => x.id === id);
    if (!w) return;
    setSelected([]);
    if (c.fontId && w.fit) c = { ...c, box: boxOf(w.fit.ranked.find((f) => f.font.id === c.fontId)!.quad) };
    change(id, c);
    if ((c.on || c.clean) && (c.clean ?? w.clean) && !w.fit && analysis) void refit(analysis, w, w.text, false, job.current);
  };

  /** Turn the frame within the sign's own plane by the lean still visible, then trace again. */
  const level = () => {
    if (!photo || !analysis) return;
    const { width: fw, height: fh } = analysis.raster, m = squareToQuad(corners);
    const q = turnFrame([{ x: 0, y: 0 }, { x: fw, y: 0 }, { x: fw, y: fh }, { x: 0, y: fh }], lean).map((p) => { const o = apply(m, { x: p.x / fw, y: p.y / fh }); return { x: o.x, y: o.y }; });
    setCorners(q);
    find(q);
  };
  const preview = useMemo(() => {
    if (!photo || analysis) return "";
    const aspect = aspectOf(corners);
    if (!(aspect > 0.03 && aspect < 30)) return "";
    const f = flatten(photo, corners, aspect, 320);
    return toCanvas(new ImageData(new Uint8ClampedArray(f.data), f.width, f.height)).toDataURL("image/jpeg", 0.8);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [photo, corners, analysis, realW, realH]);

  const flatUrl = useMemo(() => (analysis ? toCanvas(new ImageData(new Uint8ClampedArray(analysis.raster.data), analysis.raster.width, analysis.raster.height)).toDataURL("image/jpeg", 0.9) : ""), [analysis]);
  const w = analysis?.raster.width ?? 1, h = analysis?.raster.height ?? 1;
  const traced = useMemo(() => (analysis ? tracePieces(analysis, wanted, { smooth, minArea: (w * h * 4 ** speck) / 200000 }) : { pieces: [], skipped: [] }), [analysis, wanted, smooth, speck, w, h]);
  // Letter faces outlined from the photo: only in the "just the words" view, or they would double the shapes traced there.
  const faces = useMemo(() => (analysis && wordsOnly ? words.filter((x) => x.on && !x.clean && x.fit).flatMap((x) => {
    const b = boxOf(x.fit!.best.quad), t = b.y1 - b.y0;
    return outlineField(faceField(analysis.raster, x.fit!), w, h, WORD + x.id, { smooth, minArea: t * t * 0.0015 }).pieces;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }) : []), [analysis, wordsOnly, words.map((x) => `${x.id}${x.on}${x.clean}${x.text}${!!x.fit}`).join(), smooth, w, h]);
  const set = words.filter((x) => x.on && x.clean && x.fit && x.box), dropped = words.filter((x) => !x.on || (x.clean && x.fit)).map((x) => (x.fit ? boxOf(x.fit.best.quad) : boxOf(x.around)));
  const covered = (b: Box) => dropped.some((d) => { const m = 0.12 * (d.y1 - d.y0), x = (b.x0 + b.x1) / 2, y = (b.y0 + b.y1) / 2; return b.y1 - b.y0 < 1.5 * (d.y1 - d.y0) && x > d.x0 - m && x < d.x1 + m && y > d.y0 - m && y < d.y1 + m; });
  const pieces = wordsOnly ? faces : traced.pieces.filter((p) => !covered(p.box)), skipped = wordsOnly ? [] : traced.skipped.filter((b) => !covered(b));
  const lettering: RebuiltText[] = [...texts, ...set.map((x) => ({ text: x.text, fontId: x.fontId, color: x.color, box: x.box! }))];
  const colour = (id: number) => (id >= WORD ? words.find((x) => x.id === id - WORD)?.color : undefined) ?? recolour[id] ?? analysis?.palette.find((c) => c.id === id)?.hex ?? "#000000";
  const gone = [...removed, ...texts.flatMap((t) => t.pieces)];
  const kept = pieces.filter((p) => !gone.includes(p.id));
  const chosen = kept.filter((p) => selected.includes(p.id));

  const drawn = lettering.map((t) => { const m = textMetrics({ id: "", kind: "text", text: t.text, fontId: t.fontId, heightMm: t.box.y1 - t.box.y0, cx: 0, cy: 0, color: t.color }), x = (t.box.x0 + t.box.x1 - m.w) / 2; return { x0: x, y0: t.box.y0, x1: x + m.w, y1: t.box.y1 }; });
  const view = drawn.reduce((v, b) => ({ x0: Math.min(v.x0, b.x0 - h * 0.05), y0: Math.min(v.y0, b.y0 - h * 0.05), x1: Math.max(v.x1, b.x1 + h * 0.05), y1: Math.max(v.y1, b.y1 + h * 0.05) }), { x0: 0, y0: 0, x1: w, y1: h }); // a clean font can run wider than the photo
  const lightness = (hex: string) => [1, 3, 5].reduce((s, k, i) => s + parseInt(hex.slice(k, k + 2), 16) * [0.3, 0.59, 0.11][i], 0);
  const board = !analysis ? "#ffffff" : colour(analysis.palette.reduce((a, b) => (b.background && (!a.background || b.share > a.share) ? b : a)).id), ink = words.find((x) => x.on)?.color;
  const backdrop = wordsOnly && ink && Math.abs(lightness(ink) - lightness(board)) < 70 ? (lightness(ink) < 128 ? "#e9e6df" : "#1f2937") : board; // so the letters can be seen
  const at = (e: React.PointerEvent): Pt => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svgRef.current!.getScreenCTM()!.inverse());
    return { x: p.x, y: p.y };
  };
  const pickUp = () => {
    if (!band) return;
    const b: Box = { x0: Math.min(band.a.x, band.b.x), y0: Math.min(band.a.y, band.b.y), x1: Math.max(band.a.x, band.b.x), y1: Math.max(band.a.y, band.b.y) };
    setBand(null);
    if (b.x1 - b.x0 < w * 0.006 && b.y1 - b.y0 < w * 0.006) return; // a click, handled by the piece itself
    select(kept.filter((p) => { const x = (p.box.x0 + p.box.x1) / 2, y = (p.box.y0 + p.box.y1) / 2; return x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1; }).map((p) => p.id));
  };
  const select = (ids: string[]) => { run.current++; setSelected(ids); setMatches(null); setMatching(false); };

  const search = async () => {
    const box = unionBox(chosen.map((p) => p.box)), text = retype.trim();
    if (!box || !text) return;
    const mine = ++run.current;
    setMatching(true);
    const found = await matchFonts(chosen.map((p) => p.d), box, text, [...custom, ...LIBRARY], () => run.current !== mine);
    if (run.current !== mine) return;
    setMatches(found.slice(0, 8));
    setMatching(false);
  };
  const useFont = (font: SignFont) => {
    const box = unionBox(chosen.map((p) => p.box));
    if (!box) return;
    const biggest = chosen.reduce((a, b) => (b.area > a.area ? b : a));
    setTexts((all) => [...all, { text: retype.trim(), fontId: font.id, color: colour(biggest.colorId), box, pieces: chosen.map((p) => p.id) }]);
    select([]);
    setRetype("");
  };
  const finish = () => {
    const box = unionBox(kept.map((p) => p.box));
    onDone({ svg: box ? svgFile(kept, colour, box) : null, svgBox: box, texts: lettering, glow });
  };
  const download = () => {
    const box = unionBox(kept.map((p) => p.box));
    if (!box) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([svgFile(kept, colour, box)], { type: "image/svg+xml" }));
    a.download = "rebuilt-sign.svg";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const header = (
    <div className="flex items-center gap-3">
      <h2 className="text-lg font-semibold flex-1">Rebuild a sign from a photo</h2>
      <Button size="sm" onClick={onCancel}>Back to the design</Button>
    </div>
  );
  const file = <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" hidden aria-label="Photo of a sign" onChange={(e) => { void open(e.target.files?.[0]); e.target.value = ""; }} />;

  if (!photo) return (
    <div className="space-y-4">
      {header}{file}{error && <Alert>{error}</Alert>}
      <button type="button" onClick={() => input.current?.click()} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); void open(e.dataTransfer.files[0]); }}
        className="w-full rounded-xl border-2 border-dashed border-slate-300 hover:border-amber-400 bg-white py-20 transition">
        <span className="block font-medium">Choose a photo of the sign or logo</span>
        <span className="block text-sm text-slate-500 mt-1">An old board, a visiting card or a picture from WhatsApp</span>
      </button>
      <p className="text-sm text-slate-500">The words are read for you, even on lit signs photographed at an angle. Works best when the sign is in focus and fills most of the picture. Only rebuild designs your customer has the right to use.</p>
    </div>
  );

  if (!analysis) return (
    <div className="space-y-4">
      {header}{file}{error && <Alert>{error}</Alert>}
      <div className="grid lg:grid-cols-[minmax(0,1fr)_340px] gap-5 items-start">
        <SignStage photo={photo} wall={null} corners={corners} elements={[]} style={NO_STYLE} night={false} mode="wall" showTop selected={null} fontsVersion={0} onCorners={moveCorners} onSelect={none} onElement={none} />
        <Card className="p-5 space-y-4">
          <div>
            <h3 className="font-semibold">Frame the sign</h3>
            <p className="text-sm text-slate-600 mt-1">Drag the corners around the lettering, along edges that are square in real life. Leave a little background on every side.</p>
          </div>
          {stage && <p role="status" className="flex items-center gap-2 text-sm text-slate-700"><Spinner className="w-4 h-4" />{stage}</p>}
          {framed && <Alert tone="info">{framed}</Alert>}
          {!stage && lines.length > 0 && <p className="text-sm text-slate-600">Reads: <strong className="text-slate-900">{lines.map((l) => l.text).join(" · ")}</strong></p>}
          {preview && (
            <figure>
              <figcaption className="text-xs text-slate-500 mb-1">It will come out like this</figcaption>
              <img src={preview} alt="Straightened preview" data-testid="preview" className="w-full max-h-48 object-contain rounded-lg bg-slate-100 border border-slate-200" />
            </figure>
          )}
          <div className="grid grid-cols-2 gap-2">
            <Button size="sm" onClick={() => moveCorners(quarterTurn(corners, 1))}>↺ Turn left 90°</Button>
            <Button size="sm" onClick={() => moveCorners(quarterTurn(corners, -1))}>↻ Turn right 90°</Button>
            <Button size="sm" onClick={() => moveCorners(turnFrame(corners, 1))}>↺ Nudge 1°</Button>
            <Button size="sm" onClick={() => moveCorners(turnFrame(corners, -1))}>↻ Nudge 1°</Button>
          </div>
          <Button className="w-full" onClick={() => moveCorners([{ x: 0, y: 0 }, { x: photo.width, y: 0 }, { x: photo.width, y: photo.height }, { x: 0, y: photo.height }])}>Use the whole picture</Button>
          <div className="grid grid-cols-2 gap-3">
            <MeasureField label="Real width" mm={realW} min={10} max={60000} placeholder="optional" onChange={setRealW} />
            <MeasureField label="Real height" mm={realH} min={10} max={60000} placeholder="optional" onChange={setRealH} />
          </div>
          <p className="text-xs text-slate-500">Enter both for exact proportions. Otherwise they are estimated from the perspective.</p>
          <Button variant="primary" className="w-full" disabled={!!stage} onClick={() => find()}>{lines.length ? "Rebuild the sign" : "Find the shapes"}</Button>
          <Button variant="ghost" className="w-full" onClick={() => input.current?.click()}>Choose another photo</Button>
        </Card>
      </div>
    </div>
  );

  const slider = (label: string, value: number, max: number, set: (v: number) => void) => (
    <label className="block text-xs text-slate-500">{label}
      <input type="range" min={0} max={max} step={1} value={value} onChange={(e) => { resetEdits(); set(Number(e.target.value)); }} className="mt-1 w-full accent-amber-600" />
    </label>
  );
  return (
    <div className="space-y-4">
      {header}{error && <Alert>{error}</Alert>}
      <div className="grid lg:grid-cols-[minmax(0,1fr)_340px] gap-5 items-start">
        <div className="space-y-3">
          {lean !== 0 && <Alert tone="info"><span className="flex items-center gap-3"><span className="flex-1">The lettering still leans by about {Math.abs(lean).toFixed(1)}°.</span><Button size="sm" onClick={level}>Straighten it</Button></span></Alert>}
          <figure>
            <figcaption className="text-xs text-slate-500 mb-1">Your photo, straightened</figcaption>
            <img src={flatUrl} alt="Straightened sign" className="w-full max-h-[36vh] object-contain rounded-xl bg-slate-200" />
          </figure>
          <figure>
            <figcaption className="flex items-center text-xs text-slate-500 mb-1"><span className="flex-1">Rebuilt sign. Click a shape, or drag a box around several, to select.</span><Toggle checked={showPhoto} onChange={setShowPhoto} label="Photo behind" /></figcaption>
            <svg ref={svgRef} viewBox={`${view.x0} ${view.y0} ${view.x1 - view.x0} ${view.y1 - view.y0}`} data-testid="rebuilt" className="w-full max-h-[44vh] rounded-xl border border-slate-200 touch-none select-none"
              style={{ background: backdrop }}
              onPointerDown={(e) => { const ctm = at(e); e.currentTarget.setPointerCapture(e.pointerId); setBand({ a: ctm, b: ctm }); }}
              onPointerMove={(e) => band && setBand({ a: band.a, b: at(e) })}
              onPointerCancel={() => setBand(null)}
              onPointerUp={(e) => {
                const p = at(e), click = band && Math.hypot(p.x - band.a.x, p.y - band.a.y) < w * 0.006;
                if (click) {
                  const id = document.elementsFromPoint(e.clientX, e.clientY).map((x) => x.getAttribute("data-piece")).find(Boolean);
                  select(id ? (selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id]) : []);
                }
                pickUp();
              }}>
              {showPhoto && <image href={flatUrl} width={w} height={h} opacity={0.6} />}
              {kept.map((p) => {
                const on = selected.includes(p.id);
                return <path key={p.id} data-piece={p.id} d={p.d} fillRule="evenodd" fill={colour(p.colorId)} fillOpacity={showPhoto ? 0.7 : 1} stroke={on ? "#0ea5e9" : "none"} strokeWidth={on ? 3 : 0} vectorEffect="non-scaling-stroke" className="cursor-pointer" />;
              })}
              {lettering.map((t, i) => {
                const f = signFont(t.fontId), m = textMetrics({ id: "", kind: "text", text: t.text, fontId: t.fontId, heightMm: t.box.y1 - t.box.y0, cx: 0, cy: 0, color: t.color });
                return <text key={i} x={(t.box.x0 + t.box.x1 - m.w) / 2 + m.ox} y={t.box.y0 + m.oy} fontSize={m.fontMm} fill={t.color} xmlSpace="preserve" style={{ fontFamily: f.family, fontWeight: f.weight, fontKerning: "normal" }}>{t.text}</text>;
              })}
              {skipped.length <= MAX_RINGS && skipped.map((b, i) => <circle key={`s${i}`} data-skipped cx={(b.x0 + b.x1) / 2} cy={(b.y0 + b.y1) / 2} r={Math.hypot(b.x1 - b.x0, b.y1 - b.y0) / 2 + w * 0.006} fill="none" stroke="#ef4444" strokeWidth={2} vectorEffect="non-scaling-stroke" pointerEvents="none" />)}
              {band && <rect x={Math.min(band.a.x, band.b.x)} y={Math.min(band.a.y, band.b.y)} width={Math.abs(band.a.x - band.b.x)} height={Math.abs(band.a.y - band.b.y)} fill="rgba(14,165,233,0.15)" stroke="#0ea5e9" vectorEffect="non-scaling-stroke" />}
            </svg>
          </figure>
        </div>

        <div className="space-y-4">
          {words.length > 0 && (
            <WordsCard words={words} facesOnly={wordsOnly} onText={(id, text) => { const x = words.find((k) => k.id === id); if (x?.clean) void refit(analysis, x, text, true, job.current); else change(id, { text, fit: null, box: null, tried: false }); }} onChange={changeWord}>
              {glow && <p className="text-xs text-slate-500">Light behind the letters was recognised and left out of the shapes. The sign will be set to halo-lit.</p>}
              <Toggle checked={!wordsOnly} onChange={(on) => { resetEdits(); setWordsOnly(!on); }} label="Also trace logos and other shapes" />
            </WordsCard>
          )}
          {wordsOnly ? faces.length > 0 && (
            <Card className="p-5 space-y-3">
              {slider("Smoothness of the traced letters", smooth, 4, setSmooth)}
              {lines[0] && Math.hypot(lines[0].quad[3].x - lines[0].quad[0].x, lines[0].quad[3].y - lines[0].quad[0].y) < 300 && <Alert tone="warning">The letters are small in this photo, so traced edges will be rough. Use a clean font, or a closer photo, for anything that will be cut.</Alert>}
            </Card>
          ) : <Card className="p-5 space-y-3">
            <h3 className="font-semibold">Colours to keep</h3>
            <ul className="space-y-2">
              {analysis.palette.map((c) => (
                <li key={c.id} className="flex items-center gap-3">
                  <input type="color" aria-label={`Colour ${c.hex}`} value={colour(c.id)} onChange={(e) => { const v = e.target.value; setRecolour((r) => ({ ...r, [c.id]: v })); }} className="w-8 h-7 cursor-pointer bg-transparent" />
                  <span className="flex-1 text-xs text-slate-500">{Math.max(1, Math.round(c.share * 100))}% of the picture{c.background ? " · background" : ""}</span>
                  <Toggle checked={wanted.includes(c.id)} label="Keep" onChange={(on) => { resetEdits(); setWanted((all) => (on ? [...all, c.id] : all.filter((x) => x !== c.id))); }} />
                </li>
              ))}
            </ul>
            {analysis.palette.length < 2 && <Alert tone="warning">Only one colour was found. The sign may be too close to its background colour; try a clearer photo.</Alert>}
            {slider("Smoothness", smooth, 4, setSmooth)}
            {slider("Ignore small marks", speck, 5, setSpeck)}
            <p className="text-xs text-slate-500">{kept.length} shapes. Changing these settings starts your edits again.</p>
            {skipped.length > 0 && <Alert tone="warning">{skipped.length === 1 ? "1 small mark was" : `${skipped.length} small marks were`} left out{skipped.length <= MAX_RINGS ? ", ringed in red" : ""}. If any is part of the sign, such as the dot of an i, move &ldquo;Ignore small marks&rdquo; to the left.</Alert>}
            {pieces.length > MAX_PIECES && <Alert tone="warning">That is a lot of shapes, so the photo is probably noisy. Turn off a colour or ignore more small marks.</Alert>}
          </Card>}

          {kept.length + removed.length + texts.length > 0 && <Card className="p-5 space-y-3">
            <h3 className="font-semibold">{chosen.length ? `${chosen.length} selected` : "Fix the details"}</h3>
            {!chosen.length && <p className="text-sm text-slate-600">Select marks that do not belong and remove them. Select ordinary lettering to replace it with a clean font.</p>}
            {chosen.length > 0 && (
              <>
                <Button size="sm" variant="danger" onClick={() => { setRemoved([...removed, ...chosen.map((p) => p.id)]); select([]); }}>Remove selected</Button>
                <label className="block text-xs text-slate-500">What does the selected lettering say? One line at a time.
                  <input value={retype} maxLength={80} onChange={(e) => { run.current++; setMatches(null); setMatching(false); setRetype(e.target.value); }} onKeyDown={(e) => e.key === "Enter" && void search()}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm text-slate-900 outline-none focus:border-amber-500" />
                </label>
                <Button size="sm" disabled={!retype.trim() || matching} onClick={() => void search()}>{matching && <Spinner className="w-4 h-4" />}Find similar fonts</Button>
                {matches && !matches.length && <Alert tone="info">No font in the library has all those letters. Keep the traced shapes instead.</Alert>}
                {matches && matches.length > 0 && (
                  <div className="space-y-1" data-testid="matches">
                    {matches.map((m) => (
                      <button key={m.font.id} type="button" onClick={() => useFont(m.font)} className="w-full text-left rounded-lg px-3 py-2 hover:bg-amber-50 border border-slate-200">
                        <span className="block h-8 leading-8 text-xl truncate" style={{ fontFamily: m.font.family, fontWeight: m.font.weight }}>{retype}</span>
                        <span className="text-xs text-slate-500">{m.font.name} · {Math.round(m.score * 100)}% overlap</span>
                      </button>
                    ))}
                    <p className="text-xs text-slate-500">{matches[0].score < 0.7 ? "None of these is close. Keeping the traced shapes may be better." : "Compare with the photo before choosing."}</p>
                  </div>
                )}
              </>
            )}
            {(removed.length > 0 || texts.length > 0) && <Button size="sm" onClick={resetEdits}>Undo all edits</Button>}
          </Card>}
          <Button variant="primary" className="w-full" disabled={(!kept.length && !lettering.length) || words.some((x) => x.on && x.busy)} onClick={finish}>Put it on the storefront</Button>
          <div className="flex gap-2">
            <Button size="sm" className="flex-1" onClick={() => setAnalysis(null)}>Move the corners</Button>
            <Button size="sm" className="flex-1" disabled={!kept.length} onClick={download}>Download traced SVG</Button>
          </div>
        </div>
      </div>
    </div>
  );
}
