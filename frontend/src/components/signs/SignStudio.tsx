"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { registerLibrary, type SignFont } from "@/lib/signs/fonts";
import { Alert, Button, Card, Segmented, Tabs, Toggle } from "@/components/ui";
import { UnitToggle } from "@/components/UnitToggle";
import { elementBox, isSvgFile, loadFonts, loadLogo, loadPhoto, turnLogo, unionBox } from "@/lib/signs/artwork";
import { wallModel, type Pt } from "@/lib/signs/geometry";
import { photoFrom, type Photo } from "@/lib/signs/render";
import { SAMPLE_WALL, sampleStorefront } from "@/lib/signs/sample";
import { LED_COLORS, SIGN_KINDS, type LogoElement, type SignElement, type SignKind, type SignStyle, type TextElement } from "@/lib/signs/types";
import { useUnits } from "@/lib/units";
import { FontPicker } from "./FontPicker";
import { MeasureField } from "./MeasureField";
import { ProofSheet } from "./ProofSheet";
import { RebuildPanel, type Rebuilt } from "./RebuildPanel";
import { SignStage } from "./SignStage";

type Step = "wall" | "design" | "proof";
const PLACEHOLDER = "YOUR SIGN";
const DEFAULT_STYLE: SignStyle = { kind: "frontlit", depthMm: SIGN_KINDS.frontlit.depthMm, sideColor: "#2b2b2b", ledColor: LED_COLORS[1].value };
let counter = 0;
const newId = () => `s${++counter}`;
const message = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong with that file.");

function ColorField({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <label className="block text-xs text-slate-500">
      {label}
      <span className="mt-1 flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-2 py-1">
        <input type="color" value={value} onChange={(e) => onChange(e.target.value)} className="w-7 h-6 cursor-pointer bg-transparent" />
        <span className="text-sm text-slate-700 tabular-nums">{value}</span>
      </span>
    </label>
  );
}

export function SignStudio() {
  const { fmt } = useUnits();
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [corners, setCorners] = useState<Pt[]>([]);
  const [wallWidth, setWallWidth] = useState<number | null>(null);
  const [wallHeight, setWallHeight] = useState<number | null>(null);
  const [step, setStep] = useState<Step>("wall");
  const [elements, setElements] = useState<SignElement[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [style, setStyle] = useState<SignStyle>(DEFAULT_STYLE);
  const [night, setNight] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [fontsVersion, setFontsVersion] = useState(0);
  const [custom, setCustom] = useState<SignFont[]>([]);
  const [rebuilding, setRebuilding] = useState(false);
  const [picture, setPicture] = useState<File | null>(null);
  useEffect(registerLibrary, []);
  const photoInput = useRef<HTMLInputElement>(null);
  const logoInput = useRef<HTMLInputElement>(null);

  const wall = useMemo(
    () => (photo && wallWidth ? wallModel(corners, photo, wallWidth, wallHeight) : null),
    [photo, corners, wallWidth, wallHeight],
  );

  // Text can only be measured once its font has arrived; redraw then.
  const fontKey = elements.map((e) => (e.kind === "text" ? `${e.fontId}:${e.text}` : "")).join("|");
  useEffect(() => {
    let cancelled = false;
    loadFonts(elements)
      .then(() => !cancelled && setFontsVersion((v) => v + 1))
      .catch(() => !cancelled && setError("A font could not be loaded, so the sign may be shown in the wrong typeface. Check your connection and reload."));
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fontKey]);

  const begin = (canvas: HTMLCanvasElement, quad: Pt[], width: number | null, height: number | null) => {
    setPhoto(photoFrom(canvas));
    setCorners(quad);
    setWallWidth(width);
    setWallHeight(height);
    setElements([]);
    setSelected(null);
    setNight(false);
    setNotice(null);
    setRebuilding(false);
    setStep("wall");
  };
  const openPhoto = async (file?: File) => {
    if (!file) return;
    setError(null);
    try {
      const c = await loadPhoto(file), w = c.width, h = c.height;
      begin(c, [{ x: w * 0.2, y: h * 0.25 }, { x: w * 0.8, y: h * 0.25 }, { x: w * 0.8, y: h * 0.45 }, { x: w * 0.2, y: h * 0.45 }], null, null);
    } catch (e) {
      setError(message(e));
    }
  };
  const openSample = () => {
    const s = sampleStorefront();
    begin(s.canvas, s.corners, SAMPLE_WALL.widthMm, null);
  };

  /** Largest height at which an element fills at most `share` of the wall. */
  const fitted = (el: SignElement, share = 0.8): SignElement => {
    if (!wall) return el;
    const b = elementBox(el), aspect = (b.x1 - b.x0) / (b.y1 - b.y0) || 5;
    return { ...el, heightMm: Math.round(Math.min(wall.heightMm * share * 0.7, (wall.widthMm * share) / aspect)), cx: wall.widthMm / 2, cy: wall.heightMm / 2 };
  };
  const addText = async (text: string) => {
    if (!wall) return;
    const el: TextElement = { id: newId(), kind: "text", text, fontId: "montserrat", heightMm: 100, cx: 0, cy: 0, color: "#c8102e" };
    try { await loadFonts([el]); } catch { /* reported by the font effect */ }
    const placed = fitted(el);
    setElements((all) => {
      if (!all.length) return [placed];
      const box = unionBox(all.map(elementBox)); // a second line goes under the sign, smaller
      const heightMm = Math.round(placed.heightMm * 0.35);
      return [...all, { ...placed, heightMm, cy: (box?.y1 ?? placed.cy) + heightMm * 1.1 }];
    });
    setSelected(el.id);
  };
  const addLogo = async (file?: File) => {
    if (!file || !wall) return;
    setError(null);
    setNotice(null);
    if (!isSvgFile(file)) { // a picture is never used as it is: its shapes are rebuilt
      setPicture(file);
      setRebuilding(true);
      return;
    }
    try {
      const { art: logo, notes } = await loadLogo(file);
      const el = fitted({ id: newId(), kind: "logo", heightMm: 100, cx: 0, cy: 0, tint: null, ...logo });
      setElements((all) => {
        const sign = unionBox(all.map(elementBox));
        if (!sign) return [el];
        // Beside the existing sign and as tall as it, then shrink the whole group if it no longer fits the wall.
        const h = sign.y1 - sign.y0, w = (h * logo.crop.w) / logo.crop.h, gap = h * 0.25;
        const group = [...all, { ...el, heightMm: h, cx: sign.x0 - gap - w / 2, cy: (sign.y0 + sign.y1) / 2 }];
        const total = w + gap + sign.x1 - sign.x0, s = Math.min(1, (wall.widthMm * 0.9) / total);
        const mid = sign.x1 - total / 2, midY = (sign.y0 + sign.y1) / 2;
        return group.map((g) => ({ ...g, heightMm: g.heightMm * s, cx: wall.widthMm / 2 + (g.cx - mid) * s, cy: midY + (g.cy - midY) * s }));
      });
      setSelected(el.id);
if (notes.length) setNotice(notes.join(" "));
    } catch (e) {
      setError(message(e));
    }
  };
  /** Resize every item together about the sign's centre. */
  const scaleSign = (all: SignElement[], widthMm: number, to?: Pt): SignElement[] => {
    const b = unionBox(all.map(elementBox));
    if (!b) return all;
    const s = widthMm / (b.x1 - b.x0), mx = (b.x0 + b.x1) / 2, my = (b.y0 + b.y1) / 2, c = to ?? { x: mx, y: my };
    return all.map((el) => ({ ...el, heightMm: el.heightMm * s, cx: c.x + (el.cx - mx) * s, cy: c.y + (el.cy - my) * s }));
  };
  const insertRebuilt = async (r: Rebuilt) => {
    if (!wall) return;
    setError(null);
    try {
      const made: SignElement[] = r.texts.map((t) => ({
        id: newId(), kind: "text", text: t.text, fontId: t.fontId, color: t.color, heightMm: t.box.y1 - t.box.y0, cx: (t.box.x0 + t.box.x1) / 2, cy: (t.box.y0 + t.box.y1) / 2,
      }));
      if (r.svg && r.svgBox) {
        const { art: logo } = await loadLogo(new File([r.svg], "Rebuilt sign.svg", { type: "image/svg+xml" }), false);
        made.unshift({ id: newId(), kind: "logo", tint: null, ...logo, heightMm: r.svgBox.y1 - r.svgBox.y0, cx: (r.svgBox.x0 + r.svgBox.x1) / 2, cy: (r.svgBox.y0 + r.svgBox.y1) / 2 });
      }
      await loadFonts(made);
      const b = unionBox(made.map(elementBox));
      if (!b) return;
      const width = Math.min(wall.widthMm * 0.8, (wall.heightMm * 0.7 * (b.x1 - b.x0)) / (b.y1 - b.y0));
      const placed = scaleSign(made, width, { x: wall.widthMm / 2, y: wall.heightMm / 2 });
      setElements((all) => [...all.filter((el) => !(el.kind === "text" && el.text === PLACEHOLDER)), ...placed]);
      setSelected(placed[0].id);
      if (r.glow) { // the photo shows light behind the letters
        const rgb = (hex: string) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16)), warmth = (hex: string) => { const [red, , blue] = rgb(hex); return (red - blue) / Math.max(red, 1); };
        const led = LED_COLORS.reduce((a, b) => (Math.abs(warmth(b.value) - warmth(r.glow!)) < Math.abs(warmth(a.value) - warmth(r.glow!)) ? b : a));
        setStyle((s) => ({ ...s, kind: "halo", depthMm: SIGN_KINDS.halo.depthMm, ledColor: led.value }));
      }
      setRebuilding(false);
    } catch (e) {
      setError(message(e));
    }
  };
  const go = (next: Step) => {
    if (next !== "wall" && !wall) return;
    setRebuilding(false);
    setStep(next);
    if (next !== "wall" && !elements.length) void addText(PLACEHOLDER);
  };

  const update = (id: string, change: Partial<Record<string, unknown>>) =>
    setElements((all) => all.map((el) => (el.id === id ? ({ ...el, ...change } as SignElement) : el)));
  /** Turn a logo, keeping its overall scale and centre. */
  const turn = async (el: LogoElement, deg: number) => {
    const angle = ((Math.round(deg * 10) / 10 + 540) % 360) - 180;
    try {
      const art = await turnLogo(el, angle);
      const unit = (l: Pick<LogoElement, "image" | "svg">) => Number(/viewBox="([^"]+)"/.exec(l.svg)![1].split(/[\s,]+/)[3]) / l.image.naturalHeight; // drawing units per image px
      const mmPerUnit = el.heightMm / (el.crop.h * unit(el));
      update(el.id, { ...art, heightMm: art.crop.h * unit(art) * mmPerUnit });
    } catch (e) {
      setError(message(e));
    }
  };
  const remove = (id: string) => {
    setElements((all) => all.filter((el) => el.id !== id));
    setSelected(null);
  };

  const current = elements.find((e) => e.id === selected) ?? null;
  const box = typeof document === "undefined" ? null : unionBox(elements.map(elementBox));
  const outside = !!(box && wall && (box.x0 < -1 || box.y0 < -1 || box.x1 > wall.widthMm + 1 || box.y1 > wall.heightMm + 1));
  const kind = SIGN_KINDS[style.kind];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 print:bg-white print:min-h-0">
      <header className="sticky top-0 z-20 bg-white/90 backdrop-blur border-b border-slate-200 print:hidden">
        <div className="max-w-[1500px] mx-auto px-6 h-16 flex items-center gap-4">
          <span className="w-8 h-8 rounded-lg bg-amber-600 text-white font-bold flex items-center justify-center" aria-hidden>S</span>
          <h1 className="font-semibold text-lg tracking-tight">Sign Studio</h1>
          <Link href="/" className="text-sm text-slate-500 hover:text-slate-900" onClick={(e) => photo && !confirm("Leave this sign? It is not saved.") && e.preventDefault()}>All studios</Link>
          <span className="flex-1" />
          <UnitToggle />
          {photo && <Button size="sm" onClick={() => confirm("Start again with a new photo? This sign is not saved.") && setPhoto(null)}>New photo</Button>}
        </div>
      </header>

      <main className="max-w-[1500px] mx-auto px-6 py-8 space-y-4 print:p-0 print:max-w-none">
        {error && <div className="print:hidden"><Alert>{error}</Alert></div>}

        {!photo && (
          <Card className="max-w-2xl mx-auto p-8 text-center space-y-5">
            <div>
              <h2 className="text-2xl font-semibold">Show a sign on a real storefront</h2>
              <p className="text-slate-600 mt-1">You need a photo and one measurement, such as the width of the board above the shop.</p>
            </div>
            <button
              type="button"
              onClick={() => photoInput.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => { e.preventDefault(); void openPhoto(e.dataTransfer.files[0]); }}
              className="w-full rounded-xl border-2 border-dashed border-slate-300 hover:border-amber-400 bg-slate-50 py-14 transition"
            >
              <span className="block font-medium">Choose a storefront photo</span>
              <span className="block text-sm text-slate-500 mt-1">or drop it here · JPG, PNG or WebP</span>
            </button>
            <Button variant="ghost" onClick={openSample}>Try the sample storefront</Button>
            <p className="text-xs text-slate-500">Photos stay in this browser. Nothing is uploaded.</p>
          </Card>
        )}
        <input ref={photoInput} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(e) => { void openPhoto(e.target.files?.[0]); e.target.value = ""; }} />
        <input ref={logoInput} type="file" aria-label="Logo file" accept=".svg,image/svg+xml,image/png,image/jpeg,image/webp" hidden onChange={(e) => { void addLogo(e.target.files?.[0]); e.target.value = ""; }} />

        {photo && (
          <>
            <div className="print:hidden">
              <Tabs<Step> value={step} onChange={go} tabs={[{ value: "wall", label: "1 · Mark the wall" }, { value: "design", label: "2 · Design the sign" }, { value: "proof", label: "3 · Proof" }]} />
            </div>

            {step === "design" && rebuilding ? (
              <RebuildPanel custom={custom} file={picture} onDone={(r) => void insertRebuilt(r)} onCancel={() => setRebuilding(false)} />
            ) : step === "proof" && wall ? (
              <ProofSheet photo={photo} wall={wall} elements={elements} style={style} fontsVersion={fontsVersion} estimatedHeight={!wallHeight} />
            ) : (
              <div className="grid lg:grid-cols-[minmax(0,1fr)_340px] gap-5 items-start">
                <SignStage
                  photo={photo} wall={wall} corners={corners} elements={elements} style={style} night={night}
                  mode={step === "wall" ? "wall" : "design"} selected={selected} fontsVersion={fontsVersion}
                  onCorners={setCorners} onSelect={setSelected} onElement={update}
                />
                {step === "wall" ? (
                  <Card className="p-5 space-y-4">
                    <div>
                      <h2 className="font-semibold">Mark a flat rectangle on the wall</h2>
                      <p className="text-sm text-slate-600 mt-1">Drag the four corners onto something rectangular that you can measure, such as the board above the shop.</p>
                    </div>
                    <MeasureField label="Its real width (required)" mm={wallWidth} min={100} max={60000} onChange={(v) => v && setWallWidth(v)} />
                    <MeasureField
                      label="Its real height (recommended)" mm={wallHeight} min={50} max={60000} onChange={setWallHeight}
                      placeholder={wall && !wallHeight ? `estimated ${fmt(wall.heightMm)}` : "optional"}
                    />
                    <p className="text-xs text-slate-500">Without a height, it is estimated from the photo’s perspective, which is less accurate.</p>
                    <Button variant="primary" className="w-full" disabled={!wall} onClick={() => go("design")}>Continue to design</Button>
                  </Card>
                ) : (
                  <div className="space-y-4">
                    <Card className="p-5 space-y-4">
                      <div className="flex items-center justify-between">
                        <h2 className="font-semibold">Sign</h2>
                        <Toggle checked={night} onChange={setNight} label="Night view" />
                      </div>
                      <Segmented<SignKind>
                        label="Sign type" value={style.kind}
                        onChange={(k) => setStyle((s) => ({ ...s, kind: k, depthMm: SIGN_KINDS[k].depthMm }))}
                        options={(Object.keys(SIGN_KINDS) as SignKind[]).map((k) => ({ value: k, label: SIGN_KINDS[k].label }))}
                      />
                      <p className="text-xs text-slate-500">{kind.hint}</p>
                      <div className="grid grid-cols-2 gap-3">
                        <MeasureField label="Letter depth" mm={style.depthMm} min={3} max={400} onChange={(v) => v && setStyle((s) => ({ ...s, depthMm: v }))} />
                        <ColorField label="Side colour" value={style.sideColor} onChange={(v) => setStyle((s) => ({ ...s, sideColor: v }))} />
                      </div>
                      {kind.lit && (
                        <Segmented label="Light colour" value={style.ledColor} onChange={(v) => setStyle((s) => ({ ...s, ledColor: v }))} options={LED_COLORS} />
                      )}
                      {box && (
                        <div className="border-t border-slate-100 pt-3 space-y-2">
                          <p className="text-sm">Overall <b className="tabular-nums">{fmt(box.x1 - box.x0)} × {fmt(box.y1 - box.y0)}</b></p>
                          <MeasureField label="Whole sign width" mm={box.x1 - box.x0} min={50} max={60000} onChange={(v) => v && setElements((all) => scaleSign(all, v))} />
                        </div>
                      )}
                      {outside && <Alert tone="warning">The sign goes past the area you marked. Check there is wall behind it.</Alert>}
                    </Card>

                    <Card className="p-5 space-y-4">
                      <div className="flex items-center gap-2">
                        <h2 className="font-semibold flex-1">Text and logos</h2>
                        <Button size="sm" onClick={() => void addText("Second line")}>+ Text</Button>
                        <Button size="sm" onClick={() => logoInput.current?.click()}>+ Logo</Button>
                      </div>
                      <Button size="sm" className="w-full" onClick={() => { setPicture(null); setRebuilding(true); }}>Rebuild a sign from a photo</Button>
                      {notice && <Alert tone="info">{notice}</Alert>}
                      {elements.length > 0 && (
                        <ul className="space-y-1">
                          {elements.map((el) => (
                            <li key={el.id}>
                              <button type="button" onClick={() => setSelected(el.id)} aria-pressed={el.id === selected}
                                className={`w-full text-left truncate rounded-lg px-3 py-1.5 text-sm ${el.id === selected ? "bg-amber-50 text-amber-800 font-medium" : "hover:bg-slate-50"}`}>
                                {el.kind === "text" ? el.text || "(empty text)" : el.name}
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                      {!current && <p className="text-sm text-slate-500">{elements.length ? "Select an item to edit it." : "Add text or a logo to begin."}</p>}
                      {current && (
                        <div className="space-y-3 border-t border-slate-100 pt-4">
                          {current.kind === "text" && (
                            <>
                              <label className="block text-xs text-slate-500">
                                Text
                                <input value={current.text} maxLength={80} onChange={(e) => update(current.id, { text: e.target.value })}
                                  className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm text-slate-900 outline-none focus:border-amber-500" />
                              </label>
                              <FontPicker value={current.fontId} text={current.text} custom={custom} onCustom={(f) => setCustom((all) => [...all, f])} onChange={(fontId) => update(current.id, { fontId })} />
                            </>
                          )}
                          <div className="grid grid-cols-2 gap-3">
                            <MeasureField label="Visible height" mm={current.heightMm} min={20} max={5000} onChange={(v) => v && update(current.id, { heightMm: v })} />
                            {current.kind === "text" && <ColorField label="Face colour" value={current.color} onChange={(v) => update(current.id, { color: v })} />}
                            {current.kind === "logo" && current.tint && <ColorField label="Logo colour" value={current.tint} onChange={(v) => update(current.id, { tint: v })} />}
                          </div>
                          {current.kind === "logo" && (
                            <div className="flex items-end gap-2">
                              <label className="block text-xs text-slate-500 flex-1">Angle (degrees)
                                <input key={`${current.id}:${current.turn}`} type="number" step="0.5" defaultValue={Math.round(current.turn * 10) / 10}
                                  onBlur={(e) => { const v = e.target.valueAsNumber; if (Number.isFinite(v) && Math.abs(v - current.turn) > 0.05) void turn(current, v); }}
                                  onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                                  className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm text-slate-900 outline-none focus:border-amber-500" />
                              </label>
                              <Button size="sm" onClick={() => void turn(current, current.turn + 90)}>↻ Turn 90°</Button>
                            </div>
                          )}
                          {current.kind === "logo" && <Toggle checked={!!current.tint} onChange={(v) => update(current.id, { tint: v ? "#ffffff" : null })} label="Use one colour for the whole logo" />}
                          <div className="flex flex-wrap gap-2">
                            <Button size="sm" onClick={() => wall && update(current.id, { cx: wall.widthMm / 2 })}>Centre across</Button>
                            <Button size="sm" onClick={() => wall && update(current.id, { cy: wall.heightMm / 2 })}>Centre up/down</Button>
                            <Button size="sm" variant="danger" onClick={() => remove(current.id)}>Remove</Button>
                          </div>
                        </div>
                      )}
                      <p className="text-xs text-slate-500">Drag the sign on the photo to move it. Arrow keys nudge it 10 mm.</p>
                    </Card>
                    <Button variant="primary" className="w-full" disabled={!box} onClick={() => setStep("proof")}>Make the proof</Button>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
