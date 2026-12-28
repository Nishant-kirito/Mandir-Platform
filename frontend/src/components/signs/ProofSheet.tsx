"use client";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useState } from "react";
import { signFont } from "@/lib/signs/fonts";
import { elementBox, logoCanvas, textMetrics, unionBox } from "@/lib/signs/artwork";
import type { WallModel } from "@/lib/signs/geometry";
import { renderMockup, toCanvas, type Photo } from "@/lib/signs/render";
import { LED_COLORS, SIGN_KINDS, type SignElement, type SignStyle } from "@/lib/signs/types";
import { useUnits } from "@/lib/units";
import { Button } from "@/components/ui";

// Browser only: the outline library contains Node code that must not reach the server render.
const ProductionPanel = dynamic(() => import("./ProductionPanel").then((m) => m.ProductionPanel), { ssr: false });

const MM2_PER_SQFT = 92903.04;

/** Face-on drawing in mm. Letters stay vector, so the printed PDF is sharp at any zoom. */
function Drawing({ elements }: { elements: SignElement[] }) {
  const { fmt } = useUnits();
  const box = unionBox(elements.map(elementBox));
  const logos = useMemo(() => {
    const out: Record<string, string> = {};
    elements.forEach((el) => { if (el.kind === "logo") out[el.id] = logoCanvas(el, 700).toDataURL(); });
    return out;
  }, [elements]);
  if (!box) return null;
  const w = box.x1 - box.x0, h = box.y1 - box.y0;
  const fs = Math.max(w / 42, h / 14), gap = fs * 1.4, line = fs / 14;
  const rows = elements.map((el) => ({ el, b: elementBox(el) })).filter(({ b }) => b.x1 > b.x0);
  const vb = { x: box.x0 - fs * 7, y: box.y0 - fs * 3.4, w: w + fs * (14 + 5.5 * Math.max(0, rows.length - 1)), h: h + fs * 5 };
  const tick = (x: number, y: number) => <line x1={x - fs * 0.25} y1={y + fs * 0.25} x2={x + fs * 0.25} y2={y - fs * 0.25} />;
  const vertical = (x: number, y0: number, y1: number, right: boolean) => (
    <g>
      <line x1={x} y1={y0} x2={x} y2={y1} />{tick(x, y0)}{tick(x, y1)}
      <text x={x + (right ? 0.5 : -0.5) * fs} y={(y0 + y1) / 2} dy="0.35em" textAnchor={right ? "start" : "end"} stroke="none" fill="#0f172a" fontSize={fs}>{fmt(y1 - y0)}</text>
    </g>
  );
  return (
    <svg viewBox={`${vb.x} ${vb.y} ${vb.w} ${vb.h}`} className="w-full" style={{ maxHeight: "62mm" }} role="img" aria-label="Dimensioned drawing">
      {rows.map(({ el, b }) => {
        if (el.kind === "logo") return <image key={el.id} href={logos[el.id]} x={b.x0} y={b.y0} width={b.x1 - b.x0} height={b.y1 - b.y0} preserveAspectRatio="none" />;
        const m = textMetrics(el), font = signFont(el.fontId);
        return (
          <text key={el.id} x={b.x0 + m.ox} y={b.y0 + m.oy} fontSize={m.fontMm} fill={el.color} stroke="#334155" strokeWidth={line * 1.4} paintOrder="stroke" xmlSpace="preserve"
            style={{ fontFamily: font.family, fontWeight: font.weight, fontKerning: "normal" }}>{el.text}</text>
        );
      })}
      <g stroke="#475569" strokeWidth={line} fill="none">
        <line x1={box.x0} y1={box.y0 - gap} x2={box.x1} y2={box.y0 - gap} />{tick(box.x0, box.y0 - gap)}{tick(box.x1, box.y0 - gap)}
        <text x={(box.x0 + box.x1) / 2} y={box.y0 - gap - fs * 0.5} textAnchor="middle" stroke="none" fill="#0f172a" fontSize={fs}>{fmt(w)}</text>
        {vertical(box.x0 - gap, box.y0, box.y1, false)}
        {rows.length > 1 && rows.map(({ el, b }, i) => <g key={el.id}>{vertical(box.x1 + gap + i * fs * 5.5, b.y0, b.y1, true)}</g>)}
      </g>
    </svg>
  );
}

export function ProofSheet({ photo, wall, elements, style, fontsVersion, estimatedHeight }: {
  photo: Photo; wall: WallModel; elements: SignElement[]; style: SignStyle; fontsVersion: number; estimatedHeight: boolean;
}) {
  const { fmt } = useUnits();
  const [shop, setShop] = useState("");
  const [client, setClient] = useState("");
  const [images, setImages] = useState<{ day: string; night: string } | null>(null);
  const kind = SIGN_KINDS[style.kind];
  const box = unionBox(elements.map(elementBox));

  useEffect(() => {
    const t = setTimeout(() => {
      const url = (night: boolean) => toCanvas(renderMockup(photo, wall, elements, style, night)).toDataURL("image/jpeg", 0.92);
      setImages({ day: url(false), night: url(true) });
    }, 0);
    return () => clearTimeout(t);
  }, [photo, wall, elements, style, fontsVersion]);

  const save = (which: "day" | "night") => {
    if (!images) return;
    const a = document.createElement("a");
    a.href = images[which];
    a.download = `sign-mockup-${which}.jpg`;
    a.click();
  };

  const visible = elements.filter((el) => elementBox(el).x1 > elementBox(el).x0);
  const area = box ? (box.x1 - box.x0) * (box.y1 - box.y0) : 0;
  const colours = Array.from(new Set(visible.map((el) => (el.kind === "text" ? el.color : el.tint ?? "Logo colours"))));
  const specs: [string, string][] = [
    ["Sign type", kind.label],
    ["Overall size", box ? `${fmt(box.x1 - box.x0)} × ${fmt(box.y1 - box.y0)}` : "–"],
    ["Overall area", `${(area / 1e6).toFixed(2)} m² (${(area / MM2_PER_SQFT).toFixed(1)} sq ft)`],
    ["Letter depth", fmt(style.depthMm)],
    ...(kind.standoffMm ? [["Gap from wall", fmt(kind.standoffMm)] as [string, string]] : []),
    ["Face colour", colours.join(", ")],
    ["Side colour", style.sideColor],
    ...(kind.lit ? [["Lighting", LED_COLORS.find((c) => c.value === style.ledColor)?.label ?? style.ledColor] as [string, string]] : []),
    ["Fonts", Array.from(new Set(visible.map((el) => (el.kind === "text" ? signFont(el.fontId).name : "Logo artwork")))).join(", ")],
  ];
  const field = "mt-1 block w-56 rounded-lg border border-slate-300 px-2 py-1.5 text-sm outline-none focus:border-amber-500";

  return (
    <div className="space-y-4">
      <style>{`@media print { @page { size: A4 landscape; margin: 8mm; } body { background: #fff; } * { print-color-adjust: exact; -webkit-print-color-adjust: exact; } }`}</style>
      <div className="flex flex-wrap items-end gap-3 print:hidden">
        <label className="text-xs text-slate-500">Your business<input className={field} value={shop} onChange={(e) => setShop(e.target.value)} placeholder="Shop name" /></label>
        <label className="text-xs text-slate-500">Customer / project<input className={field} value={client} onChange={(e) => setClient(e.target.value)} placeholder="Customer name" /></label>
        <span className="flex-1" />
        <Button disabled={!images} onClick={() => save("day")}>Day image</Button>
        <Button disabled={!images} onClick={() => save("night")}>Night image</Button>
        <Button variant="primary" disabled={!images || !box} onClick={() => window.print()}>Print / save PDF</Button>
      </div>
      <section className="bg-white border border-slate-200 rounded-xl p-6 print:border-0 print:p-0 space-y-4 print:space-y-2">
        <header className="flex items-end justify-between border-b border-slate-300 pb-2">
          <div>
            <h2 className="text-lg font-semibold">{shop || "Sign proof"}</h2>
            <p className="text-sm text-slate-600">{client ? `Prepared for ${client}` : "Design proof for approval"}</p>
          </div>
          <p className="text-sm text-slate-600">{new Date().toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" })}</p>
        </header>
        <div className="grid grid-cols-2 gap-4">
          {(["day", "night"] as const).map((k) => (
            <figure key={k}>
              {images ? <img src={images[k]} alt={`${k} mockup`} className="w-full rounded-lg print:rounded-none object-contain print:max-h-[88mm]" /> : <div className="aspect-[4/3] bg-slate-100 rounded-lg animate-pulse" />}
              <figcaption className="text-xs text-slate-500 mt-1">{k === "day" ? "By day" : "By night"}</figcaption>
            </figure>
          ))}
        </div>
        <div className="grid grid-cols-1 md:grid-cols-[3fr_2fr] print:grid-cols-[3fr_2fr] gap-6 items-center">
          <Drawing key={fontsVersion} elements={elements} />
          <dl className="text-sm print:text-xs divide-y divide-slate-100">
            {specs.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-4 py-1 print:py-0.5"><dt className="text-slate-500">{k}</dt><dd className="text-right font-medium">{v}</dd></div>
            ))}
          </dl>
        </div>
        <footer className="border-t border-slate-300 pt-2 text-xs text-slate-600 flex justify-between gap-8">
          <p>
            Mockup for illustration; colours and brightness will vary. Sized from a {fmt(wall.widthMm)} wall measurement
            {estimatedHeight ? ", with the wall height estimated from the photo" : ""}. Verify all dimensions on site before making.
          </p>
          <p className="whitespace-nowrap self-end">Approved by ____________________ Date __________</p>
        </footer>
      </section>
      <ProductionPanel elements={elements} fontsVersion={fontsVersion} />
    </div>
  );
}
