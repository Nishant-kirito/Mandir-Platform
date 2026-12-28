"use client";
import { useEffect, useState } from "react";
import { prepareProduction, productionDxf, productionSvg, type Production } from "@/lib/signs/production";
import type { SignElement } from "@/lib/signs/types";
import { useUnits } from "@/lib/units";
import { Alert, Button, Spinner } from "@/components/ui";

export function ProductionPanel({ elements, fontsVersion }: { elements: SignElement[]; fontsVersion: number }) {
  const { fmt } = useUnits();
  const [made, setMade] = useState<Production | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setMade(null);
    setError(null);
    prepareProduction(elements)
      .then((p) => !cancelled && setMade(p))
      .catch((e) => { console.error(e); if (!cancelled) setError("The production files could not be prepared. Check your connection and open the proof again."); });
    return () => { cancelled = true; };
  }, [elements, fontsVersion]);

  const save = (kind: "svg" | "dxf") => {
    if (!made) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([kind === "svg" ? productionSvg(made) : productionDxf(made)], { type: kind === "svg" ? "image/svg+xml" : "application/dxf" }));
    a.download = `sign-${Math.round(made.widthMm)}x${Math.round(made.heightMm)}mm.${kind}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const ready = !!made && made.outlines.length > 0;
  const pad = made ? Math.max(made.widthMm, made.heightMm) * 0.01 : 0;

  return (
    <section className="print:hidden bg-white border border-slate-200 rounded-xl p-6 space-y-4" data-testid="production" data-mismatch={made?.mismatch}>
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex-1 min-w-[260px]">
          <h2 className="text-lg font-semibold">Files for the workshop</h2>
          <p className="text-sm text-slate-600">The approved sign as real-size outlines. Text is already turned into shapes, so no fonts are needed.</p>
        </div>
        <Button disabled={!ready} onClick={() => save("svg")}>SVG for CorelDRAW</Button>
        <Button disabled={!ready} onClick={() => save("dxf")}>DXF for cutting</Button>
      </div>
      {error && <Alert>{error}</Alert>}
      {!made && !error && <p className="flex items-center gap-2 text-sm text-slate-500"><Spinner />Preparing outlines…</p>}
      {made?.warnings.map((w) => <Alert key={w} tone="warning">{w}</Alert>)}
      {made && ready && (
        <>
          <svg viewBox={`${-pad} ${-pad} ${made.widthMm + 2 * pad} ${made.heightMm + 2 * pad}`} className="w-full max-h-[34vh] rounded-lg bg-slate-50" role="img" aria-label="Cutting outlines">
            {made.outlines.map((o, i) => <path key={i} d={o.d} fill="none" stroke="#0f172a" strokeWidth={1.2} vectorEffect="non-scaling-stroke" />)}
          </svg>
          <p className="text-sm text-slate-600">{fmt(made.widthMm)} × {fmt(made.heightMm)} · {made.loops} closed outlines · {(made.cutLengthMm / 1000).toFixed(1)} m to cut</p>
          <p className="text-xs text-slate-500">These are the letter faces only. Sides, back trays, LEDs, wiring, fixings and cutter allowance are not included. Check the size after importing, and check site measurements, before cutting.</p>
        </>
      )}
    </section>
  );
}
