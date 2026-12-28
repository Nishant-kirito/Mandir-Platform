"use client";
import { useMemo } from "react";
import { absoluteUrl, type JobResult, type ModelGeometry, type PartLabel } from "@/lib/api";
import { LABEL_TITLE } from "@/lib/labels";
import { materialFor, useShop } from "@/lib/shop";
import { MM_PER_IN, useUnits } from "@/lib/units";
import { Alert, Button, Card } from "./ui";

const FILES: Record<string, { title: string; body: string }> = {
  "mandir_production_ready.dxf": { title: "Production DXF", body: "Millimetres · CUT_LINES, JAALI_VECTORS, CARVING, ENGRAVING" },
  "import_macro.bas": { title: "CorelDRAW macro", body: "Opens a new mm document and imports the DXF" },
  "preview.svg": { title: "Layout preview (SVG)", body: "Quick-look drawing for WhatsApp / email" },
};

type Row = { part: string; type: string; material: string; t: number; w: number; h: number; qty: number };

export function ExportPanel({ result, model }: { result: JobResult; model: ModelGeometry | null }) {
  const { shop } = useShop();
  const { fmt, num, unit, suffix } = useUnits();
  // Real boards as cut (shelves and counter tops are width × depth, not their thin front edge).
  const rows = useMemo<Row[]>(() => {
    if (!model) return [];
    const totals = new Map<string, number>();
    for (const p of model.cut_pieces ?? []) totals.set(p.label, (totals.get(p.label) ?? 0) + 1);
    const counters = new Map<string, number>();
    return (model.cut_pieces ?? []).map((p) => {
      const n = (counters.get(p.label) ?? 0) + 1;
      counters.set(p.label, n);
      const carcass = p.label === "carcass";
      const title = carcass
        ? p.name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase())
        : totals.get(p.label)! > 1 ? `${LABEL_TITLE[p.label as PartLabel]} ${n}` : LABEL_TITLE[p.label as PartLabel];
      const mat = materialFor(shop, p.label, p.name);
      const extras = [p.holes_mm?.length ? `${p.holes_mm.length} jaali` : "", p.carving_mm?.length ? `${p.carving_mm.length} carving` : ""].filter(Boolean);
      return {
        part: title,
        type: carcass ? "Carcass" : ["Front", ...extras].join(" · "),
        material: mat?.name ?? "—",
        t: mat?.thickness_mm ?? result.parameters.material_thickness,
        w: p.width_mm,
        h: p.height_mm,
        qty: 1,
      };
    });
  }, [model, shop, result.parameters.material_thickness]);

  const areaM2 = rows.reduce((s, r) => s + (r.w * r.h) / 1e6, 0);

  const downloadCsv = () => {
    const conv = (mm: number) => (unit === "in" ? (mm / MM_PER_IN).toFixed(3) : Math.round(mm));
    const lines = [
      ["Part", "Type", "Material", `Width (${suffix})`, `Height (${suffix})`, `Thickness (${suffix})`, "Qty"],
      ...rows.map((r) => [r.part, r.type, r.material, conv(r.w), conv(r.h), conv(r.t), r.qty]),
    ];
    const csv = lines.map((l) => l.map((v) => `"${String(v).replaceAll('"', '""')}"`).join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `mandir-cut-list-rev${result.revision}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid lg:grid-cols-[minmax(0,1fr)_360px] gap-6">
      <Card className="p-5">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="font-semibold text-slate-900">Cut list</h3>
            <p className="text-xs text-slate-500">
              {rows.length} parts · ≈ {areaM2.toFixed(2)} m² of board before nesting · sizes in {suffix}
            </p>
          </div>
          <Button size="sm" onClick={downloadCsv} disabled={!rows.length}>⤓ Download CSV</Button>
        </div>
        <div className="overflow-auto max-h-[60vh] rounded-lg border border-slate-200">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-slate-500 text-xs uppercase tracking-wide sticky top-0">
              <tr>
                <th className="text-left font-medium px-3 py-2">Part</th>
                <th className="text-left font-medium px-3 py-2">Type</th>
                <th className="text-left font-medium px-3 py-2">Material</th>
                <th className="text-right font-medium px-3 py-2">Width</th>
                <th className="text-right font-medium px-3 py-2">Height</th>
                <th className="text-right font-medium px-3 py-2">Qty</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((r) => (
                <tr key={`${r.type}-${r.part}`}>
                  <td className="px-3 py-1.5 text-slate-800">{r.part}</td>
                  <td className="px-3 py-1.5 text-slate-500">{r.type}</td>
                  <td className="px-3 py-1.5 text-slate-500">{r.material} · {fmt(r.t)}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums">{num(r.w)}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums">{num(r.h)}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums">{r.qty}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="space-y-4">
        <Card className="p-5 space-y-3">
          <h3 className="font-semibold text-slate-900">Downloads</h3>
          {result.artifacts.map((a) => (
            <a
              key={a.name}
              href={absoluteUrl(a.url)}
              download={a.name}
              className="flex items-center gap-3 rounded-lg border border-slate-200 p-3 hover:border-amber-400 hover:bg-amber-50/40 transition"
            >
              <span className="w-9 h-9 rounded-lg bg-amber-100 text-amber-700 flex items-center justify-center text-xs font-bold uppercase">
                {a.name.split(".").pop()}
              </span>
              <span className="flex-1">
                <span className="block text-sm font-medium text-slate-800">{FILES[a.name]?.title ?? a.name}</span>
                <span className="block text-xs text-slate-500">{FILES[a.name]?.body}</span>
              </span>
              <span className="text-slate-400">⤓</span>
            </a>
          ))}
          {result.warnings.map((w) => (
            <Alert key={w} tone="warning">{w}</Alert>
          ))}
        </Card>
        <Card className="p-5">
          <h3 className="font-semibold text-slate-900 mb-2">Open in CorelDRAW</h3>
          <ol className="list-decimal list-inside space-y-1.5 text-sm text-slate-600">
            <li>Download the DXF and the macro.</li>
            <li>In CorelDRAW open <b>Tools → Scripts → Script Editor</b>.</li>
            <li><b>File → Import File…</b> and choose <code>import_macro.bas</code>.</li>
            <li>Run <code>ImportMandirProductionFiles</code> and paste the DXF path.</li>
          </ol>
        </Card>
      </div>
    </div>
  );
}
