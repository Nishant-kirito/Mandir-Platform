"use client";
import { useEffect, useMemo, useState } from "react";
import {
  absoluteUrl, ApiError, generateToolpaths, planNesting, type CamResult, type MachineSettings, type ModelGeometry, type NestingRequest,
  type NestingResult, type PartLabel,
} from "@/lib/api";
import { svgPoints, type Pt } from "@/lib/geometry";
import { LABEL_COLOR, LABEL_TITLE, LABELS } from "@/lib/labels";
import { materialFor, openSupplierProfile, useShop, type AssignKey } from "@/lib/shop";
import { useUnits } from "@/lib/units";
import { MachineFields } from "./MachineFields";
import { Alert, Button, Card, Spinner, Toggle } from "./ui";

// Strip the part-id suffix ("_p8", "_u1a2b3c4d", "_g…") from internal names.
const human = (name: string) => name.replace(/_(p\d+|[ug][0-9a-f]{8})$/, "").replaceAll("_", " ");
const labelTitle = (label: string) => (label === "carcass" ? "Carcass" : LABEL_TITLE[label as PartLabel] ?? label);
const labelColor = (label: string) => (label === "carcass" ? "#64748b" : LABEL_COLOR[label as PartLabel] ?? "#64748b");

const TOOLPATH_COLOR = { outside: "#dc2626", inside: "#2563eb", pocket: "#a21caf" } as const;

function SheetView({ sheet, toolpaths }: { sheet: NestingResult["sheets"][number]; toolpaths?: CamResult["sheets"][number]["toolpaths"] }) {
  const flip = (pts: [number, number][]): Pt[] => pts.map(([x, y]) => [x, sheet.height_mm - y]);
  const stroke = sheet.width_mm / 500;
  return (
    <svg viewBox={`-10 -10 ${sheet.width_mm + 20} ${sheet.height_mm + 20}`} className="w-full h-auto rounded-md" role="img" aria-label={`Sheet ${sheet.index} layout`}>
      <rect x={0} y={0} width={sheet.width_mm} height={sheet.height_mm} fill="#fef3c7" stroke="#b45309" strokeWidth={stroke} />
      {sheet.pieces.map((p, i) => {
        const color = labelColor(p.label);
        const pts = flip(p.outline_mm);
        const xs = pts.map((q) => q[0]);
        const ys = pts.map((q) => q[1]);
        const w = Math.max(...xs) - Math.min(...xs);
        const h = Math.max(...ys) - Math.min(...ys);
        return (
          <g key={i}>
            <title>{`${human(p.name)}${p.rotated ? " (rotated)" : ""}`}</title>
            <polygon points={svgPoints(pts)} fill={color} fillOpacity={0.18} stroke={color} strokeWidth={stroke} />
            {p.holes_mm.map((h2, j) => <polygon key={j} points={svgPoints(flip(h2))} fill="#fff" stroke="#0284c7" strokeWidth={stroke * 0.4} />)}
            {(p.carving_mm ?? []).map((c, j) => <polygon key={`c${j}`} points={svgPoints(flip(c))} fill="none" stroke="#c026d3" strokeWidth={stroke * 0.3} />)}
            {w > 120 && h > 50 && (
              <text x={(Math.min(...xs) + Math.max(...xs)) / 2} y={(Math.min(...ys) + Math.max(...ys)) / 2} fontSize={Math.min(36, h / 3, w / 8)} textAnchor="middle" dominantBaseline="middle" fill="#334155">
                {human(p.name)}
              </text>
            )}
          </g>
        );
      })}
      {toolpaths?.map((t, i) => (
        <polyline key={`t${i}`} points={svgPoints(flip(t.points))} fill="none" stroke={TOOLPATH_COLOR[t.kind]} strokeWidth={stroke * 0.5} strokeOpacity={0.9} />
      ))}
    </svg>
  );
}

type CamProps = {
  jobId: string;
  nesting: Partial<NestingRequest>;
  result: NestingResult;
  cam: CamResult | null;
  onCam: (cam: CamResult | null) => void;
};

function CamCard({ jobId, nesting, result, cam, onCam: setCam }: CamProps) {
  const { shop } = useShop();
  const { toUnit, suffix } = useUnits();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const m = shop.machine;

  // Toolpaths belong to one nesting layout: drop them when the layout changes.
  useEffect(() => setCam(null), [result, setCam]);

  const generate = async () => {
    setBusy(true);
    setError(null);
    try {
      setCam(await generateToolpaths(jobId, nesting, m));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not generate the toolpaths.");
    } finally {
      setBusy(false);
    }
  };
  const mins = (v: number) => (v >= 90 ? `${Math.floor(v / 60)} h ${Math.round(v % 60)} min` : `${Math.round(v)} min`);

  return (
    <Card className="p-5 space-y-4" >
      <div className="flex flex-wrap items-start gap-3">
        <div className="flex-1 min-w-[220px]">
          <h3 className="text-sm font-semibold text-slate-900">CNC toolpaths &amp; G-code</h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Ready-to-run programs per sheet — no ArtCAM / Aspire needed: carving pockets, jaali inside profiles, then parts cut out with
            holding tabs. Uses the cutter, feed and depth per pass from <i>Machine &amp; pricing</i>.
          </p>
        </div>
        <Button variant="primary" onClick={generate} disabled={busy}>{busy ? <Spinner className="w-4 h-4" /> : null}{cam ? "Regenerate" : "Generate G-code"}</Button>
      </div>
      <MachineFields />
      {error && <Alert>{error}</Alert>}
      {cam && (
        <div className="space-y-3 border-t border-slate-100 pt-4">
          <div className="flex flex-wrap items-center gap-3">
            <p className="text-sm text-slate-700 flex-1">
              <b>{cam.sheets.reduce((n, s) => n + s.operations.length, 0)} programs</b> for {cam.sheets.length} sheet{cam.sheets.length > 1 ? "s" : ""} · about <b>{mins(cam.minutes)}</b> machine time
            </p>
            <a href={absoluteUrl(cam.artifact.url)} download className="inline-flex items-center rounded-lg bg-amber-600 text-white px-3 py-2 text-sm font-medium hover:bg-amber-700 shadow-sm">
              ⤓ G-code + setup sheet (.zip)
            </a>
          </div>
          {cam.warnings.map((w) => <Alert key={w} tone="warning">{w}</Alert>)}
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-slate-500 border-b border-slate-200">
                <th className="py-1.5 font-medium">Sheet</th><th className="font-medium">Program</th><th className="font-medium">Operation</th>
                <th className="font-medium">Tool</th><th className="font-medium text-right">Passes</th><th className="font-medium text-right">Time</th>
              </tr>
            </thead>
            <tbody>
              {cam.sheets.flatMap((s) =>
                s.operations.map((o, i) => (
                  <tr key={o.file} className="border-b border-slate-100 last:border-0">
                    <td className="py-1.5 text-slate-700">{i === 0 ? `${s.index} · ${s.material_name}` : ""}</td>
                    <td className="font-mono text-slate-600">{o.file}</td>
                    <td className="text-slate-800">
                      <span className="inline-block w-2 h-2 rounded-full mr-1.5" style={{ background: TOOLPATH_COLOR[o.kind] }} />
                      {o.name} <span className="text-slate-400">({o.paths})</span>
                    </td>
                    <td className="text-slate-600">{o.tool}</td>
                    <td className="text-right tabular-nums">{o.passes} × to {toUnit(o.depth_mm)}{suffix}</td>
                    <td className="text-right tabular-nums">{mins(o.minutes)}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
          <p className="text-[11px] text-slate-500">
            Zero X0 Y0 at the sheet&apos;s front-left corner, Z0 on top of the material. Run each sheet&apos;s files in number order; toolpaths are
            drawn on the sheets below (red outside, blue inside, purple carving).
          </p>
        </div>
      )}
      <details className="text-xs text-slate-500">
        <summary className="cursor-pointer text-amber-700">Prefer your own CAM (Vectric Aspire / ArtCAM)?</summary>
        <p className="mt-1.5">
          Import the nested DXF and assign: <b>CUT_LINES</b> → 2D Profile, outside, full depth + tabs · <b>JAALI_VECTORS</b> → 2D Profile,
          inside, full depth (V-Carve for apertures smaller than the cutter) · <b>CARVING</b> → V-Carve or shallow pocket. Then save G-code
          with your machine&apos;s post-processor.
        </p>
      </details>
    </Card>
  );
}

export function NestingPanel({ jobId, revision, model }: { jobId: string; revision: number; model: ModelGeometry | null }) {
  const { shop, update } = useShop();
  const { fmt } = useUnits();
  const [result, setResult] = useState<NestingResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showPieces, setShowPieces] = useState(false);
  const [copied, setCopied] = useState(false);

  const pieces = model?.cut_pieces ?? [];
  const labelsInUse = useMemo(() => {
    const order = [...LABELS.map((l) => l.value as string), "carcass"];
    const counts = new Map<string, number>();
    for (const p of pieces) counts.set(p.label, (counts.get(p.label) ?? 0) + 1);
    return order.filter((l) => counts.has(l)).map((l) => ({ label: l, count: counts.get(l)! }));
  }, [pieces]);

  // Keyed on content, so machine-only setting changes don't trigger a re-nest.
  const ids = new Set(shop.materials.map((m) => m.id));
  const clean = <T extends Record<string, string | undefined>>(o: T) =>
    Object.fromEntries(Object.entries(o).filter(([, v]) => v && ids.has(v))) as Record<string, string>;
  const reqKey = JSON.stringify({
        materials: shop.materials,
        assignments: clean(shop.assignments),
        overrides: clean(shop.overrides),
        tool_diameter_mm: shop.tool_diameter_mm,
        spacing_mm: shop.spacing_mm,
        edge_margin_mm: shop.edge_margin_mm,
        allow_rotation: shop.allow_rotation,
        currency: shop.currency,
        cnc_rate_per_hour: shop.cnc_rate_per_hour,
        feed_rate_mm_per_min: shop.feed_rate_mm_per_min,
        carve_feed_mm_per_min: shop.carve_feed_mm_per_min,
        pass_depth_mm: shop.pass_depth_mm,
        setup_minutes_per_sheet: shop.setup_minutes_per_sheet,
        finish_cost_per_m2: shop.finish_cost_per_m2,
        margin_pct: shop.margin_pct,
        resin_cost_per_ml: shop.resin_cost_per_ml,
        inlay_depth_mm: shop.inlay_depth_mm,
        resin_waste: shop.resin_waste,
        inlay_labour_per_100cm2: shop.inlay_labour_per_100cm2,
        inlay_colour_setup: shop.inlay_colour_setup,
        addon_prices: shop.addon_prices,
  });
  const nestingReq = useMemo<Partial<NestingRequest>>(() => JSON.parse(reqKey), [reqKey]);

  useEffect(() => {
    if (!shop.materials.length) return;
    const t = setTimeout(() => {
      setLoading(true);
      planNesting(jobId, nestingReq)
        .then((r) => {
          setResult(r);
          setError(null);
        })
        .catch((e) => setError(e instanceof ApiError ? e.message : "Could not plan the sheets."))
        .finally(() => setLoading(false));
    }, 350);
    return () => clearTimeout(t);
  }, [jobId, revision, nestingReq, shop.materials.length]);
  const [showToolpaths, setShowToolpaths] = useState(true);
  const [camPreview, setCamPreview] = useState<CamResult | null>(null);

  const money = (v: number) => `${shop.currency}${Math.round(v).toLocaleString("en-IN")}`;
  const q = result?.quote;

  const copyQuote = async () => {
    if (!q) return;
    const lines = [
      "Mandir — production estimate",
      ...q.materials.map((m) => `${m.name} ${fmt(m.thickness_mm)}: ${m.sheets} sheet(s) — ${money(m.cost)}`),
      `CNC: ${q.cut_length_m.toFixed(1)} m of cutting ≈ ${Math.round(q.machine_minutes)} min — ${money(q.machine_cost)}`,
      `Finishing: ${q.finish_area_m2.toFixed(2)} m² — ${money(q.finish_cost)}`,
      `Total: ${money(q.total)}`,
    ];
    await navigator.clipboard.writeText(lines.join("\n"));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const sheetsByMaterial = useMemo(() => {
    const groups = new Map<string, NestingResult["sheets"]>();
    for (const s of result?.sheets ?? []) groups.set(s.material_id, [...(groups.get(s.material_id) ?? []), s]);
    return Array.from(groups.entries());
  }, [result]);

  return (
    <div className="grid xl:grid-cols-[380px_minmax(0,1fr)] gap-6">
      <aside className="space-y-4">
        <Card className="p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Supplier profile</h3>
            <Button size="sm" onClick={() => openSupplierProfile("materials")}>Edit prices</Button>
          </div>
          <p className="text-xs text-slate-500">
            {shop.materials.length} materials in {new Set(shop.materials.map((m) => m.type)).size} types · CNC {shop.currency}
            {shop.cnc_rate_per_hour}/hr · finishing {shop.currency}{shop.finish_cost_per_m2}/m² · margin {shop.margin_pct}% · {shop.tool_diameter_mm} mm cutter
          </p>
          <div className="flex gap-3 text-xs">
            <button type="button" className="text-amber-700 hover:underline" onClick={() => openSupplierProfile("rates")}>Rates &amp; margin</button>
            <button type="button" className="text-amber-700 hover:underline" onClick={() => openSupplierProfile("machine")}>Machine &amp; G-code</button>
          </div>
        </Card>

        <Card className="p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-slate-900">Material per part type</h3>
          {labelsInUse.map(({ label, count }) => (
            <label key={label} className="flex items-center gap-2 text-sm">
              <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: labelColor(label) }} />
              <span className="flex-1 text-slate-700">{labelTitle(label)} <span className="text-slate-400 text-xs">×{count}</span></span>
              <select
                aria-label={`Material for ${labelTitle(label)}`}
                value={shop.assignments[label as AssignKey] ?? shop.materials[0]?.id}
                onChange={(e) => update((s) => ({ assignments: { ...s.assignments, [label]: e.target.value } }))}
                className="w-44 rounded-lg border border-slate-300 px-1.5 py-1 text-sm bg-white"
              >
                {shop.materials.map((m) => <option key={m.id} value={m.id}>{m.name} · {fmt(m.thickness_mm)}</option>)}
              </select>
            </label>
          ))}
          <button type="button" className="text-xs text-amber-700 hover:underline" onClick={() => setShowPieces((v) => !v)}>
            {showPieces ? "Hide" : "Set material for individual parts"}{Object.keys(shop.overrides).length ? ` (${Object.keys(shop.overrides).length} set)` : ""}
          </button>
          {showPieces && (
            <ul className="max-h-64 overflow-y-auto divide-y divide-slate-100 border border-slate-200 rounded-lg">
              {pieces.map((p) => (
                <li key={p.name} className="flex items-center gap-2 px-2 py-1.5 text-xs">
                  <span className="w-2 h-2 rounded-full shrink-0" style={{ background: labelColor(p.label) }} />
                  <span className="flex-1 truncate capitalize">{human(p.name)} <span className="text-slate-400">{fmt(p.width_mm).replace(/ mm|″/, "")}×{fmt(p.height_mm)}</span></span>
                  <select
                    aria-label={`Material for ${human(p.name)}`}
                    value={shop.overrides[p.name] ?? ""}
                    onChange={(e) =>
                      update((s) => {
                        const overrides = { ...s.overrides };
                        if (e.target.value) overrides[p.name] = e.target.value;
                        else delete overrides[p.name];
                        return { overrides };
                      })
                    }
                    className="w-36 rounded border border-slate-300 px-1 py-0.5 bg-white"
                  >
                    <option value="">By type ({materialFor({ ...shop, overrides: {} }, p.label)?.name})</option>
                    {shop.materials.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  </select>
                </li>
              ))}
            </ul>
          )}
        </Card>

      </aside>

      <div className="space-y-5 min-w-0">
        {error && <Alert>{error}</Alert>}
        {!result && !error && <div className="h-64 flex items-center justify-center"><Spinner /></div>}
        {result && q && (
          <>
            <div className="grid lg:grid-cols-2 gap-5">
              <Card className="p-5">
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-xs uppercase tracking-wide text-slate-500">Estimated price</p>
                    <p className="text-3xl font-bold text-slate-900 mt-1 tabular-nums" data-testid="quote-total">{money(q.total)}</p>
                  </div>
                  {loading && <Spinner className="w-4 h-4" />}
                </div>
                <dl className="mt-4 space-y-1.5 text-sm" data-testid="quote-lines">
                  {q.materials.map((m) => (
                    <div key={m.material_id} className="flex justify-between gap-3">
                      <dt className="text-slate-500">
                        {m.name} · {fmt(m.thickness_mm)} · {m.sheets} sheet{m.sheets > 1 ? "s" : ""} ({m.pieces} parts)
                      </dt>
                      <dd className="tabular-nums text-slate-800">{money(m.cost)}</dd>
                    </div>
                  ))}
                  {q.inlay.length > 0 && (
                    <div className="pt-1" data-testid="quote-inlay">
                      <dt className="text-xs font-medium uppercase tracking-wide text-slate-400 mb-1">Resin inlay (CNC pockets, poured, sanded flush)</dt>
                      {q.inlay.map((l) => (
                        <div key={l.name} className="flex justify-between gap-3">
                          <dt className="flex items-center gap-2 text-slate-500">
                            <span className="inline-block h-3 w-3 rounded-full border border-slate-300" style={{ background: `rgb(${l.rgb.join(",")})` }} />
                            <span className="capitalize">{l.name}</span> · {l.area_cm2} cm² · {l.resin_ml} mL
                          </dt>
                          <dd className="tabular-nums text-slate-800">{money(l.cost)}</dd>
                        </div>
                      ))}
                    </div>
                  )}
                  {q.addons.length > 0 && (
                    <div className="pt-1" data-testid="quote-addons">
                      <dt className="text-xs font-medium uppercase tracking-wide text-slate-400 mb-1">Cast resin / 3D-printed add-ons (catalogue price)</dt>
                      {q.addons.map((a) => (
                        <div key={a.name} className="flex justify-between gap-3">
                          <dt className="text-slate-500">{a.name.replace(/ \(.*\)$/, "")} <span className="text-slate-400">· {a.type.replace("_", " ")}</span></dt>
                          <dd className="tabular-nums text-slate-800">{money(a.price)}</dd>
                        </div>
                      ))}
                    </div>
                  )}
                  {[
                    [`CNC · ${q.cut_length_m.toFixed(1)} m ≈ ${Math.round(q.machine_minutes)} min`, q.machine_cost],
                    [`Finishing · ${q.finish_area_m2.toFixed(2)} m²`, q.finish_cost],
                    [`Margin · ${shop.margin_pct}%`, q.margin],
                  ].map(([k, v]) => (
                    <div key={k as string} className="flex justify-between gap-3">
                      <dt className="text-slate-500">{k}</dt>
                      <dd className="tabular-nums text-slate-800">{money(v as number)}</dd>
                    </div>
                  ))}
                </dl>
                <div className="flex gap-2 mt-4">
                  <Button size="sm" variant="primary" onClick={copyQuote}>{copied ? "Copied ✓" : "Copy quote"}</Button>
                  <a href={absoluteUrl(result.artifact.url)} download className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 shadow-sm">
                    ⤓ Nested DXF for CNC
                  </a>
                </div>
              </Card>

              <Card className="p-5">
                <p className="text-xs uppercase tracking-wide text-slate-500 mb-3">CNC readiness</p>
                <ul className="space-y-2.5" data-testid="cnc-checks">
                  {result.checks.map((c) => (
                    <li key={c.title} className="flex gap-2.5 text-sm">
                      <span className={`mt-0.5 w-5 h-5 shrink-0 rounded-full flex items-center justify-center text-xs ${c.level === "ok" ? "bg-emerald-100 text-emerald-700" : c.level === "warning" ? "bg-amber-100 text-amber-700" : "bg-rose-100 text-rose-700"}`}>
                        {c.level === "ok" ? "✓" : "!"}
                      </span>
                      <span>
                        <span className="text-slate-800">{c.title}</span>
                        {c.detail && <span className="block text-xs text-slate-500 mt-0.5">{c.detail}</span>}
                      </span>
                    </li>
                  ))}
                </ul>
                <p className="text-xs text-slate-500 mt-4 border-t border-slate-100 pt-3">
                  CAM: <b>CUT_LINES</b> → outside profile · <b>JAALI_VECTORS</b> → inside profile · <b>CARVING</b> → V-carve / engrave.
                </p>
              </Card>
            </div>

            <CamCard jobId={jobId} nesting={nestingReq} result={result} cam={camPreview} onCam={setCamPreview} />

            <div className="space-y-6" data-testid="sheets">
              {sheetsByMaterial.map(([mid, sheets]) => (
                <section key={mid}>
                  {camPreview && mid === sheetsByMaterial[0][0] && (
                    <div className="mb-2"><Toggle checked={showToolpaths} onChange={setShowToolpaths} label="Show toolpaths on the sheets" /></div>
                  )}
                  <h4 className="text-sm font-semibold text-slate-800 mb-2">
                    {sheets[0].material_name} · {fmt(sheets[0].thickness_mm)}{" "}
                    <span className="font-normal text-slate-500">— {sheets.length} sheet{sheets.length > 1 ? "s" : ""} of {fmt(sheets[0].width_mm)} × {fmt(sheets[0].height_mm)}</span>
                  </h4>
                  <div className="grid lg:grid-cols-2 gap-4">
                    {sheets.map((s) => (
                      <Card key={s.index} className="p-4">
                        <div className="flex items-center justify-between mb-2 text-sm">
                          <span className="font-medium text-slate-800">Sheet {s.index}</span>
                          <span className="text-slate-500 text-xs">{s.pieces.length} parts · {Math.round(s.utilisation * 100)}% used</span>
                        </div>
                        <SheetView sheet={s} toolpaths={showToolpaths ? camPreview?.sheets.find((c) => c.index === s.index)?.toolpaths : undefined} />
                        <div className="mt-2 h-1.5 rounded-full bg-slate-100 overflow-hidden">
                          <div className="h-full bg-amber-500" style={{ width: `${Math.round(s.utilisation * 100)}%` }} />
                        </div>
                      </Card>
                    ))}
                  </div>
                </section>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
