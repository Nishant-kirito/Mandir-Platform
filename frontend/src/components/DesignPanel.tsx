"use client";
import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  absoluteUrl, ApiError, designSheetUrl, getDesign, previewDesign, refitDesign, setSource, updateDesign,
  type DesignParams, type DesignState, type Job, type JobResult, type Motif, type PanelDesign, type Pattern,
} from "@/lib/api";
import { useUnits } from "@/lib/units";
import { DepthEditor } from "./DepthEditor";
import { LibraryPicker } from "./LibraryPicker";
import { MatchReport } from "./MatchReport";
import { UnitToggle } from "./UnitToggle";
import { Alert, Button, Card, Spinner, Toggle } from "./ui";

const STYLES: { value: DesignParams["style"]; title: string }[] = [
  { value: "open_shrine", title: "Open shrine (crown & shikhar)" },
  { value: "cabinet", title: "Cabinet with doors" },
  { value: "wall_unit", title: "Wall unit with side shelves" },
];
const MOTIFS: { value: Motif; title: string }[] = [
  { value: "none", title: "None" },
  { value: "om", title: "Om" },
  { value: "swastika", title: "Swastika" },
  { value: "ganesha", title: "Ganesha" },
  { value: "peacock", title: "Peacock" },
  { value: "kalash", title: "Kalash" },
  { value: "lotus", title: "Lotus" },
  { value: "bell", title: "Bells" },
];
const PATTERNS: { value: Pattern; title: string }[] = [
  { value: "plain", title: "Plain" },
  { value: "grid", title: "Square lattice" },
  { value: "diamond", title: "Diamond lattice" },
  { value: "flower", title: "Floral lattice" },
  { value: "mandala", title: "Lotus mandala" },
];
const LATTICE: Pattern[] = ["grid", "diamond", "flower"];
const PREVIEW_DELAY_MS = 300;

function Section({ title, children, open = false }: { title: string; children: ReactNode; open?: boolean }) {
  return (
    <details open={open} className="group border-b border-slate-200 last:border-0">
      <summary className="cursor-pointer select-none py-2.5 text-sm font-semibold text-slate-800 flex items-center justify-between">
        {title}
        <span className="text-slate-400 group-open:rotate-90 transition">›</span>
      </summary>
      <div className="pb-3 grid grid-cols-2 gap-x-3 gap-y-2.5">{children}</div>
    </details>
  );
}

function Field({ label, children, wide = false }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <label className={`block ${wide ? "col-span-2" : ""}`}>
      <span className="block text-xs font-medium text-slate-500 mb-1">{label}</span>
      {children}
    </label>
  );
}

const inputCls = "w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm tabular-nums focus:outline-none focus:ring-2 focus:ring-amber-500";

/** A length typed in the selected unit and stored in millimetres. */
function Length({ label, mm, onChange }: { label: string; mm: number; onChange: (mm: number) => void }) {
  const { toUnit, toMm, suffix } = useUnits();
  const [text, setText] = useState(String(toUnit(mm)));
  useEffect(() => {
    setText((t) => (Math.abs(toMm(Number(t)) - mm) < 0.05 ? t : String(toUnit(mm))));
  }, [mm, toMm, toUnit]);
  return (
    <Field label={`${label} (${suffix})`}>
      <input
        className={inputCls}
        inputMode="decimal"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          const v = Number(e.target.value);
          if (e.target.value.trim() !== "" && Number.isFinite(v) && v >= 0) onChange(Math.round(toMm(v) * 10) / 10);
        }}
      />
    </Field>
  );
}

function Count({ label, value, min, max, onChange }: { label: string; value: number; min: number; max: number; onChange: (v: number) => void }) {
  return (
    <Field label={label}>
      <input className={inputCls} type="number" min={min} max={max} value={value} onChange={(e) => onChange(Math.min(max, Math.max(min, Math.round(Number(e.target.value) || 0))))} />
    </Field>
  );
}

function Select<T extends string>({ label, value, options, onChange, wide }: { label: string; value: T; options: { value: T; title: string }[]; onChange: (v: T) => void; wide?: boolean }) {
  return (
    <Field label={label} wide={wide}>
      <select className={inputCls} value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o.value} value={o.value}>{o.title}</option>
        ))}
      </select>
    </Field>
  );
}

function PanelFields({ value, onChange, latticeCounts = true }: { value: PanelDesign; onChange: (v: PanelDesign) => void; latticeCounts?: boolean }) {
  const set = <K extends keyof PanelDesign>(k: K, v: PanelDesign[K]) => onChange({ ...value, [k]: v });
  // Patterns read from the photo stay selectable only while their traced / measured data is present.
  const options = [
    ...(value.traced?.length ? [{ value: "traced" as Pattern, title: `Traced from photo (${value.traced.length} openings)` }] : []),
    ...(value.lattice ? [{ value: "lattice" as Pattern, title: "Measured repeat from photo" }] : []),
    ...PATTERNS,
  ];
  return (
    <>
      <Select label="Pattern" value={value.pattern} options={options} onChange={(v) => set("pattern", v)} />
      {(value.pattern === "traced" || value.pattern === "lattice") && value.web_mm != null && (
        <Length label="Bar width" mm={value.web_mm} onChange={(v) => set("web_mm", Math.max(2, v))} />
      )}
      <Select label="Centre motif" value={value.motif} options={MOTIFS} onChange={(v) => set("motif", v)} />
      {latticeCounts && LATTICE.includes(value.pattern) && (
        <>
          <Count label="Cells across" value={value.cols} min={1} max={16} onChange={(v) => set("cols", v)} />
          <Count label="Cells down" value={value.rows} min={1} max={30} onChange={(v) => set("rows", v)} />
        </>
      )}
      <div className="col-span-2">
        <Toggle checked={value.cut} onChange={(v) => set("cut", v)} label={value.cut ? "Cut through (backlit jaali)" : "V-carved on the surface"} />
      </div>
    </>
  );
}

function Confidence({ value }: { value: number }) {
  const tone = value >= 0.7 ? "bg-emerald-500" : value >= 0.45 ? "bg-amber-500" : "bg-rose-400";
  return (
    <span className="inline-flex items-center gap-1.5" title={`${Math.round(value * 100)}% confident`}>
      <span className="w-14 h-1.5 rounded-full bg-slate-200 overflow-hidden"><span className={`block h-full ${tone}`} style={{ width: `${value * 100}%` }} /></span>
      <span className="text-xs tabular-nums text-slate-500 w-8">{Math.round(value * 100)}%</span>
    </span>
  );
}

export function DesignPanel({ job, onSaved }: { job: Job & { result: JobResult }; onSaved: (job: Job) => void }) {
  const { result } = job;
  const { unit } = useUnits();
  const units = unit === "in" ? "in" : "mm";
  const [state, setState] = useState<DesignState | null>(null);
  const [params, setParams] = useState<DesignParams | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [invalid, setInvalid] = useState<string | null>(null);
  const [sheet, setSheet] = useState<string | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const sheetRef = useRef<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getDesign(job.id)
      .then((s) => {
        if (cancelled) return;
        setState(s);
        setParams(s.params);
        setLoadError(null);
      })
      .catch((e) => !cancelled && setLoadError(e instanceof ApiError ? e.message : "Could not load the design."));
    return () => {
      cancelled = true;
    };
  }, [job.id, result.revision]);

  // Live sheet preview of the (possibly unsaved) parameters.
  useEffect(() => {
    if (!params) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      setPreviewing(true);
      previewDesign(job.id, params, units, ctrl.signal)
        .then((svg) => {
          const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
          if (sheetRef.current) URL.revokeObjectURL(sheetRef.current);
          sheetRef.current = url;
          setSheet(url);
          setInvalid(null);
        })
        .catch((e) => {
          if ((e as Error).name !== "AbortError") setInvalid(e instanceof ApiError ? e.message : "Preview failed.");
        })
        .finally(() => !ctrl.signal.aborted && setPreviewing(false));
    }, PREVIEW_DELAY_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [job.id, params, units]);

  useEffect(() => () => {
    if (sheetRef.current) URL.revokeObjectURL(sheetRef.current);
  }, []);

  if (loadError)
    return (
      <Alert tone="warning">
        {loadError}. Jobs created before parametric designs were added have no design — upload the photo again to get one.
      </Alert>
    );
  if (!state || !params) return <div className="h-[60vh] flex items-center justify-center"><Spinner /></div>;

  const set = <K extends keyof DesignParams>(k: K, v: DesignParams[K]) => setParams((p) => (p ? { ...p, [k]: v } : p));
  const dirty = JSON.stringify(params) !== JSON.stringify(state.params);
  const active = result.source === "design";

  const run = async (fn: () => Promise<Job>) => {
    setBusy(true);
    setActionError(null);
    try {
      onSaved(await fn());
    } catch (e) {
      setActionError(e instanceof ApiError ? e.message : "Could not save the design.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex-1 min-w-[240px]">
          <h2 className="text-lg font-semibold text-slate-900">Parametric design</h2>
          <p className="text-sm text-slate-500">
            Rebuilt from your photo as clean, symmetric boards. Change any number — the sheet updates live.
          </p>
        </div>
        <UnitToggle />
        {active ? (
          <span className="text-xs font-medium rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 px-2.5 py-1">
            Drives 3D, cut list &amp; quote
          </span>
        ) : (
          <Button onClick={() => run(() => setSource(job.id, "design"))} disabled={busy}>Use design for 3D &amp; cut list</Button>
        )}
        <Button variant="ghost" onClick={() => state.fitted && setParams(state.fitted)} disabled={busy || !state.fitted}>Reset to photo fit</Button>
        <Button variant="ghost" onClick={() => { if (window.confirm("Fit the design to the photo again with the current pipeline? Your depth placement and chosen library back panel are kept; other parameter edits are replaced.")) run(() => refitDesign(job.id)); }} disabled={busy}>Re-fit from photo</Button>
        <Button variant="primary" onClick={() => run(() => updateDesign(job.id, params))} disabled={busy || !dirty || !!invalid}>
          {busy ? <Spinner className="w-4 h-4" /> : null}Save design
        </Button>
      </div>
      {actionError && <Alert>{actionError}</Alert>}

      <div className="grid lg:grid-cols-[340px_1fr] gap-5 items-start">
        <Card className="px-4 py-1 max-h-[78vh] overflow-y-auto">
          <Section title="Overall" open>
            <Select label="Style" value={params.style} options={STYLES} onChange={(v) => set("style", v)} wide />
            <Length label="Width" mm={params.width_mm} onChange={(v) => set("width_mm", v)} />
            <Length label="Height" mm={params.height_mm} onChange={(v) => set("height_mm", v)} />
            <Length label="Depth" mm={params.depth_mm} onChange={(v) => set("depth_mm", v)} />
            <Length label="Board" mm={params.thickness_mm} onChange={(v) => set("thickness_mm", v)} />
            <Select
              label="Look (3D)"
              value={params.finish}
              options={[
                { value: "teak", title: "Teak" }, { value: "sheesham", title: "Sheesham" }, { value: "rosewood", title: "Rosewood" },
                { value: "walnut", title: "Walnut" }, { value: "marble", title: "White marble / Corian" },
              ]}
              onChange={(v) => set("finish", v)}
              wide
            />
          </Section>
          <Section title="Base & drawers">
            <Length label="Plinth height" mm={params.plinth_mm} onChange={(v) => set("plinth_mm", v)} />
            <Length label="Drawer base height" mm={params.base_mm} onChange={(v) => set("base_mm", v)} />
            <Count label="Drawers across" value={params.drawers_across} min={0} max={8} onChange={(v) => set("drawers_across", v)} />
            <Count label="Drawers down" value={params.drawers_down} min={1} max={6} onChange={(v) => set("drawers_down", v)} />
            <Length label="Counter overhang" mm={params.counter_overhang_mm} onChange={(v) => set("counter_overhang_mm", v)} />
          </Section>
          <Section title="Pillars, bays & shelves">
            <Length label="Pillar width" mm={params.pillar_mm} onChange={(v) => set("pillar_mm", v)} />
            <Select label="Pillar motifs" value={params.pillar_motif} options={MOTIFS} onChange={(v) => set("pillar_motif", v)} />
            <Length label="Side bay width" mm={params.bay_mm} onChange={(v) => set("bay_mm", v)} />
            <Count label="Shelves per bay" value={params.shelves} min={0} max={10} onChange={(v) => set("shelves", v)} />
            <Length label="Inner pillar width" mm={params.mullion_mm} onChange={(v) => set("mullion_mm", v)} />
          </Section>
          <Section title="Depth (front to back)">
            <DepthEditor boards={state.boards} overrides={params.depth_overrides ?? {}} onChange={(next) => set("depth_overrides", next)} />
          </Section>
          <Section title="Back panel (jaali)">
            <LibraryPicker role="back_panel" aspect={Math.max(1, params.width_mm - 2 * params.pillar_mm) / Math.max(1, params.height_mm - params.plinth_mm - params.base_mm)}
              value={params.back_library_id} onChange={(id) => set("back_library_id", id)} />
            <PanelFields value={params.back} onChange={(v) => set("back", v)} />
            <Select label="Motif row above" value={params.back_top_motif} options={MOTIFS} onChange={(v) => set("back_top_motif", v)} wide />
          </Section>
          <Section title="Valance & canopy">
            <Select
              label="Valance"
              value={params.valance}
              options={[{ value: "none", title: "None" }, { value: "straight", title: "Straight" }, { value: "arch", title: "Arch" }, { value: "scalloped", title: "Scalloped" }]}
              onChange={(v) => set("valance", v)}
            />
            <Length label="Valance height" mm={params.valance_mm} onChange={(v) => set("valance_mm", v)} />
            <Select label="Valance motif" value={params.valance_motif} options={MOTIFS} onChange={(v) => set("valance_motif", v)} wide />
            <Length label="Canopy thickness" mm={params.canopy_mm} onChange={(v) => set("canopy_mm", v)} />
            <Length label="Canopy overhang" mm={params.canopy_overhang_mm} onChange={(v) => set("canopy_overhang_mm", v)} />
          </Section>
          <Section title="Crown & shikhar">
            <Count label="Crown tiers" value={params.crown_tiers} min={0} max={6} onChange={(v) => set("crown_tiers", v)} />
            <Length label="Tier height" mm={params.tier_mm} onChange={(v) => set("tier_mm", v)} />
            <Length label="Step in per tier" mm={params.tier_step_mm} onChange={(v) => set("tier_step_mm", v)} />
            <div className="flex items-end pb-1"><Toggle checked={params.finials} onChange={(v) => set("finials", v)} label="Finials" /></div>
            <PanelFields value={params.tier} onChange={(v) => set("tier", v)} />
            <Select
              label="Shikhar"
              value={params.shikhar}
              options={[{ value: "none", title: "None" }, { value: "pyramid", title: "Pyramid" }, { value: "dome", title: "Dome" }, { value: "crest", title: "Arched crest" }]}
              onChange={(v) => set("shikhar", v)}
            />
            <Length label="Shikhar height" mm={params.shikhar_mm} onChange={(v) => set("shikhar_mm", v)} />
          </Section>
          <Section title="Doors / side panels">
            <Select
              label="Type"
              value={params.side_panels}
              options={[{ value: "none", title: "None" }, { value: "doors", title: "Doors (pair)" }, { value: "fixed", title: "Fixed side panels" }]}
              onChange={(v) => set("side_panels", v)}
              wide
            />
            <Length label="Width (each)" mm={params.side_width_mm} onChange={(v) => set("side_width_mm", v)} />
            <Length label="Height" mm={params.side_height_mm} onChange={(v) => set("side_height_mm", v)} />
            {params.side_panels === "fixed" && (
              <Length label="Back narrower by (each side)" mm={params.back_inset_mm} onChange={(v) => set("back_inset_mm", v)} />
            )}
            <PanelFields value={params.side} onChange={(v) => set("side", v)} />
          </Section>
        </Card>

        <Card className="p-3 lg:sticky lg:top-4">
          <div className="flex items-center gap-2 px-1 pb-2">
            <p className="text-sm font-medium text-slate-700 flex-1">
              Design sheet {dirty && <span className="text-amber-600">· unsaved changes</span>}
            </p>
            {previewing && <Spinner className="w-4 h-4" />}
            <a className="text-xs font-medium text-amber-700 hover:underline" href={designSheetUrl(job.id, units, "svg", state.revision)}>SVG</a>
            <a className="text-xs font-medium text-amber-700 hover:underline" href={designSheetUrl(job.id, units, "dxf", state.revision)}>DXF (dimensioned)</a>
          </div>
          {invalid && <div className="mb-2"><Alert tone="warning">{invalid}</Alert></div>}
          <div className="rounded-lg border border-slate-200 bg-white overflow-hidden">
            {sheet ? (
              <img src={sheet} alt="Design sheet: front elevation with side panels drawn flat" className={`w-full max-h-[72vh] object-contain ${invalid ? "opacity-40" : ""}`} />
            ) : (
              <div className="h-[60vh] flex items-center justify-center"><Spinner /></div>
            )}
          </div>
          {dirty && <p className="text-xs text-slate-500 mt-2 px-1">Downloads show the last saved design — save to include your changes.</p>}
        </Card>
      </div>

      <MatchReport jobId={job.id} revision={state.revision} />

      {state.reference.length > 0 && (
        <Card className="p-4" data-testid="reference-parts">
          <h3 className="text-sm font-semibold text-slate-900">Reference only: not cut</h3>
          <p className="text-xs text-slate-500 mb-3">
            Shown as dashed grey outlines on the sheet so you can check them against the photo. They never go on a cutting layer: the DXF keeps them on REFERENCE_NOT_CUT.
          </p>
          <div className="grid md:grid-cols-3 gap-4">
            {(["pillar", "opening", "add_on"] as const).map((kind) => {
              const items = state.reference.filter((r) => r.kind === kind);
              if (!items.length) return null;
              const title = { pillar: "Skipped pillars", opening: "Deity niches / openings", add_on: "Cast add-on figures" }[kind];
              return (
                <div key={kind}>
                  <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{title} · {items.length}</p>
                  <p className="text-xs text-slate-500 mb-1.5">{items[0].note}</p>
                  <ul className="text-sm text-slate-700 space-y-0.5 max-h-40 overflow-y-auto">
                    {items.map((r) => (
                      <li key={r.name} className="flex justify-between gap-2">
                        <span>{r.name}</span>
                        <span className="tabular-nums text-slate-500">{Math.round(r.width_mm)} × {Math.round(r.height_mm)} mm</span>
                      </li>
                    ))}
                  </ul>
                </div>
              );
            })}
          </div>
        </Card>
      )}

      <Card className="p-4">
        <h3 className="text-sm font-semibold text-slate-900">What we read from your photo</h3>
        <p className="text-xs text-slate-500 mb-3">
          Structure from depth and long board edges, mirrored about the symmetry axis{state.symmetry != null && ` (photo symmetry ${Math.round(state.symmetry * 100)}%)`};
          motifs recognised on each board after flattening it. Low-confidence items are worth a check.
        </p>
        {state.warnings.map((w) => (
          <div key={w} className="mb-2"><Alert tone="warning">{w}</Alert></div>
        ))}
        <div className="grid md:grid-cols-[1fr_300px] gap-5">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-slate-500 border-b border-slate-200">
                <th className="py-1.5 font-medium">Feature</th>
                <th className="py-1.5 font-medium">Read as</th>
                <th className="py-1.5 font-medium">From</th>
                <th className="py-1.5 font-medium">Confidence</th>
              </tr>
            </thead>
            <tbody>
              {state.evidence.map((e, i) => (
                <tr key={i} className="border-b border-slate-100 last:border-0">
                  <td className="py-1.5 text-slate-700 capitalize">{e.name}</td>
                  <td className="py-1.5 text-slate-900">{e.value}</td>
                  <td className="py-1.5 text-slate-500">{e.source}</td>
                  <td className="py-1.5"><Confidence value={e.confidence} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          {state.overlay_url && (
            <a href={absoluteUrl(state.overlay_url)} target="_blank" rel="noreferrer" className="block">
              <img src={absoluteUrl(state.overlay_url)} alt="Structure found on the photo" className="w-full rounded-lg border border-slate-200" />
              <span className="block text-xs text-slate-500 mt-1">Orange: levels · blue: pillars &amp; back panel · pink: doors · green: symmetry axis</span>
            </a>
          )}
        </div>
      </Card>
    </div>
  );
}
