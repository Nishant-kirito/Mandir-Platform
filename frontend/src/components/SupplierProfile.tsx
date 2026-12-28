"use client";
import { useEffect, useState } from "react";
import { MATERIAL_TYPES, onOpenSupplierProfile, useShop, type Material, type MaterialType, type ProfileTab } from "@/lib/shop";
import { useUnits } from "@/lib/units";
import { MachineFields } from "./MachineFields";
import { Button, NumberField, Tabs, Toggle } from "./ui";

const SHEET_PRESETS = [
  { name: "8×4 ft", w: 2440, h: 1220 },
  { name: "7×4 ft", w: 2135, h: 1220 },
  { name: "6×3 ft", w: 1830, h: 915 },
  { name: "12×2.5 ft (Corian)", w: 3660, h: 760 },
];

function SheetSize({ m, onChange }: { m: Material; onChange: (w: number, h: number) => void }) {
  const { fmt } = useUnits();
  const preset = SHEET_PRESETS.find((p) => p.w === m.sheet_width_mm && p.h === m.sheet_height_mm);
  return (
    <label className="block min-w-0">
      <span className="text-xs text-slate-500">Sheet</span>
      <select
        aria-label="Sheet size"
        value={preset?.name ?? "custom"}
        onChange={(e) => {
          const p = SHEET_PRESETS.find((x) => x.name === e.target.value);
          if (p) onChange(p.w, p.h);
        }}
        className="mt-1 w-full rounded-lg border border-slate-300 px-1.5 py-1.5 text-sm bg-white"
      >
        {SHEET_PRESETS.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
        {!preset && <option value="custom">{fmt(m.sheet_width_mm)}×{fmt(m.sheet_height_mm)}</option>}
      </select>
    </label>
  );
}

/** Default prices per material type: one row per thickness the supplier stocks. */
function MaterialPrices() {
  const { shop, update } = useShop();
  const { toUnit, toMm, suffix, fmt } = useUnits();
  const [newType, setNewType] = useState("");

  const types: MaterialType[] = [
    ...MATERIAL_TYPES,
    ...Array.from(new Set(shop.materials.map((m) => m.type)))
      .filter((t) => !MATERIAL_TYPES.some((k) => k.id === t))
      .map((t) => ({ id: t, name: t, note: "Custom material", sheet_width_mm: 2440, sheet_height_mm: 1220 })),
  ];
  const setMaterial = (id: string, patch: Partial<Material>) =>
    update((s) => ({ materials: s.materials.map((m) => (m.id === id ? { ...m, ...patch } : m)) }));
  const addThickness = (t: MaterialType) =>
    update((s) => {
      const same = s.materials.filter((m) => m.type === t.id);
      const last = same[same.length - 1];
      const m: Material = {
        id: `${t.id}${Date.now().toString(36)}`, type: t.id, name: last?.name ?? t.name,
        thickness_mm: last ? Math.max(3, last.thickness_mm - 6) : 18,
        sheet_width_mm: last?.sheet_width_mm ?? t.sheet_width_mm, sheet_height_mm: last?.sheet_height_mm ?? t.sheet_height_mm,
        sheet_price: last?.sheet_price ?? 3000,
      };
      return { materials: [...s.materials, m] };
    });
  const remove = (id: string) =>
    update((s) => ({
      materials: s.materials.filter((m) => m.id !== id),
      assignments: Object.fromEntries(Object.entries(s.assignments).filter(([, v]) => v !== id)),
      overrides: Object.fromEntries(Object.entries(s.overrides).filter(([, v]) => v !== id)),
    }));

  return (
    <div className="space-y-4">
      <p className="text-sm text-slate-500">
        Your buying price per sheet for each material and thickness. Quotes, nesting (each material on its own sheet size) and the
        cut list use these. Starter prices are typical trade rates — replace them with your supplier&apos;s.
      </p>
      {types.map((t) => {
        const rows = shop.materials.filter((m) => m.type === t.id);
        return (
          <section key={t.id} className="rounded-xl border border-slate-200 p-4" data-testid={`type-${t.id}`}>
            <div className="flex items-start gap-3 mb-3">
              <div className="flex-1">
                <h3 className="font-semibold text-slate-900">{t.name}</h3>
                <p className="text-xs text-slate-500">{t.note}</p>
              </div>
              <Button size="sm" onClick={() => addThickness(t)}>+ Thickness</Button>
            </div>
            {rows.length === 0 && <p className="text-xs text-slate-400">Not stocked. Add a thickness to price it.</p>}
            <div className="space-y-2">
              {rows.map((m) => (
                <div key={m.id} className="grid grid-cols-[1.4fr_0.8fr_1fr_1fr_auto] gap-2 items-end">
                  <label className="block min-w-0">
                    <span className="text-xs text-slate-500">Name on quotes</span>
                    <input aria-label="Material name" value={m.name} onChange={(e) => setMaterial(m.id, { name: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm" />
                  </label>
                  <NumberField label="Thickness" suffix={suffix} value={toUnit(m.thickness_mm)} onChange={(v) => setMaterial(m.id, { thickness_mm: toMm(v) })} />
                  <SheetSize m={m} onChange={(w, h) => setMaterial(m.id, { sheet_width_mm: w, sheet_height_mm: h })} />
                  <NumberField label="Price / sheet" suffix={shop.currency} value={m.sheet_price} onChange={(v) => setMaterial(m.id, { sheet_price: v })} />
                  <button type="button" aria-label={`Remove ${m.name} ${fmt(m.thickness_mm)}`} disabled={shop.materials.length < 2}
                    onClick={() => remove(m.id)} className="pb-2 px-1 text-slate-400 hover:text-rose-500 disabled:opacity-30">✕</button>
                </div>
              ))}
            </div>
            {rows.length > 0 && (
              <p className="text-[11px] text-slate-400 mt-2">
                {rows.map((m) => `${fmt(m.thickness_mm)}: ${shop.currency}${Math.round(m.sheet_price / ((m.sheet_width_mm * m.sheet_height_mm) / 1e6)).toLocaleString("en-IN")}/m²`).join(" · ")}
              </p>
            )}
          </section>
        );
      })}
      <div className="flex gap-2 items-end">
        <label className="block flex-1">
          <span className="text-xs text-slate-500">Another material type</span>
          <input value={newType} onChange={(e) => setNewType(e.target.value)} placeholder="e.g. WPC board, acrylic"
            className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm" />
        </label>
        <Button disabled={!newType.trim() || shop.materials.some((m) => m.type === newType.trim())}
          onClick={() => {
            addThickness({ id: newType.trim(), name: newType.trim(), note: "", sheet_width_mm: 2440, sheet_height_mm: 1220 });
            setNewType("");
          }}>
          Add type
        </Button>
      </div>
    </div>
  );
}

function Rates() {
  const { shop, update } = useShop();
  return (
    <div className="space-y-4">
      <p className="text-sm text-slate-500">Used for every quote: machine time, finishing and your margin.</p>
      <div className="grid sm:grid-cols-3 gap-3">
        <NumberField label="CNC rate" suffix={`${shop.currency}/hr`} value={shop.cnc_rate_per_hour} onChange={(v) => update({ cnc_rate_per_hour: v })} />
        <NumberField label="Finishing (polish / paint)" suffix={`${shop.currency}/m²`} value={shop.finish_cost_per_m2} onChange={(v) => update({ finish_cost_per_m2: v })} />
        <NumberField label="Margin" suffix="%" value={shop.margin_pct} onChange={(v) => update({ margin_pct: v })} />
        <NumberField label="Setup per sheet" suffix="min" value={shop.setup_minutes_per_sheet} onChange={(v) => update({ setup_minutes_per_sheet: v })} />
        <NumberField label="Resin (pigmented)" suffix={`${shop.currency}/mL`} value={shop.resin_cost_per_ml} onChange={(v) => update({ resin_cost_per_ml: v })} />
        <NumberField label="Inlay pocket depth" suffix="mm" value={shop.inlay_depth_mm} onChange={(v) => update({ inlay_depth_mm: v })} />
        <NumberField label="Inlay pour + sand" suffix={`${shop.currency}/100 cm²`} value={shop.inlay_labour_per_100cm2} onChange={(v) => update({ inlay_labour_per_100cm2: v })} />
        <NumberField label="Colour mixing" suffix={`${shop.currency}/colour`} value={shop.inlay_colour_setup} onChange={(v) => update({ inlay_colour_setup: v })} />
        {(["elephant", "peacock", "pillar_capital", "figure"] as const).map((k) => (
          <NumberField key={k} label={`Cast add-on: ${k.replace("_", " ")}`} suffix={shop.currency} value={shop.addon_prices[k] ?? 0}
            onChange={(v) => update({ addon_prices: { ...shop.addon_prices, [k]: v } })} />
        ))}
        <label className="block">
          <span className="text-xs text-slate-500">Currency</span>
          <input value={shop.currency} maxLength={4} onChange={(e) => update({ currency: e.target.value })}
            className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm" />
        </label>
      </div>
    </div>
  );
}

function Machine() {
  const { shop, update } = useShop();
  const { toUnit, toMm, suffix } = useUnits();
  return (
    <div className="space-y-5">
      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-slate-900">Cutting</h3>
        <div className="grid sm:grid-cols-3 gap-3">
          <NumberField label="Cutter Ø" suffix={suffix} value={toUnit(shop.tool_diameter_mm)} onChange={(v) => update({ tool_diameter_mm: toMm(v) })} />
          <NumberField label="Gap between parts" suffix={suffix} value={toUnit(shop.spacing_mm)} onChange={(v) => update({ spacing_mm: toMm(v) })} />
          <NumberField label="Sheet edge margin" suffix={suffix} value={toUnit(shop.edge_margin_mm)} onChange={(v) => update({ edge_margin_mm: toMm(v) })} />
          <NumberField label="Cutting feed" suffix={`${suffix}/min`} value={toUnit(shop.feed_rate_mm_per_min)} onChange={(v) => update({ feed_rate_mm_per_min: toMm(v) })} />
          <NumberField label="Carving feed" suffix={`${suffix}/min`} value={toUnit(shop.carve_feed_mm_per_min)} onChange={(v) => update({ carve_feed_mm_per_min: toMm(v) })} />
          <NumberField label="Depth per pass" suffix={suffix} value={toUnit(shop.pass_depth_mm)} onChange={(v) => update({ pass_depth_mm: toMm(v) })} />
        </div>
        <Toggle checked={shop.allow_rotation} onChange={(v) => update({ allow_rotation: v })} label="Allow rotating parts when nesting (ignore grain)" />
      </section>
      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-slate-900">G-code</h3>
        <MachineFields />
      </section>
    </div>
  );
}

/** Shop / supplier settings in one place: material prices, rates and machine. Open with openSupplierProfile(). */
export function SupplierProfile() {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<ProfileTab>("materials");
  const { reset } = useShop();

  useEffect(() => onOpenSupplierProfile((t) => {
    setTab(t);
    setOpen(true);
  }), []);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 bg-slate-900/40 flex items-start justify-center p-4 overflow-y-auto" onClick={() => setOpen(false)}>
      <div role="dialog" aria-modal="true" aria-label="Supplier profile" className="bg-white rounded-2xl shadow-xl w-full max-w-4xl my-8"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 px-6 pt-5">
          <div className="flex-1">
            <h2 className="text-lg font-semibold text-slate-900">Supplier profile</h2>
            <p className="text-xs text-slate-500">Saved in this browser and used for every project&apos;s quote, sheets and G-code.</p>
          </div>
          <Button size="sm" variant="ghost" onClick={() => confirm("Reset all prices, rates and machine settings to the starter values?") && reset()}>
            Reset to starter values
          </Button>
          <Button size="sm" onClick={() => setOpen(false)}>Done</Button>
        </div>
        <div className="px-6 pt-3">
          <Tabs<ProfileTab>
            value={tab}
            onChange={setTab}
            tabs={[
              { value: "materials", label: "Material prices" },
              { value: "rates", label: "Rates & margin" },
              { value: "machine", label: "Machine & G-code" },
            ]}
          />
        </div>
        <div className="p-6 max-h-[70vh] overflow-y-auto">
          {tab === "materials" && <MaterialPrices />}
          {tab === "rates" && <Rates />}
          {tab === "machine" && <Machine />}
        </div>
      </div>
    </div>
  );
}
