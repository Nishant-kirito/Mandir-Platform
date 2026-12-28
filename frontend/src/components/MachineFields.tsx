"use client";
import type { MachineSettings } from "@/lib/api";
import { useShop } from "@/lib/shop";
import { useUnits } from "@/lib/units";
import { NumberField, Toggle } from "./ui";

/** G-code machine settings (controller, spindle, carving bit, tabs…), saved with the shop settings. */
export function MachineFields() {
  const { shop, update } = useShop();
  const { toUnit, toMm, suffix } = useUnits();
  const m = shop.machine;
  const setM = (patch: Partial<MachineSettings>) => update((s) => ({ machine: { ...s.machine, ...patch } }));
  return (
    <>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        <label className="block min-w-0">
          <span className="text-xs text-slate-500">Controller</span>
          <select aria-label="Controller" value={m.post} onChange={(e) => setM({ post: e.target.value as MachineSettings["post"] })} className="mt-1 w-full rounded-lg border border-slate-300 px-1.5 py-1.5 text-sm bg-white">
            <option value="grbl">GRBL / generic (.nc)</option>
            <option value="mach3">Mach3 / Mach4 (.tap)</option>
          </select>
        </label>
        <NumberField label="Spindle" suffix="rpm" step={500} value={m.spindle_rpm} onChange={(v) => setM({ spindle_rpm: Math.round(v) })} />
        <NumberField label="Plunge feed" suffix={`${suffix}/min`} value={toUnit(m.plunge_feed_mm_per_min)} onChange={(v) => setM({ plunge_feed_mm_per_min: toMm(v) })} />
        <NumberField label="Safe height" suffix={suffix} value={toUnit(m.safe_z_mm)} onChange={(v) => setM({ safe_z_mm: toMm(v) })} />
        <NumberField label="Carving bit Ø" suffix={suffix} value={toUnit(m.carve_tool_diameter_mm)} onChange={(v) => setM({ carve_tool_diameter_mm: toMm(v) })} />
        <NumberField label="Carving depth" suffix={suffix} value={toUnit(m.carve_depth_mm)} onChange={(v) => setM({ carve_depth_mm: toMm(v) })} />
        <NumberField label="Into spoilboard" suffix={suffix} value={toUnit(m.breakthrough_mm)} onChange={(v) => setM({ breakthrough_mm: toMm(v) })} />
        <label className="block min-w-0">
          <span className="text-xs text-slate-500">Cut direction</span>
          <select aria-label="Cut direction" value={m.direction} onChange={(e) => setM({ direction: e.target.value as MachineSettings["direction"] })} className="mt-1 w-full rounded-lg border border-slate-300 px-1.5 py-1.5 text-sm bg-white">
            <option value="conventional">Conventional</option>
            <option value="climb">Climb</option>
          </select>
        </label>
      </div>
      <div className="flex flex-wrap items-end gap-3">
        <Toggle checked={m.tabs} onChange={(v) => setM({ tabs: v })} label="Holding tabs" />
        {m.tabs && (
          <div className="grid grid-cols-2 gap-2 w-64">
            <NumberField label="Tab height" suffix={suffix} value={toUnit(m.tab_height_mm)} onChange={(v) => setM({ tab_height_mm: toMm(v) })} />
            <NumberField label="Tab width" suffix={suffix} value={toUnit(m.tab_width_mm)} onChange={(v) => setM({ tab_width_mm: toMm(v) })} />
          </div>
        )}
      </div>
    </>
  );
}
