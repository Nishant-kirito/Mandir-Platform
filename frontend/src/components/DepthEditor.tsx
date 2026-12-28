"use client";
import { useState } from "react";
import type { DesignParams, DesignState } from "@/lib/api";

type Overrides = NonNullable<DesignParams["depth_overrides"]>;

const num = (v: string) => (v.trim() === "" || !Number.isFinite(Number(v)) ? null : Number(v));

/** Where each board stands front to back. A board's setback is how far its front face sits behind the front plane. */
export function DepthEditor({ boards, overrides, onChange }: {
  boards: DesignState["boards"];
  overrides: Overrides;
  onChange: (next: Overrides) => void;
}) {
  const [showAll, setShowAll] = useState(false);
  const suggested = boards.filter((b) => b.suggested_z_mm != null);
  const rows = showAll ? boards : boards.filter((b) => b.overridden || b.suggested_z_mm != null || b.role === "back" || b.role === "valance" || b.role === "traced");

  const set = (key: string, patch: Partial<NonNullable<Overrides[string]>>) => {
    const merged = { ...(overrides[key] ?? {}), ...patch };
    const next = { ...overrides };
    if (merged.z_mm == null && merged.depth_mm == null) delete next[key];
    else next[key] = merged;
    onChange(next);
  };
  const acceptAll = () => {
    const next = { ...overrides };
    for (const b of suggested) next[b.key] = { ...(next[b.key] ?? {}), z_mm: b.suggested_z_mm };
    onChange(next);
  };

  return (
    <div className="col-span-2 space-y-2" data-testid="depth-editor">
      <p className="text-xs text-slate-500">
        Setback = how far a board&apos;s front face sits behind the front plane. Thickness is the board&apos;s own. Suggestions come from the photo&apos;s depth map and are
        approximate, especially on white marble: check them in the 3D view after saving.
      </p>
      {suggested.length > 0 && (
        <button type="button" className="text-xs font-medium text-amber-700 underline" onClick={acceptAll}>Use all {suggested.length} suggestions</button>
      )}
      <table className="w-full text-xs">
        <thead><tr className="text-left text-slate-500"><th className="py-1 font-medium">Board</th><th className="font-medium">Setback mm</th><th className="font-medium">Thick mm</th><th /></tr></thead>
        <tbody>
          {rows.map((b) => {
            const o = overrides[b.key];
            const setback = Math.round(-(o?.z_mm ?? b.z_mm));
            return (
              <tr key={b.key} className="border-t border-slate-100 align-top">
                <td className="py-1 pr-1 text-slate-700">{b.name}{b.overridden && <span className="ml-1 text-amber-700">· set</span>}</td>
                <td>
                  <input aria-label={`${b.name} setback`} className="w-16 rounded border border-slate-300 px-1 py-0.5 tabular-nums" type="number" value={setback}
                    onChange={(e) => { const v = num(e.target.value); if (v != null) set(b.key, { z_mm: -v }); }} />
                  {b.suggested_z_mm != null && (
                    <button type="button" className="block text-[11px] text-amber-700 underline" onClick={() => set(b.key, { z_mm: b.suggested_z_mm })}
                      title={`Depth map suggests ${Math.round(-b.suggested_z_mm)} mm (confidence ${Math.round((b.suggestion_confidence ?? 0) * 100)}%)`}>
                      suggest {Math.round(-b.suggested_z_mm)}
                    </button>
                  )}
                </td>
                <td>
                  <input aria-label={`${b.name} thickness`} className="w-14 rounded border border-slate-300 px-1 py-0.5 tabular-nums" type="number" min={1} value={Math.round(o?.depth_mm ?? b.depth_mm)}
                    onChange={(e) => { const v = num(e.target.value); if (v != null && v > 0) set(b.key, { depth_mm: v }); }} />
                </td>
                <td className="pl-1">{b.overridden && <button type="button" className="text-slate-500 underline" onClick={() => { const n = { ...overrides }; delete n[b.key]; onChange(n); }}>reset</button>}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {boards.length > rows.length && (
        <button type="button" className="text-xs text-slate-500 underline" onClick={() => setShowAll((s) => !s)}>{showAll ? "Show fewer boards" : `Show all ${boards.length} boards`}</button>
      )}
    </div>
  );
}
