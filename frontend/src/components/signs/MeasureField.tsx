"use client";
import { useState } from "react";
import { useUnits } from "@/lib/units";

/** A length in the chosen unit. Commits every valid value; while focused the typed text is left alone, so it can be cleared. */
export function MeasureField({ label, mm, onChange, min = 1, max = 100000, placeholder }: {
  label: string; mm: number | null; onChange: (mm: number | null) => void; min?: number; max?: number; placeholder?: string;
}) {
  const { toUnit, toMm, suffix } = useUnits();
  const [draft, setDraft] = useState<string | null>(null);
  const value = draft ?? (mm === null ? "" : String(toUnit(mm)));
  const typed = draft === null || draft === "" ? null : toMm(Number(draft));
  const invalid = typed !== null && !(typed >= min && typed <= max);
  return (
    <label className="block min-w-0">
      <span className="text-xs text-slate-500">{label}</span>
      <div className={`mt-1 flex rounded-lg border bg-white ${invalid ? "border-rose-400" : "border-slate-300 focus-within:border-amber-500"}`}>
        <input
          type="number"
          step="any"
          value={value}
          placeholder={placeholder}
          aria-invalid={invalid}
          onFocus={() => setDraft(value)}
          onBlur={() => setDraft(null)}
          onChange={(e) => {
            setDraft(e.target.value);
            if (e.target.value === "") {
              if (placeholder !== undefined) onChange(null); // optional field: empty means automatic
              return;
            }
            const next = toMm(Number(e.target.value));
            if (next >= min && next <= max) onChange(next);
          }}
          className="w-full min-w-0 rounded-lg px-2 py-1.5 text-sm outline-none"
        />
        <span className="px-2 py-1.5 text-xs text-slate-400 border-l border-slate-200">{suffix}</span>
      </div>
      {invalid && <span className="text-xs text-rose-600">Enter {toUnit(min)}–{toUnit(max)} {suffix}</span>}
    </label>
  );
}
