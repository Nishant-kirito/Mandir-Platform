"use client";
import { useEffect, useState } from "react";
import { ApiError, libraryThumbnailUrl, listLibraryDesigns, type LibraryDesign } from "@/lib/api";

/** Pick a workshop design from the library to cut in place of the pattern read from the photo. */
export function LibraryPicker({ role, aspect, value, onChange }: {
  role: "back_panel" | "jaali_strip" | "arch" | "border";
  aspect?: number;
  value: string | null | undefined;
  onChange: (id: string | null) => void;
}) {
  const [items, setItems] = useState<LibraryDesign[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open || items) return;
    const ctrl = new AbortController();
    listLibraryDesigns(role, aspect, ctrl.signal)
      .then(setItems)
      .catch((e) => { if (!ctrl.signal.aborted) setError(e instanceof ApiError ? e.message : "Could not load the library"); });
    return () => ctrl.abort();
  }, [open, items, role, aspect]);

  return (
    <div className="col-span-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-500">
          Library design: <span className="text-slate-800">{value ? value.replace(/_/g, " ") : "from the photo"}</span>
        </span>
        <span className="flex gap-2">
          {value && <button type="button" className="text-xs text-slate-500 underline" onClick={() => onChange(null)}>Use photo</button>}
          <button type="button" className="text-xs font-medium text-amber-700 underline" onClick={() => setOpen((o) => !o)}>
            {open ? "Close" : "Choose…"}
          </button>
        </span>
      </div>
      {open && (
        <div className="mt-2 max-h-72 overflow-y-auto rounded-md border border-slate-200 p-2">
          {error && <p className="text-xs text-red-600">{error}</p>}
          {!items && !error && <p className="text-xs text-slate-500">Loading…</p>}
          {items && items.length === 0 && <p className="text-xs text-slate-500">No library designs found. Build the library first.</p>}
          <ul className="grid grid-cols-3 gap-2">
            {items?.map((d) => (
              <li key={d.id}>
                <button
                  type="button"
                  title={`${d.source} · ${d.id.split(":")[1]} · symmetry ${(d.symmetry * 100).toFixed(0)}%`}
                  aria-pressed={value === d.id}
                  onClick={() => { onChange(d.id); setOpen(false); }}
                  className={`flex h-24 w-full items-center justify-center rounded border bg-white p-1 hover:border-amber-500 ${value === d.id ? "border-amber-600 ring-2 ring-amber-500" : "border-slate-200"}`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={libraryThumbnailUrl(d.id)} alt={d.id} loading="lazy" className="max-h-full max-w-full object-contain" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
