"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { addCustomFont, LIBRARY, missingCharacters, signFont, STYLES, type FontStyle, type SignFont } from "@/lib/signs/fonts";
import { Alert, Button } from "@/components/ui";

/** One font, shown in itself. The font file is fetched only once the row scrolls into view. */
function FontRow({ font, sample, selected, onPick }: { font: SignFont; sample: string; selected: boolean; onPick: () => void }) {
  const ref = useRef<HTMLButtonElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const io = new IntersectionObserver((es) => es.some((e) => e.isIntersecting) && setSeen(true), { rootMargin: "120px" });
    if (ref.current) io.observe(ref.current);
    return () => io.disconnect();
  }, []);
  return (
    <button ref={ref} type="button" aria-pressed={selected} onClick={onPick}
      className={`w-full text-left rounded-lg px-3 py-2 ${selected ? "bg-amber-50 ring-1 ring-amber-500" : "hover:bg-slate-50"}`}>
      <span className="block h-8 leading-8 text-xl truncate text-slate-900" style={seen ? { fontFamily: font.family, fontWeight: font.weight } : { visibility: "hidden" }}>{sample}</span>
      <span className="block text-xs text-slate-500 truncate">{font.name}</span>
    </button>
  );
}

export function FontPicker({ value, text, custom, onCustom, onChange }: {
  value: string; text: string; custom: SignFont[]; onCustom: (f: SignFont) => void; onChange: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [style, setStyle] = useState<FontStyle | "all">("all");
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const font = signFont(value), sample = text.trim() || "Sample";
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return [...custom, ...LIBRARY].filter((f) => (style === "all" || f.style === style) && f.name.toLowerCase().includes(q) && !missingCharacters(f, sample).length);
  }, [custom, query, style, sample]);
  const missing = missingCharacters(font, text);

  const upload = async (file?: File) => {
    if (!file) return;
    setError(null);
    try {
      const f = await addCustomFont(file);
      onCustom(f);
      onChange(f.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "That font could not be opened.");
    }
  };

  return (
    <div className="space-y-2">
      <span className="block text-xs text-slate-500">Font</span>
      <div className="flex gap-2">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex-1 min-w-0 flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm">
          <span className="truncate flex-1 text-left" style={{ fontFamily: font.family, fontWeight: font.weight }}>{font.name}</span>
          <span aria-hidden className="text-slate-400">{open ? "▴" : "▾"}</span>
        </button>
        <Button size="sm" onClick={() => input.current?.click()}>Upload font</Button>
        <input ref={input} type="file" accept=".ttf,.otf" hidden aria-label="Font file" onChange={(e) => { void upload(e.target.files?.[0]); e.target.value = ""; }} />
      </div>
      {error && <Alert>{error}</Alert>}
      {missing.length > 0 && <Alert tone="warning">{font.name} has no letters for “{missing.slice(0, 6).join(" ")}”. Open the list to see fonts that do.</Alert>}
      {open && (
        <div className="rounded-lg border border-slate-200 p-2 space-y-2">
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search fonts" aria-label="Search fonts" className="w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm outline-none focus:border-amber-500" />
          <div className="flex flex-wrap gap-1">
            {STYLES.filter((s) => s.value !== "custom" || custom.length).map((s) => (
              <button key={s.value} type="button" aria-pressed={style === s.value} onClick={() => setStyle(s.value)}
                className={`rounded-md px-2 py-1 text-xs ${style === s.value ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"}`}>{s.label}</button>
            ))}
          </div>
          <div className="max-h-80 overflow-y-auto space-y-0.5">
            {shown.map((f) => <FontRow key={f.id} font={f} sample={sample} selected={f.id === value} onPick={() => onChange(f.id)} />)}
            {!shown.length && <p className="p-3 text-sm text-slate-500">No font matches. Try another style, or upload one.</p>}
          </div>
          <p className="text-xs text-slate-500">{shown.length} fonts that can write “{sample.slice(0, 24)}”</p>
        </div>
      )}
    </div>
  );
}
