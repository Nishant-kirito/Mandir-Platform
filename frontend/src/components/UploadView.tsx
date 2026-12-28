"use client";
import { useEffect, useRef, useState } from "react";
import type { JobPhotos, MandirParameters } from "@/lib/api";
import { useUnits } from "@/lib/units";
import { ACCEPTED_TYPES, validateFile, validateParameters } from "@/lib/validation";
import { UnitToggle } from "./UnitToggle";
import { Alert, Button, Card } from "./ui";

const PRESETS: { name: string; params: MandirParameters }[] = [
  { name: "Compact", params: { width_mm: 600, height_mm: 900, depth_mm: 350, material_thickness: 18 } },
  { name: "Standard", params: { width_mm: 900, height_mm: 1200, depth_mm: 450, material_thickness: 25 } },
  { name: "Wall unit", params: { width_mm: 1200, height_mm: 1800, depth_mm: 450, material_thickness: 25 } },
];

const FIELDS: { key: keyof MandirParameters; label: string; hint: string }[] = [
  { key: "width_mm", label: "Width", hint: "Overall, left to right" },
  { key: "height_mm", label: "Height", hint: "Floor to top of crown" },
  { key: "depth_mm", label: "Depth", hint: "Front to back" },
  { key: "material_thickness", label: "Board thickness", hint: "Default for all parts" },
];

const MAX_FRONTS = 8;
const MAX_DETAILS = 8;

function usePreviews(files: File[]) {
  const [urls, setUrls] = useState<string[]>([]);
  useEffect(() => {
    const next = files.map((f) => URL.createObjectURL(f));
    setUrls(next);
    return () => next.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);
  return urls;
}

function PhotoSlot({
  id,
  title,
  hint,
  files,
  multiple,
  max,
  onChange,
  big,
}: {
  id: string;
  title: string;
  hint: string;
  files: File[];
  multiple: boolean;
  max: number;
  onChange: (files: File[]) => void;
  big?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const previews = usePreviews(files);
  const add = (list: FileList | null | undefined) => {
    if (!list?.length) return;
    const incoming = Array.from(list);
    onChange(multiple ? [...files, ...incoming].slice(0, max) : incoming.slice(0, 1));
  };

  return (
    <div>
      <div className="flex items-baseline justify-between mb-1.5">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <span className="text-xs text-slate-400">{hint}</span>
      </div>
      <div
        role="button"
        tabIndex={0}
        aria-label={`Add ${title.toLowerCase()}`}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          add(e.dataTransfer.files);
        }}
        className={`rounded-xl border-2 border-dashed cursor-pointer transition p-2 ${
          dragging ? "border-amber-500 bg-amber-50" : "border-slate-300 hover:border-amber-400 bg-slate-50"
        } ${big ? "min-h-[15rem]" : "min-h-[6.5rem]"}`}
      >
        {files.length === 0 ? (
          <div className={`flex flex-col items-center justify-center text-center ${big ? "h-56" : "h-24"}`}>
            <span className="text-2xl text-slate-400">＋</span>
            <p className="text-sm text-slate-600 font-medium">Drop or click to add</p>
          </div>
        ) : (
          <div className={`grid gap-2 ${big && files.length === 1 ? "grid-cols-1" : "grid-cols-3"}`}>
            {files.map((f, i) => (
              <div key={`${f.name}-${i}`} className="relative group rounded-lg overflow-hidden bg-white border border-slate-200">
                <img src={previews[i]} alt={f.name} className={`w-full object-contain ${big && files.length === 1 ? "h-56" : "h-24"}`} />
                {multiple && files.length > 1 && (
                  <span className="absolute top-1 left-1 text-[10px] bg-slate-900/70 text-white rounded px-1">{i + 1}</span>
                )}
                <button
                  type="button"
                  aria-label={`Remove ${f.name}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onChange(files.filter((_, j) => j !== i));
                  }}
                  className="absolute top-1 right-1 w-5 h-5 rounded-full bg-white/90 border border-slate-200 text-xs text-slate-600 hover:text-rose-600"
                >
                  ✕
                </button>
              </div>
            ))}
            {multiple && files.length < max && (
              <div className="flex items-center justify-center rounded-lg border border-dashed border-slate-300 text-slate-400 text-xl h-24">＋</div>
            )}
          </div>
        )}
        <input
          ref={inputRef}
          id={id}
          type="file"
          multiple={multiple}
          accept={ACCEPTED_TYPES.join(",")}
          className="hidden"
          onChange={(e) => {
            add(e.target.files);
            e.target.value = "";
          }}
        />
      </div>
    </div>
  );
}

type Props = { busy: boolean; error: string | null; onSubmit: (photos: JobPhotos, params: MandirParameters) => void };

export function UploadView({ busy, error, onSubmit }: Props) {
  const { toUnit, toMm, suffix, fmt } = useUnits();
  const [fronts, setFronts] = useState<File[]>([]);
  const [side, setSide] = useState<File[]>([]);
  const [details, setDetails] = useState<File[]>([]);
  const [params, setParams] = useState<MandirParameters>(PRESETS[1].params);
  const [errors, setErrors] = useState<string[]>([]);

  const submit = () => {
    const all = [...fronts, ...side, ...details];
    const fileErrors = all.map(validateFile).filter((e): e is string => !!e);
    const errs = [...(fronts.length ? [] : ["Add at least one front photo."]), ...Array.from(new Set(fileErrors)), ...validateParameters(params)];
    setErrors(errs);
    if (!errs.length) onSubmit({ fronts, side: side[0] ?? null, details }, params);
  };

  return (
    <div className="max-w-6xl mx-auto">
      <div className="text-center mb-10">
        <h1 className="text-4xl font-bold tracking-tight text-slate-900">
          From mandir photo to <span className="text-amber-600">CNC-ready</span> cut files
        </h1>
        <p className="mt-3 text-lg text-slate-500">
          Upload the customer’s photos and the finished size. We detect every panel, shelf, jaali and carving, and give you a
          DXF, cut list and quote in about a minute.
        </p>
      </div>

      <Card className="p-6 md:p-8">
        <div className="grid lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)] gap-8">
          <div className="space-y-5">
            <PhotoSlot
              id="photo"
              title="1. Front photo(s)"
              hint="Several overlapping shots are stitched"
              files={fronts}
              multiple
              max={MAX_FRONTS}
              onChange={setFronts}
              big
            />
            <div className="grid sm:grid-cols-2 gap-4">
              <PhotoSlot id="side-photo" title="Side view" hint="Optional · estimates depth" files={side} multiple={false} max={1} onChange={setSide} />
              <PhotoSlot id="detail-photos" title="Close-ups" hint="Optional · sharper jaali/carving" files={details} multiple max={MAX_DETAILS} onChange={setDetails} />
            </div>
            <p className="text-xs text-slate-500">
              Tip: shoot the front straight on. For a big mandir take top and bottom halves with ~40% overlap. Close-ups of the
              jaali or carvings make the cut paths noticeably cleaner.
            </p>
          </div>

          <div className="flex flex-col">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-semibold text-slate-900">2. Finished size</h3>
              <UnitToggle />
            </div>
            <div className="flex gap-2 mb-4">
              {PRESETS.map((p) => {
                const active = JSON.stringify(p.params) === JSON.stringify(params);
                return (
                  <button
                    key={p.name}
                    type="button"
                    onClick={() => setParams(p.params)}
                    className={`flex-1 rounded-lg border px-3 py-2 text-left transition ${active ? "border-amber-500 bg-amber-50" : "border-slate-200 hover:border-slate-300"}`}
                  >
                    <span className="block text-sm font-medium text-slate-800">{p.name}</span>
                    <span className="block text-xs text-slate-500">
                      {fmt(p.params.width_mm)} × {fmt(p.params.height_mm)}
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="grid grid-cols-2 gap-4">
              {FIELDS.map(({ key, label, hint }) => (
                <div key={key}>
                  <label htmlFor={key} className="block text-sm font-medium text-slate-700">{label}</label>
                  <div className="mt-1 flex rounded-lg border border-slate-300 focus-within:border-amber-500 focus-within:ring-2 focus-within:ring-amber-100 bg-white">
                    <input
                      id={key}
                      type="number"
                      min={0}
                      step="any"
                      value={Number.isNaN(params[key]) ? "" : toUnit(params[key])}
                      onChange={(e) => setParams((p) => ({ ...p, [key]: toMm(e.target.valueAsNumber) }))}
                      className="w-full rounded-l-lg px-3 py-2 text-slate-900 outline-none"
                    />
                    <span className="px-3 py-2 text-sm text-slate-400 border-l border-slate-200">{suffix}</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">{hint}</p>
                </div>
              ))}
            </div>

            <div className="mt-auto pt-6 space-y-3">
              {errors.length > 0 && (
                <Alert>
                  <ul className="space-y-0.5">
                    {errors.map((e) => <li key={e}>{e}</li>)}
                  </ul>
                </Alert>
              )}
              {error && <Alert>{error}</Alert>}
              <Button variant="primary" size="lg" className="w-full" disabled={busy} onClick={submit}>
                Generate cut files
              </Button>
            </div>
          </div>
        </div>
      </Card>

      <div className="grid md:grid-cols-3 gap-4 mt-8 text-sm">
        {[
          ["Detects every part", "Crown, pillars, shelves, drawers and back panels; jaali to cut through and carving to V-carve."],
          ["You stay in control", "Set the mandir frame, drag edges to match the photo, merge or remove parts."],
          ["Shop-ready output", "Millimetre DXF, nested sheets per material, quote, cut list and a 3D preview."],
        ].map(([title, body]) => (
          <div key={title} className="rounded-xl bg-white/60 border border-slate-200 p-4">
            <p className="font-semibold text-slate-800">{title}</p>
            <p className="text-slate-500 mt-1">{body}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
