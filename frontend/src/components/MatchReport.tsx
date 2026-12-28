"use client";
import { useEffect, useState } from "react";
import { designReportOverlayUrl, getDesignReport, type ScoreReport } from "@/lib/api";
import { Card, Spinner } from "./ui";

const pct = (v: number) => `${Math.round(v * 100)}%`;
const tone = (v: number) => (v >= 0.8 ? "bg-emerald-500" : v >= 0.5 ? "bg-amber-500" : "bg-red-500");

function Bar({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-44 shrink-0 text-slate-600">{label}</span>
      <div className="h-2 flex-1 rounded bg-slate-100"><div className={`h-2 rounded ${tone(value)}`} style={{ width: pct(Math.min(1, value)) }} /></div>
      <span className="w-9 text-right tabular-nums text-slate-700">{pct(value)}</span>
    </div>
  );
}

/** How closely the saved design matches the photo: rendered back onto it and compared, band by band. */
export function MatchReport({ jobId, revision }: { jobId: string; revision: number }) {
  const [report, setReport] = useState<ScoreReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [overlay, setOverlay] = useState(false);

  useEffect(() => {
    let live = true;
    setReport(null);
    getDesignReport(jobId).then((r) => live && setReport(r)).catch(() => live && setError("Could not measure the match."));
    return () => { live = false; };
  }, [jobId, revision]);

  if (error) return null;
  return (
    <Card className="p-4" data-testid="match-report">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">How closely the design matches your photo</h3>
          <p className="text-xs text-slate-500">The saved design is drawn back onto the photo and compared with it, measured from the crown down.</p>
        </div>
        {report && <button type="button" className="text-xs font-medium text-amber-700 underline" onClick={() => setOverlay((o) => !o)}>{overlay ? "Hide overlay" : "Show overlay"}</button>}
      </div>
      {!report ? <div className="py-6 flex justify-center"><Spinner /></div> : (
        <div className="mt-3 grid md:grid-cols-[1fr_1fr] gap-5">
          <div className="space-y-1.5">
            <Bar label="Outline" value={report.silhouette_iou} />
            <Bar label="Detail (carving, jaali, scrolls)" value={report.detail_recall} />
            <Bar label="Traced parts used" value={report.part_recall} />
            <p className="pt-2 text-xs font-medium uppercase tracking-wide text-slate-400">Top to bottom: outline / detail</p>
            {report.bands.map((b) => (
              <div key={b.name} className="flex items-center gap-2 text-xs text-slate-600">
                <span className="w-44 shrink-0">{b.name}</span>
                <span className="tabular-nums">{pct(b.iou)} / {pct(b.detail_recall)}</span>
              </div>
            ))}
          </div>
          <div>
            <ul className="space-y-1 text-sm text-slate-700">{report.summary.map((l) => <li key={l}>{l}</li>)}</ul>
            {report.unused_parts.length > 0 && (
              <p className="mt-2 text-xs text-slate-500">Traced but not in the design: {report.unused_parts.slice(0, 8).map((u) => u.label.replace("_", " ")).join(", ")}{report.unused_parts.length > 8 ? ` +${report.unused_parts.length - 8} more` : ""}.</p>
            )}
          </div>
        </div>
      )}
      {overlay && (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={designReportOverlayUrl(jobId, revision)} alt="Design (green), unused traced parts (red) and ignored shapes (grey) over the photo" className="mt-3 max-h-[70vh] w-full rounded-lg border border-slate-200 object-contain" />
      )}
    </Card>
  );
}
