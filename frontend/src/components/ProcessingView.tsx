import type { Job } from "@/lib/api";
import { Card, Spinner } from "./ui";

const STAGES = [
  ["loading_image", "Reading your photos"],
  ["stitching", "Stitching front shots"],
  ["detecting_parts", "Removing background & finding parts"],
  ["fitting_design", "Reading structure, depth & motifs"],
  ["exporting", "Building millimetre-accurate cut files"],
] as const;

export function ProcessingView({ job }: { job: Job | null }) {
  const current = job?.status === "queued" || !job ? -1 : STAGES.findIndex(([s]) => s === job.stage);
  // Only show the stitching step once it is (or was) actually used.
  const visible = STAGES.filter(([s], i) => s !== "stitching" || current >= i);
  return (
    <Card className="max-w-lg mx-auto p-8 text-center">
      <Spinner className="w-10 h-10 mx-auto" />
      <h2 className="mt-4 text-xl font-semibold text-slate-900">Analysing your mandir…</h2>
      <p className="text-sm text-slate-500 mt-1">
        {job?.status === "queued" ? "Waiting for the vision engine (the first run also loads the AI model)." : "This usually takes 15–30 seconds."}
      </p>
      <ol className="mt-6 space-y-3 text-left" aria-live="polite">
        {visible.map(([key, label]) => {
          const i = STAGES.findIndex(([s]) => s === key);
          const state = i < current ? "done" : i === current ? "active" : "pending";
          return (
            <li key={key} className="flex items-center gap-3 text-sm">
              <span
                className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-semibold ${
                  state === "done" ? "bg-emerald-100 text-emerald-700" : state === "active" ? "bg-amber-100 text-amber-700" : "bg-slate-100 text-slate-400"
                }`}
              >
                {state === "done" ? "✓" : visible.findIndex(([s]) => s === key) + 1}
              </span>
              <span className={state === "pending" ? "text-slate-400" : "text-slate-800"}>{label}</span>
              {state === "active" && <Spinner className="w-4 h-4 ml-auto" />}
            </li>
          );
        })}
      </ol>
    </Card>
  );
}
