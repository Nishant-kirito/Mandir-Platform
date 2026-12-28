"use client";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import { absoluteUrl, ApiError, getModel, setSource, type Job, type JobResult, type ModelGeometry } from "@/lib/api";
import { DesignPanel } from "./DesignPanel";
import { Drawing2D } from "./Drawing2D";
import { ExportPanel } from "./ExportPanel";
import { NestingPanel } from "./NestingPanel";
import { PartEditor } from "./PartEditor";
import { useUnits } from "@/lib/units";
import { Alert, Card, Segmented, Spinner, Tabs } from "./ui";

const Viewer3D = dynamic(() => import("./Viewer3D").then((m) => m.Viewer3D), {
  ssr: false,
  loading: () => <div className="h-[68vh] flex items-center justify-center"><Spinner /></div>,
});

type Tab = "design" | "parts" | "drawing" | "3d" | "sheets" | "export";

export function Workspace({ job, onSaved }: { job: Job & { result: JobResult }; onSaved: (job: Job) => void }) {
  const { result } = job;
  const [tab, setTab] = useState<Tab>(result.source === "design" ? "design" : "parts");
  const [dirty, setDirty] = useState(false);
  const [model, setModel] = useState<ModelGeometry | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getModel(job.id)
      .then((m) => !cancelled && (setModel(m), setModelError(null)))
      .catch((e) => !cancelled && setModelError(e instanceof ApiError ? e.message : "Could not load the model."));
    return () => {
      cancelled = true;
    };
  }, [job.id, result.revision]);

  const onDirtyChange = useCallback((d: boolean) => setDirty(d), []);
  const hasDesign = result.artifacts.some((a) => a.name === "design_sheet.svg");
  const [switching, setSwitching] = useState(false);
  const [switchError, setSwitchError] = useState<string | null>(null);
  const chooseSource = async (source: "design" | "trace") => {
    if (source === result.source || switching) return;
    setSwitching(true);
    setSwitchError(null);
    try {
      onSaved(await setSource(job.id, source));
    } catch (e) {
      setSwitchError(e instanceof ApiError ? e.message : "Could not switch the output source.");
    } finally {
      setSwitching(false);
    }
  };
  const { fmt } = useUnits();
  const p = result.parameters;
  const cut = result.detected_parts.filter((d) => d.cut).length;

  const preview = (content: (m: ModelGeometry) => React.ReactNode) =>
    modelError ? <Alert>{modelError}</Alert> : model ? (
      <>
        {dirty && <div className="mb-3"><Alert tone="info">You have unsaved part changes — save them in the Parts tab to update this preview.</Alert></div>}
        {content(model)}
      </>
    ) : (
      <div className="h-[60vh] flex items-center justify-center"><Spinner /></div>
    );

  return (
    <div className="space-y-5">
      <Card className="p-4 flex flex-wrap items-center gap-4">
        <div className="flex -space-x-3">
          {(result.photos?.length ? result.photos : [{ name: "source.jpg", url: result.image.url, media_type: "image/jpeg" }]).slice(0, 5).map((ph) => (
            <a key={ph.name} href={absoluteUrl(ph.url)} target="_blank" rel="noreferrer" title={ph.name.replace(".jpg", "").replace("source", "front").replace("_", " ")}>
              <img src={absoluteUrl(ph.url)} alt={ph.name} className="w-14 h-14 rounded-lg object-cover border-2 border-white shadow-sm bg-slate-100" />
            </a>
          ))}
        </div>
        <div className="flex-1 min-w-[200px]">
          <p className="font-semibold text-slate-900">Mandir project</p>
          <p className="text-sm text-slate-500">
            {fmt(p.width_mm)} × {fmt(p.height_mm)} × {fmt(p.depth_mm)} · {fmt(p.material_thickness)} board
          </p>
        </div>
        {hasDesign && (
          <div className="flex flex-col items-center gap-1" title="What the 2D drawing, 3D preview, cut list, sheets and G-code are built from">
            <div className="flex items-center gap-2">
              {switching && <Spinner className="w-4 h-4" />}
              <Segmented<"design" | "trace">
                label="Build outputs from"
                value={result.source}
                onChange={chooseSource}
                options={[
                  { value: "design", label: "Design" },
                  { value: "trace", label: "Traced parts" },
                ]}
              />
            </div>
            <span className="text-xs text-slate-500">Outputs built from</span>
          </div>
        )}
        <dl className="flex gap-6 text-center">
          {[
            ["Traced parts", cut],
            ["Jaali (cut)", result.jaali_exported],
            ["Carving", result.carving_exported ?? 0],
            ["Total cut parts", result.cut_parts.length],
            ["Revision", result.revision],
          ].map(([k, v]) => (
            <div key={k}>
              <dd className="text-lg font-semibold text-slate-900 tabular-nums">{v}</dd>
              <dt className="text-xs text-slate-500">{k}</dt>
            </div>
          ))}
        </dl>
      </Card>
      {switchError && <Alert>{switchError}</Alert>}

      <Card className="p-5">
        <Tabs<Tab>
          value={tab}
          onChange={setTab}
          tabs={[
            { value: "design", label: "1 · Design" },
            { value: "parts", label: <>Trace parts{dirty && <span className="ml-1.5 inline-block w-2 h-2 rounded-full bg-amber-500 align-middle" />}</> },
            { value: "drawing", label: "2D drawing" },
            { value: "3d", label: "2 · 3D preview" },
            { value: "sheets", label: "3 · Sheets & quote" },
            { value: "export", label: "4 · Export & cut list" },
          ]}
        />
        <div className="pt-5">
          {/* Design and parts editors stay mounted so unsaved edits survive tab switches. */}
          <div hidden={tab !== "design"}>
            <DesignPanel job={job} onSaved={onSaved} />
          </div>
          <div hidden={tab !== "parts"}>
            {result.source === "design" && (
              <div className="mb-3">
                <Alert tone="info">
                  The 2D/3D views, cut list and G-code are built from the <b>Design</b>. Edits here are saved but only used when you switch
                  <b> Outputs built from</b> (top right) to <b>Traced parts</b>.
                </Alert>
              </div>
            )}
            <PartEditor job={job} onSaved={onSaved} onDirtyChange={onDirtyChange} />
          </div>
          {tab === "drawing" && preview((m) => <Drawing2D model={m} />)}
          {tab === "3d" && preview((m) => <Viewer3D model={m} />)}
          {tab === "sheets" && (
            <>
              {dirty && <div className="mb-3"><Alert tone="info">Unsaved part changes are not included — save them in the Parts tab first.</Alert></div>}
              <NestingPanel jobId={job.id} revision={result.revision} model={model} />
            </>
          )}
          {tab === "export" && <ExportPanel result={result} model={model} />}
        </div>
      </Card>
    </div>
  );
}
