"use client";
import Link from "next/link";
import { ProcessingView } from "@/components/ProcessingView";
import { SupplierProfile } from "@/components/SupplierProfile";
import { openSupplierProfile } from "@/lib/shop";
import { Alert, Button, Card } from "@/components/ui";
import { UnitToggle } from "@/components/UnitToggle";
import { UploadView } from "@/components/UploadView";
import { Workspace } from "@/components/Workspace";
import { useJob } from "@/hooks/useJob";

const STEPS = ["Upload", "Review", "Preview", "Quote", "Export"];

export default function Home() {
  const { job, error, busy, submit, setJob, reset } = useJob();
  const finished = job?.status === "succeeded" && job.result ? { ...job, result: job.result } : null;
  const step = finished ? 1 : job ? 0 : 0;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 bg-white/90 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1500px] mx-auto px-6 h-16 flex items-center gap-6">
          <div className="flex items-center gap-2.5">
            <svg viewBox="0 0 32 32" className="w-8 h-8" aria-hidden>
              <rect width="32" height="32" rx="8" fill="#d97706" />
              <path d="M16 6l7 6H9l7-6zM10 13h12v13H10zM14 18h4v8h-4z" fill="#fff" />
            </svg>
            <span className="font-semibold text-lg tracking-tight">Mandir Studio</span>
          </div>
          <Link href="/" className="text-sm text-slate-500 hover:text-slate-900" onClick={(e) => job && !confirm("Leave this project? You will not be able to reopen it here.") && e.preventDefault()}>All studios</Link>
          <ol className="hidden md:flex items-center gap-2 text-sm">
            {STEPS.map((s, i) => (
              <li key={s} className="flex items-center gap-2">
                <span
                  className={`w-6 h-6 rounded-full text-xs flex items-center justify-center font-semibold ${
                    i < step || finished ? "bg-amber-600 text-white" : i === step ? "bg-amber-100 text-amber-800" : "bg-slate-100 text-slate-400"
                  }`}
                >
                  {i + 1}
                </span>
                <span className={finished || i === step ? "text-slate-700" : "text-slate-400"}>{s}</span>
                {i < STEPS.length - 1 && <span className="w-8 h-px bg-slate-200" />}
              </li>
            ))}
          </ol>
          <span className="flex-1" />
          <UnitToggle />
          <Button size="sm" variant="ghost" onClick={() => openSupplierProfile()}>Supplier profile</Button>
          {job && (
            <Button size="sm" onClick={() => (finished && !confirm("Start a new project? Unsaved changes will be lost.") ? null : reset())}>
              + New project
            </Button>
          )}
        </div>
      </header>

      <main className="max-w-[1500px] mx-auto px-6 py-10">
        {!job && <UploadView busy={busy} error={error} onSubmit={submit} />}
        {job && (job.status === "queued" || job.status === "running") && <ProcessingView job={job} />}
        {job?.status === "failed" && (
          <Card className="max-w-lg mx-auto p-8 text-center space-y-4">
            <h2 className="text-xl font-semibold">We couldn’t process this photo</h2>
            <Alert>{job.error}</Alert>
            <Button variant="primary" onClick={reset}>Try another photo</Button>
          </Card>
        )}
        {job && error && job.status !== "failed" && !finished && <div className="max-w-lg mx-auto mt-4"><Alert>{error}</Alert></div>}
        {finished && <Workspace job={finished} onSaved={setJob} />}
      </main>
      <SupplierProfile />
    </div>
  );
}
