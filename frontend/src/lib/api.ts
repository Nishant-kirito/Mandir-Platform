import type { components } from "./api-types";

export type Job = components["schemas"]["Job"];
export type JobCreated = components["schemas"]["JobCreated"];
export type JobResult = components["schemas"]["JobResult"];
export type JobStatus = components["schemas"]["JobStatus"];
export type MandirParameters = components["schemas"]["MandirParameters"];
export type DetectedPart = components["schemas"]["DetectedPart-Input"];
export type DetectedPartSummary = components["schemas"]["DetectedPartSummary"];
export type PartLabel = components["schemas"]["PartLabel"];
export type PartShape = components["schemas"]["PartShape"];
export type EditablePart = components["schemas"]["EditablePart"];
export type ModelGeometry = components["schemas"]["ModelGeometry"];
export type NestingRequest = components["schemas"]["NestingRequest"];
export type NestingResult = components["schemas"]["NestingResult"];
export type DesignParams = components["schemas"]["DesignParams-Output"];
export type DesignState = components["schemas"]["DesignState"];
export type PanelDesign = components["schemas"]["PanelDesign"];
export type Motif = components["schemas"]["Motif"];
export type MachineSettings = components["schemas"]["MachineSettings"];
export type CamResult = components["schemas"]["CamResult"];
export type Pattern = components["schemas"]["Pattern"];

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(`Cannot reach the production server at ${API_URL}.`, 0);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : Array.isArray(body?.detail)
          ? body.detail.map((d: { msg?: string }) => d.msg).join("; ")
          : response.statusText;
    throw new ApiError(detail, response.status);
  }
  return body as T;
}

export type JobPhotos = { fronts: File[]; side?: File | null; details?: File[] };

export function createJob(photos: JobPhotos, params: MandirParameters): Promise<JobCreated> {
  const form = new FormData();
  for (const f of photos.fronts) form.append("file", f);
  if (photos.side) form.append("side", photos.side);
  for (const d of photos.details ?? []) form.append("details", d);
  for (const [key, value] of Object.entries(params)) form.append(key, String(value));
  return request<JobCreated>("/jobs", { method: "POST", body: form });
}

export function getJob(id: string): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(id)}`);
}

function jsonInit(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function segmentPart(jobId: string, x: number, y: number): Promise<EditablePart> {
  return request<EditablePart>(`/jobs/${encodeURIComponent(jobId)}/parts/segment`, jsonInit("POST", { x, y }));
}

export function mergeParts(jobId: string, parts: DetectedPart[]): Promise<EditablePart> {
  return request<EditablePart>(`/jobs/${encodeURIComponent(jobId)}/parts/merge`, jsonInit("POST", { parts }));
}

export function splitPart(jobId: string, part: DetectedPart, line: [number, number][]): Promise<EditablePart[]> {
  return request<EditablePart[]>(`/jobs/${encodeURIComponent(jobId)}/parts/split`, jsonInit("POST", { part, line_px: line }));
}

export function generateToolpaths(jobId: string, nesting: Partial<NestingRequest>, machine: MachineSettings): Promise<CamResult> {
  return request<CamResult>(`/jobs/${encodeURIComponent(jobId)}/toolpaths`, jsonInit("POST", { nesting, machine }));
}

export function outlinePart(jobId: string, part: DetectedPart): Promise<EditablePart> {
  return request<EditablePart>(`/jobs/${encodeURIComponent(jobId)}/parts/outline`, jsonInit("POST", { part }));
}

export type PartsSave = { frame_px?: [number, number, number, number] | null; parameters?: MandirParameters | null; sync_design?: boolean };

export function updateParts(jobId: string, parts: DetectedPart[], extra: PartsSave = {}): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}/parts`, jsonInit("PUT", { parts, ...extra }));
}

export function getModel(jobId: string): Promise<ModelGeometry> {
  return request<ModelGeometry>(`/jobs/${encodeURIComponent(jobId)}/model`);
}

export function planNesting(jobId: string, req: Partial<NestingRequest>): Promise<NestingResult> {
  return request<NestingResult>(`/jobs/${encodeURIComponent(jobId)}/nesting`, jsonInit("POST", req));
}

export function getDesign(jobId: string): Promise<DesignState> {
  return request<DesignState>(`/jobs/${encodeURIComponent(jobId)}/design`);
}

export function updateDesign(jobId: string, params: DesignParams): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}/design`, jsonInit("PUT", { params }));
}

export function setSource(jobId: string, source: "design" | "trace"): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}/source`, jsonInit("PUT", { source }));
}

/** Sheet SVG for unsaved parameters (live preview). */
export async function previewDesign(jobId: string, params: DesignParams, units: "in" | "mm", signal?: AbortSignal): Promise<string> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/jobs/${encodeURIComponent(jobId)}/design/preview?units=${units}`, { ...jsonInit("POST", { params }), signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(`Cannot reach the production server at ${API_URL}.`, 0);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = Array.isArray(body?.detail) ? body.detail.map((d: { msg?: string }) => d.msg?.replace(/^Value error, /, "")).join("; ") : body?.detail;
    throw new ApiError(detail ?? response.statusText, response.status);
  }
  return response.text();
}

export function designSheetUrl(jobId: string, units: "in" | "mm", format: "svg" | "dxf", revision: number): string {
  return `${API_URL}/jobs/${encodeURIComponent(jobId)}/design/sheet?units=${units}&format=${format}&rev=${revision}`;
}

export function absoluteUrl(path: string): string {
  return `${API_URL}${path}`;
}

export type LibraryDesign = components["schemas"]["LibraryDesign"];

export function listLibraryDesigns(role: "back_panel" | "jaali_strip" | "arch" | "border", aspect?: number, signal?: AbortSignal): Promise<LibraryDesign[]> {
  const q = new URLSearchParams({ role, limit: "60" });
  if (aspect) q.set("aspect", aspect.toFixed(3));
  return request<LibraryDesign[]>(`/library/designs?${q}`, { signal });
}

export function libraryThumbnailUrl(id: string): string {
  return `${API_URL}/library/designs/${encodeURIComponent(id)}/thumbnail`;
}

export type ScoreReport = components["schemas"]["ScoreReport"];

export function getDesignReport(jobId: string): Promise<ScoreReport> {
  return request<ScoreReport>(`/jobs/${encodeURIComponent(jobId)}/design/report`);
}

export function designReportOverlayUrl(jobId: string, revision: number): string {
  return `${API_URL}/jobs/${encodeURIComponent(jobId)}/design/report/overlay?rev=${revision}`;
}

export function refitDesign(jobId: string): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}/design/refit`, { method: "POST" });
}
