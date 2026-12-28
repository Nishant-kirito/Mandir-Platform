"use client";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  absoluteUrl, ApiError, mergeParts, outlinePart, segmentPart, splitPart, updateParts,
  type DetectedPart, type EditablePart, type Job, type JobResult, type MandirParameters, type PartLabel, type PartShape,
} from "@/lib/api";
import { useUnits } from "@/lib/units";
import { validateParameters } from "@/lib/validation";
import { bounds, isAxisRect, svgPoints, type Box, type Pt } from "@/lib/geometry";
import { LABEL_COLOR, LABEL_TITLE, LABELS, SHAPES } from "@/lib/labels";
import { Alert, Button, Spinner, Toggle } from "./ui";

const HISTORY_LIMIT = 60;
const HANDLE_PX = 7;
const SNAP_PX = 8;
const ZOOMS = [1, 1.5, 2, 3, 4];

type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";
const HANDLES: Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
type Drag =
  | { kind: "move" | "box"; id: string; start: Pt; orig: Pt[]; box: Box; handle?: Handle; moved: boolean; base: EditablePart[] }
  | { kind: "vertex"; id: string; start: Pt; orig: Pt[]; index: number; moved: boolean; base: EditablePart[] }
  | { kind: "frame"; id: "frame"; start: Pt; orig: Pt[]; box: Box; handle: Handle; moved: boolean; base: EditablePart[] };

type Snapshot = { parts: EditablePart[]; frame: Box; params: MandirParameters };
/** select: pick & drag · add: click → AI outline · draw: freehand trace · split: drag a cut line across the selected part */
type Tool = "select" | "add" | "draw" | "split";
const boxOf = ([x0, y0, x1, y1]: number[]): Box => ({ minX: x0, minY: y0, maxX: x1, maxY: y1 });
const sameBox = (a: Box, b: Box) => a.minX === b.minX && a.minY === b.minY && a.maxX === b.maxX && a.maxY === b.maxY;

function toEditable(result: JobResult): EditablePart[] {
  return result.detected_parts.map(({ id, label, source, shape, polygon_px, traced_px, outline_px, fitted_shape, members }) => ({
    id, label, source, shape, polygon_px, traced_px, outline_px, fitted_shape, members,
  }));
}

function toDetected({ id, label, source, shape, polygon_px, traced_px, members }: EditablePart): DetectedPart {
  return { id, label, source, shape, polygon_px, traced_px, members };
}

/** Ramer–Douglas–Peucker: thins a hand-drawn stroke to the points that shape it. */
function simplify(pts: Pt[], eps: number): Pt[] {
  if (pts.length < 3) return pts;
  const [a, b] = [pts[0], pts[pts.length - 1]];
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  let worst = 0;
  let at = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.abs((b[0] - a[0]) * (a[1] - pts[i][1]) - (a[0] - pts[i][0]) * (b[1] - a[1])) / len;
    if (d > worst) [worst, at] = [d, i];
  }
  if (worst <= eps) return [a, b];
  return [...simplify(pts.slice(0, at + 1), eps).slice(0, -1), ...simplify(pts.slice(at), eps)];
}

/** RDP for a closed loop: start and end coincide, so split it at the point farthest from the start first. */
function simplifyLoop(pts: Pt[], eps: number): Pt[] {
  if (pts.length < 4) return pts;
  let far = 1;
  for (let i = 1; i < pts.length; i++) {
    if (Math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]) > Math.hypot(pts[far][0] - pts[0][0], pts[far][1] - pts[0][1])) far = i;
  }
  return [...simplify(pts.slice(0, far + 1), eps).slice(0, -1), ...simplify([...pts.slice(far), pts[0]], eps).slice(0, -1)];
}

const polyArea = (pts: Pt[]) => Math.abs(pts.reduce((s, [x, y], i) => s + x * pts[(i + 1) % pts.length][1] - pts[(i + 1) % pts.length][0] * y, 0)) / 2;
const newId = (prefix: string) => `${prefix}${Math.random().toString(16).slice(2, 10)}`;

const round = (pts: Pt[]): Pt[] => pts.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
const isTyping = (el: EventTarget | null) =>
  el instanceof HTMLElement && ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName);

/** Applies a hand-drawn outline: kept verbatim by the backend, with the original trace preserved for "reset". */
function withOutline(p: EditablePart, outline: Pt[]): EditablePart {
  const pts = round(outline);
  return {
    ...p,
    shape: "custom",
    polygon_px: pts,
    outline_px: pts,
    traced_px: p.traced_px ?? p.polygon_px,
    fitted_shape: isAxisRect(pts) ? "rectangle" : p.fitted_shape === "ellipse" ? "ellipse" : "freeform",
  };
}

function scaleToBox(points: Pt[], from: Box, to: Box): Pt[] {
  const sx = (to.maxX - to.minX) / Math.max(from.maxX - from.minX, 1e-6);
  const sy = (to.maxY - to.minY) / Math.max(from.maxY - from.minY, 1e-6);
  return points.map(([x, y]) => [to.minX + (x - from.minX) * sx, to.minY + (y - from.minY) * sy]);
}

function nearest(value: number, targets: number[], tol: number): number | null {
  let best: number | null = null;
  for (const t of targets) if (Math.abs(t - value) <= tol && (best === null || Math.abs(t - value) < Math.abs(best - value))) best = t;
  return best;
}

type Props = {
  job: Job & { result: JobResult };
  onSaved: (job: Job) => void;
  onDirtyChange: (dirty: boolean) => void;
};

export function PartEditor({ job, onSaved, onDirtyChange }: Props) {
  const { result } = job;
  const [parts, setParts] = useState<EditablePart[]>(() => toEditable(result));
  const [history, setHistory] = useState<Snapshot[]>([]);
  const initialFrame = useMemo(() => boxOf(result.calibration.subject_bbox_px), [result]);
  const [frame, setFrame] = useState<Box>(initialFrame);
  const [params, setParams] = useState<MandirParameters>(result.parameters);
  const [frameMode, setFrameMode] = useState(false);
  const [syncDesign, setSyncDesign] = useState(false);
  const { fmt, toUnit, toMm, suffix } = useUnits();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [category, setCategory] = useState<PartLabel | "all">("all");
  const [tool, setTool] = useState<Tool>("select");
  const addMode = tool !== "select"; // any creation tool: parts ignore the pointer
  const [stroke, setStroke] = useState<Pt[] | null>(null);
  const strokeRef = useRef<Pt[] | null>(null);
  const [showTrace, setShowTrace] = useState(false);
  const [showIgnored, setShowIgnored] = useState(true);
  const ignored = result.ignored_parts ?? [];
  const [dimBackground, setDimBackground] = useState(true);
  const [snap, setSnap] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [scale, setScale] = useState(1); // screen px per image px
  const [guides, setGuides] = useState<{ x: number | null; y: number | null }>({ x: null, y: null });
  const [working, setWorking] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);

  const { width: imgW, height: imgH } = result.image;
  // Live calibration: the frame maps onto the entered width × height.
  const mmX = params.width_mm / Math.max(frame.maxX - frame.minX, 1);
  const mmY = params.height_mm / Math.max(frame.maxY - frame.minY, 1);

  const reset = useCallback(() => {
    setParts(toEditable(result));
    setFrame(boxOf(result.calibration.subject_bbox_px));
    setParams(result.parameters);
    setHistory([]);
    setSelected(new Set());
  }, [result]);
  useEffect(reset, [reset]);

  const dirty = history.length > 0;
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  useLayoutEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const update = () => setScale(svg.getBoundingClientRect().width / imgW || 1);
    update();
    const ro = new ResizeObserver(update);
    ro.observe(svg);
    return () => ro.disconnect();
  }, [imgW, zoom]);

  // Human-friendly names: "Shelf 3", numbered in list order within each type.
  const names = useMemo(() => {
    const counters = new Map<string, number>();
    const total = new Map<string, number>();
    for (const p of parts) total.set(p.label, (total.get(p.label) ?? 0) + 1);
    const out = new Map<string, string>();
    for (const p of parts) {
      const n = (counters.get(p.label) ?? 0) + 1;
      counters.set(p.label, n);
      out.set(p.id, total.get(p.label)! > 1 ? `${LABEL_TITLE[p.label]} ${n}` : LABEL_TITLE[p.label]);
    }
    return out;
  }, [parts]);

  const counts = useMemo(() => {
    const c = new Map<PartLabel, number>();
    for (const p of parts) c.set(p.label, (c.get(p.label) ?? 0) + 1);
    return c;
  }, [parts]);

  useEffect(() => {
    if (category !== "all" && !counts.get(category)) setCategory("all");
  }, [category, counts]);

  const inCategory = (p: EditablePart) => category === "all" || p.label === category;
  const visible = parts.filter(inCategory);
  const selectedParts = parts.filter((p) => selected.has(p.id));
  const single = selectedParts.length === 1 ? selectedParts[0] : null;

  useEffect(() => {
    if (tool === "split" && !single) setTool("select");
  }, [tool, single]);

  const snapshot = useCallback((over: Partial<Snapshot> = {}): Snapshot => ({ parts, frame, params, ...over }), [parts, frame, params]);
  const push = useCallback((snap: Snapshot) => setHistory((h) => [...h.slice(-HISTORY_LIMIT + 1), snap]), []);

  const commit = useCallback(
    (next: EditablePart[], base: EditablePart[] = parts) => {
      push(snapshot({ parts: base }));
      setParts(next);
    },
    [parts, push, snapshot],
  );

  const commitParams = (next: MandirParameters) => {
    push(snapshot());
    setParams(next);
  };

  const undo = useCallback(() => {
    if (!history.length) return;
    const last = history[history.length - 1];
    setParts(last.parts);
    setFrame(last.frame);
    setParams(last.params);
    setHistory(history.slice(0, -1));
  }, [history]);

  const removeSelected = useCallback(() => {
    if (!selected.size) return;
    commit(parts.filter((p) => !selected.has(p.id)));
    setSelected(new Set());
  }, [commit, parts, selected]);

  const nudge = useCallback(
    (dx: number, dy: number) => {
      if (!single) return;
      commit(parts.map((p) => (p.id === single.id ? withOutline(p, p.outline_px.map(([x, y]) => [x + dx, y + dy])) : p)));
    },
    [commit, parts, single],
  );

  const select = (id: string, additive: boolean) =>
    setSelected((cur) => {
      if (!additive) return new Set([id]);
      const next = new Set(cur);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      const step = e.shiftKey ? 10 : 1;
      if ((e.key === "Delete" || e.key === "Backspace") && selected.size) {
        e.preventDefault();
        removeSelected();
      } else if (e.key === "Escape") {
        strokeRef.current = null;
        setStroke(null);
        setSelected(new Set());
        setTool("select");
        setFrameMode(false);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
      } else if (single && e.key.startsWith("Arrow")) {
        const d = ({ ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] } as Record<string, number[]>)[e.key];
        if (d) {
          e.preventDefault();
          nudge(d[0], d[1]);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [nudge, removeSelected, selected.size, single, undo]);

  const run = async (what: string, fn: () => Promise<void>) => {
    setWorking(what);
    setError(null);
    try {
      await fn();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : `Could not complete: ${what.toLowerCase()}.`);
    } finally {
      setWorking(null);
    }
  };

  const toImage = (e: { clientX: number; clientY: number }): Pt => {
    const svg = svgRef.current!;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    return [p.x, p.y];
  };

  // ---------- dragging ----------
  const snapTargets = (excludeId: string) => {
    const xs: number[] = [0, imgW];
    const ys: number[] = [0, imgH];
    for (const p of parts) {
      if (p.id === excludeId || p.label === "opening") continue;
      for (const [x, y] of p.outline_px) {
        xs.push(x);
        ys.push(y);
      }
    }
    return { xs, ys };
  };

  const beginDrag = (e: React.PointerEvent, d: Omit<Extract<Drag, { kind: "move" | "box" }>, "start" | "moved" | "base"> | Omit<Extract<Drag, { kind: "vertex" }>, "start" | "moved" | "base">) => {
    if (addMode) return;
    e.stopPropagation();
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    drag.current = { ...d, start: toImage(e), moved: false, base: parts } as Drag;
  };

  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (tool !== "draw" && tool !== "split") return;
    if (working) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    strokeRef.current = [toImage(e)];
    setStroke(strokeRef.current);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (strokeRef.current) {
      const p = toImage(e);
      const last = strokeRef.current[strokeRef.current.length - 1];
      if (Math.hypot(p[0] - last[0], p[1] - last[1]) * scale >= 2) {
        strokeRef.current = [...strokeRef.current, p];
        setStroke(strokeRef.current);
      }
      return;
    }
    const d = drag.current;
    if (!d) return;
    const [px, py] = toImage(e);
    let dx = px - d.start[0];
    let dy = py - d.start[1];
    if (!d.moved && Math.hypot(dx, dy) * scale < 3) return;
    d.moved = true;
    const tol = SNAP_PX / scale;
    const useSnap = snap && !e.altKey;
    const { xs, ys } = snapTargets(d.id);
    let gx: number | null = null;
    let gy: number | null = null;
    let outline: Pt[];

    if (d.kind === "frame") {
      const h = d.handle;
      const nb = { ...d.box };
      if (h.includes("w")) nb.minX += dx;
      if (h.includes("e")) nb.maxX += dx;
      if (h.includes("n")) nb.minY += dy;
      if (h.includes("s")) nb.maxY += dy;
      if (useSnap) {
        const all = snapTargets("");
        for (const edge of ["minX", "maxX"] as const) {
          if ((edge === "minX" && h.includes("w")) || (edge === "maxX" && h.includes("e"))) {
            const sv = nearest(nb[edge], all.xs, tol);
            if (sv !== null) [nb[edge], gx] = [sv, sv];
          }
        }
        for (const edge of ["minY", "maxY"] as const) {
          if ((edge === "minY" && h.includes("n")) || (edge === "maxY" && h.includes("s"))) {
            const sv = nearest(nb[edge], all.ys, tol);
            if (sv !== null) [nb[edge], gy] = [sv, sv];
          }
        }
      }
      nb.minX = Math.max(0, Math.min(nb.minX, nb.maxX - 10));
      nb.minY = Math.max(0, Math.min(nb.minY, nb.maxY - 10));
      nb.maxX = Math.min(imgW, Math.max(nb.maxX, nb.minX + 10));
      nb.maxY = Math.min(imgH, Math.max(nb.maxY, nb.minY + 10));
      setGuides({ x: gx, y: gy });
      setFrame({ minX: Math.round(nb.minX), minY: Math.round(nb.minY), maxX: Math.round(nb.maxX), maxY: Math.round(nb.maxY) });
      return;
    }
    if (d.kind === "vertex") {
      let [x, y] = d.orig[d.index];
      x += dx;
      y += dy;
      if (useSnap) {
        const sx = nearest(x, xs, tol);
        const sy = nearest(y, ys, tol);
        if (sx !== null) [x, gx] = [sx, sx];
        if (sy !== null) [y, gy] = [sy, sy];
      }
      outline = d.orig.map((p, i) => (i === d.index ? [x, y] : p));
    } else if (d.kind === "move") {
      if (useSnap) {
        for (const v of [d.box.minX + dx, d.box.maxX + dx]) {
          const s = nearest(v, xs, tol);
          if (s !== null) {
            dx += s - v;
            gx = s;
            break;
          }
        }
        for (const v of [d.box.minY + dy, d.box.maxY + dy]) {
          const s = nearest(v, ys, tol);
          if (s !== null) {
            dy += s - v;
            gy = s;
            break;
          }
        }
      }
      outline = d.orig.map(([x, y]) => [x + dx, y + dy]);
    } else {
      const h = d.handle!;
      const nb = { ...d.box };
      if (h.includes("w")) nb.minX += dx;
      if (h.includes("e")) nb.maxX += dx;
      if (h.includes("n")) nb.minY += dy;
      if (h.includes("s")) nb.maxY += dy;
      if (useSnap) {
        const edgesX = [...(h.includes("w") ? (["minX"] as const) : []), ...(h.includes("e") ? (["maxX"] as const) : [])];
        const edgesY = [...(h.includes("n") ? (["minY"] as const) : []), ...(h.includes("s") ? (["maxY"] as const) : [])];
        for (const edge of edgesX) {
          const s = nearest(nb[edge], xs, tol);
          if (s !== null) [nb[edge], gx] = [s, s];
        }
        for (const edge of edgesY) {
          const s = nearest(nb[edge], ys, tol);
          if (s !== null) [nb[edge], gy] = [s, s];
        }
      }
      const min = 2;
      if (nb.maxX - nb.minX < min) {
        if (h.includes("w")) nb.minX = nb.maxX - min;
        else nb.maxX = nb.minX + min;
      }
      if (nb.maxY - nb.minY < min) {
        if (h.includes("n")) nb.minY = nb.maxY - min;
        else nb.maxY = nb.minY + min;
      }
      outline = scaleToBox(d.orig, d.box, nb);
    }
    setGuides({ x: gx, y: gy });
    setParts(d.base.map((p) => (p.id === d.id ? withOutline(p, outline) : p)));
  };

  const finishStroke = () => {
    const pts = strokeRef.current;
    strokeRef.current = null;
    setStroke(null);
    if (!pts || pts.length < 2) return;
    const line = round(simplify(pts, 1.2 / scale));
    if (tool === "draw") {
      const loop = round(simplifyLoop(pts, 1.2 / scale));
      const outline = loop.length > 2000 ? loop.filter((_, i) => i % Math.ceil(loop.length / 2000) === 0) : loop;
      if (outline.length < 3 || polyArea(outline) * scale * scale < 150) {
        setError("Draw all the way around the missing part (a closed loop).");
        return;
      }
      const label: PartLabel = category === "all" ? "panel" : category;
      run("Cleaning up the outline", async () => {
        const part = await outlinePart(job.id, { id: newId("d"), label, source: "user", shape: "auto", polygon_px: outline });
        commit([...parts, part]);
        setSelected(new Set([part.id]));
        setTool("select");
      });
    } else if (tool === "split" && single) {
      run("Splitting", async () => {
        const pieces = await splitPart(job.id, toDetected(single), line);
        const at = parts.findIndex((p) => p.id === single.id);
        const next = parts.filter((p) => p.id !== single.id);
        next.splice(at, 0, ...pieces);
        commit(next);
        setSelected(new Set(pieces.map((p) => p.id)));
        setTool("select");
      });
    }
  };

  const endDrag = () => {
    if (strokeRef.current) {
      finishStroke();
      return;
    }
    const d = drag.current;
    drag.current = null;
    setGuides({ x: null, y: null });
    if (d?.moved) push(snapshot(d.kind === "frame" ? { frame: d.box } : { parts: d.base }));
  };

  // ---------- actions ----------
  const handleCanvasClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (frameMode) return;
    if (tool !== "add") {
      if (tool === "select") setSelected(new Set());
      return;
    }
    if (working) return;
    const [x, y] = toImage(e).map(Math.round);
    run("Outlining part", async () => {
      const part = await segmentPart(job.id, x, y);
      commit([...parts, part]);
      setSelected(new Set([part.id]));
      setTool("select");
      setCategory("all");
    });
  };

  const group = () =>
    run("Grouping", async () => {
      const merged = await mergeParts(job.id, selectedParts.map(toDetected));
      const at = parts.findIndex((p) => selected.has(p.id));
      const rest = parts.filter((p) => !selected.has(p.id));
      rest.splice(Math.min(at, rest.length), 0, merged);
      commit(rest);
      setSelected(new Set([merged.id]));
    });

  const ungroup = (part: EditablePart) =>
    run("Ungrouping", async () => {
      const taken = new Set(parts.filter((p) => p.id !== part.id).map((p) => p.id));
      const restored = await Promise.all(
        (part.members ?? []).map((m) => outlinePart(job.id, { ...m, id: taken.has(m.id) ? newId("u") : m.id })),
      );
      const at = parts.findIndex((p) => p.id === part.id);
      const next = parts.filter((p) => p.id !== part.id);
      next.splice(at, 0, ...restored);
      commit(next);
      setSelected(new Set(restored.map((p) => p.id)));
    });

  const relabel = (label: PartLabel) => commit(parts.map((p) => (selected.has(p.id) ? { ...p, label } : p)));

  const reshape = (part: EditablePart, shape: PartShape) => {
    if (shape === "custom") return;
    run("Fitting shape", async () => {
      const source: DetectedPart = { ...toDetected(part), shape, polygon_px: part.traced_px ?? part.polygon_px, traced_px: null };
      const updated = await outlinePart(job.id, source);
      commit(parts.map((p) => (p.id === part.id ? updated : p)));
    });
  };

  const setSize = (part: EditablePart, axis: "w" | "h", mm: number) => {
    const b = bounds(part.outline_px);
    const current = axis === "w" ? (b.maxX - b.minX) * mmX : (b.maxY - b.minY) * mmY;
    if (!Number.isFinite(mm) || mm <= 0 || Math.round(mm) === Math.round(current)) return;
    const nb = { ...b };
    if (axis === "w") nb.maxX = b.minX + mm / mmX;
    else nb.maxY = b.minY + mm / mmY;
    commit(parts.map((p) => (p.id === part.id ? withOutline(p, scaleToBox(p.outline_px, b, nb)) : p)));
  };

  const frameChanged = !sameBox(frame, initialFrame);
  const paramsChanged = JSON.stringify(params) !== JSON.stringify(result.parameters);
  const paramErrors = validateParameters(params);
  const save = () =>
    run("Saving", async () =>
      onSaved(
        await updateParts(job.id, parts.map(toDetected), {
          frame_px: frameChanged ? [frame.minX, frame.minY, frame.maxX, frame.maxY] : null,
          parameters: paramsChanged ? params : null,
          sync_design: result.source === "design" && syncDesign,
        }),
      ),
    );

  const sizeMm = (p: EditablePart) => {
    const b = bounds(p.outline_px);
    return [(b.maxX - b.minX) * mmX, (b.maxY - b.minY) * mmY];
  };

  // ---------- render ----------
  const r = HANDLE_PX / scale;
  const selBox = single ? bounds(single.outline_px) : null;
  const useVertices = single ? single.outline_px.length <= 12 && !isAxisRect(single.outline_px) : false;
  const handlePos = (b: Box, h: Handle): Pt => [
    h.includes("w") ? b.minX : h.includes("e") ? b.maxX : (b.minX + b.maxX) / 2,
    h.includes("n") ? b.minY : h.includes("s") ? b.maxY : (b.minY + b.maxY) / 2,
  ];
  const cursor: Record<Handle, string> = {
    nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
  };
  const categories = [
    { value: "all" as const, title: "All parts", color: "#0f172a", n: parts.length },
    ...LABELS.filter((l) => counts.get(l.value)).map((l) => ({ value: l.value, title: l.plural, color: l.color, n: counts.get(l.value)! })),
  ];

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[190px_minmax(0,1fr)_300px] gap-5">
      <nav aria-label="Part types" role="tablist" className="flex xl:flex-col gap-1 overflow-x-auto">
        {categories.map((c) => (
          <button
            key={c.value}
            type="button"
            role="tab"
            aria-selected={category === c.value}
            onClick={() => {
              setCategory(c.value);
              setSelected(new Set());
            }}
            className={`flex items-center gap-2 rounded-lg px-3 py-2 text-sm whitespace-nowrap text-left transition ${
              category === c.value ? "bg-amber-50 text-amber-800 font-medium ring-1 ring-amber-200" : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: c.color }} />
            <span className="flex-1">{c.title}</span>
            <span className="text-xs text-slate-400">{c.n}</span>
          </button>
        ))}
      </nav>

      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2 mb-3">
          <Button variant={tool === "add" ? "primary" : "secondary"} size="sm" onClick={() => { setTool((t) => (t === "add" ? "select" : "add")); setFrameMode(false); }}>
            {tool === "add" ? "Click the missing part… (Esc)" : "+ Add missing part"}
          </Button>
          <Button
            variant={tool === "draw" ? "primary" : "secondary"}
            size="sm"
            title="Trace a part by hand: drag around it"
            onClick={() => { setTool((t) => (t === "draw" ? "select" : "draw")); setFrameMode(false); }}
          >
            {tool === "draw" ? "Drawing… (Esc)" : "✎ Draw part"}
          </Button>
          <Button
            variant={frameMode ? "primary" : "secondary"}
            size="sm"
            onClick={() => {
              setFrameMode((m) => !m);
              setTool("select");
              setSelected(new Set());
            }}
          >
            {frameMode ? "Done with frame" : "⬚ Mandir frame"}
          </Button>
          <div className="flex items-center rounded-lg border border-slate-300 bg-white shadow-sm">
            <button type="button" aria-label="Zoom out" className="px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-50 disabled:opacity-30" disabled={zoom === ZOOMS[0]} onClick={() => setZoom(ZOOMS[Math.max(0, ZOOMS.indexOf(zoom) - 1)])}>−</button>
            <button type="button" title="Fit to screen" className="px-2 py-1.5 text-xs text-slate-600 w-14 border-x border-slate-200 hover:bg-slate-50" onClick={() => setZoom(1)}>{Math.round(zoom * 100)}%</button>
            <button type="button" aria-label="Zoom in" className="px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-50 disabled:opacity-30" disabled={zoom === ZOOMS[ZOOMS.length - 1]} onClick={() => setZoom(ZOOMS[Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + 1)])}>+</button>
          </div>
          <Button size="sm" variant="ghost" disabled={!dirty || !!working} onClick={undo}>↶ Undo</Button>
          <span className="flex-1" />
          <Toggle checked={snap} onChange={setSnap} label="Snap to edges" />
          <Toggle checked={showTrace} onChange={setShowTrace} label="Show detected trace" />
          {ignored.length > 0 && <Toggle checked={showIgnored} onChange={setShowIgnored} label={`Show ignored shapes (${ignored.length})`} />}
          {result.silhouette_px && <Toggle checked={dimBackground} onChange={setDimBackground} label="Dim background" />}
        </div>

        {error && <div className="mb-3"><Alert>{error}</Alert></div>}
        {tool === "draw" && (
          <div className="mb-3">
            <Alert tone="info">
              Drag around the missing part, ending near where you started. Rough is fine — it is cleaned up into straight edges, arcs or
              a rectangle; zoom in for detail. New parts are added as {category === "all" ? "Panel" : LABEL_TITLE[category]}; change the type after.
            </Alert>
          </div>
        )}
        {tool === "split" && single && (
          <div className="mb-3">
            <Alert tone="info">Drag a line across <b>{names.get(single.id)}</b> where it should be cut. It can bend; it only needs to cross the part.</Alert>
          </div>
        )}
        {frameMode && (
          <div className="mb-3">
            <Alert tone="info">
              Drag the yellow handles to the outer edges of the mandir that your size refers to ({fmt(params.width_mm)} wide ×{" "}
              {fmt(params.height_mm)} high). Leave out walls and curtains; if the photo cuts off the bottom, set the height to what is
              visible.
            </Alert>
          </div>
        )}

        {/* Padding keeps handles on the photo's edges clear of the scrollbar and reachable. */}
        <div className="relative rounded-xl border border-slate-200 bg-slate-100 overflow-auto max-h-[72vh] p-4">
          <div className="relative select-none" style={{ width: `${zoom * 100}%` }}>
            <img src={absoluteUrl(result.image.url)} alt="Uploaded mandir photograph" className="block w-full h-auto" draggable={false} />
            <svg
              ref={svgRef}
              data-testid="part-overlay"
              viewBox={`0 0 ${imgW} ${imgH}`}
              className={`absolute inset-0 w-full h-full touch-none overflow-visible ${addMode ? "cursor-crosshair" : ""}`}
              onClick={handleCanvasClick}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={endDrag}
              onPointerCancel={endDrag}
            >
              {dimBackground && result.silhouette_px && (
                <path
                  data-testid="background-dim"
                  d={`M0,0 H${imgW} V${imgH} H0 Z M${result.silhouette_px.map(([x, y]) => `${x},${y}`).join(" L")} Z`}
                  fill="#0f172a"
                  fillOpacity={0.55}
                  fillRule="evenodd"
                  pointerEvents="none"
                />
              )}
              {showIgnored && ignored.map((ig, i) => (
                <polygon key={`ignored-${i}`} points={svgPoints(ig.polygon_px)} fill="#94a3b8" fillOpacity={0.18} stroke="#475569" strokeWidth={1.5}
                  strokeDasharray="5 3" vectorEffect="non-scaling-stroke" pointerEvents="none">
                  <title>{`Ignored: ${ig.reason}`}</title>
                </polygon>
              ))}
              {parts.map((p) => {
                const isSel = selected.has(p.id);
                const active = inCategory(p);
                return (
                  <g key={p.id} opacity={active ? 1 : 0.2}>
                    {showTrace && (
                      <polygon points={svgPoints(p.traced_px ?? p.polygon_px)} fill="none" stroke="#0f172a" strokeWidth={1} strokeDasharray="3 3" vectorEffect="non-scaling-stroke" pointerEvents="none" />
                    )}
                    <polygon
                      data-part-id={p.id}
                      points={svgPoints(p.outline_px)}
                      fill={LABEL_COLOR[p.label]}
                      fillOpacity={isSel ? 0.35 : 0.12}
                      stroke={LABEL_COLOR[p.label]}
                      strokeWidth={isSel ? 2.5 : 1.5}
                      strokeDasharray={p.label === "opening" ? "6 4" : undefined}
                      vectorEffect="non-scaling-stroke"
                      pointerEvents={addMode || frameMode || !active ? "none" : "all"}
                      className={isSel && selected.size === 1 ? "cursor-move" : "cursor-pointer"}
                      onClick={(e) => {
                        e.stopPropagation();
                        select(p.id, e.shiftKey || e.metaKey || e.ctrlKey);
                      }}
                      onPointerDown={(e) => {
                        if (isSel && selected.size === 1 && !(e.shiftKey || e.metaKey || e.ctrlKey)) {
                          beginDrag(e, { kind: "move", id: p.id, orig: p.outline_px as Pt[], box: bounds(p.outline_px) });
                        }
                      }}
                    />
                  </g>
                );
              })}

              {guides.x !== null && <line x1={guides.x} x2={guides.x} y1={0} y2={imgH} stroke="#f59e0b" strokeWidth={1} vectorEffect="non-scaling-stroke" strokeDasharray="4 3" pointerEvents="none" />}
              {guides.y !== null && <line y1={guides.y} y2={guides.y} x1={0} x2={imgW} stroke="#f59e0b" strokeWidth={1} vectorEffect="non-scaling-stroke" strokeDasharray="4 3" pointerEvents="none" />}

              <g data-testid="frame" pointerEvents={frameMode ? "all" : "none"}>
                <rect
                  x={frame.minX}
                  y={frame.minY}
                  width={frame.maxX - frame.minX}
                  height={frame.maxY - frame.minY}
                  fill="none"
                  stroke="#facc15"
                  strokeWidth={frameMode ? 2.5 : 1.5}
                  strokeDasharray="10 6"
                  vectorEffect="non-scaling-stroke"
                  opacity={frameMode ? 1 : 0.7}
                />
                {frameMode &&
                  HANDLES.map((h) => {
                    const [x, y] = handlePos(frame, h);
                    return (
                      <rect
                        key={h}
                        data-frame-handle={h}
                        x={x - r * 1.2}
                        y={y - r * 1.2}
                        width={2.4 * r}
                        height={2.4 * r}
                        fill="#facc15"
                        stroke="#854d0e"
                        strokeWidth={1.5}
                        vectorEffect="non-scaling-stroke"
                        style={{ cursor: cursor[h] }}
                        onClick={(e) => e.stopPropagation()}
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                          drag.current = { kind: "frame", id: "frame", start: toImage(e), orig: [], box: frame, handle: h, moved: false, base: parts };
                        }}
                      />
                    );
                  })}
              </g>

              {tool === "split" && single && (
                <polygon points={svgPoints(single.outline_px)} fill={LABEL_COLOR[single.label]} fillOpacity={0.25} stroke={LABEL_COLOR[single.label]} strokeWidth={2.5} vectorEffect="non-scaling-stroke" pointerEvents="none" />
              )}
              {stroke && (
                <polyline
                  data-testid="stroke"
                  points={svgPoints(stroke)}
                  fill={tool === "draw" ? "#f59e0b" : "none"}
                  fillOpacity={0.15}
                  stroke={tool === "split" ? "#e11d48" : "#d97706"}
                  strokeWidth={2.5}
                  strokeDasharray={tool === "split" ? "6 4" : undefined}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                  pointerEvents="none"
                />
              )}

              {single && !addMode && !frameMode && selBox && (
                <g data-testid="handles">
                  {useVertices
                    ? single.outline_px.map(([x, y], i) => (
                        <circle
                          key={i}
                          data-handle={`v${i}`}
                          cx={x}
                          cy={y}
                          r={r}
                          fill="#fff"
                          stroke="#d97706"
                          strokeWidth={2}
                          vectorEffect="non-scaling-stroke"
                          style={{ cursor: "grab" }}
                          onClick={(e) => e.stopPropagation()}
                          onPointerDown={(e) => beginDrag(e, { kind: "vertex", id: single.id, orig: single.outline_px as Pt[], index: i })}
                        />
                      ))
                    : HANDLES.map((h) => {
                        const [x, y] = handlePos(selBox, h);
                        return (
                          <rect
                            key={h}
                            data-handle={h}
                            x={x - r}
                            y={y - r}
                            width={2 * r}
                            height={2 * r}
                            rx={r / 3}
                            fill="#fff"
                            stroke="#d97706"
                            strokeWidth={2}
                            vectorEffect="non-scaling-stroke"
                            style={{ cursor: cursor[h] }}
                            onClick={(e) => e.stopPropagation()}
                            onPointerDown={(e) => beginDrag(e, { kind: "box", id: single.id, orig: single.outline_px as Pt[], box: selBox, handle: h })}
                          />
                        );
                      })}
                </g>
              )}
            </svg>
          </div>
          {working && working !== "Saving" && (
            <div className="absolute inset-0 bg-white/50 flex items-center justify-center gap-2 text-sm text-slate-700">
              <Spinner /> {working}…
            </div>
          )}
        </div>
        <p className="text-xs text-slate-500 mt-2">
          Click a part to select it · drag to move · drag the handles to match the photo (hold <kbd>Alt</kbd> to skip snapping) ·
          arrow keys nudge (<kbd>Shift</kbd> ×10) · <kbd>Shift</kbd>-click selects several · <kbd>Delete</kbd> removes · <kbd>⌘Z</kbd> undoes ·
          <b>✎ Draw part</b> traces a missed part by hand · <b>✂ Split</b> cuts the selected part along a line · grouped parts can be ungrouped
        </p>
      </div>

      <aside className="space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4" data-testid="inspector">
          {selectedParts.length === 0 && (
            <div className="text-sm text-slate-500">
              <p className="font-medium text-slate-700 mb-1">Nothing selected</p>
              Pick a part on the photo or in the list to adjust it. Wrongly detected? Select it and press <b>Remove</b>.
            </div>
          )}
          {single && (
            <div className="space-y-3 text-sm">
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full" style={{ background: LABEL_COLOR[single.label] }} />
                <p className="font-semibold text-slate-900">{names.get(single.id)}</p>
                {single.shape === "custom" && (
                  <span className="ml-auto text-[10px] uppercase tracking-wide bg-amber-100 text-amber-800 rounded px-1.5 py-0.5">Adjusted</span>
                )}
              </div>
              <label className="block">
                <span className="text-xs text-slate-500">Part type</span>
                <select aria-label="Part type" value={single.label} onChange={(e) => relabel(e.target.value as PartLabel)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 bg-white">
                  {LABELS.map((l) => <option key={l.value} value={l.value}>{l.title}</option>)}
                </select>
              </label>
              <div className="grid grid-cols-2 gap-2">
                {(["w", "h"] as const).map((axis, i) => (
                  <label key={axis} className="block">
                    <span className="text-xs text-slate-500">{axis === "w" ? "Width" : "Height"} ({suffix})</span>
                    <input
                      key={`${single.id}-${axis}-${Math.round(sizeMm(single)[i])}-${suffix}`}
                      aria-label={axis === "w" ? "Width" : "Height"}
                      type="number"
                      step="any"
                      defaultValue={toUnit(sizeMm(single)[i])}
                      onBlur={(e) => setSize(single, axis, toMm(e.target.valueAsNumber))}
                      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
                      className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5"
                    />
                  </label>
                ))}
              </div>
              <label className="block">
                <span className="text-xs text-slate-500">Shape</span>
                <select aria-label="Shape" value={single.shape ?? "auto"} disabled={!!working} onChange={(e) => reshape(single, e.target.value as PartShape)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 bg-white">
                  {SHAPES.filter((s) => s.value !== "custom" || single.shape === "custom").map((s) => <option key={s.value} value={s.value}>{s.title}</option>)}
                </select>
              </label>
              <div className="flex gap-2">
                <Button size="sm" variant={tool === "split" ? "primary" : "secondary"} className="flex-1" disabled={!!working} onClick={() => setTool((t) => (t === "split" ? "select" : "split"))}>
                  {tool === "split" ? "Cancel split" : "✂ Split"}
                </Button>
                {!!single.members?.length && (
                  <Button size="sm" className="flex-1" disabled={!!working} onClick={() => ungroup(single)}>Ungroup ({single.members.length})</Button>
                )}
              </div>
              <div className="flex gap-2">
                {single.shape === "custom" && <Button size="sm" className="flex-1" onClick={() => reshape(single, "auto")}>Reset outline</Button>}
                <Button size="sm" variant="danger" className="flex-1" onClick={removeSelected}>Remove</Button>
              </div>
            </div>
          )}
          {selectedParts.length > 1 && (
            <div className="space-y-3 text-sm">
              <p className="font-semibold text-slate-900">{selectedParts.length} parts selected</p>
              <Button variant="primary" size="sm" className="w-full" disabled={!!working} onClick={group}>Group into one part</Button>
              <select aria-label="Change type of selected parts" value="" onChange={(e) => e.target.value && relabel(e.target.value as PartLabel)} className="w-full rounded-lg border border-slate-300 px-2 py-1.5 bg-white">
                <option value="">Change type to…</option>
                {LABELS.map((l) => <option key={l.value} value={l.value}>{l.title}</option>)}
              </select>
              <Button size="sm" variant="danger" className="w-full" onClick={removeSelected}>Remove {selectedParts.length} parts</Button>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-100 text-xs font-medium text-slate-500 uppercase tracking-wide">
            {category === "all" ? "All parts" : LABELS.find((l) => l.value === category)?.plural} · {visible.length}
          </div>
          <ul className="max-h-[40vh] overflow-y-auto divide-y divide-slate-100">
            {visible.map((p) => {
              const [w, h] = sizeMm(p);
              return (
                <li
                  key={p.id}
                  data-testid={`part-row-${p.id}`}
                  onClick={(e) => select(p.id, e.shiftKey || e.metaKey || e.ctrlKey)}
                  className={`flex items-center gap-2.5 px-4 py-2 text-sm cursor-pointer ${selected.has(p.id) ? "bg-amber-50" : "hover:bg-slate-50"}`}
                >
                  <input type="checkbox" aria-label={`Select ${names.get(p.id)}`} className="accent-amber-600" checked={selected.has(p.id)} onClick={(e) => e.stopPropagation()} onChange={() => select(p.id, true)} />
                  <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: LABEL_COLOR[p.label] }} />
                  <span className="flex-1 text-slate-800 truncate">{names.get(p.id)}</span>
                  <span className="text-xs text-slate-400 tabular-nums">{fmt(w).replace(" mm", "")} × {fmt(h)}</span>
                  <button
                    type="button"
                    aria-label={`Remove ${names.get(p.id)}`}
                    className="text-slate-300 hover:text-rose-500 px-1"
                    onClick={(e) => {
                      e.stopPropagation();
                      commit(parts.filter((q) => q.id !== p.id));
                      setSelected((cur) => new Set(Array.from(cur).filter((id) => id !== p.id)));
                    }}
                  >
                    ✕
                  </button>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3" data-testid="project-size">
          <p className="text-sm font-semibold text-slate-900">Project size</p>
          <div className="grid grid-cols-2 gap-2">
            {([
              ["width_mm", "Width"],
              ["height_mm", "Height"],
              ["depth_mm", "Depth"],
              ["material_thickness", "Board"],
            ] as const).map(([key, label]) => (
              <label key={key} className="block">
                <span className="text-xs text-slate-500">{label} ({suffix})</span>
                <input
                  key={`${key}-${params[key]}-${suffix}`}
                  aria-label={`Project ${label.toLowerCase()}`}
                  type="number"
                  step="any"
                  defaultValue={toUnit(params[key])}
                  onBlur={(e) => {
                    const mm = toMm(e.target.valueAsNumber);
                    if (Number.isFinite(mm) && Math.abs(mm - params[key]) > 0.05) commitParams({ ...params, [key]: mm });
                  }}
                  onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm"
                />
              </label>
            ))}
          </div>
          {result.depth_estimate_mm && Math.abs(result.depth_estimate_mm - params.depth_mm) > 5 && (
            <button
              type="button"
              onClick={() => commitParams({ ...params, depth_mm: result.depth_estimate_mm! })}
              className="w-full text-left text-xs rounded-lg bg-sky-50 border border-sky-200 text-sky-800 px-2.5 py-2 hover:bg-sky-100"
            >
              Side photo suggests a depth of <b>{fmt(result.depth_estimate_mm)}</b> — use it
            </button>
          )}
          {paramErrors.length > 0 && <Alert>{paramErrors[0]}</Alert>}
        </div>

        {ignored.length > 0 && (
          <div className="rounded-xl border border-slate-200 bg-white p-4" data-testid="ignored-parts">
            <p className="text-sm font-semibold text-slate-900">Traced but left out ({ignored.length})</p>
            <p className="text-xs text-slate-500 mb-2">Dashed grey on the photo. If one is a real part, draw or click it to add it back.</p>
            <ul className="text-xs text-slate-600 space-y-1 max-h-40 overflow-y-auto">
              {Object.entries(ignored.reduce<Record<string, number>>((acc, ig) => ({ ...acc, [ig.reason]: (acc[ig.reason] ?? 0) + 1 }), {})).map(([reason, n]) => (
                <li key={reason} className="flex gap-2"><span className="tabular-nums font-medium text-slate-800">{n}×</span><span>{reason}</span></li>
              ))}
            </ul>
          </div>
        )}

        <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-2">
          <p className="text-sm text-slate-600">
            {dirty ? <span className="text-amber-700 font-medium">You have unsaved changes.</span> : "All changes saved."}{" "}
            {result.source === "design"
              ? "Outputs are built from the Design. Pillar widths and drawer / shelf counts can follow your parts; crown, figures, carving and jaali inserts always do."
              : "Saving updates the DXF, 2D drawing and 3D preview."}
          </p>
          {result.source === "design" && (
            <label className="flex items-center gap-2 text-sm text-slate-700">
              <input type="checkbox" checked={syncDesign} onChange={(e) => setSyncDesign(e.target.checked)} />
              Update pillar widths and drawer / shelf counts from the part types I edited
            </label>
          )}
          <div className="flex gap-2">
            <Button size="sm" className="flex-1" disabled={!dirty || !!working} onClick={reset}>Discard</Button>
            <Button variant="primary" size="sm" className="flex-1" disabled={!dirty || !!working || paramErrors.length > 0} onClick={save}>
              {working === "Saving" ? "Saving…" : "Save changes"}
            </Button>
          </div>
        </div>
      </aside>
    </div>
  );
}
