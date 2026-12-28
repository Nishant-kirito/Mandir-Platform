"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ModelGeometry } from "@/lib/api";
import { bounds, LAYOUT_GAP_MM, svgPoints, type Pt } from "@/lib/geometry";
import { LABEL_COLOR, LABEL_TITLE } from "@/lib/labels";
import { useUnits } from "@/lib/units";
import { Button, Toggle } from "./ui";

type Item = { key: string; name: string; outline: Pt[]; color: string; w: number; h: number };

export function Drawing2D({ model }: { model: ModelGeometry }) {
  const { width_mm: W, height_mm: H, material_thickness: T } = model.parameters;
  const [view, setView] = useState<"elevation" | "sheet">("elevation");
  const [layers, setLayers] = useState({ cut: true, jaali: true, carving: true, labels: false, dims: true });
  const { fmt } = useUnits();
  const [hover, setHover] = useState<Item | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<[number, number]>([0, 0]);
  const dragRef = useRef<{ x: number; y: number; pan: [number, number] } | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const items = useMemo<Item[]>(() => {
    // Doors swing open in 3D and are drawn flat on the design sheet; closed, they would hide the elevation.
    const front = model.front_parts.filter((p) => p.label !== "door").map((p) => {
      const b = bounds(p.outline_mm);
      return {
        key: p.id,
        name: p.name.replace(/_[^_]+$/, "").replaceAll("_", " "),
        outline: p.outline_mm as Pt[],
        color: LABEL_COLOR[p.label],
        w: b.maxX - b.minX,
        h: b.maxY - b.minY,
      };
    });
    if (view === "elevation") return front;
    let x = W + LAYOUT_GAP_MM;
    const sheet = model.structural_parts.map((s) => {
      const outline: Pt[] = [[x, 0], [x + s.width_mm, 0], [x + s.width_mm, s.height_mm], [x, s.height_mm]];
      x += s.width_mm + LAYOUT_GAP_MM;
      return { key: s.name, name: s.name.replaceAll("_", " "), outline, color: "#475569", w: s.width_mm, h: s.height_mm };
    });
    return [...front, ...sheet];
  }, [model, view, W]);

  const extent = useMemo(() => {
    const b = bounds(items.flatMap((i) => i.outline).concat([[0, 0], [W, H]]));
    const m = Math.max(b.maxX - b.minX, b.maxY - b.minY) * 0.08;
    return { x: b.minX - m, y: b.minY - m, w: b.maxX - b.minX + 2 * m, h: b.maxY - b.minY + 2 * m, top: b.maxY + m };
  }, [items, W, H]);

  // Model y is up; SVG y is down.
  const flip = (pts: Pt[]): Pt[] => pts.map(([x, y]) => [x, extent.top - y + extent.y]);
  const vw = extent.w / zoom;
  const vh = extent.h / zoom;
  const vx = extent.x + (extent.w - vw) / 2 + pan[0];
  const vy = extent.y + (extent.h - vh) / 2 + pan[1];
  const stroke = extent.w / 900;
  const fy = (y: number) => extent.top - y + extent.y;

  const zoomBy = (f: number) => setZoom((z) => Math.min(12, Math.max(1, z * f)));

  // Native non-passive listener so wheel-zooming the drawing doesn't also scroll the page.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      setZoom((z) => Math.min(12, Math.max(1, z * (e.deltaY < 0 ? 1.15 : 1 / 1.15))));
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, []);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <div className="inline-flex rounded-lg border border-slate-300 bg-white p-0.5 shadow-sm">
          {(["elevation", "sheet"] as const).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => {
                setView(v);
                setZoom(1);
                setPan([0, 0]);
              }}
              className={`px-3 py-1.5 text-sm rounded-md ${view === v ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-50"}`}
            >
              {v === "elevation" ? "Front elevation" : "Full cut sheet"}
            </button>
          ))}
        </div>
        <Toggle checked={layers.cut} onChange={(v) => setLayers((l) => ({ ...l, cut: v }))} label="Cut lines" />
        <Toggle checked={layers.jaali} onChange={(v) => setLayers((l) => ({ ...l, jaali: v }))} label="Jaali (cut)" />
        <Toggle checked={layers.carving} onChange={(v) => setLayers((l) => ({ ...l, carving: v }))} label="Carving" />
        <Toggle checked={layers.dims} onChange={(v) => setLayers((l) => ({ ...l, dims: v }))} label="Dimensions" />
        <Toggle checked={layers.labels} onChange={(v) => setLayers((l) => ({ ...l, labels: v }))} label="Part names" />
        <span className="flex-1" />
        <Button size="sm" onClick={() => zoomBy(1 / 1.4)}>−</Button>
        <Button size="sm" onClick={() => { setZoom(1); setPan([0, 0]); }}>Fit</Button>
        <Button size="sm" onClick={() => zoomBy(1.4)}>+</Button>
      </div>

      <div className="relative rounded-xl border border-slate-200 bg-white overflow-hidden">
        <svg
          ref={svgRef}
          data-testid="drawing-2d"
          viewBox={`${vx} ${vy} ${vw} ${vh}`}
          className="w-full h-[68vh] cursor-grab active:cursor-grabbing touch-none"
          onPointerDown={(e) => {
            (e.currentTarget as Element).setPointerCapture(e.pointerId);
            dragRef.current = { x: e.clientX, y: e.clientY, pan };
          }}
          onPointerMove={(e) => {
            const d = dragRef.current;
            if (!d || !svgRef.current) return;
            const k = vw / svgRef.current.getBoundingClientRect().width;
            setPan([d.pan[0] - (e.clientX - d.x) * k, d.pan[1] - (e.clientY - d.y) * k]);
          }}
          onPointerUp={() => (dragRef.current = null)}
        >
          <defs>
            <pattern id="grid" width={100} height={100} patternUnits="userSpaceOnUse">
              <path d="M 100 0 L 0 0 0 100" fill="none" stroke="#f1f5f9" strokeWidth={stroke} />
            </pattern>
          </defs>
          <rect x={extent.x - extent.w} y={extent.y - extent.h} width={extent.w * 3} height={extent.h * 3} fill="url(#grid)" />

          {layers.cut &&
            items.map((it) => (
              <polygon
                key={it.key}
                points={svgPoints(flip(it.outline))}
                fill={hover?.key === it.key ? it.color : "transparent"}
                fillOpacity={0.15}
                stroke={it.color}
                strokeWidth={hover?.key === it.key ? stroke * 2.5 : stroke * 1.4}
                onPointerEnter={() => setHover(it)}
                onPointerLeave={() => setHover(null)}
              />
            ))}
          {layers.jaali &&
            model.jaali_mm.map((j, i) => (
              <polygon key={i} points={svgPoints(flip(j as Pt[]))} fill="none" stroke="#0284c7" strokeWidth={stroke * 0.8} pointerEvents="none" />
            ))}
          {layers.carving &&
            (model.carving_mm ?? []).map((c, i) => (
              <polygon key={`c${i}`} points={svgPoints(flip(c as Pt[]))} fill="none" stroke="#c026d3" strokeWidth={stroke * 0.5} pointerEvents="none" />
            ))}
          {layers.labels &&
            items.map((it) => {
              const b = bounds(flip(it.outline));
              return (
                <text key={it.key} x={(b.minX + b.maxX) / 2} y={(b.minY + b.maxY) / 2} fontSize={stroke * 11} textAnchor="middle" dominantBaseline="middle" fill="#334155" pointerEvents="none">
                  {it.name}
                </text>
              );
            })}
          {layers.dims && (
            <g stroke="#64748b" strokeWidth={stroke} fill="#334155" fontSize={stroke * 24} pointerEvents="none">
              <line x1={0} x2={W} y1={fy(-40)} y2={fy(-40)} markerStart="" />
              <line x1={0} x2={0} y1={fy(-25)} y2={fy(-55)} />
              <line x1={W} x2={W} y1={fy(-25)} y2={fy(-55)} />
              <text x={W / 2} y={fy(-40) + stroke * 28} textAnchor="middle" stroke="none">{fmt(W)}</text>
              <line x1={-40} x2={-40} y1={fy(0)} y2={fy(H)} />
              <line x1={-25} x2={-55} y1={fy(0)} y2={fy(0)} />
              <line x1={-25} x2={-55} y1={fy(H)} y2={fy(H)} />
              <text x={-40 - stroke * 14} y={fy(H / 2)} textAnchor="middle" stroke="none" transform={`rotate(-90 ${-40 - stroke * 14} ${fy(H / 2)})`}>
                {fmt(H)}
              </text>
            </g>
          )}
        </svg>
        {hover && (
          <div className="absolute top-3 left-3 rounded-lg bg-slate-900/90 text-white text-xs px-3 py-2 shadow-lg pointer-events-none">
            <p className="font-medium capitalize">{hover.name}</p>
            <p className="text-slate-300 tabular-nums">
              {fmt(hover.w)} × {fmt(hover.h)} · {fmt(T)} board
            </p>
          </div>
        )}
        <div className="absolute bottom-3 right-3 flex gap-3 text-[11px] text-slate-500 bg-white/90 rounded-md px-2 py-1 border border-slate-200">
          <span>Drag to pan · scroll to zoom</span>
          <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-sky-600" /> jaali (cut)</span>
          <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-fuchsia-600" /> carving</span>
        </div>
      </div>
      <p className="text-xs text-slate-500">
        Matches the DXF exactly ({model.front_parts.length} front parts, {model.jaali_mm.length} jaali and {(model.carving_mm ?? []).length} carving paths, revision {model.revision}). Part colours:{" "}
        {Array.from(new Set(model.front_parts.map((p) => p.label))).map((l) => (
          <span key={l} className="inline-flex items-center gap-1 mr-2">
            <span className="w-2 h-2 rounded-full inline-block" style={{ background: LABEL_COLOR[l] }} /> {LABEL_TITLE[l]}
          </span>
        ))}
      </p>
    </div>
  );
}
