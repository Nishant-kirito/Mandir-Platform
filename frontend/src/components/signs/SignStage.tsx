"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { elementBox } from "@/lib/signs/artwork";
import { apply, invert, isUsableQuad, type Pt, type WallModel } from "@/lib/signs/geometry";
import { renderMockup, type Photo } from "@/lib/signs/render";
import { SIGN_KINDS, type Box, type SignElement, type SignStyle } from "@/lib/signs/types";

type Drag = { kind: "corner"; index: number } | { kind: "move"; id: string; from: Pt; cx: number; cy: number } | { kind: "size"; id: string };

const CORNERS = ["Top left", "Top right", "Bottom right", "Bottom left"];
const boxCorners = (b: Box): Pt[] => [{ x: b.x0, y: b.y0 }, { x: b.x1, y: b.y0 }, { x: b.x1, y: b.y1 }, { x: b.x0, y: b.y1 }];
const points = (ps: Pt[]) => ps.map((p) => `${p.x},${p.y}`).join(" ");

/** The photo with the sign drawn on it, plus drag handles: wall corners while marking, the sign itself while designing. */
export function SignStage({ photo, wall, corners, elements, style, night, mode, showTop, selected, fontsVersion, onCorners, onSelect, onElement }: {
  photo: Photo; wall: WallModel | null; corners: Pt[]; elements: SignElement[]; style: SignStyle; night: boolean;
  mode: "wall" | "design"; /** Label the frame's top edge, for designs that may be turned. */ showTop?: boolean; selected: string | null; fontsVersion: number;
  onCorners: (c: Pt[]) => void; onSelect: (id: string | null) => void; onElement: (id: string, change: { cx?: number; cy?: number; heightMm?: number }) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);
  const [shown, setShown] = useState(photo.width); // displayed width, so handles keep their size on screen

  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setShown(el.clientWidth || photo.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [photo.width]);

  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      const ctx = canvasRef.current?.getContext("2d");
      if (!ctx) return;
      if (mode === "wall" || !wall) ctx.drawImage(photo.canvas, 0, 0);
      else ctx.putImageData(renderMockup(photo, wall, elements, style, night), 0, 0);
    });
    return () => cancelAnimationFrame(frame);
  }, [photo, wall, elements, style, night, mode, fontsVersion]);

  const u = photo.width / Math.max(1, shown); // photo px per screen px
  const facePlane = useMemo(() => wall?.at(SIGN_KINDS[style.kind].standoffMm + style.depthMm) ?? null, [wall, style.kind, style.depthMm]);

  const photoPoint = (e: React.PointerEvent): Pt => {
    const r = svgRef.current!.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * photo.width, y: ((e.clientY - r.top) / r.height) * photo.height };
  };
  const onWall = (e: React.PointerEvent): Pt | null => {
    if (!facePlane) return null;
    const p = photoPoint(e), m = apply(invert(facePlane), p);
    return apply(facePlane, m).w > 0 ? m : null; // beyond the wall's horizon there is no wall point
  };
  const start = (e: React.PointerEvent, d: Drag) => {
    e.stopPropagation();
    svgRef.current!.setPointerCapture(e.pointerId);
    drag.current = d;
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    if (d.kind === "corner") {
      const p = photoPoint(e);
      const next = corners.map((c, i) => (i === d.index ? { x: Math.min(photo.width, Math.max(0, p.x)), y: Math.min(photo.height, Math.max(0, p.y)) } : c));
      if (isUsableQuad(next)) onCorners(next);
      return;
    }
    const p = onWall(e), el = elements.find((x) => x.id === d.id);
    if (!p || !el) return;
    if (d.kind === "move") onElement(d.id, { cx: d.cx + p.x - d.from.x, cy: d.cy + p.y - d.from.y });
    else {
      const b = elementBox(el), aspect = (b.x1 - b.x0) / (b.y1 - b.y0);
      const half = Math.max(p.y - el.cy, (p.x - el.cx) / aspect);
      onElement(d.id, { heightMm: Math.min(5000, Math.max(20, half * 2)) });
    }
  };
  const nudge = (e: React.KeyboardEvent, el: SignElement) => {
    const dir = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[e.key];
    if (!dir) return;
    e.preventDefault();
    const by = e.shiftKey ? 100 : 10;
    onElement(el.id, { cx: el.cx + dir[0] * by, cy: el.cy + dir[1] * by });
  };

  return (
    <div className="relative select-none rounded-xl overflow-hidden bg-slate-200">
      <canvas ref={canvasRef} width={photo.width} height={photo.height} className="block w-full h-auto" aria-label="Storefront mockup" />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${photo.width} ${photo.height}`}
        className="absolute inset-0 w-full h-full touch-none"
        onPointerDown={() => mode === "design" && onSelect(null)}
        onPointerMove={move}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
      >
        {mode === "wall" && (
          <>
            <polygon points={points(corners)} fill="rgba(217,119,6,0.18)" stroke="#d97706" strokeWidth={2 * u} />
            {showTop && corners.length === 4 && (() => {
              const [a, b] = corners, deg = (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
              return (
                <g pointerEvents="none">
                  <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#d97706" strokeWidth={6 * u} />
                  <g transform={`translate(${(a.x + b.x) / 2} ${(a.y + b.y) / 2}) rotate(${deg})`}>
                    <rect x={-24 * u} y={-11 * u} width={48 * u} height={22 * u} rx={4 * u} fill="#d97706" />
                    <text textAnchor="middle" dy="0.35em" fontSize={13 * u} fontWeight={700} fill="#fff">TOP</text>
                  </g>
                </g>
              );
            })()}
            {corners.map((c, i) => (
              <g key={i} className="cursor-move" onPointerDown={(e) => start(e, { kind: "corner", index: i })}>
                <title>{CORNERS[i]} corner</title>
                <circle cx={c.x} cy={c.y} r={22 * u} fill="transparent" />
                <circle cx={c.x} cy={c.y} r={9 * u} fill="rgba(255,255,255,0.35)" stroke="#fff" strokeWidth={4 * u} />
                <circle cx={c.x} cy={c.y} r={9 * u} fill="none" stroke="#d97706" strokeWidth={2 * u} />
                <circle cx={c.x} cy={c.y} r={1.5 * u} fill="#d97706" />
              </g>
            ))}
          </>
        )}
        {mode === "design" && facePlane && elements.map((el) => {
          const box = elementBox(el);
          if (box.x1 <= box.x0) return null;
          const quad = boxCorners(box).map((p) => apply(facePlane, p));
          if (quad.some((p) => !(p.w > 0))) return null;
          const on = el.id === selected;
          return (
            <g key={el.id}>
              <polygon
                points={points(quad)}
                fill="transparent"
                stroke={on ? "#d97706" : "transparent"}
                strokeWidth={1.5 * u}
                strokeDasharray={`${6 * u} ${4 * u}`}
                className="cursor-move outline-none"
                tabIndex={0}
                role="button"
                aria-label={`${el.kind === "text" ? el.text : el.name}. Drag, or use the arrow keys to move`}
                onFocus={() => onSelect(el.id)}
                onKeyDown={(e) => nudge(e, el)}
                onPointerDown={(e) => {
                  onSelect(el.id);
                  const from = onWall(e);
                  if (from) start(e, { kind: "move", id: el.id, from, cx: el.cx, cy: el.cy });
                }}
              />
              {on && (
                <g className="cursor-nwse-resize" onPointerDown={(e) => start(e, { kind: "size", id: el.id })}>
                  <circle cx={quad[2].x} cy={quad[2].y} r={18 * u} fill="transparent" />
                  <rect x={quad[2].x - 6 * u} y={quad[2].y - 6 * u} width={12 * u} height={12 * u} rx={2 * u} fill="#fff" stroke="#d97706" strokeWidth={2 * u} />
                </g>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
