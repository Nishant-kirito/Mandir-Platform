export type Pt = [number, number];
export type Box = { minX: number; minY: number; maxX: number; maxY: number };

export function bounds(points: Pt[]): Box {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of points) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return { minX, minY, maxX, maxY };
}

export function isAxisRect(points: Pt[]): boolean {
  if (points.length !== 4) return false;
  const b = bounds(points);
  return points.every(([x, y]) => (x === b.minX || x === b.maxX) && (y === b.minY || y === b.maxY));
}

export function centroid(points: Pt[]): Pt {
  const n = points.length;
  return [points.reduce((s, p) => s + p[0], 0) / n, points.reduce((s, p) => s + p[1], 0) / n];
}

export function pointInPolygon([x, y]: Pt, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export const svgPoints = (pts: Pt[]) => pts.map(([x, y]) => `${x},${y}`).join(" ");

export const fmtMm = (v: number) => `${Math.round(v)}`;

/** Flat carcass parts are laid out left-to-right after the elevation, mirroring the backend DXF layout. */
export const LAYOUT_GAP_MM = 100;
