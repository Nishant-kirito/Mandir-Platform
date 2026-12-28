/** A drawn practice storefront seen at an angle, with known sizes: the board above the shop is exactly 4000 x 900 mm. */
import { makeCanvas } from "./artwork";
import type { Pt } from "./geometry";

export const SAMPLE_WALL = { widthMm: 4000, heightMm: 900 };

const W = 1600, H = 1100, F = 1200, YAW = 0.38;

/** Shopfront mm (x right, y up from the ground; board centred on x = 0) -> photo px. Camera 1.6 m up, 7 m away. */
function project(x: number, y: number): Pt {
  const X = x * Math.cos(YAW), Z = 7000 + x * Math.sin(YAW);
  return { x: W / 2 + (F * X) / Z, y: H / 2 - (F * (y - 1600)) / Z };
}

export function sampleStorefront(): { canvas: HTMLCanvasElement; corners: Pt[] } {
  const { canvas, ctx } = makeCanvas(W, H);
  const quad = (x0: number, y0: number, x1: number, y1: number, fill: string) => {
    ctx.beginPath();
    [project(x0, y1), project(x1, y1), project(x1, y0), project(x0, y0)].forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  };
  const sky = ctx.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, "#9fc3e0");
  sky.addColorStop(0.7, "#e4edf3");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#8f8d89";
  ctx.fillRect(0, 700, W, H - 700);
  quad(-5200, 0, 6500, 5600, "#c9b8a3");
  for (let row = 0; row < 56; row++) for (let i = -26; i < 32; i++) { // brick courses
    const x = i * 200 + (row % 2) * 100, tone = 172 + ((row * 37 + i * 53) % 23);
    quad(x + 5, row * 100 + 5, Math.min(x + 195, 6500), row * 100 + 95, `rgb(${tone + 18},${tone - 8},${tone - 34})`);
  }
  quad(-2150, 0, 2150, 3900, "#3b3f45");
  quad(-2000, 2900, 2000, 3800, "#e9e6df"); // the board
  quad(-1950, 150, -750, 2750, "#7f9aa8");
  quad(750, 150, 1950, 2750, "#7f9aa8");
  quad(-650, 0, 650, 2750, "#5d7683");
  quad(-20, 0, 20, 2750, "#2c3035");
  quad(-1850, 1500, -1300, 2650, "rgba(255,255,255,0.16)");
  quad(850, 1500, 1400, 2650, "rgba(255,255,255,0.16)");
  return { canvas, corners: [project(-2000, 3800), project(2000, 3800), project(2000, 2900), project(-2000, 2900)] };
}
