/** Finds the library fonts whose letters look most like shapes traced from a photo. Browser only. */
import { makeCanvas, setFont, textMetrics } from "./artwork";
import { missingCharacters, registerLibrary, type SignFont } from "./fonts";
import type { Box } from "./types";

const W = 320, H = 64;

function inkOf(draw: (ctx: CanvasRenderingContext2D) => void): Float32Array {
  const { ctx } = makeCanvas(W, H);
  ctx.save();
  draw(ctx);
  ctx.restore();
  const d = ctx.getImageData(0, 0, W, H).data, out = new Float32Array(W * H);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4 + 3] / 255;
  return out;
}

export type Match = { font: SignFont; score: number };

/** Ranks fonts by how much of the traced lettering they overlap when set to the same box, less for wrong proportions. */
export async function matchFonts(paths: string[], box: Box, text: string, fonts: SignFont[], cancelled: () => boolean): Promise<Match[]> {
  registerLibrary();
  const w = box.x1 - box.x0, h = box.y1 - box.y0;
  const target = inkOf((ctx) => {
    ctx.scale(W / w, H / h);
    ctx.translate(-box.x0, -box.y0);
    paths.forEach((d) => ctx.fill(new Path2D(d), "evenodd"));
  });
  const usable = fonts.filter((f) => !missingCharacters(f, text).length), out: (Match & { overlap: (edges: number[]) => number; shape: number })[] = [];
  for (let i = 0; i < usable.length && !cancelled(); i += 16) {
    await Promise.all(usable.slice(i, i + 16).map(async (font) => {
      try { await document.fonts.load(`${font.weight} 200px ${font.family}`, text); } catch { return; }
      const m = textMetrics({ id: "", kind: "text", text, fontId: font.id, heightMm: 100, cx: 0, cy: 0, color: "#000000" });
      if (!m.w) return;
      const overlap = ([l, t, r, b]: number[]) => { // edges moved by a fraction of the box
        const ink = inkOf((ctx) => {
          ctx.translate(l * W, t * H);
          ctx.scale((W * (1 + r - l)) / m.w, (H * (1 + b - t)) / m.h);
          setFont(ctx, font, m.fontMm);
          ctx.fillText(text, m.ox, m.oy);
        });
        let both = 0, either = 0;
        for (let k = 0; k < ink.length; k++) { both += Math.min(ink[k], target[k]); either += Math.max(ink[k], target[k]); }
        return either ? both / either : 0;
      };
      const shape = Math.exp(-0.5 * Math.abs(Math.log(m.w / m.h / (w / h))));
      out.push({ font, score: overlap([0, 0, 0, 0]) * shape, overlap, shape });
    }));
  }
  // Hairlines and tips lost in the photo make the traced box slightly wrong, so let the best candidates shift a little.
  const best = out.sort((a, b) => b.score - a.score).slice(0, 16);
  for (const c of best) {
    if (cancelled()) break;
    const edges = [0, 0, 0, 0];
    let top = c.overlap(edges);
    for (const step of [0.03, 0.015]) for (let e = 0; e < 4; e++) for (const move of [-step, step]) {
      const trial = edges.slice();
      trial[e] += move;
      const got = c.overlap(trial);
      if (got > top) { top = got; edges[e] = trial[e]; }
    }
    c.score = top * c.shape;
    await new Promise((r) => setTimeout(r, 0)); // keep the page responsive
  }
  return best.sort((a, b) => b.score - a.score).map(({ font, score }) => ({ font, score }));
}
