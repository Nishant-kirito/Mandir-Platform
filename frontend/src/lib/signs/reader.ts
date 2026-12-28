/** Reads the words in a photo. Everything runs in this browser; the photo is not sent anywhere. */
import type { Pt } from "./geometry";
import type { Raster } from "./trace";

/** One line of words. `quad` goes TL, TR, BR, BL as the words are read, in photo px. */
export type TextLine = { quad: Pt[]; text: string; /** How sure the reader is, 0-1. */ score: number };

let worker: Worker | null = null, count = 0;
const waiting: Record<number, { done: (l: TextLine[]) => void; fail: (e: Error) => void }> = {};

export function readText({ data, width, height }: Raster): Promise<TextLine[]> {
  if (!worker) {
    worker = new Worker(new URL("./reader.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<{ id: number; lines?: TextLine[]; error?: string }>) => {
      const w = waiting[e.data.id];
      delete waiting[e.data.id];
      if (e.data.lines) w?.done(e.data.lines); else w?.fail(new Error(e.data.error));
    };
    worker.onerror = () => { Object.keys(waiting).forEach((k) => { waiting[+k].fail(new Error("The text reader stopped.")); delete waiting[+k]; }); worker = null; };
  }
  const id = ++count, copy = new Uint8ClampedArray(data);
  return new Promise((done, fail) => { waiting[id] = { done, fail }; worker!.postMessage({ id, photo: { data: copy, width, height } }, [copy.buffer]); });
}
