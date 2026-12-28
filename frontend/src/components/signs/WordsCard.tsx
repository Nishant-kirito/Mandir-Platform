"use client";
import { useEffect, useState } from "react";
import { Alert, Button, Card, Spinner, Toggle } from "@/components/ui";
import type { LineFit } from "@/lib/signs/fit";
import type { Pt } from "@/lib/signs/geometry";
import type { Box } from "@/lib/signs/types";

/** A line of words read from the photo. */
export type Word = {
  id: number; text: string; sure: number; on: boolean; busy: boolean; /** Fonts have been looked for. */ tried: boolean;
  /** Loose box round the words in the straightened photo, px. */
  around: Pt[]; fit: LineFit | null; fontId: string; box: Box | null; color: string;
  /** Set in a clean font, or keep the outlines traced from the photo. */
  clean: boolean;
};

function WordRow({ word, recolour, onText, onChange }: { word: Word; recolour: boolean; onText: (text: string) => void; onChange: (w: Partial<Word>) => void }) {
  const [draft, setDraft] = useState(word.text);
  useEffect(() => setDraft(word.text), [word.text]);
  const commit = () => { const t = draft.trim(); if (t && t !== word.text) onText(t); else setDraft(word.text); };
  const choice = (label: string, clean: boolean) => (
    <button type="button" aria-pressed={word.clean === clean} onClick={() => onChange({ clean })} className={`flex-1 rounded-md px-2 py-1 text-xs font-medium ${word.clean === clean ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"}`}>{label}</button>
  );
  return (
    <li className="space-y-2" data-testid="word">
      <div className="flex items-end gap-3">
        <label className="flex-1 block text-xs text-slate-500">What it says
          <input value={draft} maxLength={80} disabled={!word.on} onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()}
            className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-base font-medium text-slate-900 outline-none focus:border-amber-500 disabled:bg-slate-100 disabled:text-slate-400" />
        </label>
        {(recolour || word.clean) && <input type="color" aria-label={`Colour of ${word.text}`} value={word.color} disabled={!word.on} onChange={(e) => onChange({ color: e.target.value })} className="w-8 h-8 mb-0.5 cursor-pointer bg-transparent" />}
        <span className="mb-2"><Toggle checked={word.on} label="Use" onChange={(on) => onChange({ on })} /></span>
      </div>
      {word.on && word.sure < 0.9 && <p className="text-xs text-amber-700">Hard to read, so check the spelling.</p>}
      {word.on && word.busy && <p className="flex items-center gap-2 text-xs text-slate-500"><Spinner className="w-4 h-4" />Finding the closest fonts…</p>}
      {word.on && !word.busy && !word.fit && word.tried && <Alert tone="warning">No font could be fitted to these words. Check the spelling, or turn them off and trace the shapes.</Alert>}
      {word.on && !word.busy && (word.fit || !word.tried) && (
        <>
          <div className="flex gap-1 rounded-lg border border-slate-200 p-1">{choice("Clean font", true)}{choice("Letters traced from photo", false)}</div>
          {word.clean && word.fit && (
            <div className="space-y-1" data-testid="word-fonts">
              {word.fit.ranked.slice(0, 5).map((f) => (
                <button key={f.font.id} type="button" aria-pressed={f.font.id === word.fontId} onClick={() => onChange({ fontId: f.font.id })}
                  className={`w-full text-left rounded-lg px-3 py-1.5 border ${f.font.id === word.fontId ? "border-amber-500 bg-amber-50" : "border-slate-200 hover:bg-slate-50"}`}>
                  <span className="block h-8 leading-8 text-xl truncate" style={{ fontFamily: f.font.family, fontWeight: f.font.weight }}>{word.text}</span>
                  <span className="text-xs text-slate-500">{f.font.name}</span>
                </button>
              ))}
              <p className="text-xs text-slate-500">{word.fit.best.match < 0.88 ? "These are look-alikes, not the exact font. For a brand’s own lettering, use the brand’s logo file." : "Closest first. Compare with the photo before choosing."}</p>
            </div>
          )}
        </>
      )}
    </li>
  );
}

export function WordsCard({ words, facesOnly, onText, onChange, children }: { words: Word[]; /** Traced letters get one colour each line, not the colours traced from the picture. */ facesOnly: boolean; onText: (id: number, text: string) => void; onChange: (id: number, w: Partial<Word>) => void; children?: React.ReactNode }) {
  const [all, setAll] = useState(false), unused = words.filter((w) => !w.on), shown = all ? words : words.filter((w) => w.on);
  return (
    <Card className="p-5 space-y-4">
      <h3 className="font-semibold">Words on the sign</h3>
      <ul className="space-y-5">{shown.map((w) => <WordRow key={w.id} word={w} recolour={facesOnly} onText={(t) => onText(w.id, t)} onChange={(c) => onChange(w.id, c)} />)}</ul>
      {!all && unused.length > 0 && <Button size="sm" onClick={() => setAll(true)}>{unused.length === 1 ? "Show 1 other piece of text" : `Show ${unused.length} other pieces of text`} in the photo</Button>}
      {children}
    </Card>
  );
}
