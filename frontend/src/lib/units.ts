"use client";
import { useCallback, useSyncExternalStore } from "react";

export type Unit = "mm" | "in";
export const MM_PER_IN = 25.4;
const KEY = "mandir-studio.unit";
const EVENT = "mandir-unit-change";

function read(): Unit {
  if (typeof window === "undefined") return "mm";
  return localStorage.getItem(KEY) === "in" ? "in" : "mm";
}

function subscribe(cb: () => void) {
  window.addEventListener(EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

const FRACTIONS = ["", "⅛", "¼", "⅜", "½", "⅝", "¾", "⅞"];

/** Inches to the nearest 1/8″, the way shop tapes read (e.g. 35 ⅜″). */
export function formatInches(inches: number): string {
  const eighths = Math.round(inches * 8);
  const whole = Math.trunc(eighths / 8);
  const frac = FRACTIONS[Math.abs(eighths % 8)];
  if (!frac) return `${whole}″`;
  return whole ? `${whole} ${frac}″` : `${frac}″`;
}

export function useUnits() {
  const unit = useSyncExternalStore(subscribe, read, () => "mm" as Unit);
  const setUnit = useCallback((u: Unit) => {
    localStorage.setItem(KEY, u);
    window.dispatchEvent(new Event(EVENT));
  }, []);
  /** mm -> number in the current unit (inputs). */
  const toUnit = useCallback((mm: number) => (unit === "in" ? Math.round((mm / MM_PER_IN) * 100) / 100 : Math.round(mm * 10) / 10), [unit]);
  /** number in the current unit -> mm. */
  const toMm = useCallback((v: number) => (unit === "in" ? v * MM_PER_IN : v), [unit]);
  /** Display string with unit suffix. */
  const fmt = useCallback((mm: number) => (unit === "in" ? formatInches(mm / MM_PER_IN) : `${Math.round(mm)} mm`), [unit]);
  /** Compact number only (tables). */
  const num = useCallback((mm: number) => (unit === "in" ? formatInches(mm / MM_PER_IN).replace("″", "") : `${Math.round(mm)}`), [unit]);
  return { unit, setUnit, toUnit, toMm, fmt, num, suffix: unit === "in" ? "in" : "mm" };
}
