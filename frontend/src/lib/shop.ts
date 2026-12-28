"use client";
import { useCallback, useSyncExternalStore } from "react";
import type { MachineSettings, NestingRequest, PartLabel } from "./api";

export type Material = {
  id: string;
  type: string; // MaterialType id: groups thicknesses of the same stock in the supplier profile
  name: string;
  thickness_mm: number;
  sheet_width_mm: number;
  sheet_height_mm: number;
  sheet_price: number;
};

export type MaterialType = { id: string; name: string; note: string; sheet_width_mm: number; sheet_height_mm: number };

/** Stock types a mandir shop buys; each has its usual sheet size. Prices live on the materials (one per thickness). */
export const MATERIAL_TYPES: MaterialType[] = [
  { id: "teak", name: "Teak veneer ply", note: "Pillars, crown, drawer fronts", sheet_width_mm: 2440, sheet_height_mm: 1220 },
  { id: "ply", name: "BWP plywood", note: "Carcass and back panels", sheet_width_mm: 2440, sheet_height_mm: 1220 },
  { id: "mdf", name: "MDF", note: "Jaali and painted panels", sheet_width_mm: 2440, sheet_height_mm: 1220 },
  { id: "corian", name: "Corian (solid surface)", note: "White marble look; CNC-cut jaali, backlit panels", sheet_width_mm: 3660, sheet_height_mm: 760 },
  { id: "solid", name: "Solid wood", note: "Sheesham / teak boards", sheet_width_mm: 2440, sheet_height_mm: 300 },
];
export type AssignKey = PartLabel | "carcass";

export type ShopSettings = Omit<NestingRequest, "materials" | "assignments" | "overrides" | "sheet_width_mm" | "sheet_height_mm" | "sheet_price"> & {
  catalogVersion?: number;
  materials: Material[];
  assignments: Partial<Record<AssignKey, string>>;
  overrides: Record<string, string>;
  machine: MachineSettings;
};

export const DEFAULT_MACHINE: MachineSettings = {
  post: "grbl",
  spindle_rpm: 18000,
  safe_z_mm: 10,
  plunge_feed_mm_per_min: 800,
  breakthrough_mm: 0.5,
  direction: "conventional",
  tabs: true,
  tab_height_mm: 3,
  tab_width_mm: 10,
  carve_tool_diameter_mm: 3,
  carve_depth_mm: 2,
  carve_stepover: 0.4,
};

// Starter prices (₹ per sheet) — typical trade rates; every shop should replace them in the supplier profile.
export const DEFAULT_MATERIALS: Material[] = [
  { id: "teak25", type: "teak", name: "Teak veneer ply", thickness_mm: 25, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 6500 },
  { id: "teak18", type: "teak", name: "Teak veneer ply", thickness_mm: 18, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 5200 },
  { id: "ply18", type: "ply", name: "BWP plywood", thickness_mm: 18, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 3200 },
  { id: "ply12", type: "ply", name: "BWP plywood", thickness_mm: 12, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 2400 },
  { id: "mdf12", type: "mdf", name: "MDF (jaali)", thickness_mm: 12, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 1800 },
  { id: "mdf6", type: "mdf", name: "MDF back", thickness_mm: 6, sheet_width_mm: 2440, sheet_height_mm: 1220, sheet_price: 1100 },
  { id: "corian12", type: "corian", name: "Corian", thickness_mm: 12, sheet_width_mm: 3660, sheet_height_mm: 760, sheet_price: 26000 },
  { id: "corian6", type: "corian", name: "Corian", thickness_mm: 6, sheet_width_mm: 3660, sheet_height_mm: 760, sheet_price: 16000 },
];
const CATALOG_VERSION = 3; // bump when DEFAULT_MATERIALS gains materials existing shops should receive

export const DEFAULT_SHOP: ShopSettings = {
  catalogVersion: CATALOG_VERSION,
  materials: DEFAULT_MATERIALS,
  assignments: {
    crown: "teak25", pillar: "teak25", shelf: "teak25", counter_top: "teak25", drawer_front: "teak25",
    back_panel: "ply18", panel: "ply18", valance: "teak25", scroll: "teak25", border: "ply18", jaali_insert: "mdf12", ornament: "teak25", door: "mdf12", carcass: "ply18",
  },
  overrides: {},
  machine: DEFAULT_MACHINE,
  tool_diameter_mm: 6,
  spacing_mm: 12,
  edge_margin_mm: 10,
  allow_rotation: true,
  currency: "₹",
  cnc_rate_per_hour: 1200,
  feed_rate_mm_per_min: 3000,
  carve_feed_mm_per_min: 2000,
  pass_depth_mm: 6,
  setup_minutes_per_sheet: 10,
  finish_cost_per_m2: 450,
  margin_pct: 25,
  // Placeholders: replace with your own resin cost, labour and your supplier's casting prices.
  resin_cost_per_ml: 5,
  inlay_depth_mm: 2.5,
  resin_waste: 1.3,
  inlay_labour_per_100cm2: 900,
  inlay_colour_setup: 150,
  addon_prices: { elephant: 2500, peacock: 2000, pillar_capital: 3000, figure: 1500 },
};

const KEY = "mandir-studio.shop-v2";
const EVENT = "mandir-shop-change";
let cache: { raw: string | null; value: ShopSettings } | null = null;

function read(): ShopSettings {
  if (typeof window === "undefined") return DEFAULT_SHOP;
  const raw = localStorage.getItem(KEY);
  if (cache && cache.raw === raw) return cache.value;
  let value = DEFAULT_SHOP;
  try {
    if (raw) {
      const saved = JSON.parse(raw);
      value = { ...DEFAULT_SHOP, ...saved, machine: { ...DEFAULT_MACHINE, ...saved.machine } };
      if ((saved.catalogVersion ?? 0) < CATALOG_VERSION) {
        // Older saved shops: give materials a type and add new stock (e.g. Corian), keeping the shop's own prices.
        const known = new Map(DEFAULT_MATERIALS.map((m) => [m.id, m]));
        const mats: Material[] = value.materials.map((m: Material) => ({ ...m, type: m.type ?? known.get(m.id)?.type ?? "ply" }));
        const ids = new Set(mats.map((m) => m.id));
        value = { ...value, materials: [...mats, ...DEFAULT_MATERIALS.filter((m) => !ids.has(m.id))], catalogVersion: CATALOG_VERSION };
      }
    }
  } catch {
    /* corrupt settings: fall back to defaults */
  }
  cache = { raw, value };
  return value;
}

function subscribe(cb: () => void) {
  window.addEventListener(EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

/** Shop-wide settings (materials, rates) shared by the quote, cut list and 3D tabs; persisted per browser. */
export function useShop() {
  const shop = useSyncExternalStore(subscribe, read, () => DEFAULT_SHOP);
  const update = useCallback((patch: Partial<ShopSettings> | ((s: ShopSettings) => Partial<ShopSettings>)) => {
    const cur = read();
    const next = { ...cur, ...(typeof patch === "function" ? patch(cur) : patch) };
    localStorage.setItem(KEY, JSON.stringify(next));
    window.dispatchEvent(new Event(EVENT));
  }, []);
  const reset = useCallback(() => {
    localStorage.removeItem(KEY);
    window.dispatchEvent(new Event(EVENT));
  }, []);
  return { shop, update, reset };
}

export function materialFor(shop: ShopSettings, label: string, pieceName?: string): Material | undefined {
  const id = (pieceName && shop.overrides[pieceName]) || shop.assignments[label as AssignKey];
  return shop.materials.find((m) => m.id === id) ?? shop.materials[0];
}

const PROFILE_EVENT = "mandir-open-supplier-profile";
export type ProfileTab = "materials" | "rates" | "machine";

/** Open the supplier profile (mounted once on the page) at a tab, from anywhere. */
export function openSupplierProfile(tab: ProfileTab = "materials") {
  window.dispatchEvent(new CustomEvent(PROFILE_EVENT, { detail: tab }));
}

export function onOpenSupplierProfile(cb: (tab: ProfileTab) => void): () => void {
  const handler = (e: Event) => cb((e as CustomEvent<ProfileTab>).detail);
  window.addEventListener(PROFILE_EVENT, handler);
  return () => window.removeEventListener(PROFILE_EVENT, handler);
}
