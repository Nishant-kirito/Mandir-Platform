import type { PartLabel, PartShape } from "./api";

export const LABELS: { value: PartLabel; title: string; plural: string; color: string }[] = [
  { value: "crown", title: "Crown", plural: "Crown", color: "#ea580c" },
  { value: "pillar", title: "Pillar", plural: "Pillars", color: "#ca8a04" },
  { value: "shelf", title: "Shelf", plural: "Shelves", color: "#16a34a" },
  { value: "counter_top", title: "Counter top", plural: "Counter tops", color: "#0d9488" },
  { value: "drawer_front", title: "Drawer front", plural: "Drawers", color: "#2563eb" },
  { value: "back_panel", title: "Back panel", plural: "Back panels", color: "#9333ea" },
  { value: "jaali_insert", title: "Jaali insert", plural: "Jaali", color: "#db2777" },
  { value: "panel", title: "Panel", plural: "Panels", color: "#e11d48" },
  { value: "valance", title: "Arch / valance", plural: "Arches & valances", color: "#b45309" },
  { value: "scroll", title: "Scroll carving", plural: "Scroll carvings", color: "#0369a1" },
  { value: "border", title: "Inlay border", plural: "Inlay borders", color: "#4d7c0f" },
  { value: "ornament", title: "Ornament", plural: "Ornaments", color: "#0891b2" },
  { value: "door", title: "Door / side panel", plural: "Doors & side panels", color: "#7c3aed" },
  { value: "opening", title: "Opening (not cut)", plural: "Openings", color: "#64748b" },
];

export const LABEL_COLOR = Object.fromEntries(LABELS.map((l) => [l.value, l.color])) as Record<PartLabel, string>;
/** Short names for lists ("Opening 3"); LABELS[].title is used where the "not cut" hint matters. */
export const LABEL_TITLE = Object.fromEntries(LABELS.map((l) => [l.value, l.title.replace(/ \(.*\)$/, "")])) as Record<PartLabel, string>;

export const SHAPES: { value: PartShape; title: string }[] = [
  { value: "auto", title: "Auto-fit" },
  { value: "rectangle", title: "Rectangle" },
  { value: "ellipse", title: "Circle / ellipse" },
  { value: "curved", title: "Curves (arches, ornaments)" },
  { value: "freeform", title: "Straight edges" },
  { value: "custom", title: "Hand-adjusted" },
];
