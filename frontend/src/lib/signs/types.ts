export type SignKind = "frontlit" | "halo" | "flat";

export type SignStyle = {
  kind: SignKind;
  depthMm: number;
  sideColor: string;
  ledColor: string;
};

type Base = { id: string; /** Visible height, top of the tallest stroke to the bottom of the lowest. */ heightMm: number; /** Centre on the wall. */ cx: number; cy: number };
export type TextElement = Base & { kind: "text"; text: string; fontId: string; color: string };
export type LogoElement = Base & {
  kind: "logo";
  name: string;
  /** Cleaned source, already turned; used for the workshop files. */
  svg: string;
  /** The upload before turning, and how far it is turned (degrees clockwise). */
  original: string;
  turn: number;
  image: HTMLImageElement;
  /** Visible part of the image, in its own px (empty margins removed so sizes are true). */
  crop: { x: number; y: number; w: number; h: number };
  /** One flat colour for the whole logo, or null for its own colours. */
  tint: string | null;
};
export type SignElement = TextElement | LogoElement;

export type Box = { x0: number; y0: number; x1: number; y1: number };

/** Starting values only: a sign maker's own construction decides these. */
export const SIGN_KINDS: Record<SignKind, { label: string; hint: string; depthMm: number; standoffMm: number; lit: boolean }> = {
  frontlit: { label: "Front-lit", hint: "Letter faces glow", depthMm: 80, standoffMm: 0, lit: true },
  halo: { label: "Halo-lit", hint: "Light spills onto the wall behind", depthMm: 50, standoffMm: 40, lit: true },
  flat: { label: "Flat cut", hint: "Solid letters, no lighting", depthMm: 12, standoffMm: 0, lit: false },
};

export const LED_COLORS = [
  { value: "#ffd9a0", label: "Warm white" },
  { value: "#fff4e0", label: "Neutral white" },
  { value: "#e6f1ff", label: "Cool white" },
];
