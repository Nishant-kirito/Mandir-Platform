import type { MandirParameters } from "./api";

export const MAX_UPLOAD_MB = 15;
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];

// Mirrors the backend's MandirParameters validation so users get feedback before uploading.
export function validateParameters(p: MandirParameters): string[] {
  const errors: string[] = [];
  const dims: [keyof MandirParameters, string, number][] = [
    ["width_mm", "Width", 5000],
    ["height_mm", "Height", 5000],
    ["depth_mm", "Depth", 5000],
    ["material_thickness", "Material thickness", 200],
  ];
  for (const [key, label, max] of dims) {
    const v = p[key];
    if (!Number.isFinite(v) || v <= 0) errors.push(`${label} must be greater than 0.`);
    else if (v > max) errors.push(`${label} must be at most ${max} mm.`);
  }
  const t = p.material_thickness;
  if (2 * t >= (p.width_mm)) errors.push("Material thickness must be less than half the width.");
  if (2 * t >= (p.height_mm)) errors.push("Material thickness must be less than half the height.");
  if (t >= (p.depth_mm)) errors.push("Material thickness must be less than the depth.");
  return errors;
}

export function validateFile(file: File | null): string | null {
  if (!file) return "Please choose a reference photograph.";
  if (!ACCEPTED_TYPES.includes(file.type)) return "Use a JPEG, PNG or WebP image.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `Image must be under ${MAX_UPLOAD_MB} MB.`;
  return null;
}
