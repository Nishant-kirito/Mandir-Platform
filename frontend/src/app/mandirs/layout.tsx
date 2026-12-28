import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Mandir Studio",
  description: "Convert customer reference photographs into parametric CAD and CorelDRAW production files.",
};

export default function MandirsLayout({ children }: { children: React.ReactNode }) {
  return children;
}
