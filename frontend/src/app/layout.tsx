import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mandir AI-to-CorelDRAW Production Platform",
  description: "Convert customer reference photographs into parametric CAD and CorelDRAW production files.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
