import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mandirs and Signs",
  description: "Design tools for custom mandirs and storefront signs.",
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
