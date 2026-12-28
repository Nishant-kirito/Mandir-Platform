import type { Metadata } from "next";
import { SignStudio } from "@/components/signs/SignStudio";

export const metadata: Metadata = {
  title: "Sign Studio",
  description: "Place a true-to-size sign on a storefront photo and print a customer proof.",
};

export default function SignsPage() {
  return <SignStudio />;
}
