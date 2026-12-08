import type { Metadata } from "next";
import React from "react";

export const metadata: Metadata = {
  title: "NeuroRoute — Adaptive AI Inference & Orchestration",
  description: "API-first Adaptive AI Inference and Orchestration Platform",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-slate-950 text-slate-100 antialiased">{children}</body>
    </html>
  );
}
