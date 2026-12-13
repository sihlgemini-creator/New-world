import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Saral MoneyMaker - Trading Template",
  description: "Paper-trading template UI. Live ordering disabled.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
