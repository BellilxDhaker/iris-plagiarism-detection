import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Iris | Multilingual Plagiarism Detector",
  description: "Research-oriented multilingual similarity analysis."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body suppressHydrationWarning>{children}</body>
    </html>
  );
}
