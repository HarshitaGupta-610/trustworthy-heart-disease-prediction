import type { Metadata } from "next";
import "./globals.css";
import { Footer, Nav } from "@/components/ui";

export const metadata: Metadata = {
  title: "Trustworthy Heart Risk | Ensemble learning + conformal prediction",
  description: "Heart disease risk prediction that reports how sure it is, and refers uncertain cases to a clinician.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">
        <Nav />
        <main className="mx-auto max-w-7xl px-5 pt-8">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
