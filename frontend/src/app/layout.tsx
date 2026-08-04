import type { Metadata } from "next";
import "./globals.css";
import Sidebar from "@/components/Sidebar";

export const metadata: Metadata = {
  title: "Student Success AI",
  description: "Explainable AI Student Success Prediction System",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full bg-paper text-text-main">
        <div className="flex min-h-screen">
          <Sidebar />
          <main className="flex-1 px-8 py-10 md:px-12 max-w-[1280px]">
            {children}
          </main>
        </div>
      </body>
    </html>
  );
}
