import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SLM Forge",
  description: "小規模言語モデルをローカルで作るプラットフォーム",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="ja">
      <body>{children}</body>
    </html>
  );
}
