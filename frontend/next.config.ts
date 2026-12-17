import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// Адрес бэкенда для `next dev`: браузер ходит на относительные /api/*, а
// dev-сервер Next проксирует их сюда.
const API_URL = process.env.API_URL || "http://127.0.0.1:8000";

export default function config(phase: string): NextConfig {
  if (phase === PHASE_DEVELOPMENT_SERVER) {
    return {
      async rewrites() {
        return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
      },
    };
  }
  // Сборка — статический экспорт в out/: его отдаёт сам бэкенд с того же
  // порта, отдельный Node-сервер не нужен.
  return { output: "export", images: { unoptimized: true } };
}
