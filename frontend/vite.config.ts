import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
  build: {
    // Plotly is ~4.7 MB on its own. It's split into a separate chunk that is
    // only downloaded when the first chart renders (see PlotlyChart.tsx), so
    // the size warning isn't actionable. Everything else stays well below it.
    chunkSizeWarningLimit: 5000,
  },
  server: {
    port: 5180,
    strictPort: true,
    proxy: {
      "/api": {
        target: process.env.VITE_API_URL ?? "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  preview: {
    port: 5180,
    strictPort: true,
  },
});
