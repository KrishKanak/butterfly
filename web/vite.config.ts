import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Static site: relative base so the build works from any path (e.g. GitHub Pages later).
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { include: ["src/**/*.test.ts"] },
});
