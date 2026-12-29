import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// During development the page comes from Vite (port 5173) and the data from FastAPI (port 8100).
// The proxy forwards these paths, so the browser sees a single server.
const api = "http://127.0.0.1:8100";
const paths = ["/models", "/metrics", "/drift", "/alerts", "/demo"];

export default defineConfig({
  base: "/dashboard/",
  plugins: [react()],
  server: { proxy: Object.fromEntries(paths.map((path) => [path, api])) },
  test: { environment: "jsdom" },
});
