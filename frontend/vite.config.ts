import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In development the API runs on :8000; in production FastAPI serves this build itself.
const api = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/stores": api, "/reorder": api, "/topup": api, "/health": api } },
  test: { environment: "jsdom" },
});
