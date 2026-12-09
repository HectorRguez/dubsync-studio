import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Set DUBSYNC_DEV_PROXY=https://your-studio.web.app to run the dev server against a
// deployed backend: /api is forwarded there, so sign-in and real projects work locally.
const proxyTarget = process.env.DUBSYNC_DEV_PROXY;

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    proxy: proxyTarget
      ? { "/api": { target: proxyTarget, changeOrigin: true, secure: true } }
      : undefined,
  },
  preview: {
    port: 4173,
    host: true,
  },
});
