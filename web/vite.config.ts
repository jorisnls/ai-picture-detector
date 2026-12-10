import { existsSync, readFileSync } from "node:fs";
import { resolve, sep } from "node:path";
import { defineConfig, type Plugin } from "vite";

const FIXTURES = resolve(__dirname, "fixtures");

/** Dev server only: serve web/fixtures/ (gitignored GenImage test images + expected.json from
 * the export notebook) at .../fixtures/ for parity.html. Never part of the build (D32). */
function fixtures(): Plugin {
  return {
    name: "parity-fixtures",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const m = req.url?.match(/\/fixtures\/([^?]+)/);
        if (!m) return next();
        const file = resolve(FIXTURES, decodeURIComponent(m[1]));
        if (!file.startsWith(FIXTURES + sep) || !existsSync(file)) return next();
        res.end(readFileSync(file));
      });
    },
  };
}

// GitHub Pages serves the site under /<repo>/ (D33).
export default defineConfig({
  base: "/ai-picture-detector/",
  plugins: [fixtures()],
  // ORT ships its own WASM loader; pre-bundling it breaks the .wasm lookup in dev.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
});
