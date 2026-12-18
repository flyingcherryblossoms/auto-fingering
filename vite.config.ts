import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { scoreLibraryPlugin } from "./server/scoreLibrary.ts";
import { physicsProxyPlugin } from "./server/physicsProxy.ts";
import { fingeringInferencePlugin } from "./server/fingeringProxy.ts";

function ensureHttpsCert() {
  const certDir = path.resolve(import.meta.dirname, ".certs");
  const keyPath = path.join(certDir, "key.pem");
  const certPath = path.join(certDir, "cert.pem");

  if (!fs.existsSync(keyPath) || !fs.existsSync(certPath)) {
    fs.mkdirSync(certDir, { recursive: true });
    execFileSync("openssl", [
      "req",
      "-x509",
      "-newkey",
      "rsa:2048",
      "-nodes",
      "-sha256",
      "-days",
      "3650",
      "-keyout",
      keyPath,
      "-out",
      certPath,
      "-subj",
      "/CN=localhost",
      "-addext",
      "subjectAltName=DNS:localhost,IP:127.0.0.1",
    ]);
  }

  return {
    key: fs.readFileSync(keyPath),
    cert: fs.readFileSync(certPath),
  };
}

const httpsConfig = ensureHttpsCert();

// The runtime opt-out alone would still publish public/models in dist.
function publicAssetsWithoutModels(): Plugin {
  return {
    name: "public-assets-without-models",
    apply: "build",
    generateBundle() {
      const root = path.resolve(import.meta.dirname, "public");
      for (const file of fs.readdirSync(root, { recursive: true, encoding: "utf8" })) {
        const fileName = file.split(path.sep).join("/");
        if (fileName.startsWith("models/") || !fs.statSync(path.join(root, file)).isFile()) continue;
        this.emitFile({ type: "asset", fileName, source: fs.readFileSync(path.join(root, file)) });
      }
    },
  };
}

export default defineConfig(({ mode }) => {
  const flag = loadEnv(mode, process.cwd(), "VITE_BUNDLE_PRIOR").VITE_BUNDLE_PRIOR;
  const includeModels = flag !== "0" && flag !== "false";
  return {
    plugins: [
      react(),
      tailwindcss(),
      scoreLibraryPlugin(),
      fingeringInferencePlugin(),
      physicsProxyPlugin(),
      !includeModels && publicAssetsWithoutModels(),
    ],
    build: { copyPublicDir: includeModels },
    // host: true => listen on 0.0.0.0 so other LAN devices can open the page
    server: {
      host: true,
      port: 5173,
      https: httpsConfig,
      watch: {
        ignored: [
          "**/.venv-physics/**",
          "**/models/**",
          "**/python/**",
          "**/services/**",
          "**/test-corpus/**",
          "**/uploaded-scores/**",
          "**/coverage/**",
          "**/dist/**",
          "**/.scratch/**",
        ],
      },
    },
    preview: { host: true, port: 4173, https: httpsConfig },
    worker: { format: "es" },
  };
});
