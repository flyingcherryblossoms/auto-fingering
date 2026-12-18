import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  computeModelFingerprint,
  createFingeringMiddleware,
  type FingeringPluginOptions,
  type FingeringPredictRequest,
} from "../server/fingeringProxy";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeFakeModelDir(version = "v2.9"): string {
  const dir = makeTempDir("af-models-");
  fs.writeFileSync(path.join(dir, "dummy.pt"), Buffer.from("fake-weights-" + version));
  fs.writeFileSync(
    path.join(dir, "manifest.json"),
    JSON.stringify({
      version,
      use_tta: true,
      use_marginals: true,
      motif_pool: 0.0,
      structured_weights: {
        unary: 1.0,
        transition: 0.0,
        intraChord: 0.25,
        chordTuple: 0.0,
        ergonomic: 0.008,
      },
      models: [{ file: "dummy.pt", weight: 1.0, temperature: 1.35 }],
    }),
    "utf-8"
  );
  return dir;
}

async function withServer(
  options: FingeringPluginOptions,
  fn: (baseUrl: string) => Promise<void>
): Promise<void> {
  const middleware = createFingeringMiddleware(options);
  const server = http.createServer((req, res) => {
    middleware(req, res, () => {
      res.statusCode = 404;
      res.end("not handled");
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const address = server.address();
  if (!address || typeof address === "string") {
    server.close();
    throw new Error("Failed to bind test server");
  }
  const baseUrl = `http://127.0.0.1:${address.port}`;
  try {
    await fn(baseUrl);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

const SAMPLE_REQUEST: FingeringPredictRequest = {
  hands: [
    {
      hand: "RH",
      sec: 0.002083,
      notes: [
        [0, 240, 60],
        [240, 240, 62],
      ],
      anchors: [0, 0],
    },
  ],
};

function makeFakeInferenceOutput(tag = "run-1") {
  return {
    hands: {
      RH: {
        unary: [
          [0.9, 0.05, 0.02, 0.02, 0.01],
          [0.05, 0.9, 0.02, 0.02, 0.01],
        ],
        marg_log_probs: [
          [-0.1, -3, -4, -4, -5],
          [-3, -0.1, -4, -4, -5],
        ],
        voice_pairs: [],
        intra_pairs: [],
      },
    },
    structured_weights: {
      unary: 1.0,
      transition: 0.0,
      intraChord: 0.25,
      chordTuple: 0.0,
      ergonomic: 0.008,
    },
    inference_ms: 12.3,
    tag,
  };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("on-demand fingering middleware & persistent disk cache", () => {
  it("runs one-shot inference once, hits L1 memory cache, and persists L2 disk cache across restarts", async () => {
    const modelDir = makeFakeModelDir("v2.9");
    const cacheDir = makeTempDir("af-cache-");
    const runOneShot = vi.fn(async () => makeFakeInferenceOutput("first-run"));

    await withServer({ modelDir, cacheDir, runOneShot }, async (baseUrl) => {
      const healthRes = await fetch(`${baseUrl}/api/fingering/health`);
      expect(healthRes.status).toBe(200);
      const health = (await healthRes.json()) as Record<string, unknown>;
      expect(health.ok).toBe(true);
      expect(health.mode).toBe("on-demand");
      expect(health.models).toBe(1);
      expect(typeof health.model_fingerprint).toBe("string");

      // 1st predict: cold miss -> runs one-shot subprocess once
      const res1 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(res1.status).toBe(200);
      const body1 = (await res1.json()) as Record<string, unknown>;
      expect(body1.cached).toBe(false);
      expect(body1.cache_source).toBe("none");
      expect(body1.tag).toBe("first-run");
      expect(runOneShot).toHaveBeenCalledTimes(1);

      // Verify compressed disk cache file was created
      const diskFiles = fs.readdirSync(cacheDir).filter((f) => f.endsWith(".json.gz"));
      expect(diskFiles.length).toBe(1);

      // 2nd predict: hits L1 memory cache without spawning Python
      const res2 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(res2.status).toBe(200);
      const body2 = (await res2.json()) as Record<string, unknown>;
      expect(body2.cached).toBe(true);
      expect(body2.cache_source).toBe("memory");
      expect(runOneShot).toHaveBeenCalledTimes(1);
    });

    // Simulate full server restart with a brand new middleware instance & empty RAM cache
    const runOneShotAfterRestart = vi.fn(async () => makeFakeInferenceOutput("should-not-run"));
    await withServer({ modelDir, cacheDir, runOneShot: runOneShotAfterRestart }, async (baseUrl) => {
      const res3 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(res3.status).toBe(200);
      const body3 = (await res3.json()) as Record<string, unknown>;
      expect(body3.cached).toBe(true);
      expect(body3.cache_source).toBe("disk");
      expect(body3.tag).toBe("first-run");
      expect(runOneShotAfterRestart).toHaveBeenCalledTimes(0);

      // Bypass cache header forces fresh one-shot inference
      const res4 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Bypass-Cache": "1" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(res4.status).toBe(200);
      const body4 = (await res4.json()) as Record<string, unknown>;
      expect(body4.cached).toBe(false);
      expect(body4.tag).toBe("should-not-run");
      expect(runOneShotAfterRestart).toHaveBeenCalledTimes(1);

      // Inspect & clear cache endpoints
      const cacheStats = (await (await fetch(`${baseUrl}/api/fingering/cache`)).json()) as Record<string, unknown>;
      expect(cacheStats.disk_entries).toBe(1);
      const delStats = (await (await fetch(`${baseUrl}/api/fingering/cache`, { method: "DELETE" })).json()) as Record<string, unknown>;
      expect(delStats.cleared_disk).toBe(1);
      expect(fs.readdirSync(cacheDir).filter((f) => f.endsWith(".json.gz")).length).toBe(0);
    });
  });

  it("deduplicates concurrent identical requests via singleflight", async () => {
    const modelDir = makeFakeModelDir("v2.9");
    const cacheDir = makeTempDir("af-cache-sf-");
    let releaseRun!: () => void;
    const gate = new Promise<void>((resolve) => {
      releaseRun = resolve;
    });
    const runOneShot = vi.fn(async () => {
      await gate;
      return makeFakeInferenceOutput("singleflight");
    });

    await withServer({ modelDir, cacheDir, runOneShot }, async (baseUrl) => {
      const p1 = fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      }).then((r) => r.json() as Promise<Record<string, unknown>>);

      const p2 = fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      }).then((r) => r.json() as Promise<Record<string, unknown>>);

      // Give both HTTP requests time to reach middleware before releasing the singleflight gate
      await new Promise((r) => setTimeout(r, 30));
      releaseRun();

      const [b1, b2] = await Promise.all([p1, p2]);
      expect(runOneShot).toHaveBeenCalledTimes(1);
      expect(b1.tag).toBe("singleflight");
      expect(b2.tag).toBe("singleflight");
      expect([b1.cache_source, b2.cache_source].sort()).toEqual(["inflight", "none"]);
    });
  });

  it("invalidates disk cache automatically when model manifest changes and respects disabled mode", async () => {
    const modelDir = makeFakeModelDir("v2.9");
    const cacheDir = makeTempDir("af-cache-inv-");
    const fp1 = computeModelFingerprint(modelDir).fingerprint;
    let callNum = 0;
    const runOneShot = vi.fn(async () => makeFakeInferenceOutput(`run-${++callNum}`));

    await withServer({ modelDir, cacheDir, runOneShot }, async (baseUrl) => {
      const r1 = (await (
        await fetch(`${baseUrl}/api/fingering/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(SAMPLE_REQUEST),
        })
      ).json()) as Record<string, unknown>;
      expect(r1.tag).toBe("run-1");
      expect(r1.model_fingerprint).toBe(fp1);

      // Update manifest.json to simulate upgrading model weights
      const manifestPath = path.join(modelDir, "manifest.json");
      const updated = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as Record<string, unknown>;
      updated.version = "v3.0";
      fs.writeFileSync(manifestPath, JSON.stringify(updated), "utf-8");

      const r2 = (await (
        await fetch(`${baseUrl}/api/fingering/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(SAMPLE_REQUEST),
        })
      ).json()) as Record<string, unknown>;
      expect(r2.cached).toBe(false);
      expect(r2.tag).toBe("run-2");
      expect(r2.model_fingerprint).not.toBe(fp1);
      expect(runOneShot).toHaveBeenCalledTimes(2);
    });

    // Disabled mode returns 503 cleanly
    await withServer({ modelDir, cacheDir, enabled: false, runOneShot }, async (baseUrl) => {
      const health = await fetch(`${baseUrl}/api/fingering/health`);
      expect(health.status).toBe(503);
      const pred = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(pred.status).toBe(503);
    });
  });

  it("supports ONNX-only model directories without .pt checkpoints", async () => {
    const dir = makeTempDir("af-onnx-only-");
    fs.writeFileSync(path.join(dir, "m1.onnx"), Buffer.from("fake-onnx-backbone"));
    fs.writeFileSync(path.join(dir, "m1.pair.onnx"), Buffer.from("fake-onnx-pair"));
    fs.writeFileSync(
      path.join(dir, "manifest.json"),
      JSON.stringify({
        format: "onnx-v1",
        precision: "fp32",
        version: "v2.9",
        use_tta: true,
        use_marginals: true,
        motif_pool: 0.0,
        models: [
          {
            file: "m1.onnx",
            pair_file: "m1.pair.onnx",
            arch: "bilstm",
            in_dim: 240,
            repr_dim: 448,
            crf_order: 2,
            use_tta_default: false,
            inputs: ["x"],
            weight: 1.0,
            temperature: 1.35,
          },
        ],
      }),
      "utf-8"
    );

    const fp = computeModelFingerprint(dir);
    expect(fp.ok).toBe(true);
    expect(fp.hasOnnx).toBe(true);
    expect(fp.hasTorch).toBe(false);
    expect(fp.precision).toBe("fp32");
    expect(fp.modelsCount).toBe(1);

    const cacheDir = makeTempDir("af-onnx-cache-");
    const runOneShot = vi.fn(async () => makeFakeInferenceOutput("onnx-only"));
    await withServer({ modelDir: dir, cacheDir, runOneShot }, async (baseUrl) => {
      const healthRes = await fetch(`${baseUrl}/api/fingering/health`);
      expect(healthRes.status).toBe(200);
      const health = (await healthRes.json()) as Record<string, unknown>;
      expect(health.ok).toBe(true);
      expect(health.backend).toBe("onnx");
      expect(health.precision).toBe("fp32");
    });
  });

  it("executes real one-shot Python inference subprocess and persists to disk cache when local weights exist", async () => {
    const realModelDir = path.resolve(process.cwd(), "models", "local-service");
    const info = computeModelFingerprint(realModelDir);
    if (!info.ok) {
      // Skip only in CI/environments without downloaded weights
      return;
    }

    const cacheDir = makeTempDir("af-real-cache-");
    await withServer({ modelDir: realModelDir, cacheDir }, async (baseUrl) => {
      const healthRes = await fetch(`${baseUrl}/api/fingering/health`);
      if (healthRes.status !== 200) return;

      const res1 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      expect(res1.status).toBe(200);
      const body1 = (await res1.json()) as {
        cached: boolean;
        mode: string;
        backend?: string;
        hands: { RH: { unary: number[][] } };
      };
      expect(body1.cached).toBe(false);
      expect(body1.mode).toBe("on-demand");
      if (info.hasOnnx) {
        expect(body1.backend).toBe("onnx");
      }
      expect(body1.hands.RH.unary).toHaveLength(2);
      expect(body1.hands.RH.unary[0]).toHaveLength(5);

      // Second request hits memory cache immediately
      const res2 = await fetch(`${baseUrl}/api/fingering/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(SAMPLE_REQUEST),
      });
      const body2 = (await res2.json()) as { cached: boolean; cache_source: string };
      expect(body2.cached).toBe(true);
      expect(body2.cache_source).toBe("memory");
    });
  }, 30_000);
});
