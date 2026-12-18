import { createHash, randomBytes } from "node:crypto";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http, { type IncomingMessage, type ServerResponse } from "node:http";
import https from "node:https";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import type { Plugin } from "vite";

const FINGERING_PREFIX = "/api/fingering";
const MAX_REQUEST_BYTES = 25 * 1024 * 1024;
const DEFAULT_MAX_MEMORY_ENTRIES = 32;
const DEFAULT_MAX_DISK_ENTRIES = 256;
const DEFAULT_TIMEOUT_MS = 180_000;
const DISK_CACHE_SCHEMA_VERSION = 1;

export interface HandPredictPayload {
  hand: "RH" | "LH";
  sec: number;
  notes: number[][];
  anchors?: number[] | null;
  other_hand_notes?: number[][] | null;
}

export interface FingeringPredictRequest {
  hands: HandPredictPayload[];
  bypass_cache?: boolean;
}

export interface OneShotContext {
  pythonBin: string;
  scriptPath: string;
  modelDir: string;
  timeoutMs: number;
}

export interface FingeringPluginOptions {
  rootDir?: string;
  modelDir?: string;
  cacheDir?: string;
  pythonBin?: string;
  enabled?: boolean;
  remoteTargetUrl?: string;
  maxMemoryEntries?: number;
  maxDiskEntries?: number;
  timeoutMs?: number;
  runOneShot?: (
    payload: FingeringPredictRequest,
    context: OneShotContext
  ) => Promise<Record<string, unknown>>;
}

interface ModelManifestInfo {
  ok: boolean;
  fingerprint: string;
  version: string;
  modelsCount: number;
  useMarginals: boolean;
  useTta: boolean;
  motifPool: number;
  hasOnnx?: boolean;
  hasTorch?: boolean;
  precision?: string;
  structuredWeights?: Record<string, number>;
  error?: string;
}

interface PythonRuntimeCaps {
  pythonBin: string;
  hasOnnx: boolean;
  hasTorch: boolean;
}

interface DiskCacheEnvelope {
  schemaVersion: number;
  cacheKey: string;
  modelFingerprint: string;
  createdAtMs: number;
  response: Record<string, unknown>;
}

function sendJson(res: ServerResponse, statusCode: number, body: unknown): void {
  if (res.writableEnded || res.destroyed) return;
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(body));
}

function readJsonBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let rejected = false;

    req.on("data", (chunk: Buffer) => {
      if (rejected) return;
      size += chunk.length;
      if (size > MAX_REQUEST_BYTES) {
        rejected = true;
        reject(new Error("PAYLOAD_TOO_LARGE"));
        return;
      }
      chunks.push(chunk);
    });
    req.on("error", (err) => {
      if (!rejected) {
        rejected = true;
        reject(err);
      }
    });
    req.on("end", () => {
      if (rejected) return;
      try {
        const text = Buffer.concat(chunks).toString("utf-8");
        resolve(text ? JSON.parse(text) : {});
      } catch {
        reject(new Error("INVALID_JSON"));
      }
    });
  });
}

function validatePredictRequest(raw: unknown): FingeringPredictRequest | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  if (!Array.isArray(obj.hands)) return null;
  const hands: HandPredictPayload[] = [];
  for (const item of obj.hands) {
    if (!item || typeof item !== "object") return null;
    const h = item as Record<string, unknown>;
    if (h.hand !== "RH" && h.hand !== "LH") return null;
    if (typeof h.sec !== "number" || !Number.isFinite(h.sec) || h.sec <= 0) return null;
    if (!Array.isArray(h.notes)) return null;
    hands.push({
      hand: h.hand,
      sec: h.sec,
      notes: h.notes as number[][],
      ...(Array.isArray(h.anchors) ? { anchors: h.anchors as number[] } : {}),
      ...(Array.isArray(h.other_hand_notes)
        ? { other_hand_notes: h.other_hand_notes as number[][] }
        : {}),
    });
  }
  return {
    hands,
    bypass_cache: Boolean(obj.bypass_cache),
  };
}

function validateOnnxBundle(
  onnxDir: string,
  expectedSourceSha?: string
): {
  ok: boolean;
  rawManifest: string;
  parsed: Record<string, unknown>;
  fileStamps: string[];
  precision: string;
} | null {
  const manifestPath = path.join(onnxDir, "manifest.json");
  if (!fs.existsSync(manifestPath)) return null;
  let rawManifest: string;
  let parsed: Record<string, unknown>;
  try {
    rawManifest = fs.readFileSync(manifestPath, "utf-8");
    parsed = JSON.parse(rawManifest) as Record<string, unknown>;
  } catch {
    return null;
  }
  if (parsed.format !== "onnx-v1") return null;
  if (
    expectedSourceSha &&
    typeof parsed.source_manifest_sha256 === "string" &&
    parsed.source_manifest_sha256 &&
    parsed.source_manifest_sha256 !== expectedSourceSha
  ) {
    return null;
  }
  const models = Array.isArray(parsed.models) ? parsed.models : [];
  if (models.length === 0) return null;

  const fileStamps: string[] = [];
  for (const entry of models) {
    if (!entry || typeof entry !== "object") return null;
    const rec = entry as { file?: unknown; pair_file?: unknown };
    if (typeof rec.file !== "string" || !rec.file) return null;
    const bbPath = path.join(onnxDir, rec.file);
    if (!fs.existsSync(bbPath)) return null;
    const bbStat = fs.statSync(bbPath);
    fileStamps.push(`onnx:${rec.file}:${bbStat.size}:${Math.trunc(bbStat.mtimeMs)}`);
    if (typeof rec.pair_file === "string" && rec.pair_file) {
      const prPath = path.join(onnxDir, rec.pair_file);
      if (!fs.existsSync(prPath)) return null;
      const prStat = fs.statSync(prPath);
      fileStamps.push(`onnx:${rec.pair_file}:${prStat.size}:${Math.trunc(prStat.mtimeMs)}`);
    }
  }
  return {
    ok: true,
    rawManifest,
    parsed,
    fileStamps,
    precision: typeof parsed.precision === "string" ? parsed.precision : "fp32",
  };
}

export function computeModelFingerprint(modelDir: string): ModelManifestInfo {
  const manifestPath = path.join(modelDir, "manifest.json");
  const nestedOnnxDir = path.join(modelDir, "onnx");

  // Support direct ONNX-only directory (`<modelDir>/manifest.json` with format="onnx-v1")
  const directOnnx = validateOnnxBundle(modelDir);
  if (directOnnx) {
    const hash = createHash("sha256");
    hash.update(directOnnx.rawManifest);
    for (const stamp of directOnnx.fileStamps) hash.update(`|${stamp}`);
    const parsed = directOnnx.parsed;
    const models = Array.isArray(parsed.models) ? parsed.models : [];
    return {
      ok: true,
      fingerprint: hash.digest("hex").slice(0, 24),
      version: String(parsed.version ?? "v2.9"),
      modelsCount: models.length,
      useMarginals: Boolean(parsed.use_marginals ?? true),
      useTta: Boolean(parsed.use_tta ?? true),
      motifPool: Number(parsed.motif_pool ?? 0),
      hasOnnx: true,
      hasTorch: false,
      precision: directOnnx.precision,
      structuredWeights:
        parsed.structured_weights && typeof parsed.structured_weights === "object"
          ? (parsed.structured_weights as Record<string, number>)
          : undefined,
    };
  }

  // Support nested ONNX-only directory (`<modelDir>/onnx/manifest.json` without .pt files)
  if (!fs.existsSync(manifestPath)) {
    const nestedOnlyOnnx = validateOnnxBundle(nestedOnnxDir);
    if (nestedOnlyOnnx) {
      const hash = createHash("sha256");
      hash.update(nestedOnlyOnnx.rawManifest);
      for (const stamp of nestedOnlyOnnx.fileStamps) hash.update(`|${stamp}`);
      const parsed = nestedOnlyOnnx.parsed;
      const models = Array.isArray(parsed.models) ? parsed.models : [];
      return {
        ok: true,
        fingerprint: hash.digest("hex").slice(0, 24),
        version: String(parsed.version ?? "v2.9"),
        modelsCount: models.length,
        useMarginals: Boolean(parsed.use_marginals ?? true),
        useTta: Boolean(parsed.use_tta ?? true),
        motifPool: Number(parsed.motif_pool ?? 0),
        hasOnnx: true,
        hasTorch: false,
        precision: nestedOnlyOnnx.precision,
        structuredWeights:
          parsed.structured_weights && typeof parsed.structured_weights === "object"
            ? (parsed.structured_weights as Record<string, number>)
            : undefined,
      };
    }
    return {
      ok: false,
      fingerprint: "",
      version: "",
      modelsCount: 0,
      useMarginals: true,
      useTta: true,
      motifPool: 0,
      error: `缺少指法模型权重 (${manifestPath})。请先运行 scripts/fingering/download_weights.py 下载权重。`,
    };
  }

  let rawManifestBytes: Buffer;
  let rawManifest: string;
  let parsed: Record<string, unknown>;
  try {
    rawManifestBytes = fs.readFileSync(manifestPath);
    rawManifest = rawManifestBytes.toString("utf-8");
    parsed = JSON.parse(rawManifest) as Record<string, unknown>;
  } catch (err) {
    return {
      ok: false,
      fingerprint: "",
      version: "",
      modelsCount: 0,
      useMarginals: true,
      useTta: true,
      motifPool: 0,
      error: `无法解析模型清单 (${manifestPath}): ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  const models = Array.isArray(parsed.models) ? parsed.models : [];
  if (models.length === 0) {
    return {
      ok: false,
      fingerprint: "",
      version: String(parsed.version ?? "v2.9"),
      modelsCount: 0,
      useMarginals: Boolean(parsed.use_marginals ?? true),
      useTta: Boolean(parsed.use_tta ?? true),
      motifPool: Number(parsed.motif_pool ?? 0),
      error: `模型清单中未配置任何权重文件 (${manifestPath})`,
    };
  }

  const sourceManifestSha = createHash("sha256").update(rawManifestBytes).digest("hex");
  const nestedOnnx = validateOnnxBundle(nestedOnnxDir, sourceManifestSha);

  const hash = createHash("sha256");
  hash.update(rawManifest);

  let allPtPresent = true;
  for (const entry of models) {
    if (!entry || typeof entry !== "object" || typeof (entry as { file?: unknown }).file !== "string") {
      return {
        ok: false,
        fingerprint: "",
        version: String(parsed.version ?? "v2.9"),
        modelsCount: 0,
        useMarginals: Boolean(parsed.use_marginals ?? true),
        useTta: Boolean(parsed.use_tta ?? true),
        motifPool: Number(parsed.motif_pool ?? 0),
        error: `模型清单条目缺少 file 字段 (${manifestPath})`,
      };
    }
    const file = (entry as { file: string }).file;
    const ckptPath = path.join(modelDir, file);
    if (!fs.existsSync(ckptPath)) {
      allPtPresent = false;
      if (!nestedOnnx) {
        return {
          ok: false,
          fingerprint: "",
          version: String(parsed.version ?? "v2.9"),
          modelsCount: 0,
          useMarginals: Boolean(parsed.use_marginals ?? true),
          useTta: Boolean(parsed.use_tta ?? true),
          motifPool: Number(parsed.motif_pool ?? 0),
          error: `缺少指法权重文件: ${ckptPath}`,
        };
      }
      continue;
    }
    const stat = fs.statSync(ckptPath);
    hash.update(`|${file}:${stat.size}:${Math.trunc(stat.mtimeMs)}`);
  }

  if (nestedOnnx) {
    hash.update(`|onnx_precision:${nestedOnnx.precision}`);
    for (const stamp of nestedOnnx.fileStamps) hash.update(`|${stamp}`);
  }

  return {
    ok: true,
    fingerprint: hash.digest("hex").slice(0, 24),
    version: String(parsed.version ?? "v2.9"),
    modelsCount: models.length,
    useMarginals: Boolean(parsed.use_marginals ?? true),
    useTta: Boolean(parsed.use_tta ?? true),
    motifPool: Number(parsed.motif_pool ?? 0),
    hasOnnx: Boolean(nestedOnnx),
    hasTorch: allPtPresent,
    precision: nestedOnnx?.precision,
    structuredWeights:
      parsed.structured_weights && typeof parsed.structured_weights === "object"
        ? (parsed.structured_weights as Record<string, number>)
        : undefined,
  };
}

export function computePredictCacheKey(
  modelFingerprint: string,
  req: FingeringPredictRequest
): string {
  const canonicalHands = [...req.hands]
    .sort((a, b) => a.hand.localeCompare(b.hand))
    .map((h) => [
      h.hand,
      Number(h.sec.toFixed(8)),
      h.notes,
      h.anchors ?? [],
      h.other_hand_notes ?? null,
    ]);
  return createHash("sha256")
    .update(JSON.stringify([modelFingerprint, canonicalHands]))
    .digest("hex");
}

function isExecutableFile(candidate: string): boolean {
  try {
    fs.accessSync(candidate, fs.constants.X_OK);
    return fs.statSync(candidate).isFile();
  } catch {
    return false;
  }
}

function probePythonRuntime(pythonBin: string): PythonRuntimeCaps | null {
  try {
    const out = execFileSync(
      pythonBin,
      [
        "-c",
        "import importlib.util as u; np=u.find_spec('numpy') is not None; ort=u.find_spec('onnxruntime') is not None; th=u.find_spec('torch') is not None; print(f'{int(np)},{int(ort)},{int(th)}')",
      ],
      {
        stdio: ["ignore", "pipe", "ignore"],
        timeout: 15_000,
        encoding: "utf-8",
      }
    ).trim();
    const [hasNp, hasOrt, hasTh] = out.split(",").map((v) => v === "1");
    if (!hasNp || (!hasOrt && !hasTh)) return null;
    return { pythonBin, hasOnnx: hasOrt, hasTorch: hasTh };
  } catch {
    return null;
  }
}

function resolveOnDemandPython(
  rootDir: string,
  explicit?: string,
  hasOnnxBundle = true,
  hasTorchBundle = true
): PythonRuntimeCaps | null {
  const isCompatible = (caps: PythonRuntimeCaps | null): caps is PythonRuntimeCaps => {
    if (!caps) return false;
    return (hasOnnxBundle && caps.hasOnnx) || (hasTorchBundle && caps.hasTorch);
  };

  const envPy = explicit || process.env.FINGERING_PYTHON;
  if (envPy) {
    if ((envPy.includes("/") || envPy.includes(path.sep)) && !isExecutableFile(envPy)) {
      return null;
    }
    const caps = probePythonRuntime(envPy);
    return isCompatible(caps) ? caps : null;
  }

  const candidates: string[] = [
    path.join(rootDir, ".venv-fingering", "bin", "python3"),
    path.join(rootDir, ".venv-fingering", "bin", "python"),
    path.join(rootDir, ".venv", "bin", "python3"),
    path.join(rootDir, ".venv", "bin", "python"),
    path.join(rootDir, ".venv-physics", "bin", "python3"),
    path.join(rootDir, ".venv-physics", "bin", "python"),
  ];
  if (process.env.VIRTUAL_ENV) {
    candidates.push(
      path.join(process.env.VIRTUAL_ENV, "bin", "python3"),
      path.join(process.env.VIRTUAL_ENV, "bin", "python")
    );
  }
  candidates.push("/root/venv-314/bin/python3", "python3", "python3.12", "python3.11", "python");

  let fallbackTorch: PythonRuntimeCaps | null = null;
  for (const cand of candidates) {
    if ((cand.includes("/") || cand.includes(path.sep)) && !isExecutableFile(cand)) {
      continue;
    }
    const caps = probePythonRuntime(cand);
    if (!isCompatible(caps)) continue;
    if (hasOnnxBundle && caps.hasOnnx) {
      return caps;
    }
    if (!fallbackTorch) {
      fallbackTorch = caps;
    }
  }
  return fallbackTorch;
}

export function defaultRunOneShot(
  payload: FingeringPredictRequest,
  context: OneShotContext
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const token = randomBytes(8).toString("hex");
    const tmpBase = path.join(os.tmpdir(), `auto-fingering-${process.pid}-${token}`);
    const inputPath = `${tmpBase}-in.json`;
    const outputPath = `${tmpBase}-out.json`;

    const cleanup = () => {
      try {
        fs.rmSync(inputPath, { force: true });
      } catch {
        /* ignore */
      }
      try {
        fs.rmSync(outputPath, { force: true });
      } catch {
        /* ignore */
      }
    };

    try {
      fs.writeFileSync(inputPath, JSON.stringify({ hands: payload.hands }), "utf-8");
    } catch (err) {
      cleanup();
      reject(err);
      return;
    }

    const child = spawn(
      context.pythonBin,
      [
        context.scriptPath,
        "--oneshot",
        "--model-dir",
        context.modelDir,
        "--input",
        inputPath,
        "--output",
        outputPath,
      ],
      {
        stdio: ["ignore", "pipe", "pipe"],
        env: {
          ...process.env,
          MALLOC_ARENA_MAX: process.env.MALLOC_ARENA_MAX || "2",
          OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || "4",
          MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || "4",
          OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS || "4",
          FINGERING_MODEL_DIR: context.modelDir,
        },
      }
    );

    const stderrChunks: Buffer[] = [];
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill("SIGKILL");
      cleanup();
      reject(new Error(`单次指法推理超时（>${Math.round(context.timeoutMs / 1000)}s）`));
    }, context.timeoutMs);

    child.stderr.on("data", (chunk: Buffer) => {
      if (stderrChunks.length < 64) stderrChunks.push(chunk);
    });

    child.on("error", (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      cleanup();
      reject(new Error(`无法启动指法推理进程 (${context.pythonBin}): ${err.message}`));
    });

    child.on("close", (code, signal) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);

      if (code !== 0) {
        const stderrText = Buffer.concat(stderrChunks).toString("utf-8").trim();
        cleanup();
        const detail = stderrText ? stderrText.split("\n").slice(-6).join(" | ") : `exit=${code} signal=${signal ?? ""}`;
        reject(new Error(`指法推理进程失败: ${detail}`));
        return;
      }

      try {
        const raw = fs.readFileSync(outputPath, "utf-8");
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        cleanup();
        resolve(parsed);
      } catch (err) {
        cleanup();
        reject(new Error(`读取指法推理输出失败: ${err instanceof Error ? err.message : String(err)}`));
      }
    });
  });
}

function proxyToRemoteTarget(
  req: IncomingMessage,
  res: ServerResponse,
  remoteTargetUrl: string,
  subPath: string
): void {
  let target: URL;
  try {
    target = new URL(remoteTargetUrl);
  } catch {
    sendJson(res, 503, { ok: false, error: `Invalid FINGERING_API_TARGET: ${remoteTargetUrl}` });
    return;
  }

  const transport = target.protocol === "https:" ? https : http;
  const basePath = target.pathname.replace(/\/$/, "");
  const upstreamPath = `${basePath}${subPath}`;

  const headers: Record<string, string | string[]> = {};
  for (const [key, value] of Object.entries(req.headers)) {
    if (value === undefined) continue;
    const lower = key.toLowerCase();
    if (lower === "host" || lower.startsWith(":")) continue;
    headers[lower] = value;
  }
  headers.host = target.host;

  const upstreamReq = transport.request(
    {
      hostname: target.hostname,
      port: target.port ? Number(target.port) : target.protocol === "https:" ? 443 : 80,
      path: upstreamPath,
      method: req.method ?? "GET",
      headers,
    },
    (upstreamRes) => {
      res.writeHead(upstreamRes.statusCode ?? 502, upstreamRes.headers);
      upstreamRes.pipe(res);
    }
  );

  upstreamReq.setTimeout(DEFAULT_TIMEOUT_MS, () => {
    upstreamReq.destroy(new Error("Upstream fingering service timed out"));
  });

  upstreamReq.on("error", () => {
    sendJson(res, 503, { ok: false, error: "Remote fingering service unreachable" });
  });

  req.pipe(upstreamReq);
}

export function createFingeringMiddleware(options?: FingeringPluginOptions) {
  const rootDir = options?.rootDir ?? process.cwd();
  const modelDir = options?.modelDir ?? process.env.FINGERING_MODEL_DIR ?? path.join(rootDir, "models", "local-service");
  const cacheDir =
    options?.cacheDir ??
    process.env.FINGERING_CACHE_DIR ??
    path.join(rootDir, "uploaded-scores", ".fingering-cache");
  const scriptPath = path.join(rootDir, "server", "fingering_service.py");
  const maxMemoryEntries = options?.maxMemoryEntries ?? DEFAULT_MAX_MEMORY_ENTRIES;
  const maxDiskEntries = options?.maxDiskEntries ?? DEFAULT_MAX_DISK_ENTRIES;
  const timeoutMs = options?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const runOneShot = options?.runOneShot ?? defaultRunOneShot;

  const memoryCache = new Map<string, Record<string, unknown>>();
  const inFlight = new Map<string, Promise<Record<string, unknown>>>();
  let queueTail: Promise<void> = Promise.resolve();
  let cachedPythonCaps: PythonRuntimeCaps | null | undefined = undefined;
  let cachedPythonManifestKey = "";

  function isEnabled(): boolean {
    if (options?.enabled !== undefined) return options.enabled;
    return process.env.FINGERING_ENABLED !== "0" && process.env.ENABLE_FINGERING !== "0";
  }

  function getRemoteTargetUrl(): string | undefined {
    const raw = options?.remoteTargetUrl ?? process.env.FINGERING_API_TARGET ?? process.env.FINGERING_SERVICE_URL;
    const trimmed = raw?.trim();
    return trimmed ? trimmed : undefined;
  }

  function getPythonCaps(manifestInfo: ModelManifestInfo): PythonRuntimeCaps | null {
    if (options?.runOneShot) {
      return {
        pythonBin: options.pythonBin ?? "mock-python",
        hasOnnx: Boolean(manifestInfo.hasOnnx),
        hasTorch: true,
      };
    }
    const key = `${Boolean(manifestInfo.hasOnnx)}:${Boolean(manifestInfo.hasTorch)}`;
    if (cachedPythonCaps === undefined || cachedPythonManifestKey !== key) {
      cachedPythonCaps = resolveOnDemandPython(
        rootDir,
        options?.pythonBin,
        Boolean(manifestInfo.hasOnnx),
        Boolean(manifestInfo.hasTorch)
      );
      cachedPythonManifestKey = key;
    }
    return cachedPythonCaps;
  }

  function rememberMemory(key: string, value: Record<string, unknown>): void {
    memoryCache.delete(key);
    memoryCache.set(key, value);
    while (memoryCache.size > maxMemoryEntries) {
      const oldest = memoryCache.keys().next().value;
      if (oldest === undefined) break;
      memoryCache.delete(oldest);
    }
  }

  function diskFilePath(key: string): string {
    return path.join(cacheDir, `${key}.json.gz`);
  }

  function readDiskCache(key: string, expectedFingerprint: string): Record<string, unknown> | null {
    const file = diskFilePath(key);
    if (!fs.existsSync(file)) return null;
    try {
      const compressed = fs.readFileSync(file);
      const raw = zlib.gunzipSync(compressed).toString("utf-8");
      const envelope = JSON.parse(raw) as Partial<DiskCacheEnvelope>;
      if (
        envelope.schemaVersion !== DISK_CACHE_SCHEMA_VERSION ||
        envelope.cacheKey !== key ||
        envelope.modelFingerprint !== expectedFingerprint ||
        !envelope.response ||
        typeof envelope.response !== "object"
      ) {
        fs.rmSync(file, { force: true });
        return null;
      }
      // Best-effort touch mtime for LRU pruning.
      const now = new Date();
      try {
        fs.utimesSync(file, now, now);
      } catch {
        /* ignore */
      }
      return envelope.response;
    } catch {
      try {
        fs.rmSync(file, { force: true });
      } catch {
        /* ignore */
      }
      return null;
    }
  }

  function pruneDiskCache(): void {
    try {
      const files = fs
        .readdirSync(cacheDir)
        .filter((f) => f.endsWith(".json.gz"))
        .map((f) => {
          const full = path.join(cacheDir, f);
          const stat = fs.statSync(full);
          return { full, mtimeMs: stat.mtimeMs };
        });
      if (files.length <= maxDiskEntries) return;
      files.sort((a, b) => a.mtimeMs - b.mtimeMs);
      const removeCount = files.length - maxDiskEntries;
      for (let i = 0; i < removeCount; i++) {
        fs.rmSync(files[i].full, { force: true });
      }
    } catch {
      /* ignore */
    }
  }

  function writeDiskCache(key: string, modelFingerprint: string, response: Record<string, unknown>): void {
    try {
      fs.mkdirSync(cacheDir, { recursive: true });
      const envelope: DiskCacheEnvelope = {
        schemaVersion: DISK_CACHE_SCHEMA_VERSION,
        cacheKey: key,
        modelFingerprint,
        createdAtMs: Date.now(),
        response,
      };
      const compressed = zlib.gzipSync(Buffer.from(JSON.stringify(envelope), "utf-8"));
      const targetFile = diskFilePath(key);
      const tmpFile = `${targetFile}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
      fs.writeFileSync(tmpFile, compressed);
      fs.renameSync(tmpFile, targetFile);
      pruneDiskCache();
    } catch {
      /* non-fatal: inference succeeded even if disk cache write failed */
    }
  }

  function getDiskCacheStats(): { entries: number; bytes: number } {
    if (!fs.existsSync(cacheDir)) return { entries: 0, bytes: 0 };
    try {
      let entries = 0;
      let bytes = 0;
      for (const name of fs.readdirSync(cacheDir)) {
        if (!name.endsWith(".json.gz")) continue;
        const stat = fs.statSync(path.join(cacheDir, name));
        if (stat.isFile()) {
          entries += 1;
          bytes += stat.size;
        }
      }
      return { entries, bytes };
    } catch {
      return { entries: 0, bytes: 0 };
    }
  }

  function clearDiskCache(): number {
    if (!fs.existsSync(cacheDir)) return 0;
    let cleared = 0;
    try {
      for (const name of fs.readdirSync(cacheDir)) {
        if (!name.endsWith(".json.gz")) continue;
        fs.rmSync(path.join(cacheDir, name), { force: true });
        cleared += 1;
      }
    } catch {
      /* ignore */
    }
    return cleared;
  }

  function enqueueInference<T>(task: () => Promise<T>): Promise<T> {
    const next = queueTail.then(task, task);
    queueTail = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  return (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    const url = new URL(req.url ?? "/", "http://localhost");
    if (url.pathname !== FINGERING_PREFIX && !url.pathname.startsWith(`${FINGERING_PREFIX}/`)) {
      return next();
    }

    const subPath = url.pathname.slice(FINGERING_PREFIX.length) || "/";
    const remoteTarget = getRemoteTargetUrl();
    if (remoteTarget) {
      proxyToRemoteTarget(req, res, remoteTarget, `${subPath}${url.search}`);
      return;
    }

    if (req.method === "GET" && subPath === "/health") {
      if (!isEnabled()) {
        sendJson(res, 503, {
          ok: false,
          mode: "disabled",
          error: "高精度指法推理已禁用 (--no-fingering)",
        });
        return;
      }
      const manifestInfo = computeModelFingerprint(modelDir);
      if (!manifestInfo.ok) {
        sendJson(res, 503, {
          ok: false,
          mode: "on-demand",
          error: manifestInfo.error,
        });
        return;
      }
      const pyCaps = getPythonCaps(manifestInfo);
      if (!pyCaps) {
        sendJson(res, 503, {
          ok: false,
          mode: "on-demand",
          error:
            "未找到包含 onnxruntime/torch 与 numpy 的 Python 环境，无法执行按需指法推理（轻量安装: pip install -r server/requirements-service-lite.txt）。",
        });
        return;
      }
      const forcedBackend = (process.env.FINGERING_BACKEND || "auto").trim().toLowerCase();
      const activeBackend =
        forcedBackend === "torch" || forcedBackend === "pytorch"
          ? "torch"
          : manifestInfo.hasOnnx && pyCaps.hasOnnx
            ? "onnx"
            : "torch";
      const diskStats = getDiskCacheStats();
      sendJson(res, 200, {
        ok: true,
        mode: "on-demand",
        backend: activeBackend,
        ...(activeBackend === "onnx" && manifestInfo.precision ? { precision: manifestInfo.precision } : {}),
        version: manifestInfo.version,
        device: activeBackend === "onnx" ? "on-demand (onnx)" : "on-demand",
        base_models: manifestInfo.modelsCount,
        refiners: 0,
        ar_models: 0,
        models: manifestInfo.modelsCount,
        use_marginals: manifestInfo.useMarginals,
        use_tta: manifestInfo.useTta,
        motif_pool: manifestInfo.motifPool,
        structured_weights: manifestInfo.structuredWeights,
        model_fingerprint: manifestInfo.fingerprint,
        cache_entries: diskStats.entries,
        cache_memory_entries: memoryCache.size,
      });
      return;
    }

    if (subPath === "/cache") {
      if (req.method === "GET") {
        const diskStats = getDiskCacheStats();
        sendJson(res, 200, {
          ok: true,
          mode: "on-demand",
          cache_dir: cacheDir,
          memory_entries: memoryCache.size,
          disk_entries: diskStats.entries,
          disk_bytes: diskStats.bytes,
        });
        return;
      }
      if (req.method === "DELETE") {
        const clearedMemory = memoryCache.size;
        memoryCache.clear();
        const clearedDisk = clearDiskCache();
        sendJson(res, 200, {
          ok: true,
          cleared_memory: clearedMemory,
          cleared_disk: clearedDisk,
        });
        return;
      }
      sendJson(res, 405, { ok: false, error: "Method not allowed" });
      return;
    }

    if (req.method === "POST" && subPath === "/predict") {
      if (!isEnabled()) {
        sendJson(res, 503, {
          ok: false,
          error: "高精度指法推理已禁用 (--no-fingering)",
        });
        return;
      }

      const manifestInfo = computeModelFingerprint(modelDir);
      if (!manifestInfo.ok) {
        sendJson(res, 503, { ok: false, error: manifestInfo.error });
        return;
      }

      const pyCaps = getPythonCaps(manifestInfo);
      if (!pyCaps) {
        sendJson(res, 503, {
          ok: false,
          error:
            "未找到包含 onnxruntime/torch 与 numpy 的 Python 环境，无法执行按需指法推理（轻量安装: pip install -r server/requirements-service-lite.txt）。",
        });
        return;
      }
      const pythonBin = pyCaps.pythonBin;

      const bypassHeader = String(req.headers["x-bypass-cache"] ?? "").trim() === "1";

      void (async () => {
        let rawBody: unknown;
        try {
          rawBody = await readJsonBody(req);
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (msg === "PAYLOAD_TOO_LARGE") {
            sendJson(res, 413, { ok: false, error: "请求体过大" });
          } else {
            sendJson(res, 400, { ok: false, error: "请求体不是合法的 JSON" });
          }
          return;
        }

        const parsedReq = validatePredictRequest(rawBody);
        if (!parsedReq) {
          sendJson(res, 400, { ok: false, error: "无效的 /predict 请求参数" });
          return;
        }

        const bypassCache = bypassHeader || Boolean(parsedReq.bypass_cache);
        const cacheKey = computePredictCacheKey(manifestInfo.fingerprint, parsedReq);

        if (!bypassCache) {
          const memHit = memoryCache.get(cacheKey);
          if (memHit) {
            // Refresh LRU order.
            rememberMemory(cacheKey, memHit);
            sendJson(res, 200, {
              ...memHit,
              cached: true,
              cache_source: "memory",
              cache_key: cacheKey,
              model_fingerprint: manifestInfo.fingerprint,
              mode: "on-demand",
            });
            return;
          }

          const diskHit = readDiskCache(cacheKey, manifestInfo.fingerprint);
          if (diskHit) {
            rememberMemory(cacheKey, diskHit);
            sendJson(res, 200, {
              ...diskHit,
              cached: true,
              cache_source: "disk",
              cache_key: cacheKey,
              model_fingerprint: manifestInfo.fingerprint,
              mode: "on-demand",
            });
            return;
          }
        }

        const t0 = performance.now();
        let pending = !bypassCache ? inFlight.get(cacheKey) : undefined;
        let joinedInFlight = Boolean(pending);
        if (!pending) {
          pending = enqueueInference(async () => {
            const output = await runOneShot(parsedReq, {
              pythonBin,
              scriptPath,
              modelDir,
              timeoutMs,
            });
            rememberMemory(cacheKey, output);
            writeDiskCache(cacheKey, manifestInfo.fingerprint, output);
            return output;
          });
          inFlight.set(cacheKey, pending);
          void pending.finally(() => {
            if (inFlight.get(cacheKey) === pending) {
              inFlight.delete(cacheKey);
            }
          });
        }

        try {
          const result = await pending;
          sendJson(res, 200, {
            ...result,
            cached: joinedInFlight,
            cache_source: joinedInFlight ? "inflight" : "none",
            cache_key: cacheKey,
            model_fingerprint: manifestInfo.fingerprint,
            mode: "on-demand",
            elapsed_ms: Number((performance.now() - t0).toFixed(2)),
          });
        } catch (err) {
          sendJson(res, 500, {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      })();
      return;
    }

    sendJson(res, 404, { ok: false, error: `Unknown fingering endpoint: ${subPath}` });
  };
}

/**
 * Serves `/api/fingering` on-demand via one-shot Python inference subprocesses
 * backed by an L1 in-memory LRU cache and an L2 persistent gzipped disk cache.
 * No long-running Python daemon is kept alive between imports.
 */
export function fingeringInferencePlugin(options?: FingeringPluginOptions): Plugin {
  const middleware = createFingeringMiddleware(options);
  return {
    name: "fingering-on-demand",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}
