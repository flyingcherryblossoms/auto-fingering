import {
  HAND_SIM_PROTOCOL_VERSION,
  parseHandSimResponse,
  serializeHandSimRequest,
  type HandSimCacheStats,
  type HandSimRequest,
  type HandSimResponse,
} from "./protocol";

export const PHYSICS_API_BASE = "/api/physics";

export interface PhysicsHealthResponse {
  status: string;
  protocolVersion?: number;
  handModel?: string;
  mujocoVersion?: string;
  detail?: string;
}

export interface HandSimClientOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  healthTimeoutMs?: number;
  simulateTimeoutMs?: number;
}

function combineSignals(
  externalSignal: AbortSignal | undefined,
  timeoutMs: number
): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const onExternalAbort = () => controller.abort(externalSignal?.reason);
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timer = setTimeout(() => {
    controller.abort(new Error(`Physics request timed out after ${timeoutMs}ms`));
  }, timeoutMs);
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    },
  };
}

export interface FetchWindowsOptions {
  excludeIndices?: readonly number[];
  sampleRateHz?: number;
  waitMs?: number;
}

/**
 * Same-origin HTTP client for the local Python MuJoCo physics backend (`/api/physics`).
 */
export class HandSimClient {
  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;
  private readonly healthTimeoutMs: number;
  private readonly simulateTimeoutMs: number;
  readonly usesCustomFetch: boolean;

  constructor(options: HandSimClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? PHYSICS_API_BASE).replace(/\/$/, "");
    this.usesCustomFetch = Boolean(options.fetchFn);
    this.fetchFn =
      options.fetchFn ??
      ((input: RequestInfo | URL, init?: RequestInit) => globalThis.fetch(input, init));
    this.healthTimeoutMs = options.healthTimeoutMs ?? 3000;
    this.simulateTimeoutMs = options.simulateTimeoutMs ?? 30000;
  }

  getWebSocketUrl(): string | null {
    if (typeof window === "undefined" || !window.location) return null;
    if (this.baseUrl.startsWith("http://") || this.baseUrl.startsWith("https://")) {
      return `${this.baseUrl.replace(/^http/, "ws")}/ws`;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const prefix = this.baseUrl.startsWith("/") ? this.baseUrl : `/${this.baseUrl}`;
    return `${proto}//${window.location.host}${prefix}/ws`;
  }

  async checkHealth(signal?: AbortSignal): Promise<PhysicsHealthResponse | null> {
    const { signal: reqSignal, cleanup } = combineSignals(signal, this.healthTimeoutMs);
    try {
      const response = await this.fetchFn(`${this.baseUrl}/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: reqSignal,
      });
      if (!response.ok) return null;
      const data = (await response.json()) as Partial<PhysicsHealthResponse> | null;
      if (!data || data.status !== "ok") return null;
      if (
        data.protocolVersion !== undefined &&
        data.protocolVersion !== HAND_SIM_PROTOCOL_VERSION
      ) {
        return null;
      }
      return data as PhysicsHealthResponse;
    } catch {
      return null;
    } finally {
      cleanup();
    }
  }

  async simulate(
    request: HandSimRequest,
    signal?: AbortSignal
  ): Promise<HandSimResponse | null> {
    return this.postSimEndpoint("/simulate", request, signal);
  }

  async simulateWindow(
    request: HandSimRequest,
    signal?: AbortSignal
  ): Promise<HandSimResponse | null> {
    return this.postSimEndpoint("/simulate-window", request, signal);
  }

  private async postSimEndpoint(
    path: "/simulate" | "/simulate-window",
    request: HandSimRequest,
    signal?: AbortSignal
  ): Promise<HandSimResponse | null> {
    const { signal: reqSignal, cleanup } = combineSignals(signal, this.simulateTimeoutMs);
    try {
      const response = await this.fetchFn(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: serializeHandSimRequest(request),
        signal: reqSignal,
      });
      if (!response.ok) return null;
      const payload = await response.json();
      return parseHandSimResponse(payload);
    } catch {
      return null;
    } finally {
      cleanup();
    }
  }

  async fetchWindows(
    contactsHash: string,
    options: FetchWindowsOptions = {},
    signal?: AbortSignal
  ): Promise<HandSimResponse | null> {
    const params = new URLSearchParams();
    if (options.excludeIndices && options.excludeIndices.length > 0) {
      params.set("exclude", options.excludeIndices.join(","));
    }
    if (options.sampleRateHz !== undefined) {
      params.set("sampleRateHz", String(options.sampleRateHz));
    }
    if (options.waitMs !== undefined) {
      params.set("waitMs", String(Math.max(0, Math.round(options.waitMs))));
    }
    const qs = params.toString();
    const url = `${this.baseUrl}/windows/${encodeURIComponent(contactsHash)}${qs ? `?${qs}` : ""}`;
    const timeoutMs = Math.max(this.simulateTimeoutMs, (options.waitMs ?? 0) + 5000);
    const { signal: reqSignal, cleanup } = combineSignals(signal, timeoutMs);
    try {
      const response = await this.fetchFn(url, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: reqSignal,
      });
      if (!response.ok) return null;
      const payload = await response.json();
      return parseHandSimResponse(payload);
    } catch {
      return null;
    } finally {
      cleanup();
    }
  }

  async getCacheStats(signal?: AbortSignal): Promise<HandSimCacheStats | null> {
    const { signal: reqSignal, cleanup } = combineSignals(signal, this.healthTimeoutMs);
    try {
      const response = await this.fetchFn(`${this.baseUrl}/cache-stats`, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: reqSignal,
      });
      if (!response.ok) return null;
      return (await response.json()) as HandSimCacheStats;
    } catch {
      return null;
    } finally {
      cleanup();
    }
  }
}
