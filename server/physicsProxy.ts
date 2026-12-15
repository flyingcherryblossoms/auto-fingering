import http, { type IncomingHttpHeaders, type IncomingMessage, type ServerResponse } from "node:http";
import https from "node:https";
import type { Duplex } from "node:stream";
import type { Plugin } from "vite";

const DEFAULT_PHYSICS_BACKEND_URL = "http://127.0.0.1:8766";
const PHYSICS_PREFIX = "/api/physics";
const UPSTREAM_TIMEOUT_MS = 120_000;
const UNAVAILABLE_BODY = JSON.stringify({
  status: "unavailable",
  detail: "Physics backend unreachable",
});

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "proxy-connection",
  "te",
  "trailers",
  "transfer-encoding",
  "upgrade",
]);

export interface PhysicsProxyOptions {
  targetUrl?: string;
}

interface MatchedRoute {
  pathname: string;
  search: string;
}

function matchPhysicsRoute(rawUrl: string | undefined): MatchedRoute | null {
  const url = new URL(rawUrl ?? "/", "http://localhost");
  if (url.pathname === PHYSICS_PREFIX || url.pathname.startsWith(`${PHYSICS_PREFIX}/`)) {
    return { pathname: url.pathname, search: url.search };
  }
  return null;
}

function resolveTarget(explicitTarget?: string): URL {
  const raw = explicitTarget || process.env.PHYSICS_BACKEND_URL || DEFAULT_PHYSICS_BACKEND_URL;
  return new URL(raw);
}

function targetPort(target: URL): number {
  if (target.port) return Number(target.port);
  return target.protocol === "https:" ? 443 : 80;
}

function buildUpstreamPath(target: URL, matched: MatchedRoute): string {
  const basePath = target.pathname.replace(/\/$/, "");
  return `${basePath}${matched.pathname}${matched.search}`;
}

function toHeaderValue(value: string | string[] | undefined): string | undefined {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.join(", ");
  return undefined;
}

function buildUpstreamHeaders(
  rawHeaders: IncomingHttpHeaders,
  target: URL,
  options: { keepUpgrade: boolean; encrypted: boolean; remoteAddress?: string }
): Record<string, string | string[]> {
  const out: Record<string, string | string[]> = {};
  for (const [rawKey, value] of Object.entries(rawHeaders)) {
    if (value === undefined) continue;
    const key = rawKey.toLowerCase();
    if (key.startsWith(":") || key === "host") continue;
    if (HOP_BY_HOP_HEADERS.has(key)) {
      if (options.keepUpgrade && (key === "upgrade" || key === "connection")) {
        out[key] = value;
      }
      continue;
    }
    out[key] = value;
  }

  out.host = target.host;
  const forwardedHost = toHeaderValue(rawHeaders[":authority"]) ?? toHeaderValue(rawHeaders.host);
  if (forwardedHost) {
    out["x-forwarded-host"] = forwardedHost;
  }
  out["x-forwarded-proto"] =
    toHeaderValue(rawHeaders[":scheme"]) ?? (options.encrypted ? "https" : "http");
  if (options.remoteAddress) {
    const prior = toHeaderValue(rawHeaders["x-forwarded-for"]);
    out["x-forwarded-for"] = prior ? `${prior}, ${options.remoteAddress}` : options.remoteAddress;
  }
  if (options.keepUpgrade) {
    out.connection = "Upgrade";
    if (!out.upgrade) {
      out.upgrade = "websocket";
    }
  }
  return out;
}

function filterResponseHeaders(rawHeaders: IncomingHttpHeaders): Record<string, string | string[]> {
  const out: Record<string, string | string[]> = {};
  for (const [rawKey, value] of Object.entries(rawHeaders)) {
    if (value === undefined) continue;
    const key = rawKey.toLowerCase();
    if (key.startsWith(":") || HOP_BY_HOP_HEADERS.has(key)) continue;
    out[key] = value;
  }
  return out;
}

function sendHttpUnavailable(res: ServerResponse): void {
  if (res.writableEnded || res.destroyed) return;
  if (!res.headersSent) {
    res.statusCode = 503;
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.end(UNAVAILABLE_BODY);
    return;
  }
  res.destroy();
}

function sendUpgradeUnavailable(socket: Duplex): void {
  if (socket.destroyed || !socket.writable) return;
  socket.write(
    "HTTP/1.1 503 Service Unavailable\r\n" +
      "Content-Type: application/json; charset=utf-8\r\n" +
      `Content-Length: ${Buffer.byteLength(UNAVAILABLE_BODY)}\r\n` +
      "Connection: close\r\n\r\n" +
      UNAVAILABLE_BODY
  );
  socket.end();
}

export function createPhysicsHttpMiddleware(options?: PhysicsProxyOptions) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    const matched = matchPhysicsRoute(req.url);
    if (!matched) return next();

    let target: URL;
    try {
      target = resolveTarget(options?.targetUrl);
    } catch {
      sendHttpUnavailable(res);
      return;
    }

    const transport = target.protocol === "https:" ? https : http;
    const encrypted = Boolean((req.socket as { encrypted?: boolean } | undefined)?.encrypted);
    const headers = buildUpstreamHeaders(req.headers, target, {
      keepUpgrade: false,
      encrypted,
      remoteAddress: req.socket?.remoteAddress,
    });

    let settled = false;
    const upstreamReq = transport.request(
      {
        hostname: target.hostname,
        port: targetPort(target),
        path: buildUpstreamPath(target, matched),
        method: req.method ?? "GET",
        headers,
      },
      (upstreamRes) => {
        settled = true;
        if (res.writableEnded || res.destroyed) {
          upstreamRes.resume();
          return;
        }
        const statusCode = upstreamRes.statusCode ?? 502;
        res.writeHead(statusCode, filterResponseHeaders(upstreamRes.headers));
        upstreamRes.on("error", () => {
          if (!res.writableEnded) res.destroy();
        });
        upstreamRes.pipe(res);
      }
    );

    upstreamReq.setTimeout(UPSTREAM_TIMEOUT_MS, () => {
      upstreamReq.destroy(new Error("Upstream physics backend timed out"));
    });

    upstreamReq.on("error", () => {
      if (!settled) {
        settled = true;
        sendHttpUnavailable(res);
      } else if (!res.writableEnded) {
        res.destroy();
      }
    });

    req.on("aborted", () => {
      upstreamReq.destroy();
    });
    res.on("close", () => {
      if (!res.writableEnded) upstreamReq.destroy();
    });

    req.pipe(upstreamReq);
  };
}

function attachPhysicsUpgradeHandler(
  httpServer: { on: (event: "upgrade", listener: (req: IncomingMessage, socket: Duplex, head: Buffer) => void) => unknown } | null | undefined,
  options?: PhysicsProxyOptions
): void {
  if (!httpServer) return;

  httpServer.on("upgrade", (req: IncomingMessage, socket: Duplex, head: Buffer) => {
    const matched = matchPhysicsRoute(req.url);
    if (!matched) return;

    let target: URL;
    try {
      target = resolveTarget(options?.targetUrl);
    } catch {
      sendUpgradeUnavailable(socket);
      return;
    }

    const transport = target.protocol === "https:" ? https : http;
    const encrypted = Boolean((req.socket as { encrypted?: boolean } | undefined)?.encrypted);
    const headers = buildUpstreamHeaders(req.headers, target, {
      keepUpgrade: true,
      encrypted,
      remoteAddress: req.socket?.remoteAddress,
    });

    const upstreamReq = transport.request({
      hostname: target.hostname,
      port: targetPort(target),
      path: buildUpstreamPath(target, matched),
      method: req.method ?? "GET",
      headers,
    });

    const cleanup = () => {
      if (!upstreamReq.destroyed) upstreamReq.destroy();
    };
    socket.on("error", cleanup);
    socket.on("close", cleanup);

    upstreamReq.on("upgrade", (upstreamRes, upstreamSocket, upstreamHead) => {
      if (socket.destroyed) {
        upstreamSocket.destroy();
        return;
      }
      const headerLines: string[] = [];
      for (let i = 0; i + 1 < upstreamRes.rawHeaders.length; i += 2) {
        headerLines.push(`${upstreamRes.rawHeaders[i]}: ${upstreamRes.rawHeaders[i + 1]}`);
      }
      socket.write(`HTTP/1.1 101 Switching Protocols\r\n${headerLines.join("\r\n")}\r\n\r\n`);
      if (upstreamHead.length > 0) socket.write(upstreamHead);
      if (head.length > 0) upstreamSocket.write(head);

      upstreamSocket.on("error", () => socket.destroy());
      socket.on("error", () => upstreamSocket.destroy());
      upstreamSocket.on("close", () => {
        if (!socket.destroyed) socket.end();
      });
      socket.on("close", () => {
        if (!upstreamSocket.destroyed) upstreamSocket.end();
      });

      upstreamSocket.pipe(socket);
      socket.pipe(upstreamSocket);
    });

    upstreamReq.on("response", (upstreamRes) => {
      if (socket.destroyed) {
        upstreamRes.resume();
        return;
      }
      const status = upstreamRes.statusCode ?? 502;
      const statusText = upstreamRes.statusMessage ?? "Bad Gateway";
      const headerLines: string[] = [];
      for (const [k, v] of Object.entries(filterResponseHeaders(upstreamRes.headers))) {
        headerLines.push(`${k}: ${Array.isArray(v) ? v.join(", ") : v}`);
      }
      headerLines.push("connection: close");
      socket.write(`HTTP/1.1 ${status} ${statusText}\r\n${headerLines.join("\r\n")}\r\n\r\n`);
      upstreamRes.pipe(socket);
    });

    upstreamReq.on("error", () => {
      sendUpgradeUnavailable(socket);
    });

    upstreamReq.end();
  });
}

/**
 * Proxies `/api/physics` (HTTP and WebSocket upgrades) over Vite dev/preview HTTPS servers
 * to the local Python MuJoCo backend without CORS or mixed-content errors.
 */
export function physicsProxyPlugin(options?: PhysicsProxyOptions): Plugin {
  const middleware = createPhysicsHttpMiddleware(options);
  return {
    name: "physics-proxy",
    configureServer(server) {
      server.middlewares.use(middleware);
      attachPhysicsUpgradeHandler(server.httpServer, options);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
      attachPhysicsUpgradeHandler(server.httpServer, options);
    },
  };
}
