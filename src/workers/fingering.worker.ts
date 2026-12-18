import type { FingeringPrior } from "../domain/types";
import { getCachedPrior, loadPrior } from "../prior/loader";
import {
  checkRemoteServiceHealth,
  fetchStructuredRemotePrior,
  getCachedRemotePriorForScore,
} from "../prior/remoteService";
import { applyAnchorOverridesToSlices, localResolveFingering } from "../solver/localResolve";
import { solveFingering } from "../solver/solveFingering";
import type { WorkerRequest, WorkerResponse } from "./protocol";

interface WorkerScopeLike {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (msg: WorkerResponse) => void;
}

function requestedPrior(req: WorkerRequest) {
  if (req.type === "load-prior") return req.priorMode ?? "model-assist";
  return (req.lambda ?? 1) > 0 ? req.priorMode : undefined;
}

/**
 * Synchronous worker handler for heuristic or already-cached prior requests.
 */
export function handleWorkerRequest(
  req: WorkerRequest,
  priorOverride?: FingeringPrior | null
): WorkerResponse {
  try {
    if (req.type === "load-prior") {
      return {
        requestId: req.requestId,
        type: "prior-ready",
        ok: true,
        priorReady: true,
      };
    }

    const mode = requestedPrior(req);
    const activePrior =
      priorOverride !== undefined
        ? priorOverride
        : mode && mode !== "local-service"
          ? getCachedPrior(mode, req.customModelBaseUrl)
          : null;

    const result =
      req.type === "local-resolve"
        ? localResolveFingering({
            onsetSlices: req.onsetSlices,
            profile: req.profile,
            priorFingerByNoteUid: req.priorFingerByNoteUid,
            priorReleases: req.priorReleases,
            targetNoteUid: req.targetNoteUid,
            override: req.override,
            anchors: req.anchors,
            removedRawAnchorUids: req.removedRawAnchorUids,
            ignoreExistingFingerings: req.ignoreExistingFingerings,
            priorModel: activePrior,
            priorLambda: req.lambda,
          })
        : solveFingering(req.onsetSlices, req.profile, {
            ignoreExistingFingerings: req.ignoreExistingFingerings,
            priorModel: activePrior,
            priorLambda: req.lambda,
          });
    return {
      requestId: req.requestId,
      ok: true,
      result,
      priorReady: Boolean(activePrior),
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { requestId: req.requestId, ok: false, error: message };
  }
}

export async function handleWorkerRequestAsync(
  req: WorkerRequest,
  postProgress?: (msg: WorkerResponse) => void
): Promise<WorkerResponse> {
  const mode = requestedPrior(req);
  if (!mode) return handleWorkerRequest(req);

  try {
    if (mode === "local-service") {
      if (req.type === "load-prior") {
        const health = await checkRemoteServiceHealth();
        if (!health.ok) {
          return {
            requestId: req.requestId,
            ok: false,
            error: health.error || "高精度本地指法服务未启动",
          };
        }
        return handleWorkerRequest(req);
      }
      if (req.type === "local-resolve") {
        if (req.override?.mode === "pinOnly") {
          return handleWorkerRequest(req, null);
        }
        const effectiveSlices = applyAnchorOverridesToSlices(
          req.onsetSlices,
          req.anchors,
          req.removedRawAnchorUids ?? [],
          Boolean(req.ignoreExistingFingerings)
        );
        const cachedPrior = await getCachedRemotePriorForScore(effectiveSlices, {
          ignoreExistingFingerings: req.ignoreExistingFingerings,
        });
        const prior =
          cachedPrior ??
          (await fetchStructuredRemotePrior(effectiveSlices, {
            ignoreExistingFingerings: req.ignoreExistingFingerings,
          }));
        return handleWorkerRequest(req, prior);
      }
      const prior = await fetchStructuredRemotePrior(req.onsetSlices, {
        ignoreExistingFingerings: req.ignoreExistingFingerings,
      });
      return handleWorkerRequest(req, prior);
    }
    const prior = await loadPrior(mode, {
      baseUrl: req.customModelBaseUrl,
      onProgress: progress => postProgress?.({
        requestId: req.requestId, type: "prior-progress", ...progress,
      }),
    });
    return handleWorkerRequest(req, prior);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    if (req.type === "load-prior") return { requestId: req.requestId, ok: false, error: reason };
    const resp = handleWorkerRequest(req, null);
    if ("result" in resp && resp.ok) {
      resp.result = { ...resp.result, priorUsed: false, priorFallbackReason: reason };
    }
    return resp;
  }
}

// Keep the exported handlers safe to import from main-thread/test code.
declare const DedicatedWorkerGlobalScope: { new (): WorkerScopeLike };

if (
  typeof DedicatedWorkerGlobalScope !== "undefined" &&
  globalThis instanceof DedicatedWorkerGlobalScope
) {
  const workerScope = globalThis as unknown as WorkerScopeLike;
  workerScope.onmessage = (event: MessageEvent<WorkerRequest>) => {
    const req = event.data;
    if (!requestedPrior(req)) {
      workerScope.postMessage(handleWorkerRequest(req));
      return;
    }
    // A cache hit still reports the byte count after switching models.
    void handleWorkerRequestAsync(req, msg => workerScope.postMessage(msg))
      .then(response => workerScope.postMessage(response));
  };
}
