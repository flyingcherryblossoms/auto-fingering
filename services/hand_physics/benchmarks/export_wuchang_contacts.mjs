import { createJiti } from "jiti";
import { JSDOM } from "jsdom";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";

const VALID_MODES = new Set([
  "classic",
  "sequence",
  "temporal",
  "model-assist",
  "local-service",
]);

const {
  values: { score: scoreArg, out: outArg, mode: modeArg, "service-url": serviceUrlArg },
} = parseArgs({
  options: {
    score: { type: "string", default: "test-corpus/05-realworld-wuchang.musicxml" },
    out: { type: "string" },
    mode: { type: "string", default: "classic" },
    "service-url": { type: "string", default: "http://127.0.0.1:8765" },
  },
});

if (!VALID_MODES.has(modeArg)) {
  throw new Error(
    `Unsupported mode "${modeArg}". Expected one of: ${[...VALID_MODES].join(", ")}`
  );
}

const repoRoot = process.cwd();
const load = createJiti(resolve(repoRoot, "package.json"), { fsCache: false, jsx: true });
const { parseMusicXml } = load("./src/musicxml/parser.ts");
const { DEFAULT_HAND_SPAN_PROFILE } = load("./src/domain/types.ts");
const { defaultStrength } = load("./src/prior/types.ts");
const { createSequencePrior } = load("./src/prior/sequence.ts");
const { createTemporalPrior } = load("./src/prior/temporal.ts");
const { createLumikeyPrior, parseLumikeyWeightBinary } = load("./src/prior/lumikeyTransformer.ts");
const { fetchStructuredRemotePrior } = load("./src/prior/remoteService.ts");
const { solveFingering } = load("./src/solver/solveFingering.ts");
const { buildHandPostureIndex } = load("./src/components/handPostureModel.ts");
const { extractKeyContacts, computeKeyContactsHash } = load("./src/handSim/protocol.ts");

async function loadPriorForMode(mode, onsetSlices, serviceUrl) {
  if (mode === "classic") return null;
  if (mode === "sequence") {
    const bytes = new Uint8Array(
      readFileSync(resolve(repoRoot, "public/models/sequence-v1.bin"))
    );
    return createSequencePrior(bytes);
  }
  if (mode === "temporal") {
    const bytes = new Uint8Array(
      readFileSync(resolve(repoRoot, "public/models/temporal-v1.bin"))
    );
    return createTemporalPrior(bytes);
  }
  if (mode === "model-assist") {
    const left = parseLumikeyWeightBinary(
      new Uint8Array(readFileSync(resolve(repoRoot, "public/models/lumikey-prior-left.bin")))
    );
    const right = parseLumikeyWeightBinary(
      new Uint8Array(readFileSync(resolve(repoRoot, "public/models/lumikey-prior-right.bin")))
    );
    return createLumikeyPrior({ left, right });
  }
  return await fetchStructuredRemotePrior(onsetSlices, { baseUrl: serviceUrl });
}

const xmlPath = resolve(repoRoot, scoreArg);
const xml = readFileSync(xmlPath, "utf8");
const scoreDoc = parseMusicXml(xml, { DOMParser: new JSDOM("").window.DOMParser });
const priorModel = await loadPriorForMode(modeArg, scoreDoc.onsetSlices, serviceUrlArg);
const solveOptions = priorModel
  ? { priorModel, priorLambda: defaultStrength(modeArg) }
  : undefined;
const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE, solveOptions);
const postureIndex = buildHandPostureIndex(scoreDoc, solveResult, DEFAULT_HAND_SPAN_PROFILE);
const contacts = extractKeyContacts(postureIndex);
const contactsHash = computeKeyContactsHash(contacts);
const onsetTimesSec = [...new Set(scoreDoc.onsetSlices.map((s) => s.onsetSec))].sort((a, b) => a - b);

const warningCount = solveResult.warnings.length;
const highRiskCount = solveResult.warnings.filter((w) => w.severity === "danger").length;
const earlyReleaseCount = Object.keys(solveResult.earlyReleasesByNoteUid ?? {}).length;

const payload = {
  scorePath: scoreArg,
  mode: modeArg,
  handModel: "M",
  contactsHash,
  measureCount: scoreDoc.measureCount,
  lastOnsetSec: onsetTimesSec.at(-1) ?? 0,
  warningCount,
  highRiskCount,
  earlyReleaseCount,
  fingerByNoteUid: solveResult.fingerByNoteUid,
  onsetTimesSec,
  contacts,
};

const jsonText = JSON.stringify(payload, null, 2);
if (outArg) {
  const outPath = resolve(repoRoot, outArg);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, jsonText, "utf8");
} else {
  process.stdout.write(jsonText);
}
