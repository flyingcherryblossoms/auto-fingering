// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_HAND_SPAN_PROFILE as profile,
  type Hand,
  type OnsetSlice,
  type SolveOptions,
} from "../src/domain/types";
import { parseMusicXml } from "../src/musicxml/parser";
import {
  buildHandPostureIndex,
  computeDualHandPostureFrameAtTime,
} from "../src/components/handPostureModel";
import { buildHeldReleaseOptions, solveFingering } from "../src/solver/solveFingering";
import { localResolveFingering } from "../src/solver/localResolve";
import { createLumikeyPrior, parseLumikeyWeightBinary } from "../src/prior/lumikeyTransformer";

function fragment(chords: number[][], hand: Hand = "RH", dt = 0.125): OnsetSlice[] {
  const ticks = Math.round(dt * 960);
  return chords.map((midis, i) => {
    const common = { onsetTick: i * ticks, onsetSec: i * dt, hand, isGrace: false, measureIndex: 0 };
    return {
      ...common,
      sliceId: "s" + i,
      phraseId: 0,
      heldNotes: [],
      notes: midis.map((midi, j) => ({
        ...common,
        noteUid: i + "-" + j,
        midi,
        durationTick: ticks,
        durationSec: dt,
        voice: "1",
        staff: hand === "RH" ? 1 : 2,
        isTieStart: false,
        isTieStop: false,
      })),
    };
  });
}
function fromXml(notes: string) {
  const doc = parseMusicXml(
    `<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>${notes}</measure></part></score-partwise>`,
    { DOMParser }
  );
  return buildHandPostureIndex(doc, solveFingering(doc.onsetSlices, profile));
}
describe("ergonomic fingering and score contacts", () => {
  it("keeps the optimal continuation after pinning an already suggested finger", () => {
    const slices = fragment([68, 67, 62, 69, 64, 63, 66, 65].map(m => [m]), "RH", 0.25);
    const initial = solveFingering(slices).fingerByNoteUid;
    const uid = slices[2].notes[0].noteUid;
    const override = { finger: initial[uid], mode: "phrase" } as const;
    const local = localResolveFingering({
      onsetSlices: slices, priorFingerByNoteUid: initial, targetNoteUid: uid,
      override, anchors: { [uid]: override },
    });
    expect(local.fingerByNoteUid).toEqual(initial);
  });

  it("prices the transition into the unchanged measure beyond the local window", () => {
    const melody = [61, 68, 65, 66, 61, 64, 67, 64, 67, 62, 67, 68, 65, 68, 67, 62, 69, 64, 63, 66, 65];
    const slices = fragment(melody.map(m => [m]), "RH", 0.25);
    slices.forEach((s, i) => { s.measureIndex = s.notes[0].measureIndex = i; });
    const prior = solveFingering(slices).fingerByNoteUid;
    const target = slices[1].notes[0].noteUid;
    const override = { finger: prior[target], mode: "phrase" } as const;
    const edited = localResolveFingering({
      onsetSlices: slices, priorFingerByNoteUid: prior,
      targetNoteUid: target, override, anchors: { [target]: override },
    });
    expect(edited.fingerByNoteUid).toEqual(prior);
  });

  it("sends updated locks and removals to a whole-hand model during local editing", () => {
    const slices = fragment([[60], [62], [64], [65], [67]]);
    slices[0].notes[0].anchorFinger = 1;
    slices[3].notes[0].anchorFinger = 4;
    slices[3].notes[0].anchorRawPreserved = true;
    slices[4].phraseId = 1;
    const override = { finger: 3, mode: "phrase" } as const;
    let seen: Array<number | undefined> = [];
    const local = localResolveFingering({
      onsetSlices: slices, priorFingerByNoteUid: solveFingering(slices).fingerByNoteUid,
      targetNoteUid: "1-0", override, anchors: { "1-0": override, "4-0": override },
      removedRawAnchorUids: ["0-0"], ignoreExistingFingerings: true,
      priorModel: {
        scoreOnly: true,
        logProbs: (_, notes) => {
          seen = notes.map(n => n.anchorFinger);
          return new Float32Array(5 * notes.length).fill(-Math.log(5));
        },
      },
    });
    expect(seen).toEqual([undefined, 3, undefined, undefined, 3]);
    expect(local.fingerByNoteUid["1-0"]).toBe(3);
    expect(slices[0].notes[0].anchorFinger).toBe(1);
  });

  it.each(["LH", "RH"] as const)("uses opposite ends of a small hand for rapid %s octaves", (hand) => {
    for (const low of [46, 48]) {
      const slices = fragment([[low], [low + 12], [low], [low + 12]], hand, 0.1);
      const result = solveFingering(slices, { ...profile, preset: "S" });
      const fingers = slices.map((s) => result.fingerByNoteUid[s.notes[0].noteUid]);
      expect(fingers).toEqual(hand === "LH" ? [5, 1, 5, 1] : [1, 5, 1, 5]);
    }
  });

  it.each(["classic", "assist"])(
    "%s leaves a finger free across all 48 fast triad exits and preserves held notes",
    (mode) => {
      const options: SolveOptions = {};
      if (mode === "assist") {
        const weights = (side: string) =>
          parseLumikeyWeightBinary(readFileSync(`public/models/lumikey-prior-${side}.bin`));
        options.priorModel = createLumikeyPrior({ left: weights("left"), right: weights("right") });
        options.priorLambda = 0.85;
      }
      for (const hand of ["RH", "LH"] as const)
        for (let root = 60; root < 72; root++)
          for (const third of [3, 4]) {
            const [a, b] = fragment(
              [[root, root + third, root + 7], [hand === "RH" ? root + 9 : root - 2]],
              hand
            );
            const r = solveFingering([a, b], profile, options);
            if (mode === "assist") expect(r.priorUsed).toBe(true);
            expect(a.notes.map((n) => r.fingerByNoteUid[n.noteUid])).not.toContain(
              r.fingerByNoteUid[b.notes[0].noteUid]
            );
          }
      for (const midi of [62, 69]) {
        const [a, b] = fragment([[midi], [60, 64, 67]], "RH", 0.25);
        const n = a.notes[0];
        n.anchorFinger = midi === 62 ? 3 : 4;
        n.durationTick = 480;
        n.durationSec = 0.5;
        n.voice = "2";
        b.heldNotes = [{ noteUid: n.noteUid, midi, onsetTick: 0, endTick: 480 }];
        const r = solveFingering([a, b], profile, options);
        expect(r.fingerByNoteUid[n.noteUid]).toBe(n.anchorFinger);
        expect(b.notes.map((n) => r.fingerByNoteUid[n.noteUid])).not.toContain(n.anchorFinger);
        expect(r.earlyReleasesByNoteUid).toEqual({});
      }
    }
  );
  it("allows a newer inner voice to lift while the bass continues", () => {
    const [, b] = fragment([[48, 52], [60]]);
    b.heldNotes = [
      { noteUid: "bass", midi: 48, onsetTick: 0, endTick: 480 },
      { noteUid: "inner", midi: 52, onsetTick: 60, endTick: 240 },
    ];
    const options = buildHeldReleaseOptions(
      b,
      new Map([
        ["bass", 5],
        ["inner", 3],
      ])
    );
    expect(options.find((o) => o.releasedUids?.join() === "inner")?.heldFingers).toEqual(
      new Map([[5, 48]])
    );
  });
  it("preserves right-hand release timestamps when editing the left and ignores a late pedal in measure 36", () => {
    const doc = parseMusicXml(readFileSync("test-corpus/05-realworld-wuchang.musicxml", "utf8"), {
      DOMParser,
    });
    const initial = solveFingering(doc.onsetSlices, profile);
    const targetNoteUid = doc.onsetSlices.find((s) => s.hand === "LH")!.notes[0].noteUid;
    const rh = doc.noteEvents.filter((n) => n.hand === "RH");
    for (const mode of ["phrase", "pinOnly"] as const) {
      const override = { mode, finger: 4 as const };
      const edited = localResolveFingering({
        onsetSlices: doc.onsetSlices,
        priorFingerByNoteUid: initial.fingerByNoteUid,
        priorReleases: initial.earlyReleasesByNoteUid,
        targetNoteUid,
        override,
        anchors: { [targetNoteUid]: override },
        profile,
      });
      for (const n of rh) {
        expect(edited.fingerByNoteUid[n.noteUid]).toBe(initial.fingerByNoteUid[n.noteUid]);
        expect(edited.earlyReleasesByNoteUid?.[n.noteUid]).toEqual(
          initial.earlyReleasesByNoteUid?.[n.noteUid]
        );
      }
    }
    const n = rh.find((n) => n.measureIndex === 35 && n.midi === 65)!;
    const lift = initial.earlyReleasesByNoteUid![n.noteUid];
    const index = buildHandPostureIndex(doc, initial);
    const frame = computeDualHandPostureFrameAtTime(index, lift.releaseSec + 0.1);
    expect(frame.activeKeyHighlights.has(n.midi)).toBe(false);
  });
  it("uses an explicit descending arpeggio and does not infer a direction from a plain marking", () => {
    const roll = (direction: string) =>
      fromXml(`<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><notations><arpeggiate ${direction}/></notations></note>
    <note><chord/><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><notations><arpeggiate/></notations></note>`);
    const ordered = roll('direction="down"');
    expect(ordered.rh.windows.map((w) => w.ev.midi)).toEqual([76, 60]);
    expect(ordered.rh.windows[0].fingerEndSec).toBe(ordered.rh.windows[1].onsetSec);
    const ambiguous = roll("");
    expect(ambiguous.rh.windows.every((w) => w.ambiguousRoll)).toBe(true);
    expect(computeDualHandPostureFrameAtTime(ambiguous, 0.04).activeKeyHighlights.size).toBe(2);
  });
  it("substitutes fingers on one key without a second strike", () => {
    const index = fromXml(
      "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><notations><technical><fingering>2-1</fingering></technical></notations></note>"
    );
    expect(index.rh.windows.map((w) => w.finger)).toEqual([2, 1]);
    const change = index.rh.windows[1].onsetSec;
    expect(index.rh.windows[0].fingerEndSec).toBeCloseTo(change, 6);
    expect(index.rh.windows[0].ev.noteUid).toBe(index.rh.windows[1].ev.noteUid);
    expect(computeDualHandPostureFrameAtTime(index, change).activeKeyHighlights.has(60)).toBe(true);
    expect(computeDualHandPostureFrameAtTime(index, change + 0.25).activeKeyHighlights.has(60)).toBe(true);
  });
});
