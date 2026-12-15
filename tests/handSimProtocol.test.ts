// @vitest-environment jsdom
import { JSDOM } from "jsdom";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { buildHandPostureIndex } from "../src/components/handPostureModel";
import { UnifiedPiano88 } from "../src/components/UnifiedPiano88";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import {
  HAND_SIM_KEY_COUNT,
  HAND_SIM_PROTOCOL_VERSION,
  M_HAND_JOINT_NAMES,
  WORLD_FRAME_MM,
  computeKeyContactsHash,
  createHandSimRequest,
  extractKeyContacts,
  getMHandBoneNames,
  getMHandPrefixedJointNames,
  keyXMm,
  parseHandSimRequest,
  parseHandSimResponse,
  serializeHandSimRequest,
  serializeHandSimResponse,
  type HandSimFrame,
  type HandSimHandState,
  type HandSimResponse,
  type KeyContactInput,
} from "../src/handSim/protocol";
import {
  NULL_HAND_SIMULATION_PROVIDER,
  NullHandSimulationProvider,
  type HandSimulationProvider,
} from "../src/handSim/provider";
import { parseMusicXml } from "../src/musicxml/parser";
import { solveFingering } from "../src/solver/solveFingering";

function wrapPianoXml(body: string): string {
  return `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">${body}</part>
</score-partwise>`;
}

function makeEmptyHandState(overrides: Partial<HandSimHandState> = {}): HandSimHandState {
  return {
    jointAngles: Array.from({ length: M_HAND_JOINT_NAMES.length }, () => 0),
    tipPositionsMm: [
      [300, 140, 20],
      [325, 125, 20],
      [350, 115, 20],
      [375, 123, 20],
      [400, 138, 20],
    ],
    wristMm: [350, 210, 42],
    hidden: false,
    timingDeviation: false,
    unorderedArpeggio: false,
    reasons: [],
    maxOverlapMm: 0,
    ...overrides,
  };
}

describe("handSim canonical protocol", () => {
  it("freezes canonical M-hand DOFs, bone names, and world frame constants", () => {
    expect(HAND_SIM_PROTOCOL_VERSION).toBe(1);
    expect(M_HAND_JOINT_NAMES).toHaveLength(28);
    expect(getMHandPrefixedJointNames("LH")[0]).toBe("lh_wrist_tx");
    expect(getMHandPrefixedJointNames("RH")[3]).toBe("rh_forearm_roll");
    expect(getMHandBoneNames("LH")).toEqual([
      "lh_forearm",
      "lh_palm",
      "lh_cmc4",
      "lh_cmc5",
      "lh_f1_mc",
      "lh_f1_pp",
      "lh_f1_dp",
      "lh_f2_pp",
      "lh_f2_mp",
      "lh_f2_dp",
      "lh_f3_pp",
      "lh_f3_mp",
      "lh_f3_dp",
      "lh_f4_pp",
      "lh_f4_mp",
      "lh_f4_dp",
      "lh_f5_pp",
      "lh_f5_mp",
      "lh_f5_dp",
    ]);

    expect(WORLD_FRAME_MM.whiteKeyWidthMm).toBe(23.5);
    expect(WORLD_FRAME_MM.pianoWidthMm).toBe(1222.0);
    expect(WORLD_FRAME_MM.blackKeyFrontYMm).toBeCloseTo(117.5, 6);
    expect(WORLD_FRAME_MM.whiteKeyFrontYMm).toBeCloseTo(158.625, 6);
    expect(WORLD_FRAME_MM.whiteKeyTravelMm).toBe(10);
    expect(WORLD_FRAME_MM.blackKeyTopZMm).toBe(12);
    expect(WORLD_FRAME_MM.blackKeyTravelMm).toBe(8);
    expect(keyXMm(21)).toBeCloseTo(11.75, 6);
    expect(keyXMm(108)).toBeCloseTo(51.5 * 23.5, 6);
  });

  it("extracts KeyContacts for ties, pedal isolation, silent substitution, and ordered/ambiguous arpeggios", () => {
    const xml = wrapPianoXml(`
      <measure number="1">
        <attributes>
          <divisions>4</divisions>
          <staves>2</staves>
          <clef number="1"><sign>G</sign><line>2</line></clef>
          <clef number="2"><sign>F</sign><line>4</line></clef>
        </attributes>
        <direction><sound tempo="60"/></direction>
        <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type></direction>
        <note>
          <pitch><step>C</step><octave>4</octave></pitch>
          <duration>4</duration>
          <tie type="start"/>
          <voice>1</voice><staff>1</staff>
          <notations><tied type="start"/><technical><fingering>2-1</fingering></technical></notations>
        </note>
        <note>
          <pitch><step>C</step><octave>4</octave></pitch>
          <duration>4</duration>
          <tie type="stop"/>
          <voice>1</voice><staff>1</staff>
          <notations><tied type="stop"/></notations>
        </note>
        <backup><duration>8</duration></backup>
        <note>
          <pitch><step>C</step><octave>3</octave></pitch>
          <duration>4</duration>
          <voice>2</voice><staff>2</staff>
          <notations><arpeggiate direction="up"/><technical><fingering>5</fingering></technical></notations>
        </note>
        <note>
          <chord/>
          <pitch><step>G</step><octave>3</octave></pitch>
          <duration>4</duration>
          <voice>2</voice><staff>2</staff>
          <notations><arpeggiate direction="up"/><technical><fingering>2</fingering></technical></notations>
        </note>
        <note>
          <pitch><step>C</step><octave>2</octave></pitch>
          <duration>4</duration>
          <voice>2</voice><staff>2</staff>
          <notations><arpeggiate/><technical><fingering>5</fingering></technical></notations>
        </note>
        <note>
          <chord/>
          <pitch><step>E</step><octave>3</octave></pitch>
          <duration>4</duration>
          <voice>2</voice><staff>2</staff>
          <notations><arpeggiate/><technical><fingering>1</fingering></technical></notations>
        </note>
      </measure>
      <measure number="2">
        <note>
          <pitch><step>D</step><octave>4</octave></pitch>
          <duration>4</duration>
          <voice>1</voice><staff>1</staff>
        </note>
        <direction placement="below"><direction-type><pedal type="stop"/></direction-type></direction>
      </measure>
    `);

    const scoreDoc = parseMusicXml(xml, { DOMParser });
    const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const postureIndex = buildHandPostureIndex(scoreDoc, solveResult, DEFAULT_HAND_SPAN_PROFILE);
    const contacts = extractKeyContacts(postureIndex);

    // Tied C4 produces two silent-substitution contacts spanning 0..1s and 1..2s (not re-struck at tie stop).
    const c4Contacts = contacts.filter((c) => c.hand === "RH" && c.midi === 60);
    expect(c4Contacts).toHaveLength(2);
    expect(c4Contacts[0].finger).toBe(2);
    expect(c4Contacts[0].startSec).toBeCloseTo(0, 6);
    expect(c4Contacts[0].endSec).toBeCloseTo(1, 6);
    expect(c4Contacts[0].silentSubstitution).toBeUndefined();
    expect(c4Contacts[1].finger).toBe(1);
    expect(c4Contacts[1].startSec).toBeCloseTo(1, 6);
    expect(c4Contacts[1].endSec).toBeCloseTo(2, 6);
    expect(c4Contacts[1].silentSubstitution).toBe(true);
    expect(c4Contacts[0].phraseId).toBe(0);

    // Ordered LH arpeggio carries arpeggioOrder 0 -> 1 and staggered startSec.
    const orderedRoll = contacts.filter((c) => c.hand === "LH" && c.startSec < 1);
    expect(orderedRoll.map((c) => c.midi)).toEqual([48, 55]);
    expect(orderedRoll.map((c) => c.arpeggioOrder)).toEqual([0, 1]);
    expect(orderedRoll[1].startSec).toBeGreaterThan(orderedRoll[0].startSec);
    expect(orderedRoll.every((c) => !c.ambiguousArpeggio)).toBe(true);

    // Wide LH arpeggio without direction carries ambiguousArpeggio = true and no arpeggioOrder.
    const ambiguousRoll = contacts.filter((c) => c.hand === "LH" && (c.midi === 36 || c.midi === 52));
    expect(ambiguousRoll).toHaveLength(2);
    expect(ambiguousRoll.every((c) => c.ambiguousArpeggio === true)).toBe(true);
    expect(ambiguousRoll.every((c) => c.arpeggioOrder === undefined)).toBe(true);
  });

  it("computes deterministic content hashes independent of input ordering and sensitive to edits", () => {
    const a: KeyContactInput = {
      hand: "RH",
      finger: 1,
      midi: 60,
      startSec: 0,
      endSec: 0.5,
      noteUid: "n1",
      phraseId: 0,
    };
    const b: KeyContactInput = {
      hand: "LH",
      finger: 5,
      midi: 48,
      startSec: 0,
      endSec: 0.5,
      noteUid: "n2",
      phraseId: 0,
    };

    const hashAB = computeKeyContactsHash([a, b]);
    const hashBA = computeKeyContactsHash([b, a]);
    expect(hashAB).toMatch(/^[0-9a-f]{64}$/);
    expect(hashAB).toBe(hashBA);

    const hashModifiedFinger = computeKeyContactsHash([{ ...a, finger: 2 }, b]);
    const hashModifiedTiming = computeKeyContactsHash([{ ...a, endSec: 0.55 }, b]);
    const hashModifiedSub = computeKeyContactsHash([{ ...a, silentSubstitution: true }, b]);
    expect(hashModifiedFinger).not.toBe(hashAB);
    expect(hashModifiedTiming).not.toBe(hashAB);
    expect(hashModifiedSub).not.toBe(hashAB);
  });

  it("serializes and validates HandSimRequest and HandSimResponse payloads", () => {
    const contacts: KeyContactInput[] = [
      { hand: "RH", finger: 3, midi: 64, startSec: 0, endSec: 0.5, noteUid: "n1", phraseId: 0 },
    ];
    const req = createHandSimRequest(contacts, {
      windowStartSec: 0,
      windowEndSec: 1.5,
      sampleRateHz: 60,
      handSpanProfile: "S",
      invalidatedPhraseIds: [0],
    });
    const serializedReq = serializeHandSimRequest(req);
    expect(parseHandSimRequest(serializedReq)).toEqual(req);

    const frame: HandSimFrame = {
      timeSec: 0.1,
      hands: {
        LH: makeEmptyHandState(),
        RH: makeEmptyHandState({ maxOverlapMm: 1.2 }),
      },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, (_, i) => (i === 64 - 21 ? 9.5 : 0)),
    };
    const res: HandSimResponse = {
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contactsHash: req.contactsHash,
      handModel: "M",
      sampleRateHz: 60,
      windowStartSec: 0,
      windowEndSec: 1.5,
      frames: [frame],
      complete: true,
    };
    const serializedRes = serializeHandSimResponse(res);
    expect(parseHandSimResponse(serializedRes)).toEqual(res);

    expect(() =>
      parseHandSimRequest({ ...req, protocolVersion: 99 })
    ).toThrow(/protocolVersion/);
    expect(() =>
      parseHandSimResponse({
        ...res,
        frames: [{ ...frame, keyDepthsMm: [0, 1] }],
      })
    ).toThrow(/keyDepthsMm/);
    expect(() =>
      parseHandSimResponse({
        ...res,
        frames: [
          {
            ...frame,
            hands: { ...frame.hands, RH: { ...frame.hands.RH, jointAngles: [0] } },
          },
        ],
      })
    ).toThrow(/jointAngles/);
  });

  it("provides NullHandSimulationProvider fallback with null frames", () => {
    expect(NULL_HAND_SIMULATION_PROVIDER.status).toBe("unavailable");
    expect(NULL_HAND_SIMULATION_PROVIDER.getFrameAt(0.1)).toBeNull();
    expect(NULL_HAND_SIMULATION_PROVIDER.getPracticeFrame?.(0.1, 0.4)).toBeNull();
  });

  it("renders UnifiedPiano88 cleanly in target-only fallback mode without backend", () => {
    const xml = wrapPianoXml(`
      <measure number="1">
        <attributes>
          <divisions>1</divisions>
          <staves>2</staves>
          <clef number="1"><sign>G</sign><line>2</line></clef>
          <clef number="2"><sign>F</sign><line>4</line></clef>
        </attributes>
        <direction><sound tempo="60"/></direction>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
        <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
        <backup><duration>2</duration></backup>
        <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
      </measure>
    `);
    const scoreDoc = parseMusicXml(xml, { DOMParser });
    const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);

    for (const provider of [undefined, new NullHandSimulationProvider(), null]) {
      const html = renderToStaticMarkup(
        createElement(UnifiedPiano88, {
          scoreDoc,
          solveResult,
          selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
          simulationProvider: provider,
        })
      );
      const doc = new JSDOM(html).window.document;

      expect(doc.querySelectorAll('[data-testid^="piano-key-"]')).toHaveLength(88);
      expect(doc.querySelector('[data-midi="60"]')?.getAttribute("data-key-rh")).toBe("active");
      expect(doc.querySelector('[data-midi="48"]')?.getAttribute("data-key-lh")).toBe("active");
      expect(doc.querySelector('[data-layer="finger-labels"] [data-contact="60"]')).not.toBeNull();
      expect(doc.querySelector('[data-layer="upcoming-target-markers"]')).not.toBeNull();
      expect(
        doc.querySelector('[data-layer="hand-posture-simulation"]')?.getAttribute("data-simulation-status")
      ).toBe("unavailable");
      expect(doc.querySelector('[data-testid="hand-overlay-RH"]')).toBeNull();
      expect(doc.querySelector('[data-testid="hand-overlay-LH"]')).toBeNull();
      expect(doc.querySelector(".keyboard-toolbar")?.textContent).not.toContain("自然肤色");
    }
  });

  it("consumes non-legacy HandSimFrame providers and warns when Hand Span Profile is S or L", () => {
    const xml = wrapPianoXml(`
      <measure number="1">
        <attributes><divisions>1</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
        <direction><sound tempo="60"/></direction>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      </measure>
    `);
    const scoreDoc = parseMusicXml(xml, { DOMParser });
    const solveResult = solveFingering(scoreDoc.onsetSlices, {
      ...DEFAULT_HAND_SPAN_PROFILE,
      preset: "S",
    });

    const rhTipX = keyXMm(60);
    const tips = makeEmptyHandState().tipPositionsMm;
    tips[0] = [rhTipX, 145, -8];

    const mockFrame: HandSimFrame = {
      timeSec: 0.04,
      hands: {
        LH: makeEmptyHandState(),
        RH: makeEmptyHandState({
          tipPositionsMm: tips,
          hidden: true,
          reasons: ["missing-contact"],
        }),
      },
      keyDepthsMm: Array.from({ length: 88 }, (_, i) => (i === 60 - 21 ? 9 : 0)),
    };

    const mockProvider: HandSimulationProvider = {
      status: "ready",
      getFrameAt: () => mockFrame,
    };

    const html = renderToStaticMarkup(
      createElement(UnifiedPiano88, {
        scoreDoc,
        solveResult,
        selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
        handSpanProfile: { ...DEFAULT_HAND_SPAN_PROFILE, preset: "S" },
        simulationProvider: mockProvider,
      })
    );
    const doc = new JSDOM(html).window.document;

    expect(doc.querySelector(".keyboard-toolbar")?.textContent).not.toContain("自然肤色");
    expect(doc.querySelector('[data-testid="m-hand-profile-notice"]')?.textContent).toContain(
      "手模按标准 M 手型模拟"
    );
    expect(doc.querySelector('[data-testid="simulation-unavailable"]')?.textContent).toContain(
      "右手仅示目标"
    );
    expect(
      doc.querySelector('[data-contact="60"]')?.getAttribute("data-target-only")
    ).toBe("true");
  });
});
