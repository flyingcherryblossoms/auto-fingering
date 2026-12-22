// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { midiBufferToMusicXml } from "../src/musicxml/midiImport";
import { parseMusicXml } from "../src/musicxml/parser";
import { loadScoreInput } from "../src/musicxml/scoreSession";

function encodeVlq(value: number): number[] {
  const bytes: number[] = [];
  let v = value >>> 0;
  bytes.unshift(v & 0x7f);
  while ((v >>>= 7) > 0) bytes.unshift((v & 0x7f) | 0x80);
  return bytes;
}

type Event = [delta: number, ...bytes: number[]];

function track(events: Event[]): number[] {
  const bytes = events.flatMap(([delta, ...data]) => [...encodeVlq(delta), ...data]);
  return [...bytes, 0, 0xff, 0x2f, 0x00];
}

function buildSmf(ppq: number, tracks: number[][]): Uint8Array {
  const header = [
    0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6,
    0, 1, 0, tracks.length, (ppq >> 8) & 0xff, ppq & 0xff,
  ];
  const chunks = [...header];
  for (const data of tracks) {
    chunks.push(0x4d, 0x54, 0x72, 0x6b,
      (data.length >>> 24) & 0xff, (data.length >>> 16) & 0xff, (data.length >>> 8) & 0xff, data.length & 0xff, ...data);
  }
  return new Uint8Array(chunks);
}

describe("direct MIDI file import", () => {
  it("turns note-on/off events into a parseable two-staff piano score with a tempo", () => {
    const midi = buildSmf(480, [track([
      [0, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20], // 120 BPM
      [0, 0x90, 60, 100],
      [0, 0x90, 64, 96],
      [480, 0x80, 60, 0],
      [0, 0x80, 64, 0],
      [0, 0x90, 48, 80],
      [960, 0x80, 48, 0],
    ])]);
    const xml = midiBufferToMusicXml(midi, { title: "Test Etude" });
    const doc = parseMusicXml(xml);

    expect(xml).toContain("<work-title>Test Etude</work-title>");
    expect(doc.measureCount).toBe(1);
    expect(doc.ticksPerQuarter).toBe(480);
    expect(doc.tempoPoints[0].bpm).toBe(120);
    expect(doc.timeSignaturePoints[0]).toMatchObject({ beats: 4, beatType: 4 });
    const right = doc.noteEvents.filter((note) => note.hand === "RH");
    expect(right.map((note) => note.midi).sort((a, b) => a - b)).toEqual([60, 64]);
    expect(right.every((note) => note.onsetTick === 0 && note.durationTick === 480)).toBe(true);
    expect(doc.noteEvents.some((note) => note.hand === "LH" && note.midi === 48)).toBe(true);
  });

  it("splits MIDI tracks into right and left hand staves and keeps time signatures", () => {
    const midi = buildSmf(480, [
      track([
        [0, 0xff, 0x58, 0x04, 3, 2, 24, 8], // 3/4
        [0, 0xff, 0x51, 0x03, 0x09, 0x27, 0xc0], // 100 BPM (600000 µs)
        [0, 0x90, 67, 90],
        [480, 0x80, 67, 0],
      ]),
      track([
        [0, 0x90, 48, 80],
        [480, 0x80, 48, 0],
      ]),
    ]);
    const doc = parseMusicXml(midiBufferToMusicXml(midi, { title: "Waltz" }));

    expect(doc.measureCount).toBe(1);
    expect(doc.timeSignaturePoints[0]).toMatchObject({ beats: 3, beatType: 4 });
    expect(Math.round(doc.tempoPoints[0].bpm)).toBe(100);
    const hands = Object.fromEntries(doc.noteEvents.map((note) => [note.midi, note.hand]));
    expect(hands[67]).toBe("RH");
    expect(hands[48]).toBe("LH");
  });

  it("ties notes that cross a barline instead of dropping or blocking the voice", () => {
    const midi = buildSmf(480, [track([
      [0, 0xff, 0x58, 0x04, 3, 2, 24, 8], // 3/4: one bar is 1440 ticks
      [960, 0x90, 60, 90],
      [960, 0x80, 60, 0],
    ])]);
    const xml = midiBufferToMusicXml(midi);
    const doc = parseMusicXml(xml);

    expect(doc.measureCount).toBe(2);
    expect(xml).toContain('<tie type="start"/>');
    expect(xml).toContain('<tie type="stop"/>');
    expect(doc.noteEvents.filter((note) => note.midi === 60)).toHaveLength(2);
  });

  it("loads .mid and .midi bytes through the shared score loader", async () => {
    const midi = buildSmf(480, [track([[0, 0x90, 60, 90], [480, 0x80, 60, 0]])]);
    for (const fileName of ["study.mid", "study.midi"]) {
      const session = await loadScoreInput({ fileName, bytes: midi });
      expect(session.sourceFormat).toBe("musicxml");
      expect(session.rawXmlText).toContain("<score-partwise");
      expect(session.scoreDoc.noteEvents.some((note) => note.midi === 60)).toBe(true);
    }
  });

  it("rejects an empty MIDI file with an actionable message", () => {
    const midi = buildSmf(480, [track([])]);
    expect(() => midiBufferToMusicXml(midi)).toThrow(/没有可用的音符/);
  });

  it("converts the repository's multi-track MuseScore MIDI fixture", () => {
    const bytes = readFileSync(resolve(__dirname, "../test-corpus/ms4-fixtures/01-grand-staff.mid"));
    const doc = parseMusicXml(midiBufferToMusicXml(bytes, { title: "Grand Staff" }));
    expect(doc.measureCount).toBeGreaterThan(1);
    expect(doc.noteEvents.length).toBeGreaterThan(10);
  });
});
