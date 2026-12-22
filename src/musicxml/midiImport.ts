import { buildMusicXml } from "../musescore/musicxmlBuilder";
import {
  activeKeySigAt,
  activeTimeSigAt,
  assignStaffByTrack,
  buildMeasureSpans,
  buildStaffVoicesForMeasure,
  type NoteSegment,
} from "../musescore/midiToScoreModel";
import { parseRawMidi } from "../musescore/rawMidi";
import type { BuildAttributes, BuildMeasure, RawMidiTempo } from "../musescore/types";

export interface MidiImportOptions {
  title?: string;
  /** MIDI pitches at or above this value go to the right hand when tracks cannot be split. */
  splitPitch?: number;
}

const MAX_MEASURES = 10_000;

/**
 * Convert a Standard MIDI File directly into a two-staff piano MusicXML score.
 *
 * This is a notation-first reduction for practice: pitches, note on/off timing,
 * tempo, time/key signatures and CC64 pedal events are kept. MIDI velocity,
 * articulations, ornaments, lyrics and original enharmonic spelling are not
 * recoverable, and expressive (un-quantized) timing is preserved as written.
 */
export function midiBufferToMusicXml(
  input: ArrayBuffer | Uint8Array,
  options: MidiImportOptions = {},
): string {
  const raw = parseRawMidi(input);
  if (!Number.isFinite(raw.ppq) || raw.ppq <= 0) {
    throw new Error("MIDI 文件缺少有效的 PPQ 分辨率。");
  }
  const notes = raw.notes.filter((note) => note.endTick > note.startTick);
  if (notes.length === 0) {
    throw new Error("MIDI 文件中没有可用的音符。");
  }

  const spans = buildMeasureSpans(raw);
  if (spans.length === 0) throw new Error("MIDI 文件中没有可用的音符。");
  if (spans.length > MAX_MEASURES) {
    throw new Error(`MIDI 乐谱过长（超过 ${MAX_MEASURES} 小节），请先精简后再导入。`);
  }

  const ppq = raw.ppq;
  const staffOf = assignStaffByTrack(raw, options.splitPitch ?? 60);
  // SMF defaults to 120 BPM until the first Set Tempo meta event.
  const tempos: RawMidiTempo[] = raw.tempos.some((tempo) => tempo.tick === 0)
    ? raw.tempos
    : [{ tick: 0, usPerQuarter: 500_000, bpm: 120 }, ...raw.tempos];

  let previousKey: { fifths: number; mode: "major" | "minor" } | undefined;
  let previousTime: { numerator: number; denominator: number } | undefined;
  const measures: BuildMeasure[] = spans.map((span, index) => {
    const ts = activeTimeSigAt(raw.timeSigs, span.startTick);
    const ks = activeKeySigAt(raw.keySigs, span.startTick);
    const first = index === 0;
    const keyChanged = !previousKey || previousKey.fifths !== ks.fifths || previousKey.mode !== ks.mode;
    const timeChanged = !previousTime ||
      previousTime.numerator !== ts.numerator || previousTime.denominator !== ts.denominator;
    let attributes: BuildAttributes | undefined;
    if (first || keyChanged || timeChanged) {
      attributes = {};
      if (first) {
        attributes.divisions = ppq;
        attributes.staves = 2;
      }
      if (first || keyChanged) {
        attributes.fifths = ks.fifths;
        attributes.mode = ks.mode;
      }
      if (first || timeChanged) {
        attributes.beats = ts.numerator;
        attributes.beatType = ts.denominator;
      }
    }
    previousKey = { fifths: ks.fifths, mode: ks.mode };
    previousTime = { numerator: ts.numerator, denominator: ts.denominator };

    const [right, left]: [NoteSegment[], NoteSegment[]] = [[], []];
    const seen = new Set<string>();
    for (const note of notes) {
      if (note.endTick <= span.startTick || note.startTick >= span.endTick) continue;
      const startTick = Math.max(note.startTick, span.startTick);
      const endTick = Math.min(note.endTick, span.endTick);
      if (endTick <= startTick) continue;
      // Identical overlapping notes cannot be represented as one chord member twice.
      const key = `${note.pitch}:${startTick}:${endTick}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const staff = staffOf(note);
      const segment: NoteSegment = {
        pitch: note.pitch,
        startTick,
        endTick,
        staff,
        tieStart: note.endTick > span.endTick,
        tieStop: note.startTick < span.startTick,
      };
      (staff === 1 ? right : left).push(segment);
    }

    const rightNotes = buildStaffVoicesForMeasure(right, span.startTick, span.duration, 1, ppq, ks.fifths);
    const leftNotes = buildStaffVoicesForMeasure(left, span.startTick, span.duration, 2, ppq, ks.fifths);
    const measureTempos = tempos
      .filter((tempo) => tempo.tick >= span.startTick && tempo.tick < span.endTick)
      .map((tempo) => ({ tickOffset: tempo.tick - span.startTick, bpm: tempo.bpm }));
    const measurePedals = raw.pedals
      .filter((pedal) => pedal.tick >= span.startTick && pedal.tick < span.endTick)
      .map((pedal) => ({ tickOffset: pedal.tick - span.startTick, type: pedal.type, staff: 2 as const }));

    return {
      number: span.implicit && index === 0 ? "0" : String(index + 1),
      implicit: span.implicit && index === 0 ? true : undefined,
      attributes,
      duration: span.duration,
      notes: [...rightNotes, ...leftNotes],
      tempos: measureTempos.length > 0 ? measureTempos : undefined,
      pedals: measurePedals.length > 0 ? measurePedals : undefined,
    };
  });

  return buildMusicXml({
    title: options.title?.trim() || "MIDI 导入",
    divisions: ppq,
    staves: 2,
    measures,
  });
}
