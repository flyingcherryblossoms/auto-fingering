import type { Hand, Finger } from "../domain/types";
import {
  M_HAND_PAD_RADIUS_MM,
  PIANO_MM_TO_PX,
  PIANO_WHITE_KEY_W,
  type HandSimFrame,
  type HandSimHandState,
} from "../handSim/protocol";
import { isHandStateInvalid } from "../handSim/provider";
import { midiToPitchLabel } from "../solver/keyboard";
import { midiToWhiteUnitX, type DualHandPostureFrame, type HandPosture } from "./handPostureModel";

const colors = { LH: "#5145bf", RH: "#007765" };

export function HandOverlay({
  posture,
  simHand,
  dimmed,
  visible,
}: {
  posture: HandPosture;
  simHand?: HandSimHandState;
  dimmed: boolean;
  visible: boolean;
}) {
  if (!simHand) return null;
  const { hand } = posture;
  const overlayOpacity = !visible ? 0 : dimmed ? 0.28 : posture.isResting ? 0.48 : 1;

  return (
    <g
      data-testid={`hand-overlay-${hand}`}
      data-simulation-source="protocol"
      data-crossing-style={posture.crossingStyle}
      data-resting={posture.isResting}
      data-dimmed={dimmed}
      opacity={overlayOpacity}
      transform={`scale(${PIANO_MM_TO_PX})`}
    >
      {simHand.tipPositionsMm.map((tip, idx) => {
        const f = (idx + 1) as Finger;
        const fp = posture.fingers[f];
        return (
          <g
            key={f}
            data-testid={`hand-${hand}-finger-${f}`}
            data-layer-offset={fp.layerOffset}
            data-press-depth={fp.pressDepth.toFixed(2)}
            data-held={fp.isHeld}
            data-tip-x={tip[0].toFixed(2)}
            data-tip-y={tip[1].toFixed(2)}
            data-tip-z={tip[2].toFixed(2)}
          />
        );
      })}
    </g>
  );
}

interface Badge {
  hand: Hand;
  finger: Finger;
  midi: number;
  held: boolean;
  repaired: boolean;
  targetOnly: boolean;
  x: number;
  y: number;
  anchorY: number;
}

export function contactBadges(
  frame: DualHandPostureFrame,
  simFrame?: HandSimFrame | null,
  invalid?: ReadonlySet<Hand>
): Badge[] {
  const placed: Badge[] = [];

  for (const posture of [frame.lh, frame.rh]) {
    const simHand = simFrame?.hands[posture.hand];
    const handInvalid = Boolean(
      invalid?.has(posture.hand) || (simHand && isHandStateInvalid(simHand))
    );
    for (const fp of posture.contacts ?? []) {
      const { finger, targetMidi: midi } = fp;
      const x = midiToWhiteUnitX(midi) * PIANO_WHITE_KEY_W;
      let anchorY = fp.isBlack ? 103 : 139;
      let start = anchorY;

      if (!handInvalid && simHand) {
        const tip = simHand.tipPositionsMm[finger - 1];
        if (tip && Math.abs(tip[0] * PIANO_MM_TO_PX - x) < 7) {
          anchorY = tip[1] * PIANO_MM_TO_PX;
          const distalY = simHand.distalJointPositionsMm?.[finger - 1]?.[1] ?? tip[1];
          const padMm = M_HAND_PAD_RADIUS_MM[finger];
          start = Math.max(
            fp.isBlack ? 55 : 125,
            Math.min(anchorY, distalY * PIANO_MM_TO_PX) - padMm * PIANO_MM_TO_PX - 11
          );
        }
      }

      let y = start;
      for (let i = 0; i < 50; i++) {
        const test = start + (i % 2 === 0 ? 1 : -1) * Math.ceil(i / 2) * 4;
        if (test < 55 || test > 155) continue;
        if (placed.every((b) => (x - b.x) ** 2 + (test - b.y) ** 2 >= 22 ** 2)) {
          y = test;
          break;
        }
      }
      placed.push({
        hand: posture.hand,
        finger,
        midi,
        x,
        y,
        anchorY,
        held: fp.isHeld,
        repaired: !!fp.isRepairedAnchor,
        targetOnly: handInvalid,
      });
    }
  }
  return placed;
}

export function FingerLabels({ badges, dim }: { badges: Badge[]; dim: Record<Hand, boolean> }) {
  return (
    <g data-layer="finger-labels" pointerEvents="none">
      {badges.map(({ hand, midi, finger, x, y, anchorY, held, repaired, targetOnly }) => {
        const color = repaired ? "#b91c1c" : colors[hand];
        const label = `${targetOnly ? "谱面目标 " : ""}${hand === "LH" ? "左" : "右"}手 ${finger} 指${held ? "保持" : "新按"} ${midiToPitchLabel(midi)}`;
        return (
          <g
            key={hand + finger + "-" + midi}
            data-contact={midi}
            data-target-only={targetOnly || undefined}
            opacity={dim[hand] ? 0.45 : 1}
            transform={`translate(${x} ${y})`}
            aria-label={label}
          >
            <title>{label}</title>
            {Math.abs(y - anchorY) > 15 && (
              <line y2={anchorY - y - 5 * Math.sign(anchorY - y)} stroke={color} strokeWidth={1.5} />
            )}
            <circle
              r={10}
              fill="white"
              stroke={targetOnly ? "#b45309" : held ? color : "white"}
              strokeDasharray={targetOnly ? "3 2" : undefined}
              strokeWidth={1.3}
            />
            <circle
              r={held ? 7.9 : 8.6}
              fill={held ? "white" : color}
              stroke={color}
              strokeWidth={1.35}
            />
            <text y={4} fill={held ? color : "white"} fontSize={12} textAnchor="middle" fontWeight={750}>
              {finger}
            </text>
          </g>
        );
      })}
    </g>
  );
}

export function upcomingLayout(frame: DualHandPostureFrame) {
  const targets = [frame.lh, frame.rh].flatMap((p) =>
    (p.upcomingTargets ?? []).map((t) => ({ ...t, hand: p.hand }))
  );
  const distinct = [...new Map(targets.map((t) => [t.midi, t])).values()];
  let previous = -Infinity;
  return distinct
    .sort((a, b) => a.midi - b.midi)
    .map((t) => {
      const x = midiToWhiteUnitX(t.midi) * PIANO_WHITE_KEY_W;
      // Three consecutive semitones span at least a white key. A second
      // lane therefore always accommodates the close neighbour.
      const y = x - previous < 14 ? 6 : -8;
      if (y === -8) previous = x;
      return { ...t, x, y };
    });
}

export function UpcomingMarkers({
  frame,
  dim,
}: {
  frame: DualHandPostureFrame;
  dim: Record<Hand, boolean>;
}) {
  return (
    <g pointerEvents="none" data-layer="upcoming-target-markers">
      {upcomingLayout(frame).map(({ hand, midi, finger, x, y }) => {
        return (
          <g
            key={midi}
            data-testid={`upcoming-target-key-${hand}-${midi}`}
            transform={`translate(${x} ${y})`}
            opacity={dim[hand] ? 0.4 : 1}
          >
            <rect x={-6.5} y={-6.6} width={13} height={13.6} fill="white" rx={2.5} />
            <text textAnchor="middle" fontSize={10.5} fontWeight={700} y={3.6} fill={colors[hand]}>
              {finger ?? "·"}
            </text>
            <path d="M-4 6.5H4" stroke={colors[hand]} strokeWidth={2} strokeLinecap="round" />
          </g>
        );
      })}
    </g>
  );
}
