import type { MutableRefObject } from "react";
import type { HandPosture } from "../components/handPostureModel";
import type { Hand } from "../domain/types";
import { PIANO_SVG_H } from "../solver/handKinematics";
import {
  M_HAND_JOINT_NAMES,
  MM_PER_METER,
  PIANO_PX_TO_MM,
  WORLD_FRAME_MM,
  type HandSimHandState,
  type Vec3Mm,
} from "./protocol";

export const HAND_OVERLAY_UNIFIED_OPACITY = 0.62;
export const HAND_OVERLAY_COLORS: Record<Hand, string> = {
  LH: "#3b6ee8",
  RH: "#129c8a",
};

export const HAND_ASSET_PATHS = {
  LH: "/assets/hands/hand-left.glb",
  RH: "/assets/hands/hand-right.glb",
  manifest: "/assets/hands/hand-manifest.json",
} as const;

export interface OrthographicBounds {
  left: number;
  right: number;
  top: number;
  bottom: number;
  near: number;
  far: number;
  topSvgMm: number;
  bottomSvgMm: number;
  fadeEndSvgMm: number;
  fadeSpanMm: number;
}

/**
 * Computes Three.js orthographic frustum bounds in metres aligned 1:1 to `<svg viewBox="0 viewBoxTop 1248 viewBoxHeight">`.
 */
export function computeOrthographicBounds(
  viewBoxTop: number,
  viewBoxHeight: number
): OrthographicBounds {
  const topSvgMm = viewBoxTop * PIANO_PX_TO_MM;
  const bottomSvgMm = (viewBoxTop + viewBoxHeight) * PIANO_PX_TO_MM;
  return {
    left: 0,
    right: WORLD_FRAME_MM.pianoWidthMm / MM_PER_METER,
    top: -topSvgMm / MM_PER_METER,
    bottom: -bottomSvgMm / MM_PER_METER,
    near: 0.01,
    far: 5.0,
    topSvgMm,
    bottomSvgMm,
    fadeEndSvgMm: PIANO_SVG_H * PIANO_PX_TO_MM,
    fadeSpanMm: 48,
  };
}

export interface ManifestDofSpec {
  joint: string;
  dofIndex: number;
  bone: string;
  kind: "translation" | "rotation";
  axis: Vec3Mm;
  refValueM: number;
  sign: number;
  composeOrder: number;
}

export interface ManifestBoneRest {
  position: Vec3Mm;
  quaternion: [number, number, number, number];
}

export interface HandSideManifest {
  hand: Hand;
  rootBone?: string;
  dofs: ManifestDofSpec[];
  dofsByBone: Map<string, ManifestDofSpec[]>;
  restBones?: Record<string, ManifestBoneRest>;
}

export interface HandManifest {
  upAxis: "Y" | "Z";
  composeMode: "post" | "pre";
  hands: Record<Hand, HandSideManifest>;
}

function asVec3(value: unknown, fallback: Vec3Mm): Vec3Mm {
  if (
    Array.isArray(value) &&
    value.length === 3 &&
    value.every((n) => typeof n === "number" && Number.isFinite(n))
  ) {
    return [value[0], value[1], value[2]];
  }
  return fallback;
}

function normalizeAxis(axis: Vec3Mm): Vec3Mm {
  const lenSq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
  if (lenSq < 1e-12) return [0, 0, 0];
  if (Math.abs(lenSq - 1) < 1e-9) return axis;
  const inv = 1 / Math.sqrt(lenSq);
  return [axis[0] * inv, axis[1] * inv, axis[2] * inv];
}

function asQuat(
  value: unknown,
  fallback: [number, number, number, number]
): [number, number, number, number] {
  if (
    Array.isArray(value) &&
    value.length === 4 &&
    value.every((n) => typeof n === "number" && Number.isFinite(n))
  ) {
    return [value[0], value[1], value[2], value[3]];
  }
  return fallback;
}

function defaultBoneForDof(hand: Hand, jointName: string): string {
  const prefix = hand === "LH" ? "lh" : "rh";
  if (
    jointName === "wrist_tx" ||
    jointName === "wrist_ty" ||
    jointName === "wrist_tz" ||
    jointName === "forearm_roll"
  ) {
    return `${prefix}_forearm`;
  }
  if (jointName === "wrist_pitch" || jointName === "wrist_yaw") return `${prefix}_palm`;
  if (jointName === "cmc4_flex") return `${prefix}_cmc4`;
  if (jointName === "cmc5_flex") return `${prefix}_cmc5`;
  if (jointName === "f1_cmc_abd" || jointName === "f1_cmc_flex") return `${prefix}_f1_mc`;
  if (jointName === "f1_mcp_flex") return `${prefix}_f1_pp`;
  if (jointName === "f1_ip_flex") return `${prefix}_f1_dp`;
  for (let k = 2; k <= 5; k++) {
    if (jointName === `f${k}_mcp_abd` || jointName === `f${k}_mcp_flex`) {
      return `${prefix}_f${k}_pp`;
    }
    if (jointName === `f${k}_pip_flex`) return `${prefix}_f${k}_mp`;
    if (jointName === `f${k}_dip_flex`) return `${prefix}_f${k}_dp`;
  }
  return `${prefix}_palm`;
}

function defaultDofsForHand(hand: Hand): ManifestDofSpec[] {
  return M_HAND_JOINT_NAMES.map((joint, dofIndex) => ({
    joint,
    dofIndex,
    bone: defaultBoneForDof(hand, joint),
    kind:
      joint === "wrist_tx" || joint === "wrist_ty" || joint === "wrist_tz"
        ? ("translation" as const)
        : ("rotation" as const),
    axis:
      joint === "wrist_tx"
        ? ([1, 0, 0] as Vec3Mm)
        : joint === "wrist_ty"
          ? ([0, 0, 1] as Vec3Mm)
          : joint === "wrist_tz"
            ? ([0, 1, 0] as Vec3Mm)
            : ([1, 0, 0] as Vec3Mm),
    refValueM: 0,
    sign: 1,
    composeOrder: dofIndex,
  }));
}

function groupDofsByBone(dofs: ManifestDofSpec[]): Map<string, ManifestDofSpec[]> {
  const map = new Map<string, ManifestDofSpec[]>();
  for (const dof of dofs) {
    const list = map.get(dof.bone);
    if (list) list.push(dof);
    else map.set(dof.bone, [dof]);
  }
  for (const list of map.values()) {
    list.sort((a, b) => a.composeOrder - b.composeOrder || a.dofIndex - b.dofIndex);
  }
  return map;
}

function parseSideManifest(rawSide: unknown, hand: Hand): HandSideManifest {
  const prefix = hand === "LH" ? "lh" : "rh";
  const obj = rawSide && typeof rawSide === "object" ? (rawSide as Record<string, unknown>) : {};
  const rawDofs = Array.isArray(obj.dofs)
    ? obj.dofs
    : Array.isArray(obj.joints)
      ? obj.joints
      : null;

  let dofs: ManifestDofSpec[];
  if (rawDofs) {
    dofs = rawDofs.map((entry, idx) => {
      const e = (entry && typeof entry === "object" ? entry : {}) as Record<string, unknown>;
      const rawName =
        typeof e.joint === "string" ? e.joint : typeof e.name === "string" ? e.name : "";
      const stripped = rawName.replace(/^(lh_|rh_)/, "");
      const foundIndex = M_HAND_JOINT_NAMES.indexOf(
        stripped as (typeof M_HAND_JOINT_NAMES)[number]
      );
      const dofIndex =
        typeof e.index === "number"
          ? e.index
          : typeof e.dofIndex === "number"
            ? e.dofIndex
            : foundIndex >= 0
              ? foundIndex
              : idx;
      const joint = stripped || M_HAND_JOINT_NAMES[dofIndex] || rawName;
      const isTrans =
        e.kind === "translation" ||
        (e.kind !== "rotation" &&
          (joint === "wrist_tx" || joint === "wrist_ty" || joint === "wrist_tz"));
      return {
        joint,
        dofIndex,
        bone:
          typeof e.bone === "string"
            ? e.bone
            : typeof e.boneName === "string"
              ? e.boneName
              : defaultBoneForDof(hand, joint),
        kind: isTrans ? "translation" : "rotation",
        axis: normalizeAxis(asVec3(e.gltfAxis ?? e.axis, [1, 0, 0])),
        refValueM:
          typeof e.refValueM === "number" && Number.isFinite(e.refValueM) ? e.refValueM : 0,
        sign: typeof e.sign === "number" && Number.isFinite(e.sign) ? e.sign : 1,
        composeOrder:
          typeof e.composeOrder === "number" && Number.isFinite(e.composeOrder)
            ? e.composeOrder
            : typeof e.order === "number" && Number.isFinite(e.order)
              ? e.order
              : idx,
      };
    });
  } else if (obj.jointAxes && typeof obj.jointAxes === "object") {
    const axesObj = obj.jointAxes as Record<string, unknown>;
    dofs = M_HAND_JOINT_NAMES.map((joint, dofIndex) => {
      const entry = (axesObj[`${prefix}_${joint}`] ?? axesObj[joint]) as
        | Record<string, unknown>
        | Vec3Mm
        | undefined;
      const isTrans = joint === "wrist_tx" || joint === "wrist_ty" || joint === "wrist_tz";
      if (Array.isArray(entry)) {
        return {
          joint,
          dofIndex,
          bone: defaultBoneForDof(hand, joint),
          kind: isTrans ? "translation" : "rotation",
          axis: normalizeAxis(asVec3(entry, [1, 0, 0])),
          refValueM: 0,
          sign: 1,
          composeOrder: dofIndex,
        };
      }
      const rec = entry && typeof entry === "object" ? entry : {};
      return {
        joint,
        dofIndex,
        bone: typeof rec.bone === "string" ? rec.bone : defaultBoneForDof(hand, joint),
        kind: isTrans ? "translation" : "rotation",
        axis: normalizeAxis(asVec3(rec.gltfAxis ?? rec.axis, [1, 0, 0])),
        refValueM: typeof rec.refValueM === "number" ? rec.refValueM : 0,
        sign: typeof rec.sign === "number" ? rec.sign : 1,
        composeOrder:
          typeof rec.composeOrder === "number"
            ? rec.composeOrder
            : typeof rec.order === "number"
              ? rec.order
              : dofIndex,
      };
    });
  } else {
    dofs = defaultDofsForHand(hand);
  }

  let restBones: Record<string, ManifestBoneRest> | undefined;
  const rawRest = obj.restBones ?? obj.bones;
  if (rawRest && typeof rawRest === "object") {
    restBones = {};
    for (const [boneName, rawBone] of Object.entries(rawRest as Record<string, unknown>)) {
      if (!rawBone || typeof rawBone !== "object") continue;
      const b = rawBone as Record<string, unknown>;
      restBones[boneName] = {
        position: asVec3(b.restPosition ?? b.position ?? b.pos, [0, 0, 0]),
        quaternion: asQuat(b.restQuaternionXYZW ?? b.quaternion ?? b.quat, [0, 0, 0, 1]),
      };
    }
  }

  return {
    hand,
    rootBone: typeof obj.rootBone === "string" ? obj.rootBone : `${prefix}_forearm`,
    dofs: dofs.slice().sort((a, b) => a.dofIndex - b.dofIndex),
    dofsByBone: groupDofsByBone(dofs),
    restBones,
  };
}

export function parseHandManifest(raw: unknown): HandManifest {
  const obj = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const handsObj =
    obj.hands && typeof obj.hands === "object" ? (obj.hands as Record<string, unknown>) : {};
  return {
    upAxis: obj.upAxis === "Z" ? "Z" : "Y",
    composeMode: obj.composeMode === "pre" ? "pre" : "post",
    hands: {
      LH: parseSideManifest(handsObj.LH ?? handsObj.lh ?? obj.LH ?? obj.lh, "LH"),
      RH: parseSideManifest(handsObj.RH ?? handsObj.rh ?? obj.RH ?? obj.rh, "RH"),
    },
  };
}

export const WEBGL_CONTEXT_ATTRIBUTES: WebGLContextAttributes = {
  alpha: true,
  antialias: true,
  premultipliedAlpha: true,
  preserveDrawingBuffer: true,
  powerPreference: "low-power",
};

export function canCreateWebGLContext(canvas: HTMLCanvasElement): boolean {
  try {
    return Boolean(
      canvas.getContext("webgl2", WEBGL_CONTEXT_ATTRIBUTES) ||
        canvas.getContext("webgl", WEBGL_CONTEXT_ATTRIBUTES)
    );
  } catch {
    return false;
  }
}

export type ThreeHandSyncFn = (
  lhSim: HandSimHandState | null,
  rhSim: HandSimHandState | null,
  lhResting: boolean,
  rhResting: boolean
) => void;

export interface ThreeHandOverlayProps {
  lhPosture: HandPosture;
  rhPosture: HandPosture;
  lhSim: HandSimHandState | null;
  rhSim: HandSimHandState | null;
  lhDimmed: boolean;
  rhDimmed: boolean;
  viewBoxTop: number;
  viewBoxHeight: number;
  simulationStatus: string;
  /** Optional ref populated with a synchronous pose+render updater for zero-lag 60 FPS playback. */
  syncPoseRef?: MutableRefObject<ThreeHandSyncFn | null>;
}

export interface HandOverlayVisualState {
  visible: boolean;
  opacity: number;
}

/** Keep hands continuously visible across validation flags and resting gaps to prevent strobing. */
export function resolveHandOverlayVisibility(
  simHand: HandSimHandState | null,
  posture: HandPosture,
  dimmed: boolean
): HandOverlayVisualState {
  if (!simHand) return { visible: false, opacity: 0 };
  const opacity = dimmed ? 0.5 : posture.isResting ? 0.65 : 1;
  return { visible: true, opacity };
}
