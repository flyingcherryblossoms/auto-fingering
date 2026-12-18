import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
} from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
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

export const HAND_OVERLAY_UNIFIED_OPACITY = 0.46;
export const HAND_OVERLAY_COLORS: Record<Hand, string> = {
  LH: "#5145bf",
  RH: "#007765",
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
        axis: asVec3(e.gltfAxis ?? e.axis, [1, 0, 0]),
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
          axis: asVec3(entry, [1, 0, 0]),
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
        axis: asVec3(rec.gltfAxis ?? rec.axis, [1, 0, 0]),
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

export interface PosedBoneMap {
  bonesByName: Map<string, THREE.Object3D>;
  restTransforms: Map<string, { position: THREE.Vector3; quaternion: THREE.Quaternion }>;
}

export function indexSkeletonBones(root: THREE.Object3D): PosedBoneMap {
  const bonesByName = new Map<string, THREE.Object3D>();
  const restTransforms = new Map<
    string,
    { position: THREE.Vector3; quaternion: THREE.Quaternion }
  >();
  root.traverse((obj) => {
    if ((obj as THREE.Bone).isBone || /^(lh|rh)_/.test(obj.name)) {
      bonesByName.set(obj.name, obj);
      restTransforms.set(obj.name, {
        position: obj.position.clone(),
        quaternion: obj.quaternion.clone(),
      });
    }
  });
  return { bonesByName, restTransforms };
}

const _axisVec = new THREE.Vector3();
const _stepQuat = new THREE.Quaternion();
const _deltaRot = new THREE.Quaternion();

/**
 * Applies a 28-DOF `HandSimHandState.jointAngles` vector onto a loaded Three.js hand rig
 * matching the manifest's `local_right_multiply_in_dof_order` convention.
 */
export function applyHandSimPoseToBones(
  hand: Hand,
  state: HandSimHandState,
  boneMap: PosedBoneMap,
  manifest: HandManifest
): void {
  const sideManifest = manifest.hands[hand];
  for (const [name, rest] of boneMap.restTransforms) {
    const bone = boneMap.bonesByName.get(name);
    if (!bone) continue;
    bone.position.copy(rest.position);
    bone.quaternion.copy(rest.quaternion);
  }

  const angles = state.jointAngles;
  for (const [boneName, boneDofs] of sideManifest.dofsByBone) {
    const bone = boneMap.bonesByName.get(boneName);
    const rest = boneMap.restTransforms.get(boneName);
    if (!bone || !rest) continue;

    bone.position.copy(rest.position);
    _deltaRot.identity();
    let hasRotation = false;

    for (const dof of boneDofs) {
      _axisVec.set(dof.axis[0], dof.axis[1], dof.axis[2]);
      if (_axisVec.lengthSq() < 1e-12) continue;
      _axisVec.normalize();

      if (dof.kind === "translation") {
        const valM = (angles[dof.dofIndex] ?? dof.refValueM * MM_PER_METER) / MM_PER_METER;
        const deltaM = (valM - dof.refValueM) * dof.sign;
        if (Math.abs(deltaM) >= 1e-9) {
          bone.position.addScaledVector(_axisVec, deltaM);
        }
      } else {
        const angle = ((angles[dof.dofIndex] ?? dof.refValueM) - dof.refValueM) * dof.sign;
        if (Math.abs(angle) >= 1e-9) {
          _stepQuat.setFromAxisAngle(_axisVec, angle);
          _deltaRot.multiply(_stepQuat);
          hasRotation = true;
        }
      }
    }

    if (hasRotation) {
      if (manifest.composeMode === "pre") {
        bone.quaternion.copy(_deltaRot).multiply(rest.quaternion);
      } else {
        bone.quaternion.copy(rest.quaternion).multiply(_deltaRot);
      }
    }
  }
}

export function createOffscreenCompositeMaterial(
  texture: THREE.Texture | null,
  bounds: OrthographicBounds
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      tHands: { value: texture },
      uUnifiedOpacity: { value: HAND_OVERLAY_UNIFIED_OPACITY },
      uTopSvgMm: { value: bounds.topSvgMm },
      uBottomSvgMm: { value: bounds.bottomSvgMm },
      uFadeEndSvgMm: { value: bounds.fadeEndSvgMm },
      uFadeSpanMm: { value: bounds.fadeSpanMm },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D tHands;
      uniform float uUnifiedOpacity;
      uniform float uTopSvgMm;
      uniform float uBottomSvgMm;
      uniform float uFadeEndSvgMm;
      uniform float uFadeSpanMm;
      varying vec2 vUv;
      void main() {
        vec4 tex = texture2D(tHands, vUv);
        if (tex.a <= 0.001) {
          gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);
          return;
        }
        vec3 lin = clamp(tex.rgb, 0.0, 1.0);
        vec3 srgb = mix(
          lin * 12.92,
          1.055 * pow(lin, vec3(1.0 / 2.4)) - 0.055,
          step(vec3(0.0031308), lin)
        );
        float ySvgMm = mix(uBottomSvgMm, uTopSvgMm, vUv.y);
        float fade = smoothstep(0.0, 1.0, clamp((uFadeEndSvgMm - ySvgMm) / uFadeSpanMm, 0.0, 1.0));
        float outAlpha = tex.a * uUnifiedOpacity * fade;
        gl_FragColor = vec4(srgb * outAlpha, outAlpha);
      }
    `,
    depthTest: false,
    depthWrite: false,
    transparent: false,
    blending: THREE.NoBlending,
  });
}

const HAND_TIP_COLORS: Record<Hand, string> = {
  LH: "#8b83f6",
  RH: "#22b8a3",
};

const HAND_RIM_COLORS: Record<Hand, string> = {
  LH: "#c7d2fe",
  RH: "#99f6e4",
};

function createHandMaterial(hand: Hand): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(HAND_OVERLAY_COLORS[hand]),
    roughness: 0.46,
    metalness: 0.02,
    vertexColors: true,
    alphaTest: 0.02,
    transparent: true,
    opacity: 1,
    depthTest: true,
    depthWrite: true,
    blending: THREE.NoBlending,
  });
  const tipColor = new THREE.Color(HAND_TIP_COLORS[hand]);
  const rimColor = new THREE.Color(HAND_RIM_COLORS[hand]);
  mat.customProgramCacheKey = () => "m-hand-translucent-v1";
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTipColor = { value: tipColor };
    shader.uniforms.uRimColor = { value: rimColor };
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        "#include <common>\nuniform vec3 uTipColor;\nuniform vec3 uRimColor;"
      )
      .replace(
        "#include <color_fragment>",
        `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
          float shadeVal = vColor.r;
          float nailMask = smoothstep(0.965, 0.996, shadeVal);
          float tipFactor = smoothstep(0.83, 0.95, shadeVal);
          vec3 baseHue = mix(diffuseColor.rgb, uTipColor, tipFactor * 0.42);
          baseHue *= mix(0.76, 1.04, smoothstep(0.68, 0.95, shadeVal));
          diffuseColor.rgb = mix(baseHue, vec3(0.92, 0.95, 0.98), nailMask * 0.45);
          #ifdef USE_COLOR_ALPHA
            diffuseColor.a *= vColor.a;
          #endif
        #endif`
      )
      .replace(
        "#include <opaque_fragment>",
        `float ndotv = clamp(abs(dot(normalize(normal), normalize(vViewPosition))), 0.0, 1.0);
        float edgeBevel = smoothstep(0.58, 0.14, ndotv) * (1.0 - smoothstep(0.18, 0.04, ndotv));
        float rimContour = smoothstep(0.24, 0.04, ndotv);
        outgoingLight = outgoingLight * (1.0 - 0.24 * edgeBevel) + uRimColor * (0.28 * rimContour);
        #include <opaque_fragment>`
      );
  };
  return mat;
}

function canCreateWebGLContext(canvas: HTMLCanvasElement): boolean {
  try {
    return Boolean(
      canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true }) ||
        canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: true })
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

interface LoadedAssets {
  manifest: HandManifest;
  lhScene: THREE.Object3D;
  rhScene: THREE.Object3D;
  lhBones: PosedBoneMap;
  rhBones: PosedBoneMap;
  lhMaterial: THREE.MeshStandardMaterial;
  rhMaterial: THREE.MeshStandardMaterial;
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
  const opacity = dimmed ? 0.35 : posture.isResting ? 0.55 : 1;
  return { visible: true, opacity };
}

/**
 * Single orthographic top-down Three.js dual-hand overlay rendered into one offscreen
 * render target and composited once onto a pointer-transparent canvas at 46% opacity.
 */
export function ThreeHandOverlay({
  lhPosture,
  rhPosture,
  lhSim,
  rhSim,
  lhDimmed,
  rhDimmed,
  viewBoxTop,
  viewBoxHeight,
  simulationStatus,
  syncPoseRef,
}: ThreeHandOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [assetsVersion, setAssetsVersion] = useState(0);
  const assetsRef = useRef<LoadedAssets | null>(null);
  const dimmedRef = useRef({ LH: lhDimmed, RH: rhDimmed });
  dimmedRef.current = { LH: lhDimmed, RH: rhDimmed };
  const lastValidHandsRef = useRef<{ LH: HandSimHandState | null; RH: HandSimHandState | null }>({
    LH: null,
    RH: null,
  });
  const lastPropHandsRef = useRef<{ LH: HandSimHandState | null; RH: HandSimHandState | null }>({
    LH: null,
    RH: null,
  });
  const latestRestingRef = useRef({ LH: lhPosture.isResting, RH: rhPosture.isResting });
  if (lhSim !== lastPropHandsRef.current.LH) {
    lastPropHandsRef.current.LH = lhSim;
    if (lhSim) {
      lastValidHandsRef.current.LH = lhSim;
    }
  }
  if (rhSim !== lastPropHandsRef.current.RH) {
    lastPropHandsRef.current.RH = rhSim;
    if (rhSim) {
      lastValidHandsRef.current.RH = rhSim;
    }
  }
  latestRestingRef.current = { LH: lhPosture.isResting, RH: rhPosture.isResting };
  const effectiveLhSim = lastValidHandsRef.current.LH ?? lhSim;
  const effectiveRhSim = lastValidHandsRef.current.RH ?? rhSim;
  const lhVisual = resolveHandOverlayVisibility(effectiveLhSim, lhPosture, lhDimmed);
  const rhVisual = resolveHandOverlayVisibility(effectiveRhSim, rhPosture, rhDimmed);
  const bounds = useMemo(
    () => computeOrthographicBounds(viewBoxTop, viewBoxHeight),
    [viewBoxTop, viewBoxHeight]
  );

  const rendererStateRef = useRef<{
    renderer: THREE.WebGLRenderer;
    renderTarget: THREE.WebGLRenderTarget;
    handScene: THREE.Scene;
    handCamera: THREE.OrthographicCamera;
    compositeScene: THREE.Scene;
    compositeCamera: THREE.OrthographicCamera;
    compositeMaterial: THREE.ShaderMaterial;
    renderFrame: () => void;
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof WebGLRenderingContext === "undefined") return;
    if (!canCreateWebGLContext(canvas)) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        premultipliedAlpha: true,
        powerPreference: "low-power",
      });
    } catch {
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round((canvas.clientWidth || 1248) * dpr));
    const height = Math.max(1, Math.round((canvas.clientHeight || 244) * dpr));
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x000000, 0);

    const renderTarget = new THREE.WebGLRenderTarget(width, height, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: true,
      stencilBuffer: false,
      samples: renderer.capabilities.isWebGL2 ? 2 : 0,
    });

    const handScene = new THREE.Scene();
    handScene.add(new THREE.AmbientLight(0xffffff, 0.18));
    handScene.add(new THREE.HemisphereLight(0xf8fafc, 0x0f172a, 0.52));
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.35);
    keyLight.position.set(-0.75, 1.15, -0.55);
    handScene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xe0f2fe, 0.65);
    rimLight.position.set(0.85, 0.55, 0.75);
    handScene.add(rimLight);

    const handCamera = new THREE.OrthographicCamera(
      bounds.left,
      bounds.right,
      bounds.top,
      bounds.bottom,
      bounds.near,
      bounds.far
    );
    handCamera.position.set(0, 1.0, 0);
    handCamera.up.set(0, 0, -1);
    handCamera.lookAt(0, 0, 0);
    handCamera.updateProjectionMatrix();

    const compositeScene = new THREE.Scene();
    const compositeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const compositeMaterial = createOffscreenCompositeMaterial(renderTarget.texture, bounds);
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), compositeMaterial);
    compositeScene.add(quad);

    const renderFrame = () => {
      renderer.setRenderTarget(renderTarget);
      renderer.clear();
      renderer.render(handScene, handCamera);
      renderer.setRenderTarget(null);
      renderer.clear();
      renderer.render(compositeScene, compositeCamera);
    };

    rendererStateRef.current = {
      renderer,
      renderTarget,
      handScene,
      handCamera,
      compositeScene,
      compositeCamera,
      compositeMaterial,
      renderFrame,
    };

    const syncSize = () => {
      const state = rendererStateRef.current;
      const el = canvasRef.current;
      if (!state || !el) return;
      const rect = el.getBoundingClientRect();
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round((rect.width || el.clientWidth || 1248) * pixelRatio));
      const h = Math.max(1, Math.round((rect.height || el.clientHeight || 244) * pixelRatio));
      state.renderer.setSize(w, h, false);
      state.renderTarget.setSize(w, h);
      state.renderFrame();
    };

    const resizeObserver =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(syncSize) : null;
    resizeObserver?.observe(canvas);

    return () => {
      resizeObserver?.disconnect();
      quad.geometry.dispose();
      compositeMaterial.dispose();
      renderTarget.dispose();
      renderer.dispose();
      rendererStateRef.current = null;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const state = rendererStateRef.current;
    if (!state || typeof fetch === "undefined") return;

    const loader = new GLTFLoader();
    async function loadAll() {
      try {
        const manifestRes = await fetch(HAND_ASSET_PATHS.manifest);
        if (!manifestRes.ok || cancelled) return;
        const manifest = parseHandManifest(await manifestRes.json());
        const [lhGltf, rhGltf] = await Promise.all([
          loader.loadAsync(HAND_ASSET_PATHS.LH),
          loader.loadAsync(HAND_ASSET_PATHS.RH),
        ]);
        if (cancelled) return;

        const lhMaterial = createHandMaterial("LH");
        const rhMaterial = createHandMaterial("RH");

        const prepHand = (root: THREE.Object3D, mat: THREE.MeshStandardMaterial) => {
          root.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const mesh = obj as THREE.Mesh;
              mesh.material = mat;
              mesh.frustumCulled = false;
            }
          });
          if (manifest.upAxis === "Z") {
            root.rotation.x = -Math.PI / 2;
          }
          return indexSkeletonBones(root);
        };

        const lhBones = prepHand(lhGltf.scene, lhMaterial);
        const rhBones = prepHand(rhGltf.scene, rhMaterial);

        const activeState = rendererStateRef.current;
        if (!activeState) return;
        activeState.handScene.add(lhGltf.scene);
        activeState.handScene.add(rhGltf.scene);
        assetsRef.current = {
          manifest,
          lhScene: lhGltf.scene,
          rhScene: rhGltf.scene,
          lhBones,
          rhBones,
          lhMaterial,
          rhMaterial,
        };
        setAssetsVersion((v) => v + 1);
      } catch {
        // Keep transparent fallback if hand assets are missing or failed to load.
      }
    }

    void loadAll();
    return () => {
      cancelled = true;
      const loaded = assetsRef.current;
      if (loaded) {
        const disposeObject = (root: THREE.Object3D) => {
          root.traverse((obj) => {
            const mesh = obj as THREE.Mesh;
            if (mesh.isMesh) {
              mesh.geometry?.dispose();
            }
          });
        };
        disposeObject(loaded.lhScene);
        disposeObject(loaded.rhScene);
        loaded.lhScene.removeFromParent();
        loaded.rhScene.removeFromParent();
        loaded.lhMaterial.dispose();
        loaded.rhMaterial.dispose();
        assetsRef.current = null;
      }
    };
  }, []);

  const lastRenderedPoseRef = useRef<{
    lh: HandSimHandState | null;
    rh: HandSimHandState | null;
    lhOpacity: number;
    rhOpacity: number;
    assetsVersion: number;
    bounds: OrthographicBounds | null;
  } | null>(null);

  const renderHandsPose = (
    nextLhSim: HandSimHandState | null,
    nextRhSim: HandSimHandState | null,
    nextLhResting: boolean,
    nextRhResting: boolean,
    forceRender = false
  ) => {
    if (nextLhSim) {
      lastValidHandsRef.current.LH = nextLhSim;
    }
    if (nextRhSim) {
      lastValidHandsRef.current.RH = nextRhSim;
    }
    latestRestingRef.current = { LH: nextLhResting, RH: nextRhResting };

    const effLh = nextLhSim ?? lastValidHandsRef.current.LH;
    const effRh = nextRhSim ?? lastValidHandsRef.current.RH;
    const lhVis = Boolean(effLh);
    const rhVis = Boolean(effRh);
    const lhOpacity = lhVis ? (dimmedRef.current.LH ? 0.35 : nextLhResting ? 0.55 : 1) : 0;
    const rhOpacity = rhVis ? (dimmedRef.current.RH ? 0.35 : nextRhResting ? 0.55 : 1) : 0;

    const canvas = canvasRef.current;
    if (canvas) {
      const lhAttr = lhVis ? "true" : "false";
      const rhAttr = rhVis ? "true" : "false";
      if (canvas.getAttribute("data-lh-visible") !== lhAttr) {
        canvas.setAttribute("data-lh-visible", lhAttr);
      }
      if (canvas.getAttribute("data-rh-visible") !== rhAttr) {
        canvas.setAttribute("data-rh-visible", rhAttr);
      }
    }

    const state = rendererStateRef.current;
    if (!state) return;

    const prev = lastRenderedPoseRef.current;
    if (
      !forceRender &&
      prev &&
      prev.lh === effLh &&
      prev.rh === effRh &&
      prev.lhOpacity === lhOpacity &&
      prev.rhOpacity === rhOpacity &&
      prev.assetsVersion === assetsVersion &&
      prev.bounds === bounds
    ) {
      return;
    }
    lastRenderedPoseRef.current = {
      lh: effLh,
      rh: effRh,
      lhOpacity,
      rhOpacity,
      assetsVersion,
      bounds,
    };

    const assets = assetsRef.current;
    if (assets) {
      assets.lhScene.visible = lhVis;
      assets.rhScene.visible = rhVis;
      assets.lhMaterial.opacity = lhOpacity;
      assets.rhMaterial.opacity = rhOpacity;

      if (lhVis && effLh) {
        applyHandSimPoseToBones("LH", effLh, assets.lhBones, assets.manifest);
      }
      if (rhVis && effRh) {
        applyHandSimPoseToBones("RH", effRh, assets.rhBones, assets.manifest);
      }
    }

    state.renderFrame();
  };

  useLayoutEffect(() => {
    if (!syncPoseRef) return;
    syncPoseRef.current = renderHandsPose;
    return () => {
      if (syncPoseRef.current === renderHandsPose) {
        syncPoseRef.current = null;
      }
    };
  });

  useLayoutEffect(() => {
    const state = rendererStateRef.current;
    if (!state) return;

    const prev = lastRenderedPoseRef.current;
    const cameraOrAssetsChanged = !prev || prev.assetsVersion !== assetsVersion || prev.bounds !== bounds;

    if (cameraOrAssetsChanged) {
      state.handCamera.left = bounds.left;
      state.handCamera.right = bounds.right;
      state.handCamera.top = bounds.top;
      state.handCamera.bottom = bounds.bottom;
      state.handCamera.near = bounds.near;
      state.handCamera.far = bounds.far;
      state.handCamera.updateProjectionMatrix();

      state.compositeMaterial.uniforms.uTopSvgMm.value = bounds.topSvgMm;
      state.compositeMaterial.uniforms.uBottomSvgMm.value = bounds.bottomSvgMm;
      state.compositeMaterial.uniforms.uFadeEndSvgMm.value = bounds.fadeEndSvgMm;
      state.compositeMaterial.uniforms.uFadeSpanMm.value = bounds.fadeSpanMm;
    }

    renderHandsPose(
      effectiveLhSim,
      effectiveRhSim,
      latestRestingRef.current.LH,
      latestRestingRef.current.RH,
      cameraOrAssetsChanged
    );
  }, [
    assetsVersion,
    bounds,
    lhVisual.visible,
    lhVisual.opacity,
    rhVisual.visible,
    rhVisual.opacity,
    effectiveLhSim,
    effectiveRhSim,
  ]);

  return (
    <canvas
      ref={canvasRef}
      data-testid="three-hand-canvas"
      data-simulation-status={simulationStatus}
      data-lh-visible={lhVisual.visible ? "true" : "false"}
      data-rh-visible={rhVisual.visible ? "true" : "false"}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 block h-full w-full"
    />
  );
}
