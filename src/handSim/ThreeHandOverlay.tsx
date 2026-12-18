export {
  HAND_ASSET_PATHS,
  HAND_OVERLAY_COLORS,
  HAND_OVERLAY_UNIFIED_OPACITY,
  computeOrthographicBounds,
  parseHandManifest,
  resolveHandOverlayVisibility,
  type HandManifest,
  type HandOverlayVisualState,
  type HandSideManifest,
  type ManifestBoneRest,
  type ManifestDofSpec,
  type OrthographicBounds,
  type ThreeHandOverlayProps,
  type ThreeHandSyncFn,
} from "./threeHandMath";
export {
  applyHandSimPoseToBones,
  createOffscreenCompositeMaterial,
  indexSkeletonBones,
  type PosedBoneMap,
} from "./threeHandRuntime";
export { ThreeHandOverlay } from "./ThreeHandOverlayCanvas";
