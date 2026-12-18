import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Hand } from "../domain/types";
import { MM_PER_METER, type HandSimHandState } from "./protocol";
import {
  HAND_ASSET_PATHS,
  HAND_OVERLAY_COLORS,
  HAND_OVERLAY_UNIFIED_OPACITY,
  WEBGL_CONTEXT_ATTRIBUTES,
  parseHandManifest,
  type HandManifest,
  type OrthographicBounds,
} from "./threeHandMath";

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
      const ax = dof.axis[0];
      const ay = dof.axis[1];
      const az = dof.axis[2];
      const lenSq = ax * ax + ay * ay + az * az;
      if (lenSq < 1e-12) continue;
      _axisVec.set(ax, ay, az);
      if (Math.abs(lenSq - 1) > 1e-6) {
        _axisVec.normalize();
      }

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
  LH: "#7aa6ff",
  RH: "#5eead4",
};

const HAND_RIM_COLORS: Record<Hand, string> = {
  LH: "#bfdbfe",
  RH: "#a7f3e7",
};

function createHandMaterial(hand: Hand): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(HAND_OVERLAY_COLORS[hand]),
    roughness: 0.78,
    metalness: 0.0,
    specularIntensity: 0.08,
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
  mat.customProgramCacheKey = () => "m-hand-matte-sculpted-v6";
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
          float nailMask = smoothstep(0.968, 0.996, shadeVal);
          float tipFactor = smoothstep(0.88, 0.96, shadeVal);
          vec3 baseHue = mix(diffuseColor.rgb, uTipColor, tipFactor * 0.32);
          baseHue *= mix(0.74, 1.08, smoothstep(0.68, 0.95, shadeVal));
          diffuseColor.rgb = mix(baseHue, vec3(0.92, 0.96, 0.99), nailMask * 0.48);
          #ifdef USE_COLOR_ALPHA
            diffuseColor.a *= vColor.a;
          #endif
        #endif`
      )
      .replace(
        "#include <opaque_fragment>",
        `float ndotv = clamp(abs(dot(normalize(normal), normalize(vViewPosition))), 0.0, 1.0);
        float edgeBevel = smoothstep(0.58, 0.12, ndotv);
        float hairlineRim = smoothstep(0.18, 0.03, ndotv);
        outgoingLight = outgoingLight * (1.0 - 0.34 * edgeBevel) + uRimColor * (0.07 * hairlineRim);
        #include <opaque_fragment>`
      );
  };
  return mat;
}

interface RawHandAssetsCache {
  manifest: HandManifest;
  lhGlb: ArrayBuffer;
  rhGlb: ArrayBuffer;
}

let rawAssetsCachePromise: Promise<RawHandAssetsCache | null> | null = null;

function fetchRawHandAssets(): Promise<RawHandAssetsCache | null> {
  if (!rawAssetsCachePromise) {
    rawAssetsCachePromise = (async () => {
      if (typeof fetch === "undefined") return null;
      try {
        const [manifestRes, lhRes, rhRes] = await Promise.all([
          fetch(HAND_ASSET_PATHS.manifest),
          fetch(HAND_ASSET_PATHS.LH),
          fetch(HAND_ASSET_PATHS.RH),
        ]);
        if (!manifestRes.ok || !lhRes.ok || !rhRes.ok) {
          rawAssetsCachePromise = null;
          return null;
        }
        const [manifestJson, lhGlb, rhGlb] = await Promise.all([
          manifestRes.json(),
          lhRes.arrayBuffer(),
          rhRes.arrayBuffer(),
        ]);
        return {
          manifest: parseHandManifest(manifestJson),
          lhGlb,
          rhGlb,
        };
      } catch {
        rawAssetsCachePromise = null;
        return null;
      }
    })();
  }
  return rawAssetsCachePromise;
}

export interface ThreeHandRuntimeHandle {
  updateBounds(bounds: OrthographicBounds): void;
  applyPoseAndRender(
    lhSim: HandSimHandState | null,
    rhSim: HandSimHandState | null,
    lhVis: boolean,
    rhVis: boolean,
    lhOpacity: number,
    rhOpacity: number
  ): void;
  dispose(): void;
}

export function createThreeHandRuntime(
  canvas: HTMLCanvasElement,
  initialBounds: OrthographicBounds,
  onAssetsLoaded: () => void
): ThreeHandRuntimeHandle | null {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      ...WEBGL_CONTEXT_ATTRIBUTES,
    });
  } catch {
    return null;
  }

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let curW = Math.max(1, Math.round((canvas.clientWidth || 1248) * dpr));
  let curH = Math.max(1, Math.round((canvas.clientHeight || 244) * dpr));
  renderer.setPixelRatio(1);
  renderer.setSize(curW, curH, false);
  renderer.setClearColor(0x000000, 0);

  const renderTarget = new THREE.WebGLRenderTarget(curW, curH, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    depthBuffer: true,
    stencilBuffer: false,
    samples: renderer.capabilities.isWebGL2 ? 4 : 0,
  });

  const handScene = new THREE.Scene();
  handScene.add(new THREE.AmbientLight(0xffffff, 0.14));
  handScene.add(new THREE.HemisphereLight(0xf8fafc, 0x162230, 0.48));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2.35);
  keyLight.position.set(-0.9, 0.95, -0.6);
  handScene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0xeef6ff, 0.55);
  fillLight.position.set(0.9, 0.55, 0.7);
  handScene.add(fillLight);

  const handCamera = new THREE.OrthographicCamera(
    initialBounds.left,
    initialBounds.right,
    initialBounds.top,
    initialBounds.bottom,
    initialBounds.near,
    initialBounds.far
  );
  handCamera.position.set(0, 1.0, 0);
  handCamera.up.set(0, 0, -1);
  handCamera.lookAt(0, 0, 0);
  handCamera.updateProjectionMatrix();

  const compositeScene = new THREE.Scene();
  const compositeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const compositeMaterial = createOffscreenCompositeMaterial(renderTarget.texture, initialBounds);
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

  const syncSize = () => {
    if (disposed) return;
    const rect = canvas.getBoundingClientRect();
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round((rect.width || canvas.clientWidth || 1248) * pixelRatio));
    const h = Math.max(1, Math.round((rect.height || canvas.clientHeight || 244) * pixelRatio));
    if (w === curW && h === curH) return;
    curW = w;
    curH = h;
    renderer.setSize(w, h, false);
    renderTarget.setSize(w, h);
    renderFrame();
  };

  const resizeObserver =
    typeof ResizeObserver !== "undefined" ? new ResizeObserver(syncSize) : null;
  resizeObserver?.observe(canvas);

  let disposed = false;
  let loaded: {
    manifest: HandManifest;
    lhScene: THREE.Object3D;
    rhScene: THREE.Object3D;
    lhBones: PosedBoneMap;
    rhBones: PosedBoneMap;
    lhMaterial: THREE.MeshStandardMaterial;
    rhMaterial: THREE.MeshStandardMaterial;
  } | null = null;

  const loader = new GLTFLoader();
  void (async () => {
    try {
      const raw = await fetchRawHandAssets();
      if (!raw || disposed) return;
      const [lhGltf, rhGltf] = await Promise.all([
        loader.parseAsync(raw.lhGlb.slice(0), ""),
        loader.parseAsync(raw.rhGlb.slice(0), ""),
      ]);
      if (disposed) return;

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
        if (raw.manifest.upAxis === "Z") {
          root.rotation.x = -Math.PI / 2;
        }
        return indexSkeletonBones(root);
      };

      const lhBones = prepHand(lhGltf.scene, lhMaterial);
      const rhBones = prepHand(rhGltf.scene, rhMaterial);

      handScene.add(lhGltf.scene);
      handScene.add(rhGltf.scene);
      loaded = {
        manifest: raw.manifest,
        lhScene: lhGltf.scene,
        rhScene: rhGltf.scene,
        lhBones,
        rhBones,
        lhMaterial,
        rhMaterial,
      };
      onAssetsLoaded();
    } catch {
      // Keep transparent fallback if hand assets are missing or failed to load.
    }
  })();

  return {
    updateBounds(bounds: OrthographicBounds) {
      if (disposed) return;
      handCamera.left = bounds.left;
      handCamera.right = bounds.right;
      handCamera.top = bounds.top;
      handCamera.bottom = bounds.bottom;
      handCamera.near = bounds.near;
      handCamera.far = bounds.far;
      handCamera.updateProjectionMatrix();

      compositeMaterial.uniforms.uTopSvgMm.value = bounds.topSvgMm;
      compositeMaterial.uniforms.uBottomSvgMm.value = bounds.bottomSvgMm;
      compositeMaterial.uniforms.uFadeEndSvgMm.value = bounds.fadeEndSvgMm;
      compositeMaterial.uniforms.uFadeSpanMm.value = bounds.fadeSpanMm;
    },

    applyPoseAndRender(
      lhSim: HandSimHandState | null,
      rhSim: HandSimHandState | null,
      lhVis: boolean,
      rhVis: boolean,
      lhOpacity: number,
      rhOpacity: number
    ) {
      if (disposed) return;
      if (loaded) {
        loaded.lhScene.visible = lhVis;
        loaded.rhScene.visible = rhVis;
        loaded.lhMaterial.opacity = lhOpacity;
        loaded.rhMaterial.opacity = rhOpacity;
        if (lhVis && lhSim) {
          applyHandSimPoseToBones("LH", lhSim, loaded.lhBones, loaded.manifest);
        }
        if (rhVis && rhSim) {
          applyHandSimPoseToBones("RH", rhSim, loaded.rhBones, loaded.manifest);
        }
      }
      renderFrame();
    },

    dispose() {
      disposed = true;
      resizeObserver?.disconnect();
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
        loaded = null;
      }
      quad.geometry.dispose();
      compositeMaterial.dispose();
      renderTarget.dispose();
      renderer.dispose();
    },
  };
}
