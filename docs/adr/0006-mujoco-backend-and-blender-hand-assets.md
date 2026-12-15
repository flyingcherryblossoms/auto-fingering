---
status: accepted
supersedes: 0005-simulate-hands-and-keys.md
---

# Local Python MuJoCo Physics Backend and Single Blender M-Hand Assets

## Context

In-browser rigid-body simulation and procedural 2D height-field hand rendering in TypeScript cannot replicate true 3D hand anatomy, forearm pronation/supination, metacarpal arch compliance, thumb CMC opposition, or multi-finger collision dynamics at interactive frame rates across `S`, `M`, and `L` presets. Maintaining separate browser physics and hand-drawn silhouettes also duplicates geometry definitions and couples rendering layout to a simplified 2D kinematic rig.

Moving rigid-body dynamics to an established physics engine and sourcing hand geometry from a single 3D rigging pipeline solves those physics and geometry limits, provided browser-side fingering deduction and offline usability remain intact.

## Decision

We supersede [ADR 0005](0005-simulate-hands-and-keys.md) and adopt a split frontend/backend architecture bounded by the `Key Contact` JSON protocol:

1. **Local Python MuJoCo Physics Backend with Same-Origin HTTPS Proxy**:
   - A local Python service runs MuJoCo (`mujoco`) rigid-body simulation and control over an articulated dual-hand and 88-key model, exposed via FastAPI (`uvicorn`).
   - Vite proxies `/api/physics` over the same-origin HTTPS server used by the studio so desktop browsers and LAN iPad clients connect without mixed-content or CORS errors.

2. **Single-Source Blender `.blend` Asset for Standard `M` Hand Only (Plus Optional Offline Video CLI)**:
   - One Apache-2.0 compatible Blender `.blend` file serves as the single source of truth for standard medium (`M`) adult hand geometry, armature hierarchy, and collider shapes; non-commercial research meshes such as MANO or SMPL-X are prohibited.
   - An automated headless `bpy` export pipeline produces aligned `.glb` (for browser rendering) and MuJoCo MJCF (hands plus 88 hinged keys) from that single `.blend` source.
   - Only the standard `M` physical hand model is built and simulated; no `S` or `L` hand meshes or morph targets are maintained.
   - An optional offline CLI may drive the same `.blend` scene with exported MuJoCo trajectories to render high-definition demonstration videos via Eevee or Cycles, independent of live browser practice.

3. **Three.js Single Orthographic Top-Down Dual-Color Translucent Overlay**:
   - The browser renders the `.glb` hands using Three.js with a single orthographic top-down camera aligned 1:1 to the SVG 88-key keyboard.
   - Both hands composite into an offscreen target before applying a unified ~46% (`0.46`) opacity blend over the keyboard in dual-color coding (indigo for `LH`, teal for `RH`) so crossed hands do not double-darken.
   - Natural skin tone rendering and the skin-tone toggle are removed; dual-color translucent orthographic rendering is the sole 3D hand visual style.
   - Finger badges, key seams, pitch labels, wrong-note highlights, and pointer clicks remain separated from and unobstructed by the hand overlay.

4. **Permanent Strict Decoupling from the Fingering Solver**:
   - The fingering solver (`src/solver/` and `src/prior/`) remains pure client-side TypeScript in Web Workers with zero runtime or build dependency on Python, MuJoCo, or Blender.
   - Physics simulation consumes read-only [Key Contacts](0004-key-contact-and-pedal-sustain.md) (`src/handSim/protocol.ts`) extracted from `HandPostureIndex` and never feeds back into fingering search, MusicXML export, audio scheduling, or practice progression.
   - Simulated validation failures hide or flag the affected hand overlay while leaving target key highlights and finger numbers intact.

5. **Graceful Target-Only Fallback When Backend Is Absent**:
   - When `/api/physics` is unavailable (for example, static-site builds or stopped local backend), `UnifiedPiano88` consumes `NullHandSimulationProvider` (`status: "unavailable"`) and degrades cleanly to target key highlights, finger badges, and upcoming target markers with zero errors.

6. **Explicit UI Notice for `S` and `L` Hand Span Profiles**:
   - When the user selects `S` or `L` in `Hand Span Profile`, the fingering solver continues optimizing fingerings with that profile's span limits while the 3D simulator runs on the standard `M` hand model, and the keyboard toolbar displays `手模按标准 M 手型模拟`.

## Canonical Technical Contract

All frontend, Blender export, MuJoCo MJCF, and FastAPI code conforms to the frozen contract in `src/handSim/protocol.ts`:

- **Protocol version and units**: `HAND_SIM_PROTOCOL_VERSION = 1`. Protocol JSON uses millimetres (`mm`) for positions/depths and radians (`rad`) for joint angles. MuJoCo MJCF and glTF `.glb` assets use metres (`m`), with `1 m = 1000 mm`.
- **World coordinate frame** (aligned to keyboard SVG where `PIANO_WHITE_KEY_W = 24 px` and `REAL_WHITE_KEY_WIDTH_MM = 23.5 mm`):
  - `+X`: low pitch `A0` toward `C8` (`x_mm = 0` at the left edge of `A0`, `1222.0 mm` at the right edge of `C8`, and `key_x_mm(midi) = midiToWhiteUnitX(midi) * 23.5`).
  - `+Y`: fallboard toward the pianist (`y_mm = 20 * 23.5 / 24` at the fallboard rear, `120 * 23.5 / 24 = 117.5 mm` at the black-key front, and `162 * 23.5 / 24 = 158.625 mm` at the white-key front).
  - `+Z`: vertically upward from the resting white-key top surface (`z = 0 mm`; white-key travel `10 mm`, black-key resting top `+12 mm`, black-key travel `8 mm`).
- **Canonical `M`-hand skeleton (`M_HAND_JOINT_NAMES`, 28 DOFs per hand, prefixed `lh_` / `rh_` in MJCF and `.glb`)**:
  - Wrist and forearm (6): `wrist_tx`, `wrist_ty`, `wrist_tz`, `forearm_roll`, `wrist_pitch`, `wrist_yaw`
  - Palm arch (2): `cmc4_flex`, `cmc5_flex`
  - Thumb (4): `f1_cmc_abd`, `f1_cmc_flex`, `f1_mcp_flex`, `f1_ip_flex`
  - Fingers `k in 2..5` (16): `f{k}_mcp_abd`, `f{k}_mcp_flex`, `f{k}_pip_flex`, `f{k}_dip_flex`
- **Canonical `M`-hand bone names** (`hand` in `lh | rh`, `METACARPAL_1_LENGTH_MM = 41`, `BASE_FINGER_LENGTH_MM = { 1: 59, 2: 75, 3: 83, 4: 78, 5: 64 }`):
  `{hand}_forearm`, `{hand}_palm`, `{hand}_cmc4`, `{hand}_cmc5`, `{hand}_f1_mc`, `{hand}_f1_pp`, `{hand}_f1_dp`, `{hand}_f{2..5}_pp`, `{hand}_f{2..5}_mp`, `{hand}_f{2..5}_dp`.
- **Exchange payloads**:
  - `KeyContactInput`: `hand`, `finger`, `midi`, `startSec`, `endSec`, plus optional `noteUid`, `silentSubstitution`, `arpeggioOrder`, `ambiguousArpeggio`, and `phraseId`.
  - `HandSimRequest` and `HandSimResponse`: versioned requests carrying `contacts` and deterministic `computeKeyContactsHash(contacts)` (SHA-256) returning sampled `HandSimFrame` items (`timeSec`, `hands: { LH, RH }` as `HandSimHandState`, and 88-element `keyDepthsMm`).

## Consequences

- **Positive**: Physics fidelity improves through MuJoCo rigid-body contact and articulated 28-DOF anatomy (forearm roll, palm arch, and thumb CMC opposition) while removing physics solver duplication across browsers. Static builds without a backend remain fully usable for fingering and practice via target-only fallback.
- **Negative**: Full 3D physical hand simulation requires running the local Python MuJoCo service alongside Vite rather than running purely inside a browser tab. Users with `S` or `L` `Hand Span Profile` settings see a visual mismatch between their solver reach preset and the standard `M` hand geometry, mitigated only by the explicit UI notice.
- **Neutral**: During the initial rollout, legacy browser-side physics and 2D heightfield canvas rendering remained behind a transitional adapter; once the MuJoCo backend and Three.js overlay landed, the legacy browser physics modules and natural-skin toggle were removed in favor of `NullHandSimulationProvider` target-only fallback.

## Alternatives Considered

- **Upgrade in-browser TypeScript physics (`src/physics/`) for `S`/`M`/`L` and natural skin**:
  - *For*: Keeps zero backend dependency and supports `S`/`M`/`L` visual scaling in a static page.
  - *Against*: Implementing stable multi-finger soft-contact QP control, forearm/palm-arch DOFs, and self-collision in custom TS physics duplicates MuJoCo poorly and blocks on 2D height-field surface artifacts.
  - *Why not chosen*: Higher maintenance burden and lower physical accuracy than MuJoCo + single Blender `.blend` sourcing.
- **Run MuJoCo compiled to WebAssembly inside a browser Web Worker**:
  - *For*: Preserves static single-bundle deployment without a local Python server.
  - *Against*: Large WASM asset size, JS/WASM QP solver performance limits for long scores, and separation from the Python/Blender offline pipeline.
  - *Why not chosen*: Local Python FastAPI with `/api/physics` proxy and target-only fallback satisfies local practice and CI testing cleanly; `HandSimulationProvider` keeps the frontend transport swappable if WASM is revisited later.

## References

- [ADR 0001: Dual-Hand 88-Key Timeline Studio](0001-dual-hand-88key-timeline-studio.md)
- [ADR 0004: Key Contact and Pedal Sustain](0004-key-contact-and-pedal-sustain.md)
- [ADR 0005: Simulate Both Hands and the Keys Together](0005-simulate-hands-and-keys.md)
- [SPEC.md Section 5.2 and Section 7.5](../../SPEC.md)
- [src/handSim/protocol.ts](../../src/handSim/protocol.ts) and [src/handSim/provider.ts](../../src/handSim/provider.ts)
