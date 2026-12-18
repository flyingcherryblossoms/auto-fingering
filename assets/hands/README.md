# Standard M Hand and 88-Key Piano Assets

`assets/hands/m-hand.blend` is the single source of truth for the standard adult medium (`M`) left and right hand models and the 88-key grand piano geometry (`A0` to `C8`).

## Provenance and License

- The sculpted adult hand base mesh, clean quad topology, UVs, and initial skinning weights are adapted from the MakeHuman `hm08` assets (`base.obj`, `default.mhskel`, `default_weights.mhw`, vendored extract in `assets/hands/sources/makehuman_hm08_rhand_cc0.json`), released under **CC0 1.0 Universal (Public Domain)**.
- The canonical 19-bone / 28-DOF M-hand armatures, anatomical retargeting, MuJoCo colliders, vertex-color shading attributes, and 88-key grand piano geometry in `m-hand.blend` are built via `services/hand_physics/blender_tools/build_m_hand_blend.py` under the repository's Apache-2.0 license.
- No non-commercial research assets (such as MANO, SMPL, or SMPL-X) are used.

## Coordinate Contract

- Blender & MuJoCo world coordinates (`1 BU = 1 m = 1000 mm`, Z-up right-handed):
  - `+X`: low pitch `A0` (`0.0 m`) to high pitch `C8` (`1.222 m`), white key pitch `0.0235 m`.
  - `+Y`: pianist toward fallboard (`y_mj = -y_svg_mm / 1000.0`; fallboard rear `-0.0195833 m`, black front `-0.1175000 m`, white front `-0.1586250 m`).
  - `+Z`: vertically upward from resting white-key top surface (`z = 0.0 m`, travel `0.010 m`; black-key top `z = +0.012 m`, travel `0.008 m`).
- glTF `.glb` assets use glTF Y-up coordinates (`+X = +X`, `+Y = +Z_mj`, `+Z = -Y_mj = +y_svg_m`), with per-bone rest transforms and exact local DOF axis vectors recorded in `public/assets/hands/hand-manifest.json`.

## Skeleton and DOFs

Each hand (`lh_` / `rh_`) exposes 19 canonical bones and 28 DOFs matching `M_HAND_JOINT_NAMES` in `src/handSim/protocol.ts`:

- Wrist and forearm (6): `wrist_tx` (`+X`), `wrist_ty` (`-Y_mj`, positive toward pianist), `wrist_tz` (`+Z`), `forearm_roll`, `wrist_pitch`, `wrist_yaw`
- Palm arch (2): `cmc4_flex`, `cmc5_flex`
- Thumb (4): `f1_cmc_abd`, `f1_cmc_flex`, `f1_mcp_flex`, `f1_ip_flex`
- Fingers `2..5` (16): `f{k}_mcp_abd`, `f{k}_mcp_flex`, `f{k}_pip_flex`, `f{k}_dip_flex`

## Rebuilding and Exporting

1. Rebuild `assets/hands/m-hand.blend` from procedural source:

```bash
blender --background --python services/hand_physics/blender_tools/build_m_hand_blend.py
```

2. Export aligned `.glb` files, `hand-manifest.json`, and MuJoCo MJCF from `m-hand.blend`:

```bash
blender --background assets/hands/m-hand.blend --python services/hand_physics/blender_tools/export_assets.py
```

3. Run asset alignment and MuJoCo physics verification:

```bash
.venv-physics/bin/pytest services/hand_physics/tests/test_assets_and_mjcf.py
```
