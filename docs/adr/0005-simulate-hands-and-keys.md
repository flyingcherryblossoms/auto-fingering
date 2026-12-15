---
status: superseded
superseded_by: 0006-mujoco-backend-and-blender-hand-assets.md
---

# Simulate both hands and the keys together

> Superseded by [ADR 0006](0006-mujoco-backend-and-blender-hand-assets.md).

An overhead drawing can place a fingertip on the right key even when the finger would pass through a raised black key or require a joint to bend beyond its limit. The production preview will simulate both articulated hands and the 88 moving keys in one three-dimensional physical world. We retain the translucent overhead view from [ADR 0001](0001-dual-hand-88key-timeline-studio.md) so the player can see the keys through either hand.

## Consequences

- [Key Contacts](0004-key-contact-and-pedal-sustain.md) specify the intended fingers, keys and timing. Inverse kinematics can propose joint targets. Joint torques, inertia, limits, contact forces, friction and key return determine the resulting motion. Validate the simulated contacts against the targets before displaying the gesture.
- The score remains the clock for playback, audio and practice. If the simulation cannot reproduce a passage, retain the target cues and identify the missing gesture. A failed simulation cannot establish that the pianist needs to release early or change fingering.
- Composite the hands together before applying transparency. Keep finger numbers and key feedback separate so crossings never hide what to play. [The acceptance tests](../../SPEC.md#75-双手骨骼与琴键物理模拟验收) cover motion and readability separately.
