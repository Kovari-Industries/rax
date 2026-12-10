---
name: cloth-handling
description: Pick up, fold, release, and autonomously recover or flatten towels and other cloth on Evo v4 using live head and wrist images and bimanual control.
uses: [grasping, visual-servoing, object-localization, camera-inspection]
---
# Towels and other cloth

Inspect head and wrist frames (`evo_observe`), use [the camera overlay check](../camera-inspection/SKILL.md#check-the-overlay) before tight contact ([object-localization](../object-localization/SKILL.md)), and use `plane-fit` / `diff` only when registered depth is available.

## Set up the view and reach

Check the active profile allows both arm motion and the required grip actions. Choose carriage height and any hip lean before pickup. After a neck, hip or carriage move, reacquire the table and hem: the head view or palm-to-table geometry has changed. Use the free wrist as a side view when the working jaw hides an edge. With RGB alone, verify the same hem in both views. Use the capture-time calibration and measured joints for metric estimates.

Cartesian targets refer to the palms. Check the fixed toe and moving pad at the working aperture against the table and the opposite hand. A retained grip can report success while the finger is blocked. Use visible cloth motion during the proof lift as retention evidence.

## Flat-cloth pickup with bulky OpenArm jaws

Each Evo v4 hand has one actuated finger and one fixed finger with a wide jaw housing ([grasping](../grasping/SKILL.md)). Choose the strategy matching cloth position:

1. **Edge-overhang draw + front/under-lip pinch (when a hem can reach a verified clear table lip):** Seat the rubber pad on the cloth near the hem, draw just enough material past the lip so the hem hangs free, approach from the front/below with housing clear of the table, and close with `evo_set_grip(side=..., position_rad=..., retain=True)`.
2. **Shallow ridge gather (away from a table lip):** Aim the opposite empty wrist at the contact zone ([visual-servoing](../visual-servoing/SKILL.md)), verify pad height with the overlay and a second view, then make a bounded inward sweep along `evo_follow_path` to raise a ridge against the pad.
3. **Close under partial occlusion + proof lift:** Once tabletop clearance is verified and cloth is seated against the visible pad, **do not abort closure merely because the jaw housing occludes the far pad**. Close gently (`retain=True`) and run a small **proof lift** within verified clearance; confirm the hem rises in fresh views (or positive `api.perception diff` when depth is present) before carrying. If empty, open, switch strategy (overhang draw, different corner/edge, wrist roll), and retry.

## Bimanual folding and clean release

- Grasp both near corners (or anchor one edge while moving the opposite corner) and confirm both sides lift on a small proof lift before transferring. If only one side lifts, support the cloth and recover the missed corner before the bimanual move. Move synchronously with `evo_move_pair` or one `evo_move_body` endpoint. End path actions and verify the stop before grasp, proof lift, lay-down, or release.
- **Slip recovery:** Evo clears retained grips after force/sensor stops or timeouts; support slipped fabric and check each held edge in fresh wrist views before re-grasping.
- **Asymmetric-jaw release:** With folded cloth supported on the table, open the moving finger, keep the fixed toe clear of the tabletop and withdraw away from the cloth, and confirm the cloth stays settled across two consecutive observations.
- For multi-fold targets (e.g. quarter-fold), verify fold #1 lies flat (~50% area) and cleanly released before fold #2 (~25% area); locate the new corners on the folded stack and verify the intended layers move together.

## Autonomous self-recovery

Do not default to `request_operator` after a crooked or partial fold; raised double-layer flaps are easier to grasp than flat single layers:

| Observed cloth state | Recovery strategy |
|---|---|
| Minor corner overhang | Anchor aligned half; adjust only the misaligned corner. |
| Partial half-fold / dog-ear | Grasp raised top corner/flap, lift clear, re-lay onto uncovered quadrant, support the flap and withdraw the open toe clear. |
| Ripples / bunched hem | Pin stable side and sweep bunched edge outward, or pinch two adjacent corners and pull taut with `evo_move_pair`. |
| Twisted / crumpled heap | Grasp two separated edges, lift clear, spread with `evo_move_pair`, lower bottom hem at far side, and draw backward to drape-flatten. |

Bound recovery to 2–3 cycles; flatten until ~90%+ rectangular unfolded footprint inside reach. Call `request_operator` only if cloth leaves the table, moves out of reach, or stays tangled after bounded recovery.

See [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), [whole-body-control](../whole-body-control/SKILL.md), and [object-localization](../object-localization/SKILL.md).
