---
name: cloth-handling
description: Pick up, fold, release, and autonomously recover or flatten towels and other cloth on Evo v3 using live RGB-D perception and bimanual control.
---
# Towels and other cloth

Inspect `evo_observe` RGB-D frames alongside `python -m api.perception --help`,
`api.sam.Sam`, and `Evo(ctx)`.

## Flat-cloth pickup with bulky OpenArm / Yubi jaws

Each hand has one actuated finger and one fixed finger with a wide jaw housing
([grasping](../grasping/SKILL.md)), leaving only millimetres between pinching air and
table contact on flat cloth. Pick the strategy that fits the cloth geometry:

1. **Edge-overhang draw + front/under-lip pinch (preferred when a hem is within ~10–15 cm of a table lip):**
   Seat the rubber pad on the cloth near the hem, draw the flat towel 2–4 cm past the
   table lip so it hangs slightly free, approach the overhang from the front/below with
   open jaws clear of the tabletop, insert 3–5 cm onto the hanging flap, close with
   `evo_set_grip(..., retain=True)`, and verify lift.
2. **Shallow ridge gather (when cloth lies far from a table lip):**
   - Position the opposite empty arm as a side observer ([visual-servoing](../visual-servoing/SKILL.md))
     and check jaw-tip `dz mm` with `python -m api.perception overlay` so downward-pitched
     pads seat flush at the hem rather than hovering 14–18 mm above the surface and
     compressing the ridge underneath.
   - Sweep 20–30 mm inward along a Cartesian `evo_follow_path` to bunch a standing ridge.
   - **Close under partial occlusion and let the proof lift decide:** Once tabletop
     clearance is safe and a raised ridge/lip meets the visible pad (confirmed visually or
     via `api.perception diff`), **do not abort closure just because the gripper housing
     occludes the far pad**. Close gently (`retain=True`) and run a 20–50 mm **proof lift**
     — an empty close + short lift is cheap; refusing to close leaves the grasp untested.
   - If the proof lift comes up empty, open, switch strategy (overhang draw, different
     corner/edge, wrist roll), and retry.
3. **Verify retention before carrying:** A closed jaw angle or torque spike never proves
   cloth is held. Confirm the corner/edge rises with the hand in fresh wrist + head images
   before carrying.

## Bimanual folding and clean release

- **Use both arms for straight folds** (`evo_move_pair` or one coordinated `evo_move_body`);
  carrying one corner drags a diagonal flap. Verify the stop before stationary grasp,
  proof-lift, lay-down, or release decisions.
- **Asymmetric-jaw release:** Keep folded cloth supported on the table, rotate the open
  fixed toe downward toward the tabletop, withdraw opposite the toe so cloth cannot snag,
  and confirm settled cloth in two consecutive observations.
- **Multi-fold targets (e.g. quarter-fold):** Verify fold #1 lies flat (~50% area) and
  cleanly released before perpendicular fold #2 (~25% area).

## Autonomous self-recovery from partial or bunched cloth

Do not request an operator reset when a fold stops short or leaves cloth partially folded
or bunched — raised double-layer flaps are easier to grasp than flat single layers:

| Observed cloth state | Autonomous recovery strategy |
|---|---|
| **Minor corner misalignment / small overhang** | Anchor the aligned half lightly with one hand and adjust only the misaligned corner. |
| **Partial half-fold / dog-ear / turned flap** | Grasp the raised top corner/flap, lift clear of the lower layer, re-lay, and release with downward-toe roll. |
| **Ripples / bunched hem / off-center cloth** | Pin the stable side and sweep the bunched edge outward, or pinch two adjacent corners and spread with `evo_move_pair`. |
| **Twisted or heavily crumpled heap** | Grasp two separated edges/corners, lift clear, spread with `evo_move_pair`, lower the bottom hem onto the far side, and draw backward across the table to iron flat. |

Treat flattening as ready once fresh views show a flat rectangle (~≥ 90% unfolded area)
with all corners inside reach. Bound recovery to 2–3 cycles and watch drive temperatures;
escalate to `request_operator` only if cloth leaves the table, moves out of reach, or
stays tangled after bounded recovery attempts.

See [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), [whole-body-control](../whole-body-control/SKILL.md), and [object-localization](../object-localization/SKILL.md).
