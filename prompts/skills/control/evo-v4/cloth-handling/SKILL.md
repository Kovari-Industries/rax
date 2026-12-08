---
name: cloth-handling
description: Pick up, fold, release, and autonomously recover or flatten towels and other cloth on Evo v4 using live torso and wrist images and bimanual control.
---
# Towels and other cloth

Inspect the head and wrist RGB frames from `evo_observe`. Triangulate visible
hem points in calibrated views. Use `python -m api.perception overlay` to check
FK jaw tips, the measured table plane and planned 3D waypoints against the
brightened images before motion. Use `plane-fit` and `diff` only with registered depth.

Keep calibrated transforms, camera extrinsics, depth offsets and scale parameters
fixed when one wrist view suggests the hem is too high or too low. Update them
only when measured multi-view reprojection residuals or an independent contact
or proof-lift check confirms the geometry error. After an empty proof lift,
check whether the selected hem rose with the pads in a second view.

## Flat-cloth pickup with bulky OpenArm jaws

Each Evo v4 hand has one actuated finger and one fixed finger with a wide jaw housing ([grasping](../grasping/SKILL.md)). Approaching a single flat cloth layer from inside the tabletop leaves only a few millimetres between pinching air and the jaw housing contacting the table. Choose the pickup strategy that fits the cloth geometry:

1. **Edge-overhang draw + front/under-lip pinch (preferred whenever a hem lies within ~10–15 cm of a table lip):**
   - Gently seat the rubber tip or pad onto the cloth near the near/side hem and draw the flat towel 2–4 cm past the table lip so the hem hangs slightly free.
   - Approach the overhanging hem from the front/below with open jaws so the bulky jaw housing stays completely clear of the tabletop, close with `evo_set_grip(side=..., position_rad=..., retain=True)`, and verify lift in a fresh view.
2. **Shallow ridge gather (when cloth lies far from a table lip or edge-overhang draw is impractical):**
   - Aim the opposite empty arm's wrist camera at the contact zone ([visual-servoing](../visual-servoing/SKILL.md)).
   - **Verify flush jaw seating before closing (do not hover 14–18 mm above support):** Downward-pitched rubber pads hovering `14–18 mm` above the tabletop compress a soft cloth ridge underneath the tips instead of letting cloth enter the jaw gap. Use `python -m api.perception overlay` to check jaw-tip `dz mm` against the verified tabletop plane and seat flush at the true hem corner so the cloth enters cleanly between the opposing pads.
   - Seat the open rubber tip onto the cloth and sweep 20–30 mm inward along a verified Cartesian `evo_follow_path` to bunch a standing ridge against the pad.
   - **Close under partial occlusion and let the proof lift decide:** Once tabletop clearance is safe (open jaw housing clear of the table) and a raised cloth ridge or lip is seated against the visible pad (confirmed in the wrist view or, with registered depth, `api.perception diff`), **do not abort closure just because the gripper housing occludes the far pad or inner gap**. Close gently with `evo_set_grip(side=..., position_rad=..., retain=True)` and run a short, low-risk **proof lift (20–50 mm)** to test actual capture. An empty close + short lift is cheap and non-destructive; refusing to close leaves the grasp untested.
   - If the proof lift comes up empty, open the jaw, change strategy (switch to edge-overhang draw, shift grasp offset/roll, or try another corner/edge), and retry.
3. **Verify retention before carrying:** A closed jaw angle or joint torque spike never proves cloth is held. The **proof lift** is the decisive retention gate: confirm the same corner/edge rises with the hand in fresh wrist and head images (or, with registered depth, positive `api.perception diff` at the hem) before starting a carry.

## Bimanual folding and clean release

- **Use both arms for straight folds:** Carrying only one corner of a flat towel drags a diagonal flap and leaves the far side unfolded. Grasp both near corners (or anchor one edge while moving the opposite corner) and move synchronously with `evo_move_pair` or one coordinated `evo_move_body(targets=...)` endpoint.
- Use `evo_follow_path` or `evo_move_pair` for cleared intermediate waypoints. End the action and check the stop at each decision that requires a stationary pose (grasp, proof lift, lay-down, or release).
- **Asymmetric-jaw release:** Because one finger is fixed, opening the jaw with the fixed toe pointing upward leaves cloth draped over the finger. Keep the folded cloth supported on the table, rotate the open fixed toe downward toward the tabletop, withdraw along the direction opposite the toe, and confirm the cloth remains settled in two consecutive post-withdrawal observations.
- **Stage multi-fold targets (e.g., quarter-fold):** Verify fold #1 lies flat, aligned (~50% of unfolded area), and cleanly released before starting perpendicular fold #2 (~25% of unfolded area). Folded double-layer cloth is thicker and easier to grasp at a folded crease or drawn over the table lip.

## Autonomous self-recovery from partially folded or bunched cloth

Do **not** default to requesting an operator reset when a fold stops short, produces a diagonal flap, or leaves the towel partially folded or crumpled on the table. Partially folded cloth already has raised edges and double-layer flaps that are easier to grasp than flat single-layer cloth:

| Observed cloth state | Autonomous recovery strategy |
|---|---|
| **Minor corner misalignment / small overhang** | **Repair in place:** light anchor on the aligned half with one hand, slide or pick-and-place only the misaligned corner rather than undoing the whole fold. |
| **Partial half-fold / dog-ear / turned flap** | **Peel back and re-lay:** grasp the raised top-layer corner or standing flap, lift gently clear of the lower layer, carry back to the uncovered quadrant, lower onto the table, and release with the downward-toe roll. |
| **Ripples / bunched hem / off-center cloth** | **Pin-and-sweep or bimanual spread:** lightly pin the stable side while sweeping the bunched edge outward along the tabletop, or pinch two adjacent corners and pull gently apart with `evo_move_pair` until taut and flat. |
| **Twisted or heavily crumpled heap** | **Lift, spread, and drape-flatten:** grasp two separated edges/corners, lift clear above the table, spread to span with `evo_move_pair`, lower the hanging bottom hem onto the far side of the tabletop, and draw smoothly backward across the table so surface friction irons the cloth flat as it settles. |

**Recovery completion check & operator escalation:**
- Treat autonomous flattening as ready when fresh head/wrist views confirm a flat, roughly rectangular footprint (near full unfolded area, e.g., ≥ ~90% of initial flat area) with all four corners inside reachable tabletop bounds.
- Bound recovery attempts (e.g., 2–3 recovery cycles) and check joint temperatures before continuing so shoulders do not overheat.
- Request operator help/reset (`request_operator`) only when the cloth falls off the table, moves outside fixed-base reach, or remains tangled after bounded self-recovery attempts. Do **not** call `request_operator` or end the session after a few missed pickup attempts while the towel is still flat/reachable on the table and session budget remains—switch grasp strategy (e.g., edge-overhang draw, different corner/edge, wrist roll, or close + short proof lift) and keep iterating.

See [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), [whole-body-control](../whole-body-control/SKILL.md), and [object-localization](../object-localization/SKILL.md).
