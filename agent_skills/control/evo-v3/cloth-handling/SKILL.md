---
name: cloth-handling
description: Unfold, fold, regrasp, and stack towels or cloth on Evo v3 using composable motion/vision primitives or optional geometric cloth routines.
---
# Towels and other cloth

Evo owns motion and stops; RAX owns cloth perception and task logic. There is no bundled cloth detector — use your own visual inspection of `evo_observe` frames, SAM masks (`api.sam.Sam`), Gemini (`api.cloth_vision.ClothVision` when enabled), or custom perception code.

## Start simple: composable interactions (`api.cloth_actions.ClothActions`)

For most cloth tasks (including visual servoing or learned policies without a rectangle model), compose direct moves through `api.cloth_actions.ClothActions` or `Evo(ctx).execute`:

- `cloth.observe()` — fresh `evo_observe` RGB capture.
- `cloth.move({"left": pose, "right": pose}, duration_s=...)` — straight palm moves via `evo_follow_path`.
- `cloth.grip(side, position_rad, retain=True/False)` — sets finger angle (`retain=True` to hold cloth across moves; see [grasping](../grasping/SKILL.md)).
- `cloth.lift(hands, distance_m)` — vertical lift via `evo_follow_path` (default cap `0.25 m`, override with `max_step_m`).
- `cloth.spread_increment(distance_m)` — widens hand separation via `evo_move_pair` (does not measure tension).
- `cloth.inspect(observation, checks)` and `cloth.release_checked(...)` — optional structured Gemini checks via `api.cloth_vision.ClothVision` (requires `gemini_generate`).

Use `api.cloth_trial.TrialContext` if you want a durable call/image journal for offline replay with `ReplayContext`. Keep a separate live `Context` if you need to issue `evo_hold` while a call is pending.

## Localization and palm offsets

- `Grasp.position` is a **palm** target (`[x, y, z]` + xyzw quaternion); `Grasp.feature_position` (optional) is the cloth contact point. Account for the palm-to-pad offset or close the last few centimetres visually from wrist + head RGB.
- Use calibrated rays (`api.cloth_geometry.triangulate` / `on_measured_plane`), visual servoing, or host-mounted wrist RGB-D when available — see [object-localization](../object-localization/SKILL.md). Only use `on_measured_plane` for cloth lying flat on that surface, not crumpled or lifted corners.

## Optional structured pipeline (`api.cloth.Cloth`)

If you want reusable multi-stage recipes (`pinch_and_check`, `lift_and_inspect`, `spread_to_span`, `align_held_edge`, `anchor_and_pull`, `regrasp`, `lay_down`, `fold_over_line`, `unfold`, `fold`, `stack_folded`, `crumpled_to_pile`), supply a perception callback `perceive(observation, check) -> Scene` (or return a dict via `Scene.from_dict`):

```python
from api.runtime import Context
from api.cloth import Cloth, ClothSettings, Scene, ClothUncertain

with Context() as ctx:
    settings = ClothSettings(
        open_rad={"left": open_l, "right": open_r},
        close_rad={"left": close_l, "right": close_r},
    )
    def perceive(observation, check):
        return Scene.from_dict(estimate(observation, check))

    towel = Cloth(ctx, perceive, settings)
    try:
        towel.fold(axes=("v",))  # or crumpled_to_pile(landing_poses, span_m) / stack_folded()
    except ClothUncertain as error:
        # Inspect fresh images, adjust strategy or recovery, and continue.
        print(error, error.evidence[-1:])
```

Key `Scene` / `Grasp` / `Pile` fields (match exact names when using `Scene.from_dict`):
- `Scene`: `observation_id`, `state` (`crumpled`/`spread`/`folded`/`stacked`/`unknown`), `geometry_source` (`calibrated_triangulation`, `measured_surface`, `wrist_rgbd`, `visual`, or `simulation` in sim only), `grasps`, ordered rectangle `corners`, per-hand `held` (`verified`/`lost`/`uncertain`) and `layers` (`single`/`packet`/`unknown`), booleans `stable` and `supported`, optional `surface_z`, `packet_bottom_z`, `pile`, `alignment_error_m`.
- `Grasp`: `ident` (unique string), `position`, `quaternion_xyzw`, `feature` (`surface`/`edge`/`corner`/`packet`), `uncertainty_m`, `score`, optional `feature_position`.
- `Pile`: `center` (3-tuple; **`pile.center[2]`** is the current top Z height), `size_xy`, `yaw_rad`, `uncertainty_m`.

### Practical cloth tips

- **Verify cloth outcomes visually:** A completed grip or motion action only confirms robot state, not that cloth stayed held or that all folded layers were captured. Confirm lift/retention, support, and alignment in fresh wrist and head views — never copy desired `check.target` geometry into perception outputs as measured evidence.
- **Refolding / stacking:** Packet grasps must capture all folded layers; `stack_folded` re-measures packet bottom and pile top after pickup.
- **Handling `ClothUncertain`:** Stops before the next motion while leaving current grips retained; inspect fresh images to recover or release cleanly. Create a new `Cloth` instance after moving the base.
- **Scope:** These routines assume quasi-static manipulation (not force control, tactile sliding, or dynamic flinging).
