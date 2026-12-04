# Fold a towel in half

A flat rectangular towel is placed on the table within reach. Grasp the two near
corners, lift the near edge clear of the table, bring it toward the far edge,
lower it, release, and withdraw. Inspect the result and report whether the towel
was folded in half.

## Phases

Observe -> grasp near corners -> lift -> transfer -> lower -> release -> withdraw -> inspect.

| Phase | Intended observation |
|---|---|
| Start | Flat towel, both near corners localized from current observations, grasp targets reachable |
| Grasp | Each gripper closes around its assigned near corner |
| Lift | Both corners rise with the grippers; the near edge clears the surface |
| Transfer | Both held corners move toward the corresponding far corners |
| Lower | The near half rests on the far half |
| Release | Both grippers open without pulling the towel away |
| Withdraw | Hands clear the cloth; cloth remains on the table |
| Inspect | One fold across the middle; two overlapping halves; near and far edges approximately coincide |

## Guidance

- Read the `robot-interface`, `whole-body-control`, `object-localization`, and
  `cloth-handling` skills.
- Localize targets from fresh observations using registered wrist depth
  (`evo_pixel_to_position`), calibrated rays (`evo_camera_ray`) with a measured
  surface or multi-view triangulation, or closed-loop visual servoing. Do not
  reuse hardcoded historical coordinates or uncalibrated depth guesses for contact.
- Use `evo_follow_path` or `evo_move_pair` for coordinated arm motion and
  `evo_set_grip` (`retain=True`) to hold cloth. You may drive motions directly
  with `api.evo.Evo`, compose step-by-step routines with `api.cloth_actions.ClothActions`,
  or use `api.cloth.Cloth.fold` as a geometric baseline.
- Verify that both near corners move with the hands after grasping, verify
  support and alignment before releasing, and inspect the released towel. If a
  grasp slips or a path is refused, re-observe and adjust or recover rather than
  continuing blindly.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`. Include
the relevant image paths and Evo recording path (from `evo_history`), note the
first phase where observed behavior diverged from intent if the fold failed, and
distinguish observed evidence from hypothesized causes. A closed gripper or
completed motion command alone does not prove a grasp or a fold.
