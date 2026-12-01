# Unfold, fold, and stack a crumpled towel

Start with a crumpled towel in the robot workspace and a clear placement region
or existing towel pile. Unfold the towel flat, fold it into a neat packet, and
place the folded packet cleanly onto the placement region or pile.

```mermaid
flowchart LR
    A[Pick visible point] --> B[Lift and inspect]
    B --> C[Regrasp visible edge]
    C --> D[Spread and lay down]
    D --> E[Verify flat rectangle]
    E --> F[Fold and verify each step]
    F --> G[Pick complete packet]
    G --> H[Place on pile and verify release]
```

## Guidance

- Read the `robot-interface`, `whole-body-control`, `object-localization`, and
  `cloth-handling` skills.
- Localize towel points, surface height, and the pile top from fresh observations
  (registered wrist depth via `evo_pixel_to_position`, calibrated rays, or
  closed-loop visual servoing). Do not reuse hardcoded historical coordinates.
- You may use `api.cloth.Cloth.crumpled_to_pile` as a structured baseline,
  compose interactions with `api.cloth_actions.ClothActions`, or command motions
  directly through `api.evo.Evo` (`evo_follow_path`, `evo_move_pair`,
  `evo_set_grip`). Reposition the carriage or base if needed for reachability.
- Verify grasps, full-layer packet capture, support on the pile, and release from
  fresh observations. When a grasp slips, a second grasp is occluded, or a check
  fails, re-observe and adapt your recovery rather than retrying blindly.

## Result

Success requires a released folded packet, verified support on the pile or target
region, and a stable final image. Report `success`, `failure`, `uncertain`, or
`blocked-before-motion`, with supporting image paths and the Evo recording path
from `evo_history`. Motion completion alone is not cloth success.
