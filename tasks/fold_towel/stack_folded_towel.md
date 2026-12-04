# Place a folded towel on a pile

Start with a folded towel packet and a target placement region or existing towel
pile in the workspace. Pick the folded packet cleanly without losing layers,
transfer it to the pile, place it aligned and supported, release, and withdraw.

## Guidance

- Read the `robot-interface`, `object-localization`, and `cloth-handling` skills.
- Measure the packet footprint, grasp targets that capture all layers, and the
  pile's available footprint, orientation, and top height from fresh observations.
- You may use `api.cloth.Cloth.stack_folded`, compose interactions with
  `api.cloth_actions.ClothActions`, or drive coordinated motion directly with
  `api.evo.Evo` (`evo_follow_path`, `evo_move_pair`, `evo_set_grip`).
- After the test lift, verify complete packet capture in both hands, keep the
  hand span during turns, verify support and alignment before releasing, and
  inspect the released towel and pile after withdrawing. If a layer slips or
  support is uncertain, re-observe and recover rather than releasing blindly.

## Result

Report the final observed state along with supporting image paths and the Evo
recording path from `evo_history`. Do not claim success from finger position or
motion completion alone.
