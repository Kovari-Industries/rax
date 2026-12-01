---
name: live-stream
description: Review recent robot states and images. Get a fresh observation before moving.
---

# Live stream

Use recent observations to see what changed while the robot moved or while you
were away. Compare capture times with the measured robot state.

- Before motion after a pause, get a fresh observation. If the scene changed,
  localize the target again and check the path.
- To review a motion, fetch selected observations from before, during, and after
  the action. Save the capture IDs with the result.
- Use calibrated observations and [object localization](../object-localization/SKILL.md)
  for metric geometry.

On Evo, call `evo_history {}` for the recent state and observation index. Call
`evo_history {"observation_id": "..."}` to fetch a capture from that index. Call
`evo_observe` for the current scene. See the
[Evo live-stream skill](../../agent_skills/perception/rgb-only-evo-v3/live-stream/SKILL.md).
