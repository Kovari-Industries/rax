---
name: live-stream
description: Read bounded Evo state and image history. Use a fresh observation to inspect the current scene.
requires: [stream]
---
# Evo observations and recent history

Call `evo_observe {}` for fresh RGB images, registered depth PNGs for configured RGB-D cameras, capture timestamps, calibration validity, and capture-time measured state. Cameras whose latest frame is older than 300 ms appear under `errors` instead of `cameras`. Saved JPEGs (`<camera>.jpg`), depth PNGs (`<camera>_depth.png` when supplied), and `meta.json` live under `runtime/frames/<frame_id>/`.

Inline RGB previews have a default maximum edge of 768 pixels. Use the full-resolution saved files for crops, intrinsics, and pixel coordinates. Send `{"include_images": false}` when you only need files and metadata. `python -m api.perception observe` uses this mode by default. Add `--include-images` to include the inline JPEG blocks in its JSON output.

Call `evo_history {}` to read `states`, `observations` (capture metadata without JPEGs or depth PNGs), and `recording` (the operator's bag path). Call `evo_history {"observation_id": "..."}` with an indexed ID to save and retrieve that capture's images, depth PNGs (if captured), and capture-time state. Use this after a pause or unexpected stop to inspect captures before, during, and after the event.

Check `evo_capabilities.history` for the active ring-buffer bounds (Evo captures continuously in the background):

| Image history setting | Backend default |
|---|---|
| Capture period | 0.5 s |
| Maximum captures | 64 |
| Maximum encoded image storage | 64 MiB |

Both count and encoded byte size (RGB JPEGs plus depth PNGs) bound retention, so check the oldest and newest timestamps for actual coverage.

```python
from api.runtime import Context

with Context() as ctx:
    observation = ctx.value("evo_observe", include_images=False)
    history = ctx.value("evo_history")
    previous = ctx.value("evo_history", observation_id=observation["observation_id"])
```

Copy frames you need later to `output/` (or log through `api.trial.TrialContext`) before eviction. Ordered capture IDs from one camera can be passed to `evo_sam_track` (up to 64 frames, <= 10 s). Always take a fresh `evo_observe` before deciding on new motion.
