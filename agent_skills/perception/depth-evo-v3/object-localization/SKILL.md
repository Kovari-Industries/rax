---
name: object-localization
description: Locate 3-D targets in `base_link` using Evo v3 registered RGB-D back-projection (`evo_pixel_to_position`), calibrated RGB rays (`evo_camera_ray`), or visual servoing.
---
# Locate an object in `base_link`

`evo_observe` saves full-resolution RGB images (`base.jpg`, `left_arm.jpg`, `right_arm.jpg`), registered 16-bit millimetre depth PNGs (`<camera>_depth.png` for depth-enabled cameras, typically the Orbbec Gemini 305g wrists `left_arm` and `right_arm`), and `meta.json` under `runtime/frames/<frame_id>/`.

Check `evo_capabilities.depth` and `evo_capabilities.depth_cameras` at session start, and inspect each camera's `geometry_validated`, `depth_available`, `depth_path`, `capture_us`, and `camera_to_base` in `meta.json`.

```mermaid
flowchart LR
    D[Depth-enabled camera] --> P[evo_pixel_to_position or <camera>_depth.png]
    R[RGB-only camera e.g. base] --> T[Two views / poses + evo_camera_ray -> triangulate]
    R --> M[Known support surface -> on_measured_plane]
    V[Uncalibrated / noisy depth] --> S[Small relative steps + two-view visual servoing]
```

## Method 1 — Registered RGB-D back-projection (`evo_pixel_to_position`)

When a camera has `geometry_validated: true` and `depth_available: true`, call `evo_pixel_to_position` with the saved `observation_id`, camera name, 1–64 full-resolution **captured** pixels `[[u, v], ...]`, and optional `radius` (default `3`, a 7×7 window; range `0..15`):

```python
obs = ctx.value("evo_observe")
pts = ctx.value(
    "evo_pixel_to_position",
    observation_id=obs["observation_id"],
    camera="left_arm",
    pixels=[[u1, v1], [u2, v2]],
    radius=3,
)
```

Each entry in `pts["points"]` reports:
- `position`: `[x, y, z]` in `base_link` (metres), computed from undistorted normalized image coordinates `[x, y]` and median optical Z-depth `z` (`p_cam = [x*z, y*z, z]`, transformed by capture-time `camera_to_base`).
- `depth_m`, `valid_fraction`, `spread_m`: window median depth, fraction of nonzero depth pixels in the window, and min-to-max spread of valid depths; or `error` when no valid depth pixel exists.

Use RGB-D points carefully:
- Always pass **captured** full-resolution pixels (undo any crop or resize; if you ran `evo_sam_segment(space="rectified")`, map pixels back with the returned transform first). Do not undistort twice — Evo applies `plumb_bob`, `equidistant`, or 8-coefficient `rational_polynomial` distortion internally.
- Sample several interior pixels away from object edges, shadows, and shiny/dark/transparent surfaces (edge windows mix foreground and background depth). Discard points with low `valid_fraction` or large `spread_m`.
- Cross-check critical grasp or contact targets from a second wrist view, a second arm pose, or a head-camera `evo_camera_ray` check; disagreement means a bad pixel or noisy depth — re-select rather than averaging.
- A back-projected pixel is a visible **surface point**, not an object centre or palm target. Offset for object thickness and the palm-to-pad offset ([grasping](../grasping/SKILL.md)).

## Method 2 — Direct Python depth geometry on `<camera>_depth.png`

For dense masks, contours, or plane fits in Python, load the saved depth PNG directly (`uint16`, `0` = invalid, scaled by `cam["depth_scale_m"]`, `0.001` m/mm):

```python
import cv2, json, numpy as np
from pathlib import Path

meta = json.loads(Path(f"runtime/frames/{obs['frame_id']}/meta.json").read_text())
cam = meta["cameras"]["left_arm"]
depth_mm = cv2.imread(cam["depth_path"], cv2.IMREAD_UNCHANGED)
depth_m = depth_mm.astype(np.float64) * cam["depth_scale_m"]  # 0.0 == invalid
```

Use `cam["intrinsics"]` (`k`, `distortion`, `model`) and `cam["camera_to_base"]` (`position`, `quaternion_xyzw`) for custom masks or plane fits (applying optical Z-depth `p_cam = [x*z, y*z, z]`). For grayscale patch template matching on wrist depth, `api.towel_fold_geometry.localize(gray, depth_m, meta, template, palm, mount)` implements the template-to-base pipeline; `api.towel_pad_projection.fit_at_opening` / `project` optionally fits fingertip offsets in palm coordinates from raised wrist RGB-D views.

## Method 3 — Cameras without depth (`evo_camera_ray`) and fallbacks

Head `base` (or any camera with `depth_available: false`) supplies calibrated RGB rays when `geometry_validated: true`:

- **Two-view or two-pose triangulation:** Pick the same physical feature in two views (e.g. `base` + `left_arm`, or one camera before and after a carriage/arm move) and triangulate:
  ```python
  from api.cloth_geometry import triangulate

  ray1 = ctx.value("evo_camera_ray", observation_id=obs["observation_id"], camera="base", pixel=head_uv)
  ray2 = ctx.value("evo_camera_ray", observation_id=obs["observation_id"], camera="left_arm", pixel=wrist_uv)
  point = triangulate(ray1, ray2)  # check residual_m before trusting correspondence
  ```
- **Single ray onto a measured surface:** For a point known to rest on a measured plane (such as a tabletop contact point — not an object's top or a suspended corner), call `api.cloth_geometry.on_measured_plane(ray, plane_point, plane_normal, verified_on_surface=True)`.
- **External local capture:** `evo_camera_geometry` returns capture-time geometry if `capture_us` is within 1 s of now and matches a joint sample within 20 ms.
- **Visual servoing (when depth or calibration is unavailable or disagrees):** Move an empty hand into view, take small relative steps (2–5 cm in `base_link`), and align visually across **two views** before closing or making contact.
- **Panel point-cloud depth:** When `evo_capabilities.scene.configured` is true, `rax_detect_buttons` and `rax_camera_ray` project panel pixels onto local lidar depth; see [elevator-button-pressing](../elevator-button-pressing/SKILL.md).

## Freshness

After any base move or object shift, discard prior `base_link` estimates and re-localize from a fresh `evo_observe`. Before tight contact, confirm alignment in a fresh wrist close-up or second view.
