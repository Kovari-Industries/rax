---
name: object-localization
description: Locate 3-D targets in `base_link` using Evo v4 registered RGB-D back-projection (`evo_pixel_to_position`), calibrated RGB rays (`evo_camera_ray`), or visual servoing.
requires: [cameras]
uses: [camera-inspection]
---
# Locate an object in `base_link`

`evo_observe` saves full-resolution RGB images (`base.jpg`, `left_arm.jpg`, `right_arm.jpg`{% if camera_geometry %}, plus registered 16-bit millimetre `<camera>_depth.png` for depth-enabled cameras{% endif %}) and `meta.json` under `runtime/frames/<frame_id>/`. Use `ctx.value("evo_observe", include_images=False)` in scripts for saved paths only, and always pick calibrated pixels on the saved full-resolution RGB files (inline previews can be downscaled). {% if not camera_geometry %}In an `rgb-only` session, localize from calibrated RGB rays, visual servoing, or host-attached wrist RGB-D if present. {% endif %}Inspect `evo_capabilities.depth_cameras` and per-camera `geometry_validated`, `depth_available`, `depth_path`, `capture_us`, and `camera_to_base` in `meta.json`.
{% if camera_geometry %}

## 1. Registered RGB-D back-projection (`evo_pixel_to_position`)

When `geometry_validated` and `depth_available` are true, pass `observation_id`, camera name, 1–64 full-resolution **captured** pixels `[[u, v], ...]`, and optional `radius` (`0..15`, default `3`):

```python
obs = ctx.value("evo_observe", include_images=False)
pts = ctx.value("evo_pixel_to_position", observation_id=obs["observation_id"],
                camera="left_arm", pixels=[[u1, v1], [u2, v2]], radius=3)
```

- Undo any crop/resize first (and map `evo_sam_segment(space="rectified")` pixels back via its returned transform); Evo undistorts internally.
- Sample interior pixels away from edges/shadows/shiny surfaces and discard points with low `valid_fraction` or large `spread_m`. Cross-check critical targets from a second view.
- Back-projected pixels are **surface points** — offset for object thickness and palm-to-pad offset ([grasping](../grasping/SKILL.md)).

## 2. Workspace perception CLI (`python -m api.perception --help`) and `_depth.png`

Host-attached EVR1 wrist captures write registered 16-bit `<camera>_depth.png` (`0` = invalid, scaled by `cam["depth_scale_m"]`) and `camera_to_base` into `meta.json`. Run `python -m api.perception --help` (`observe`, `project`, `plane-fit`, `overlay`, `diff`, `sam`) for compact JSON and `< 5 ms` tabletop overlays, or import `api.perception` directly. Inspect `overlay` and `plane-fit` `warnings` (`narrow_support`, `grazing_angle`) before trusting a plane or overwriting calibrated parameters.
{% if local_vision %}
Pair pre-staged GPU masks/matches ([local-vision](../local-vision/SKILL.md)) with registered depth instead of hardcoding pixel crops.
{% endif %}

## 3. Cameras without depth (`evo_camera_ray`) and fallbacks
{% else %}

## 1. Calibrated RGB rays (`evo_camera_ray`)
{% endif %}

When `geometry_validated` is true, pass full-resolution **captured** pixel `[u, v]` (undo crop/resize/rectification; Evo undistorts internally). For an external capture, `evo_camera_geometry` returns capture-time geometry if `capture_us` is within 1 s and matches a joint sample within 20 ms.

- **Two-view or two-pose triangulation:** Pick the same feature in two views (or one camera at two poses, e.g. shifted wrist or `carriage_joint` within `0.3634 m` travel) and triangulate:
  ```python
  from api.geometry import triangulate

  ray1 = ctx.value("evo_camera_ray", observation_id=obs["observation_id"], camera="base", pixel=head_uv)
  ray2 = ctx.value("evo_camera_ray", observation_id=obs["observation_id"], camera="left_arm", pixel=wrist_uv)
  point = triangulate(ray1, ray2)  # check residual_m before trusting correspondence
  ```
- **Single ray onto a measured surface:** For a point resting on a known plane (not an object's top or suspended corner), call `api.geometry.on_measured_plane(ray, plane_point, plane_normal, verified_on_surface=True)`.
- **Visual servoing (missing/unvalidated calibration):** Move an empty hand into view, take 2–5 cm relative steps in `base_link`, and align visually across two views ([visual-servoing](../visual-servoing/SKILL.md)).
- **Reprojection self-check:** Before tight contact or dispatch, run [the camera overlay check](../camera-inspection/SKILL.md#check-the-overlay) to check FK palms, jaw tips, and planned waypoints in a second view. Never overwrite calibrated extrinsics/scale from a single view; require multi-view reprojection residuals or an independent contact/proof-lift check.
{% if not camera_geometry %}

## 2. Optional wrist RGB-D and `api.perception`

The standard Evo v4 head and wrist streams supply RGB. If a station advertises `depth_cameras` or attaches EVR1 wrist captures, `evo_observe` saves 16-bit `<camera>_depth.png` (`0` = invalid, scaled by `depth_scale_m`). Use `python -m api.perception --help` (`observe`, `project`, `plane-fit`, `overlay`, `diff`, `sam`) for metric planes and ECC change checks.
{% endif %}

## Panel point-cloud depth and freshness

- When `evo_capabilities.scene.configured` is true, `rax_detect_buttons` and `rax_camera_ray` project panel pixels onto local lidar depth ([elevator-button-pressing](../elevator-button-pressing/SKILL.md)).
- After any base move or object shift, discard prior `base_link` estimates and re-localize from a fresh `evo_observe`.
