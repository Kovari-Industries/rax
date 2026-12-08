---
name: object-localization
description: Locate 3-D targets in `base_link` using Evo v3 registered RGB-D back-projection (`evo_pixel_to_position`), calibrated RGB rays (`evo_camera_ray`), or visual servoing.
---
# Locate an object in `base_link`

`evo_observe` saves full-resolution RGB images (`base.jpg`, `left_arm.jpg`, `right_arm.jpg`{% if camera_geometry %}, plus registered 16-bit millimetre `<camera>_depth.png` for depth-enabled cameras{% endif %}) and `meta.json` under `runtime/frames/<frame_id>/`. {% if not camera_geometry %}In an `rgb-only` session, localize from calibrated RGB rays, visual servoing, or host-attached wrist RGB-D if present. {% endif %}Inspect `evo_capabilities.depth_cameras` and per-camera `geometry_validated`, `depth_available`, `depth_path`, `capture_us`, and `camera_to_base` in `meta.json`.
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

## 2. Workspace perception CLI (`python -m api.perception`) and `_depth.png`

Host-attached EVR1 wrist captures write registered 16-bit `<camera>_depth.png` (`0` = invalid, scaled by `cam["depth_scale_m"]`) and `camera_to_base` into `meta.json`. Run `python -m api.perception --help` (`observe`, `project`, `plane-fit`, `overlay`, `diff`, `sam`, `dynamics`) for compact JSON and `< 5 ms` tabletop overlays, or import `api.perception` directly. Inspect `overlay` and `plane-fit` `warnings` (`narrow_support`, `grazing_angle`) before trusting a plane or overwriting calibrated parameters.
{% if local_vision %}
Pair pre-staged GPU masks/matches ([local-vision](../local-vision/SKILL.md)) with registered depth instead of hardcoding pixel crops.
{% endif %}

## 3. Cameras without depth (`evo_camera_ray`) and fallbacks
{% else %}

## 1. Calibrated RGB rays (`evo_camera_ray`)
{% endif %}

When `geometry_validated` is true, pass full-resolution **captured** pixel `[u, v]` (undo crop/resize/rectification; Evo undistorts internally). For an external capture, `evo_camera_geometry` returns capture-time geometry if `capture_us` is within 1 s and matches a joint sample within 20 ms.

- **Two views or two poses:** Pick the same feature in two cameras (or move an empty wrist / `carriage_joint` while base and object stay still) and triangulate:
  ```python
  from api.geometry import triangulate

  ray1 = ctx.value("evo_camera_ray", observation_id=obs_id, camera="base", pixel=head_uv)
  ray2 = ctx.value("evo_camera_ray", observation_id=obs_id, camera="left_arm", pixel=wrist_uv)
  point = triangulate(ray1, ray2)  # check residual_m (increase max_skew_s across two poses)
  ```
- **Single ray onto a measured surface** (only for points known to rest on the plane, not object tops or suspended cloth):
  ```python
  from api.geometry import on_measured_plane
  point = on_measured_plane(ray, plane_point, plane_normal, verified_on_surface=True)
  ```
- **Uncalibrated or noisy geometry:** Close the final centimetres visually across two views ([visual-servoing](../visual-servoing/SKILL.md)).
{% if not camera_geometry %}
- **Optional host wrist RGB-D:** When `<camera>_depth.png` is present in `meta.json`, use `python -m api.perception --help` (`plane-fit`, `overlay`, `project`, `diff`) and check `warnings` before trusting narrow or grazing fits.
{% endif %}
- **Panel lidar depth:** When `evo_capabilities.scene.configured` is true, `rax_detect_buttons` and `rax_camera_ray` project onto local lidar depth ([elevator-button-pressing](../elevator-button-pressing/SKILL.md)).

## Freshness

After any base move or object shift, discard prior `base_link` estimates and re-localize from a fresh `evo_observe`.
