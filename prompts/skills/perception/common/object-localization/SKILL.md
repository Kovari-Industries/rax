---
name: object-localization
description: Locate 3-D targets in `base_link` using Evo v3 registered RGB-D back-projection (`evo_pixel_to_position`), calibrated RGB rays (`evo_camera_ray`), or visual servoing.
requires: [cameras]
uses: [camera-inspection]
---
# Locate an object in `base_link`

`evo_observe` saves full-resolution RGB images (`base.jpg`, `left_arm.jpg`, `right_arm.jpg`{% if camera_geometry %}, plus registered 16-bit millimetre `<camera>_depth.png` for depth-enabled cameras{% endif %}) and `meta.json` under `runtime/frames/<frame_id>/`. For cameras with `geometry_validated: true`, use {% if camera_geometry %}`evo_pixel_to_position`, {% endif %}`evo_camera_ray`, and `camera_to_base` directly (skip mount re-calibration). When `base` reports `geometry_validated: true`, localize the global tabletop layout directly from `base` without lifting the arms into high overhead wrist-survey poses; use wrist cameras for close-up inspection within comfortable reach. Use `ctx.value("evo_observe", include_images=False)` in scripts for saved paths only, and always pick calibrated pixels on the saved full-resolution RGB files (inline previews can be downscaled). {% if not camera_geometry %}In an `rgb-only` session, depth is disabled (`depth_available: false`); localize from calibrated RGB rays (`evo_camera_ray`), two-view triangulation, plane intersections, and visual servoing. {% endif %}Inspect `evo_capabilities.depth_cameras` and per-camera `geometry_validated`, `depth_available`{% if camera_geometry %}, `depth_path`{% endif %}, `capture_us`, and `camera_to_base` in `meta.json`.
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

Host-attached EVR1 wrist captures write registered 16-bit `<camera>_depth.png` (`0` = invalid, scaled by `cam["depth_scale_m"]`) and `camera_to_base` into `meta.json`. Run `python -m api.perception --help` (`observe`, `project`, `ray-plane`, `triangulate`, `plane-fit`, `overlay`, `diff`, `sam`) for compact JSON and `< 5 ms` tabletop overlays, or import `api.perception` directly. Inspect `overlay` and `plane-fit` `warnings` (`narrow_support`, `grazing_angle`) before trusting a plane or overwriting calibrated parameters.
{% if local_vision %}
Pair pre-staged GPU masks/matches ([local-vision](../local-vision/SKILL.md)) with registered depth instead of hardcoding pixel crops.
{% endif %}

## 3. Cameras without depth (`evo_camera_ray`) and fallbacks
{% else %}

## 1. Calibrated RGB rays (`evo_camera_ray`)
{% endif %}

When `geometry_validated` is true, pass full-resolution **captured** pixel `[u, v]` (undo crop/resize/rectification; Evo undistorts internally). For an external capture, `evo_camera_geometry` returns capture-time geometry if `capture_us` is within 1 s and matches a joint sample within 20 ms.

- **Same-camera two-pose triangulation (preferred in RGB-only):** Move one wrist camera by ~8–15 cm laterally while the scene stays stationary and run `python -m api.perception triangulate --obs1 <obs_id1> --camera1 right_arm --pixel1 320,240 --obs2 <obs_id2> --camera2 right_arm --pixel2 300,240 --max-skew-s 60 --max-residual-m 0.015` (or `api.geometry.triangulate(ray1, ray2, max_skew_s=60, max_residual_m=0.015)`). Only relax capture skew for a stationary target. One camera avoids mixing two arms’ calibration errors. Pose-dependent flex and common bias can still shift the result even at low ray residual. Reject residuals above 15 mm and verify actual toe clearance in a horizontal profile view before contact.
- **Single ray onto a measured surface (no depth needed):** For labeled points resting on a measured horizontal or tilted plane, pass `--plane-point x,y,z --plane-normal nx,ny,nz` (or `--fit-depth-plane` when depth is available; avoid scalar `--plane-z` whenever the chassis or table is tilted) to `python -m api.perception ray-plane --obs <obs_id> --camera left_arm --pixels corner:320,240 lip:300,260 ...`, or import `api.perception.intersect_pixels_with_plane` / `api.tabletop.TablePlane`. Do not hand-write ad-hoc ray-plane projection scripts. When head and wrist XY estimates disagree on a tilted surface, refine final XY alignment directly in the working wrist view.
- **Visual servoing (missing/unvalidated calibration):** Move an empty hand into view, take 2–5 cm relative steps in `base_link`, and align visually across two views ([visual-servoing](../visual-servoing/SKILL.md)).
- **Reprojection self-check:** Before tight contact or dispatch, run [the camera overlay check](../camera-inspection/SKILL.md#check-the-overlay) to check FK palms, jaw tips, and planned waypoints in a second view. Never overwrite calibrated extrinsics/scale from a single view; require multi-view reprojection residuals or an independent contact/proof-lift check.
{% if not camera_geometry %}

## 2. Optional wrist RGB-D and `api.perception`

The standard Evo v3 head and wrist streams supply RGB. Use `python -m api.perception --help` (`observe`, `project`, `ray-plane`, `triangulate`, `plane-fit`, `overlay`, `diff`, `sam`) for calibrated RGB ray-plane/triangulation geometry, and when a station advertises `depth_cameras` or attaches EVR1 wrist captures (`<camera>_depth.png`, `0` = invalid, scaled by `depth_scale_m`), for metric planes and ECC change checks.
{% endif %}

## Panel point-cloud depth and freshness

{% if navigation %}- When `evo_capabilities.scene.configured` is true, `rax_detect_buttons` and `rax_camera_ray` project panel pixels onto local lidar depth ([elevator-button-pressing](../elevator-button-pressing/SKILL.md)).
{% endif %}- After any base move or object shift, discard prior `base_link` estimates and re-localize from a fresh `evo_observe`.
