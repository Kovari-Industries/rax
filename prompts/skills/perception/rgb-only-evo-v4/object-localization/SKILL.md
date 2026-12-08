---
name: object-localization
description: Locate 3-D targets in `base_link` using calibrated Evo v4 RGB rays, closed-loop visual servoing, or optional host-mounted wrist RGB-D captures.
---
# Locate an object in `base_link`

`evo_observe` saves full-resolution RGB images (`base.jpg`, `left_arm.jpg`, `right_arm.jpg`) and `meta.json` under `runtime/frames/<frame_id>/`. In an `rgb-only` session, localize from calibrated RGB rays or visual servoing. Check `evo_capabilities.depth` / `depth_cameras` and `meta.json` (`observation_id`, per-camera `capture_us`, `geometry_validated`, `depth_available`, and capture-time state).

Use `ctx.value("evo_observe", include_images=False)` to get the saved file paths.
Select ray pixels on the saved RGB images. Inline previews can have fewer pixels.

```mermaid
flowchart LR
    R[Calibrated RGB pixel + evo_camera_ray] --> T[Two views / two poses -> triangulate]
    R --> P[Flat surface -> on_measured_plane]
    V[Uncalibrated RGB] --> S[Small relative steps + wrist/head visual servoing]
    D[Optional EVR1 wrist RGB-D] --> U[Direct wrist depth unprojection]
```

## Check calibrated geometry before dispatch

With calibrated captures, run `python -m api.perception overlay` (or
`render_geometry_overlay`) to project the capture-time FK palms, measured jaw
tips, support plane and planned 3D waypoints onto brightened frames. Compare
the projected pixels with observed features in a second view. This check is
especially important with RGB-only wrists.

Never rescale or overwrite a calibrated transform, camera extrinsic, depth
offset or scale parameter from a single-view estimate. Update calibration only
when an objective multi-view reprojection residual or an independent contact
or proof-lift check confirms an error. Record the captures and residuals.
Run `python -m api.policy_contract check <bundle_dir> --capabilities caps.json`
before the compiled policy touches hardware.

## Method 1 — Calibrated RGB rays (`evo_camera_ray`)

When `geometry_validated` is true for the cameras you use, pass `observation_id`, camera name (`base`, `left_arm`, or `right_arm`), and full-resolution **captured** pixel `[u, v]` (undo any crop or resize first; do not undistort twice — Evo applies `plumb_bob`, `equidistant`, or 8-coefficient `rational_polynomial` undistortion internally). If you ran `evo_sam_segment(space="rectified")`, map pixels back to captured coordinates with the returned transform first. For an external capture, `evo_camera_geometry` returns capture-time geometry if `capture_us` is within 1 s of now and matches a joint sample within 20 ms.

### 1a. Two cameras in one `evo_observe` capture

Pick the same physical feature in two views (e.g. `base` and `left_arm`, or both wrists) and triangulate:

```python
from api.geometry import triangulate

obs_id = observation["observation_id"]
ray1 = ctx.value("evo_camera_ray", observation_id=obs_id, camera="base", pixel=head_uv)
ray2 = ctx.value("evo_camera_ray", observation_id=obs_id, camera="left_arm", pixel=wrist_uv)
point = triangulate(ray1, ray2)  # defaults: max_skew_s=0.1, max_residual_m=0.02, min_angle_rad=0.05
```

Check `residual_m` as a correspondence sanity check (large residuals usually mean mismatched pixels or moving targets).

### 1b. One calibrated camera at two poses

Keep the base and object stationary. Take one observation and ray, move an empty wrist camera or change `carriage_joint` (0.3634 m travel) to create baseline, take a second `evo_observe` + `evo_camera_ray` with the **new** `observation_id`, and call `triangulate(ray1, ray2, max_skew_s=...)` with a time window covering the move.

### 1c. Single ray onto a measured surface

For a point lying on a known surface (such as a tabletop contact point — not an object's top or a suspended corner):

```python
from api.geometry import on_measured_plane

point = on_measured_plane(ray, plane_point, plane_normal, verified_on_surface=True)
```

## Method 2 — Visual servoing (works without calibration)

If camera calibration is unavailable, incomplete, or disagrees with what you see, you do not need to stop:

1. Move the empty hand into view of the head camera (or position the wrist camera over the target) using nominal kinematics (`evo_fk` / `evo_follow_path` / `evo_move_eef`).
2. Make a small, known relative step (e.g. 2–5 cm in `base_link`) and observe how the hand/target shifts in the wrist and head images.
3. Converge onto the target in small visually checked steps, using **two views** (wrist + head, or two arm poses) to eliminate depth parallax before closing or making contact.

## Method 3 — Optional wrist RGB-D and `api.perception`

The three Waveshare cameras on `jetson-112` supply RGB only. If `evo_capabilities.depth_cameras` lists a camera or the host attaches registered EVR1 wrist snapshots, `evo_observe` saves `<camera>_depth.png` (16-bit millimetre optical Z-depth, `0` = invalid) plus `k`, `distortion`, and `depth_scale_m` in `meta.json`.

- Use `python -m api.perception observe|plane-fit|project|diff|sam` (or Python helpers `api.perception.fit_dominant_plane`, `backproject_depth`, and `measure_background_compensated_change`) to fit support planes and measure background-compensated RGB + depth change.
- For manual EVR1 unprojection, sample an interior 3×3 window away from edges/shiny/dark surfaces, take the median valid depth scaled by `meta["depth_scale_m"]`, undistort `(u, v)`, and close final clearances visually ([visual-servoing](../visual-servoing/SKILL.md)).

## Panel point-cloud depth and freshness

- When `evo_capabilities.scene.configured` is true, `rax_detect_buttons` and `rax_camera_ray` project detected panel pixels onto local lidar depth; see [elevator-button-pressing](../elevator-button-pressing/SKILL.md).
- After any base move or object shift, discard prior `base_link` estimates and re-localize. Before tight contact, confirm alignment in a fresh wrist close-up or second view.
