"""Validated Fold-1 and Fold-2 bimanual trajectories for Evo v3 ``evo_move_pair``.

Ports the exact cloth-kinematics shapes validated in ``evo-sim``:
- Fold 1: ``first_fold_hinge_path`` (constant-radius cloth-height hinge, C1
  wide-plateau inward lateral relief, post-apex overshoot draw, outward lateral
  withdrawal).
- Fold 2: ``second_fold_tensioned_laydown_path`` split at the apex for rigid-wrist
  PBVS far-hem re-anchoring (full-arc monotonic C1 lateral tautening, chord
  descent with forward/vertical bow, CAD pad clearance floor, ``neon-v4-apex``
  slide-out + lift).

All waypoints convert nip targets to Evo v3 ``left_palm`` / ``right_palm`` poses,
enforce the OpenArm CAD pad clearance floor relative to the live fitted tabletop
plane, and stay within Evo v3's 32-waypoint ``evo_move_pair`` contract.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


def _load_geometry() -> Any:
    mod_name = "_towel_fold_bundle_geometry"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    geom_path = Path(__file__).resolve().with_name("geometry.py")
    spec = importlib.util.spec_from_file_location(mod_name, geom_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling geometry module from {geom_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class FoldGeometryPlan:
    """Bimanual grasp, crease, and receiving-hem targets on the fitted table plane."""

    fold_index: int
    direction_name: str  # "near_to_far" | "left_to_right" | "right_to_left"
    left_grasp_base: np.ndarray
    right_grasp_base: np.ndarray
    left_receive_base: np.ndarray
    right_receive_base: np.ndarray
    crease_line_2d: np.ndarray  # shape (2, 2) in table 2D coordinates
    travel_dir_base: np.ndarray
    grasp_edge_span_m: float
    travel_distance_m: float
    left_quat_xyzw: np.ndarray
    right_quat_xyzw: np.ndarray


def choose_fold_plan(
    footprint: Any,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    *,
    previous_travel_dir_base: np.ndarray | None = None,
    prefer_side_direction: str = "left_to_right",
) -> FoldGeometryPlan:
    """Compute bimanual grasp points, crease midline, and OpenArm palm orientations.

    Never relies on fixed scene coordinates: all targets derive from the live
    ``TowelFootprint`` corners and ``TablePlane`` tangent basis.
    """
    geom = _load_geometry()
    c = footprint.corners_base
    near_l = np.asarray(c["near_left"], dtype=np.float64)
    near_r = np.asarray(c["near_right"], dtype=np.float64)
    far_l = np.asarray(c["far_left"], dtype=np.float64)
    far_r = np.asarray(c["far_right"], dtype=np.float64)

    nf_mid_near = 0.5 * (near_l + near_r)
    nf_mid_far = 0.5 * (far_l + far_r)
    nf_vec = nf_mid_far - nf_mid_near
    nf_len = float(np.linalg.norm(nf_vec))

    lr_mid_left = 0.5 * (near_l + far_l)
    lr_mid_right = 0.5 * (near_r + far_r)
    lr_vec = lr_mid_right - lr_mid_left
    lr_len = float(np.linalg.norm(lr_vec))

    nf_dir = geom.unit_vec3(nf_vec)
    lr_dir = geom.unit_vec3(lr_vec)

    if previous_travel_dir_base is not None:
        if bool(params.get("fold2", {}).get("avoid_cross_body_side_fold", False)):
            # Fixed-carriage stations cannot reach across midline with 90-deg sideways
            # wrists; keep Fold 2 symmetric near-to-far (left on +Y, right on -Y).
            use_front_back = True
        else:
            prev = geom.unit_vec3(previous_travel_dir_base)
            # Fold 2 folds perpendicularly to Fold 1.
            use_front_back = abs(float(nf_dir @ prev)) < abs(float(lr_dir @ prev))
    elif bool(params.get("fold1", {}).get("prefer_near_to_far_first", False)):
        # Prefer symmetric dual-arm near-to-far Fold 1 (left on +Y, right on -Y,
        # zero cross-body reach) even when the towel is laid out landscape.
        use_front_back = True
    else:
        # Fold 1 folds along the longer axis of the unfolded towel.
        use_front_back = nf_len >= lr_len

    inset = float(params.get("pickup", {}).get("corner_inset_fraction", 0.15))
    inset = float(np.clip(inset, 0.05, 0.35))
    pitch_rad = math.radians(float(params.get("pickup", {}).get("grasp_pitch_down_deg", 15.0)))

    if use_front_back:
        direction_name = "near_to_far"
        m_left, m_right = near_l, near_r
        r_left, r_right = far_l, far_r
        travel_dir = nf_dir
        travel_dist = nf_len
    elif prefer_side_direction == "right_to_left":
        direction_name = "right_to_left"
        m_left, m_right = near_r, far_r
        r_left, r_right = near_l, far_l
        travel_dir = -lr_dir
        travel_dist = lr_len
    else:
        direction_name = "left_to_right"
        m_left, m_right = far_l, near_l
        r_left, r_right = far_r, near_r
        travel_dir = lr_dir
        travel_dist = lr_len

    left_grasp = m_left + inset * (m_right - m_left)
    right_grasp = m_right + inset * (m_left - m_right)
    left_recv = r_left + inset * (r_right - r_left)
    right_recv = r_right + inset * (r_left - r_right)

    # Crease line halfway across the towel, parallel to the moving edge.
    g_2d = table_plane.base_to_table_2d(np.vstack([left_grasp, right_grasp]))
    r_2d = table_plane.base_to_table_2d(np.vstack([left_recv, right_recv]))
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    edge_2d = g_2d[0] - g_2d[1]
    if float(np.linalg.norm(edge_2d)) < 0.04:
        raise ValueError("Moving towel edge span too short for bimanual grasp")
    crease_2d = np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d])

    # OpenArm parallel-jaw closing axis (+Y in palm) aligned perpendicular to the cloth edge
    # (along travel_dir or vertical) so opposing jaws pinch across the cloth edge cleanly.
    edge_unit = geom.unit_vec3(left_grasp - right_grasp)
    q_grasp = geom.build_grasp_palm_quat(
        approach_dir_base=travel_dir,
        jaw_open_axis_base=edge_unit,
        table_normal_base=table_plane.normal,
        pitch_down_rad=pitch_rad,
    )
    return FoldGeometryPlan(
        fold_index=int(fold_index),
        direction_name=direction_name,
        left_grasp_base=left_grasp,
        right_grasp_base=right_grasp,
        left_receive_base=left_recv,
        right_receive_base=right_recv,
        crease_line_2d=crease_2d,
        travel_dir_base=travel_dir,
        grasp_edge_span_m=float(np.linalg.norm(left_grasp - right_grasp)),
        travel_distance_m=travel_dist,
        left_quat_xyzw=q_grasp,
        right_quat_xyzw=q_grasp.copy(),
    )


def _fold_path_table_2d(
    grasps_3d: np.ndarray,
    line_2d: np.ndarray,
    progress: np.ndarray,
) -> np.ndarray:
    """Reflect two grips ``(2, 3)`` in tabletop ``(x, y, h)`` across ``line_2d`` on a vertical arc."""
    p = np.asarray(grasps_3d, dtype=np.float64)
    line = np.asarray(line_2d, dtype=np.float64)
    direction = line[1] - line[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        raise ValueError("Degenerate fold crease line")
    direction = direction / norm
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    signed = (p[:, :2] - line[0]) @ normal
    if signed[0] * signed[1] <= 0.0:
        raise ValueError("Moving grips must lie on the same side of the crease line")
    delta = -2.0 * signed[:, None] * normal[None, :]
    u = np.asarray(progress, dtype=np.float64)
    result = np.broadcast_to(p, u.shape + p.shape).copy()
    result[..., :2] += 0.5 * (1.0 - np.cos(np.pi * u))[..., None, None] * delta[None, :, :]
    result[..., 2] += np.sin(np.pi * u)[..., None] * np.abs(signed)[None, :]
    return result


def _material_hinge_table_2d(
    nip_start_th: np.ndarray,
    line_2d: np.ndarray,
    progress: np.ndarray,
    *,
    cloth_plane_h_m: float = 0.0,
) -> np.ndarray:
    """Rotate held edge about the cloth-height crease at constant radial distance."""
    result = _fold_path_table_2d(nip_start_th, line_2d, progress)
    direction = line_2d[1] - line_2d[0]
    direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    distance = (nip_start_th[:, :2] - line_2d[0]) @ normal
    height = np.maximum(nip_start_th[:, 2] - float(cloth_plane_h_m), 0.0)
    u = np.asarray(progress, dtype=np.float64)
    result[..., 2] = float(cloth_plane_h_m) + np.sqrt(
        height[None, :] ** 2 + (np.sin(np.pi * u)[:, None] * distance[None, :]) ** 2
    )
    return result


def _nip_pair_to_move_pair_waypoint(
    nip_left_base: np.ndarray,
    nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    profile: Any,
    table_plane: Any,
    min_pad_clearance_m: float,
    *,
    duration_s: float | None = None,
    speed_scale: float | None = None,
) -> dict[str, Any]:
    palm_l = profile.palm_position_from_nip(nip_left_base, q_left)
    palm_r = profile.palm_position_from_nip(nip_right_base, q_right)
    palm_l = profile.enforce_pad_clearance_floor(
        palm_l, q_left, table_plane.origin, table_plane.normal, min_pad_clearance_m
    )
    palm_r = profile.enforce_pad_clearance_floor(
        palm_r, q_right, table_plane.origin, table_plane.normal, min_pad_clearance_m
    )
    midpoint = 0.5 * (palm_l + palm_r)
    separation = palm_l - palm_r
    wp: dict[str, Any] = {
        "midpoint": [round(float(v), 5) for v in midpoint],
        "separation": [round(float(v), 5) for v in separation],
        "left_quaternion_xyzw": [round(float(v), 6) for v in q_left],
        "right_quaternion_xyzw": [round(float(v), 6) for v in q_right],
    }
    if duration_s is not None:
        wp["duration_s"] = round(float(np.clip(duration_s, 0.1, 29.9)), 3)
    if speed_scale is not None:
        wp["speed_scale"] = round(float(np.clip(speed_scale, 0.05, 1.0)), 3)
    return wp


def _to_table_3d(pts_base: np.ndarray, table_plane: Any) -> np.ndarray:
    xy = table_plane.base_to_table_2d(pts_base)
    h = table_plane.height_above(pts_base)
    return np.column_stack([xy, h])


def _from_table_3d(pts_th: np.ndarray, table_plane: Any) -> np.ndarray:
    out = np.empty_like(pts_th)
    for i in range(pts_th.shape[0]):
        out[i] = table_plane.table_2d_to_base(pts_th[i, :2], height_m=float(pts_th[i, 2]))
    return out


def pickup_pinch_waypoints(
    plan: FoldGeometryPlan,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Build hover -> touch -> gather-sweep -> proof-lift ``evo_move_pair`` waypoint legs."""
    pk = params.get("pickup", {})
    hover_h = float(pk.get("hover_height_m", 0.085))
    touch_h = float(pk.get("touch_nip_height_m", 0.012))
    gather_m = float(pk.get("gather_sweep_m", 0.016))
    lift_h = float(pk.get("proof_lift_height_m", 0.055))
    pad_floor = float(pk.get("pickup_pad_clearance_floor_m", 0.004))
    approach_speed = float(pk.get("approach_speed_scale", 0.45))
    touch_speed = float(pk.get("touch_speed_scale", 0.25))
    lift_speed = float(pk.get("lift_speed_scale", 0.35))

    n_hat = table_plane.normal
    t_dir = plan.travel_dir_base
    # Pre-sweep starts slightly outside/before the cloth edge so sweeping inward gathers flat cloth.
    pre_l = plan.left_grasp_base - gather_m * t_dir
    pre_r = plan.right_grasp_base - gather_m * t_dir

    wp_hover = _nip_pair_to_move_pair_waypoint(
        pre_l + hover_h * n_hat,
        pre_r + hover_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=approach_speed,
    )
    wp_descend = _nip_pair_to_move_pair_waypoint(
        pre_l + touch_h * n_hat,
        pre_r + touch_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=touch_speed,
    )
    wp_gather = _nip_pair_to_move_pair_waypoint(
        plan.left_grasp_base + touch_h * n_hat,
        plan.right_grasp_base + touch_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=touch_speed,
    )
    wp_lift = _nip_pair_to_move_pair_waypoint(
        plan.left_grasp_base + lift_h * n_hat,
        plan.right_grasp_base + lift_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=lift_speed,
    )
    return {
        "approach_and_gather": [wp_hover, wp_descend, wp_gather],
        "proof_lift": [wp_lift],
    }


def compute_pre_pull_distance_m(
    plan: FoldGeometryPlan,
    params: Mapping[str, Any],
) -> float:
    """Compute how far to slide a ``near_to_far`` towel closer before folding, or ``0.0``."""
    rc = params.get("reach", {})
    if not bool(rc.get("enable_pre_pull", False)):
        return 0.0
    if plan.direction_name != "near_to_far":
        return 0.0
    max_nip_x = float(rc.get("max_reachable_nip_x_m", 0.785))
    min_nip_x = float(rc.get("min_reachable_nip_x_m", 0.42))
    clearance_m = float(rc.get("pre_pull_clearance_m", 0.015))
    min_pull_m = float(rc.get("min_pre_pull_m", 0.02))
    max_pull_m = float(rc.get("max_pre_pull_m", 0.12))

    far_x = max(float(plan.left_receive_base[0]), float(plan.right_receive_base[0]))
    near_x = min(float(plan.left_grasp_base[0]), float(plan.right_grasp_base[0]))
    if far_x <= max_nip_x:
        return 0.0
    needed = (far_x - max_nip_x) + clearance_m
    available = max(0.0, near_x - min_nip_x)
    pull_m = min(needed, available, max_pull_m)
    return float(pull_m) if pull_m >= min_pull_m else 0.0


def pre_pull_waypoints(
    plan: FoldGeometryPlan,
    pull_distance_m: float,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Build pinch -> low-clearance pull-closer -> release-lift ``evo_move_pair`` legs."""
    geom = _load_geometry()
    pk = params.get("pickup", {})
    rc = params.get("reach", {})
    hover_h = float(pk.get("hover_height_m", 0.050))
    touch_h = float(pk.get("touch_nip_height_m", 0.012))
    pad_floor = float(pk.get("pickup_pad_clearance_floor_m", 0.004))
    lift_speed = float(pk.get("lift_speed_scale", 1.0))
    slide_lift_h = float(rc.get("pre_pull_lift_m", 0.015))
    slide_speed = float(rc.get("pre_pull_speed_scale", 0.75))

    n_hat = table_plane.normal
    # Pull strictly toward -X along the tabletop tangent plane so both hands stay symmetric.
    neg_x_tan = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    neg_x_tan = neg_x_tan - float(neg_x_tan @ n_hat) * n_hat
    pull_dir = geom.unit_vec3(neg_x_tan)
    dist = max(0.0, float(pull_distance_m))

    pickup_legs = pickup_pinch_waypoints(plan, profile, table_plane, params)
    l_end = plan.left_grasp_base + dist * pull_dir
    r_end = plan.right_grasp_base + dist * pull_dir

    wp_lift_slide = _nip_pair_to_move_pair_waypoint(
        plan.left_grasp_base + slide_lift_h * n_hat,
        plan.right_grasp_base + slide_lift_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=slide_speed,
    )
    wp_pulled = _nip_pair_to_move_pair_waypoint(
        l_end + slide_lift_h * n_hat,
        r_end + slide_lift_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=slide_speed,
    )
    wp_settle = _nip_pair_to_move_pair_waypoint(
        l_end + touch_h * n_hat,
        r_end + touch_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=float(pk.get("touch_speed_scale", 0.55)),
    )
    wp_clear = _nip_pair_to_move_pair_waypoint(
        l_end + hover_h * n_hat,
        r_end + hover_h * n_hat,
        plan.left_quat_xyzw,
        plan.right_quat_xyzw,
        profile,
        table_plane,
        pad_floor,
        speed_scale=lift_speed,
    )
    return {
        "approach_and_gather": pickup_legs["approach_and_gather"],
        "slide": [wp_lift_slide, wp_pulled, wp_settle],
        "lift_clear": [wp_clear],
        "pull_vector_base": (dist * pull_dir).tolist(),
    }


def clamp_fold_plan_reach(
    plan: FoldGeometryPlan,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[FoldGeometryPlan, dict[str, float] | None]:
    """Optionally clamp a ``near_to_far`` receiving edge inside the arm reach ceiling."""
    rc = params.get("reach", {})
    if not bool(rc.get("allow_laydown_clamp", False)) or plan.direction_name != "near_to_far":
        return plan, None
    max_nip_x = float(rc.get("max_reachable_nip_x_m", 0.785))
    max_clamp_m = max(0.0, float(rc.get("max_laydown_clamp_m", 0.035)))
    far_x = max(float(plan.left_receive_base[0]), float(plan.right_receive_base[0]))
    if far_x <= max_nip_x or max_clamp_m <= 0.0:
        return plan, None
    dir_x = float(plan.travel_dir_base[0])
    if dir_x <= 0.2:
        return plan, None
    excess_x = far_x - max_nip_x
    shift_along = min(excess_x / dir_x, max_clamp_m)
    min_travel = 0.08
    if plan.travel_distance_m - shift_along < min_travel:
        shift_along = max(0.0, plan.travel_distance_m - min_travel)
    if shift_along <= 1e-4:
        return plan, None
    new_l_recv = plan.left_receive_base - shift_along * plan.travel_dir_base
    new_r_recv = plan.right_receive_base - shift_along * plan.travel_dir_base
    g_2d = table_plane.base_to_table_2d(np.vstack([plan.left_grasp_base, plan.right_grasp_base]))
    r_2d = table_plane.base_to_table_2d(np.vstack([new_l_recv, new_r_recv]))
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    edge_2d = g_2d[0] - g_2d[1]
    new_crease_2d = np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d])
    clamped = FoldGeometryPlan(
        fold_index=plan.fold_index,
        direction_name=plan.direction_name,
        left_grasp_base=plan.left_grasp_base,
        right_grasp_base=plan.right_grasp_base,
        left_receive_base=new_l_recv,
        right_receive_base=new_r_recv,
        crease_line_2d=new_crease_2d,
        travel_dir_base=plan.travel_dir_base,
        grasp_edge_span_m=plan.grasp_edge_span_m,
        travel_distance_m=max(min_travel, plan.travel_distance_m - shift_along),
        left_quat_xyzw=plan.left_quat_xyzw,
        right_quat_xyzw=plan.right_quat_xyzw,
    )
    info = {
        "far_x_before_m": round(far_x, 4),
        "max_reachable_nip_x_m": round(max_nip_x, 4),
        "clamped_shift_m": round(float(shift_along), 4),
    }
    return clamped, info


def first_fold_hinge_waypoints(
    start_nip_left_base: np.ndarray,
    start_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    crease_line_2d: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Port of ``evo-sim`` ``first_fold_hinge_path`` split into carry + compliant lower legs."""
    f1 = params.get("fold1", {})
    n_samples = int(np.clip(f1.get("carry_waypoints", 14), 4, 28))
    apex_scale = float(np.clip(f1.get("apex_scale", 1.0), 0.25, 1.25))
    apex_inward_relief_m = float(f1.get("apex_inward_relief_m", 0.0045))
    final_draw_m = float(f1.get("final_draw_m", 0.0090))
    lower_outward_y_m = float(f1.get("lower_outward_y_m", 0.0012))
    lower_z_offset_m = float(f1.get("lower_z_offset_m", 0.0015))
    release_nip_h_m = float(f1.get("release_nip_height_m", 0.016))
    pad_floor_m = float(f1.get("pad_clearance_floor_m", 0.010))
    carry_speed = float(f1.get("carry_speed_scale", 0.45))
    lower_speed = float(f1.get("lower_speed_scale", 0.25))

    start_th = _to_table_3d(np.vstack([start_nip_left_base, start_nip_right_base]), table_plane)
    u = np.linspace(0.0, 1.0, n_samples + 1)[1:]
    u_smooth = u * u * (3.0 - 2.0 * u)
    path = _material_hinge_table_2d(start_th, crease_line_2d, u_smooth, cloth_plane_h_m=0.0)
    endpoints = _material_hinge_table_2d(start_th, crease_line_2d, np.array([0.0, 1.0]), cloth_plane_h_m=0.0)
    travel = endpoints[1, :, :2] - endpoints[0, :, :2]
    travel_dir = travel / np.maximum(np.linalg.norm(travel, axis=1, keepdims=True), 1e-8)

    lateral = start_th[:, :2] - start_th[:, :2].mean(axis=0, keepdims=True)
    lateral = lateral / np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-8)
    # C1 wide-plateau inward relief preventing jaw-corner wedging near apex.
    relief = apex_inward_relief_m * (1.0 - (2.0 * u_smooth - 1.0) ** 4)
    d_draw = np.clip(2.0 * u - 1.0, 0.0, 1.0)
    d_draw_s = d_draw * d_draw * (3.0 - 2.0 * d_draw)

    base_h = start_th[:, 2]
    path = path.copy()
    path[..., 2] = base_h[None, :] + apex_scale * (path[..., 2] - base_h[None, :])
    path[..., :2] -= relief[:, None, None] * lateral[None, :, :]
    path[..., :2] -= (final_draw_m * d_draw_s)[:, None, None] * travel_dir[None, :, :]

    carry_wps: list[dict[str, Any]] = []
    for k in range(len(u)):
        pts_base = _from_table_3d(path[k], table_plane)
        carry_wps.append(
            _nip_pair_to_move_pair_waypoint(
                pts_base[0],
                pts_base[1],
                q_left,
                q_right,
                profile,
                table_plane,
                pad_floor_m,
                speed_scale=carry_speed,
            )
        )

    # Final gentle lower onto the receiving half with symmetric outward/Z clearance bias.
    end_th = path[-1].copy()
    span = end_th[0, :2] - end_th[1, :2]
    span_norm = float(np.linalg.norm(span))
    outward = span / span_norm if span_norm > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
    end_th[0, :2] += lower_outward_y_m * outward
    end_th[1, :2] -= lower_outward_y_m * outward
    end_th[:, 2] = release_nip_h_m + lower_z_offset_m
    end_base = _from_table_3d(end_th, table_plane)
    lower_wps = [
        _nip_pair_to_move_pair_waypoint(
            end_base[0],
            end_base[1],
            q_left,
            q_right,
            profile,
            table_plane,
            pad_floor_m,
            speed_scale=lower_speed,
        )
    ]
    return carry_wps, lower_wps


def second_fold_s0_carry_waypoints(
    start_nip_left_base: np.ndarray,
    start_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    crease_line_2d: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Stage S0 (``FOLD_ARC``): carry from Fold-2 grasp to tensioned apex above the crease.

    Applies full-arc monotonic C1 lateral tautening ``+lateral_span_bow_m * up_s * (2 - up_s)``
    to eliminate center U-belly sag and crease buckling, returning ``(waypoints, apex_nip_table_3d)``.
    """
    f2 = params.get("fold2", {})
    n_samples = int(np.clip(f2.get("s0_waypoints", 10), 4, 24))
    apex_scale = float(f2.get("apex_scale", 1.0))
    lateral_bow_m = float(f2.get("lateral_span_bow_m", 0.0045))
    pad_floor_m = float(f2.get("pad_clearance_floor_m", 0.0115))
    s0_speed = float(f2.get("s0_speed_scale", 0.42))

    start_th = _to_table_3d(np.vstack([start_nip_left_base, start_nip_right_base]), table_plane)
    u_half = np.linspace(0.0, 0.5, n_samples + 1)[1:]
    up = np.clip(2.0 * u_half, 0.0, 1.0)
    up_s = up * up * (3.0 - 2.0 * up)
    arc = _material_hinge_table_2d(start_th, crease_line_2d, 0.5 * up_s, cloth_plane_h_m=0.0)
    base_h = start_th[:, 2]
    arc = arc.copy()
    arc[..., 2] = base_h[None, :] + apex_scale * (arc[..., 2] - base_h[None, :])

    lateral = start_th[:, :2] - start_th[:, :2].mean(axis=0, keepdims=True)
    lateral = lateral / np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-8)
    lateral_tension = lateral_bow_m * (up_s * (2.0 - up_s))
    arc[..., :2] += lateral_tension[:, None, None] * lateral[None, :, :]

    wps: list[dict[str, Any]] = []
    for k in range(len(u_half)):
        pts_base = _from_table_3d(arc[k], table_plane)
        wps.append(
            _nip_pair_to_move_pair_waypoint(
                pts_base[0],
                pts_base[1],
                q_left,
                q_right,
                profile,
                table_plane,
                pad_floor_m,
                speed_scale=s0_speed,
            )
        )
    return wps, arc[-1].copy()


def second_fold_s1_laydown_waypoints(
    apex_nip_left_base: np.ndarray,
    apex_nip_right_base: np.ndarray,
    target_nip_left_base: np.ndarray,
    target_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Stage S1 (``LOWER_AND_TENSION``): PBVS-reanchored tensioned chord descent.

    Preserves ``evo-sim`` ``second_fold_tensioned_laydown_path`` descent shaping:
    - ``d_shaped = d**descent_power`` (``0.96``)
    - Forward bow ``+20 mm * sin(pi * d)`` along chord travel direction
    - Vertical bow ``+14 mm * sin(pi * d)`` along ``table_plane.normal``
    - Final draw ``final_draw_m`` (``1.0 mm``) + lower Z clearance offset (``2.25 mm``)
    - Monotonic lateral tautening held through touchdown
    - Exact CAD pad clearance floor enforced at every waypoint!
    """
    f2 = params.get("fold2", {})
    n_samples = int(np.clip(f2.get("s1_waypoints", 10), 4, 24))
    forward_bow_m = float(f2.get("forward_bow_m", 0.020))
    vertical_bow_m = float(f2.get("vertical_bow_m", 0.014))
    final_draw_m = float(f2.get("final_draw_m", 0.0010))
    end_height_m = float(f2.get("end_height_m", 0.016))
    lower_z_offset_m = float(f2.get("lower_z_offset_m", 0.00225))
    descent_power = float(f2.get("descent_power", 0.96))
    pad_floor_m = float(f2.get("pad_clearance_floor_m", 0.0115))
    s1_speed = float(f2.get("s1_speed_scale", 0.28))

    apex_th = _to_table_3d(np.vstack([apex_nip_left_base, apex_nip_right_base]), table_plane)
    end_th = _to_table_3d(np.vstack([target_nip_left_base, target_nip_right_base]), table_plane)
    direction = end_th[:, :2] - apex_th[:, :2]
    direction = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    end_th = end_th.copy()
    end_th[:, :2] -= final_draw_m * direction
    end_th[:, 2] = end_height_m + lower_z_offset_m

    d_raw = np.linspace(0.0, 1.0, n_samples + 1)[1:]
    d = d_raw * d_raw * (3.0 - 2.0 * d_raw)
    d_shaped = np.power(d, descent_power)

    path = apex_th[None, :, :] + d_shaped[:, None, None] * (end_th - apex_th)[None, :, :]
    path[..., :2] += (forward_bow_m * np.sin(np.pi * d))[:, None, None] * direction[None, :, :]
    path[..., 2] += (vertical_bow_m * np.sin(np.pi * d))[:, None]

    wps: list[dict[str, Any]] = []
    for k in range(len(d_raw)):
        pts_base = _from_table_3d(path[k], table_plane)
        wps.append(
            _nip_pair_to_move_pair_waypoint(
                pts_base[0],
                pts_base[1],
                q_left,
                q_right,
                profile,
                table_plane,
                pad_floor_m,
                speed_scale=s1_speed,
            )
        )
    return wps


def fold1_withdraw_and_lift_waypoints(
    release_nip_left_base: np.ndarray,
    release_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    travel_dir_base: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fold-1 outward-lateral withdrawal faster than retreat + vertical lift clear."""
    geom = _load_geometry()
    f1 = params.get("fold1", {})
    outward_y_m = float(f1.get("withdraw_outward_y_m", 0.022))
    retreat_m = float(f1.get("withdraw_retreat_m", 0.014))
    lift_dz_m = float(f1.get("lift_dz_m", 0.045))
    pad_floor_m = float(f1.get("pad_clearance_floor_m", 0.010))
    withdraw_speed = float(f1.get("withdraw_speed_scale", 0.35))
    lift_speed = float(f1.get("lift_speed_scale", 0.45))

    outward = geom.unit_vec3(release_nip_left_base - release_nip_right_base)
    fwd = geom.unit_vec3(travel_dir_base)
    slide_l = release_nip_left_base + outward_y_m * outward + retreat_m * fwd
    slide_r = release_nip_right_base - outward_y_m * outward + retreat_m * fwd

    wp_slide = _nip_pair_to_move_pair_waypoint(
        slide_l, slide_r, q_left, q_right, profile, table_plane, pad_floor_m, speed_scale=withdraw_speed
    )
    wp_lift = _nip_pair_to_move_pair_waypoint(
        slide_l + lift_dz_m * table_plane.normal,
        slide_r + lift_dz_m * table_plane.normal,
        q_left,
        q_right,
        profile,
        table_plane,
        pad_floor_m,
        speed_scale=lift_speed,
    )
    return [wp_slide], [wp_lift]


def fold2_withdraw_and_lift_waypoints(
    release_nip_left_base: np.ndarray,
    release_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    travel_dir_base: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``neon-v4-apex`` ``WITHDRAW_SLIDE_OUT`` (+27.928 mm) + ``LIFT_CLEAR`` (+40 mm)."""
    geom = _load_geometry()
    f2 = params.get("fold2", {})
    slide_fwd_m = float(f2.get("withdraw_local_dx_m", 0.027928))
    slide_lat_m = float(f2.get("withdraw_local_dy_m", -0.000688))
    lift_dz_m = float(f2.get("lift_dz_m", 0.040))
    pad_floor_m = float(f2.get("pad_clearance_floor_m", 0.0115))
    withdraw_speed = float(f2.get("withdraw_speed_scale", 0.32))
    lift_speed = float(f2.get("lift_speed_scale", 0.45))

    fwd = geom.unit_vec3(travel_dir_base)
    lat = geom.unit_vec3(np.cross(table_plane.normal, fwd))
    delta_slide = slide_fwd_m * fwd + slide_lat_m * lat
    slide_l = release_nip_left_base + delta_slide
    slide_r = release_nip_right_base + delta_slide

    wp_slide = _nip_pair_to_move_pair_waypoint(
        slide_l, slide_r, q_left, q_right, profile, table_plane, pad_floor_m, speed_scale=withdraw_speed
    )
    wp_lift = _nip_pair_to_move_pair_waypoint(
        slide_l + lift_dz_m * table_plane.normal,
        slide_r + lift_dz_m * table_plane.normal,
        q_left,
        q_right,
        profile,
        table_plane,
        pad_floor_m,
        speed_scale=lift_speed,
    )
    return [wp_slide], [wp_lift]
