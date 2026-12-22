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
from dataclasses import dataclass, replace
import importlib.util
from itertools import zip_longest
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
    carry_yaw_deg: tuple[float, float] = (0.0, 0.0)
    side_hem: bool = False
    selected_hover: dict[str, Any] | None = None


def choose_fold_plan(
    footprint: Any,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    *,
    previous_travel_dir_base: np.ndarray | None = None,
    prefer_side_direction: str = "left_to_right",
    force_direction: str | None = None,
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

    if force_direction:
        use_front_back = force_direction == "near_to_far"
        prefer_side_direction = force_direction
    elif previous_travel_dir_base is not None:
        prev = geom.unit_vec3(previous_travel_dir_base)
        use_front_back = abs(float(nf_dir @ prev)) < abs(float(lr_dir @ prev))
    elif bool(params.get("fold1", {}).get("prefer_near_to_far_first", False)):
        # Prefer symmetric dual-arm near-to-far Fold 1 (left on +Y, right on -Y,
        # zero cross-body reach) even when the towel is laid out landscape.
        use_front_back = True
    else:
        # Fold 1 folds along the longer axis of the unfolded towel.
        use_front_back = nf_len >= lr_len

    pk = params.get("pickup", {})
    inset = float(pk.get("corner_inset_fraction", 0.15))
    inset = float(np.clip(inset, 0.05, 0.35))
    nom_pitch_deg = float(pk.get("grasp_pitch_down_deg", 15.0))
    left_pitch_rad = math.radians(
        float(pk["left_pitch_down_deg"]) if pk.get("left_pitch_down_deg") is not None else nom_pitch_deg
    )
    right_pitch_rad = math.radians(
        float(pk["right_pitch_down_deg"]) if pk.get("right_pitch_down_deg") is not None else nom_pitch_deg
    )
    left_yaw_rad = math.radians(float(pk.get("left_yaw_offset_deg", 0.0)))
    right_yaw_rad = math.radians(float(pk.get("right_yaw_offset_deg", 0.0)))
    jaw_axis_mode = str(pk.get("jaw_axis_mode", "along_edge"))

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

    side_fraction = float(pk.get("side_hem_fraction", 0.0))
    if side_fraction:
        if not use_front_back or not 0 < side_fraction <= 0.25:
            raise ValueError("Invalid side hem fraction")
        inset = 0.0
        m_left, r_left = m_left + side_fraction * (r_left - m_left), r_left + side_fraction * (m_left - r_left)
        m_right, r_right = m_right + side_fraction * (r_right - m_right), r_right + side_fraction * (m_right - r_right)
        travel_dist *= 1 - 2 * side_fraction
    if pk.get("swap_hands"):
        m_left, m_right, r_left, r_right = m_right, m_left, r_right, r_left
    # Keep each receiving point opposite its pickup even for unequal insets.
    li, ri = pk.get("hand_insets") or (inset, inset)
    if not side_fraction and not (0.05 <= li <= 0.35 and 0.05 <= ri <= 0.35):
        raise ValueError("Invalid corner inset")
    left_grasp = m_left + li * (m_right - m_left)
    right_grasp = m_right + ri * (m_left - m_right)
    left_recv = r_left + li * (r_right - r_left)
    right_recv = r_right + ri * (r_left - r_right)

    # Crease line halfway across the towel, parallel to the moving edge.
    g_2d = table_plane.base_to_table_2d(np.vstack([left_grasp, right_grasp]))
    r_2d = table_plane.base_to_table_2d(np.vstack([left_recv, right_recv]))
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    edge_2d = g_2d[0] - g_2d[1]
    if float(np.linalg.norm(edge_2d)) < 0.04:
        raise ValueError("Moving towel edge span too short for bimanual grasp")
    crease_2d = np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d])

    # OpenArm parallel-jaw opening axis (+Y in palm):
    # - "along_edge": jaws open along edge_unit (pinching a lateral ridge along the hem;
    #   keeps palm +X upright so wrist camera sits above the hand across 5-80 deg pitch).
    # - "across_edge": at steep top-down pitch (>= 35 deg), jaws open along travel_dir
    #   (straddling perpendicular across the cloth edge).
    edge_unit = geom.unit_vec3(left_grasp - right_grasp)
    use_across = jaw_axis_mode == "across_edge" and min(left_pitch_rad, right_pitch_rad) >= math.radians(30.0)
    jaw_axis = travel_dir if use_across else edge_unit
    q_left = geom.build_grasp_palm_quat(
        approach_dir_base=travel_dir,
        jaw_open_axis_base=jaw_axis,
        table_normal_base=table_plane.normal,
        pitch_down_rad=left_pitch_rad,
        yaw_offset_rad=left_yaw_rad,
        up_hint_base=edge_unit if use_across else table_plane.normal,
    )
    q_right = geom.build_grasp_palm_quat(
        approach_dir_base=travel_dir,
        jaw_open_axis_base=jaw_axis,
        table_normal_base=table_plane.normal,
        pitch_down_rad=right_pitch_rad,
        yaw_offset_rad=right_yaw_rad,
        up_hint_base=-edge_unit if use_across else table_plane.normal,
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
        left_quat_xyzw=q_left,
        right_quat_xyzw=q_right,
        carry_yaw_deg=tuple(pk.get("carry_yaw_deg", (0.0, 0.0))),
        side_hem=bool(side_fraction),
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
        "left_contact_in_palm_m": list(map(float, profile.nip_in_palm_m)),
        "right_contact_in_palm_m": list(map(float, profile.nip_in_palm_m)),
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


def ridge_pickup(plan: FoldGeometryPlan, plane: Any, params: Mapping[str, Any], *,
                 sides: tuple[str, ...] = ("left", "right")) -> tuple[FoldGeometryPlan, dict[str, Any]]:
    """Re-enter from above across an already gathered edge without another full sweep."""
    geom = _load_geometry()
    pk = params["pickup"]
    span = geom.unit_vec3(plan.left_grasp_base - plan.right_grasp_base)
    pitch = math.radians(max(pk["pitch_candidates_deg"]))
    angles = {}
    for hand in sides:
        inward = (-span if hand == "left" else span) if plan.side_hem else plan.travel_dir_base
        tangent = geom.unit_vec3(np.cross(plane.normal, inward))
        # Approach along the ridge so the closing axis stays parallel to the table.
        if float(tangent @ span) * (1 if hand == "left" else -1) > 0:
            tangent = -tangent
        angles[hand + "_quat_xyzw"] = geom.build_grasp_palm_quat(
            tangent, inward, plane.normal, pitch_down_rad=pitch)
    cfg = dict(pk, gather_sweep_m=min(pk["gather_sweep_m"], pk["ridge_gather_m"]))
    return replace(plan, selected_hover=None, **angles), dict(params, pickup=cfg)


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
    if plan.side_hem:
        outward = _load_geometry().unit_vec3(plan.left_grasp_base - plan.right_grasp_base)
        pre_l = plan.left_grasp_base + gather_m * outward
        pre_r = plan.right_grasp_base - gather_m * outward
    else:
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
        "approach_and_gather": [plan.selected_hover or wp_hover, wp_descend, wp_gather],
        "proof_lift": [wp_lift],
    }


def apply_hover_refinement(
    plan: FoldGeometryPlan,
    delta_left_base: np.ndarray,
    delta_right_base: np.ndarray,
    table_plane: Any,
) -> FoldGeometryPlan:
    """Shift a fold plan's pickup grasp points by a bounded hover close-up correction."""
    new_l = np.asarray(plan.left_grasp_base, dtype=np.float64) + np.asarray(delta_left_base, dtype=np.float64)
    new_r = np.asarray(plan.right_grasp_base, dtype=np.float64) + np.asarray(delta_right_base, dtype=np.float64)
    g_2d = table_plane.base_to_table_2d(np.vstack([new_l, new_r]))
    r_2d = table_plane.base_to_table_2d(np.vstack([plan.left_receive_base, plan.right_receive_base]))
    edge_2d = g_2d[0] - g_2d[1]
    if float(np.linalg.norm(edge_2d)) < 0.04:
        return plan
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    crease_2d = np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d])
    return FoldGeometryPlan(
        fold_index=plan.fold_index,
        direction_name=plan.direction_name,
        left_grasp_base=new_l,
        right_grasp_base=new_r,
        left_receive_base=plan.left_receive_base,
        right_receive_base=plan.right_receive_base,
        crease_line_2d=crease_2d,
        travel_dir_base=plan.travel_dir_base,
        grasp_edge_span_m=float(np.linalg.norm(new_l - new_r)),
        travel_distance_m=max(0.05, float(np.linalg.norm(0.5 * (plan.left_receive_base + plan.right_receive_base) - 0.5 * (new_l + new_r)))),
        left_quat_xyzw=plan.left_quat_xyzw,
        right_quat_xyzw=plan.right_quat_xyzw,
        carry_yaw_deg=plan.carry_yaw_deg,
        side_hem=plan.side_hem,
    )


def clamp_plan_grasp_inward(
    plan: FoldGeometryPlan,
    table_plane: Any,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    params: Mapping[str, Any],
) -> FoldGeometryPlan:
    """Pull grasp & receiving targets slightly inward inside reachable workspace bounds."""
    rc = params.get("reach", {})
    margin = max(0.005, float(rc.get("workspace_margin_m", rc.get("ik_fallback_workspace_margin_m", 0.03))))
    min_x = float(rc.get("min_reachable_nip_x_m", 0.42))
    max_x = float(rc.get("max_reachable_nip_x_m", 0.755))
    y_bounds: tuple[float, float] | None = None
    if workspace_xy is not None:
        ws_x0, ws_x1 = float(workspace_xy[0][0]), float(workspace_xy[0][1])
        ws_y0, ws_y1 = float(workspace_xy[1][0]), float(workspace_xy[1][1])
        x_lo, x_hi = max(min_x, ws_x0 + margin), min(max_x, ws_x1 - margin)
        if x_lo >= x_hi:
            x_lo, x_hi = min_x, max_x
        y_bounds = (ws_y0 + margin, ws_y1 - margin) if (ws_y0 + margin) < (ws_y1 - margin) else (ws_y0, ws_y1)
    else:
        x_lo, x_hi = min_x + margin, max(min_x + margin + 0.04, max_x - margin)

    def _clamp_pt(pt: np.ndarray, *, pull_hi_margin: float = 0.0) -> np.ndarray:
        p = np.asarray(pt, dtype=np.float64).copy()
        p[0] = float(np.clip(p[0], x_lo, max(x_lo, x_hi - pull_hi_margin)))
        if y_bounds is not None:
            p[1] = float(np.clip(p[1], y_bounds[0], y_bounds[1]))
        return table_plane.project_onto_plane(p)

    new_l = _clamp_pt(plan.left_grasp_base, pull_hi_margin=margin)
    new_r = _clamp_pt(plan.right_grasp_base, pull_hi_margin=margin)
    if max(float(np.linalg.norm(new_l - plan.left_grasp_base)), float(np.linalg.norm(new_r - plan.right_grasp_base))) < 0.002:
        edge = new_l - new_r
        span = float(np.linalg.norm(edge))
        if span > 0.09:
            inward = min(margin, 0.5 * (span - 0.08))
            new_l = new_l - inward * (edge / span)
            new_r = new_r + inward * (edge / span)
        delta = np.array([float(np.clip(0.5 * (x_lo + x_hi) - 0.5 * (new_l[0] + new_r[0]), -margin, margin)), 0.0, 0.0])
        new_l = table_plane.project_onto_plane(new_l + delta)
        new_r = table_plane.project_onto_plane(new_r + delta)

    new_rl, new_rr = _clamp_pt(plan.left_receive_base), _clamp_pt(plan.right_receive_base)
    g_2d = table_plane.base_to_table_2d(np.vstack([new_l, new_r]))
    r_2d = table_plane.base_to_table_2d(np.vstack([new_rl, new_rr]))
    edge_2d = g_2d[0] - g_2d[1]
    new_travel = float(np.linalg.norm(0.5 * (new_rl + new_rr) - 0.5 * (new_l + new_r)))
    if float(np.linalg.norm(edge_2d)) < 0.04 or new_travel < 0.05:
        return plan
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    return FoldGeometryPlan(
        fold_index=plan.fold_index,
        direction_name=plan.direction_name,
        left_grasp_base=new_l,
        right_grasp_base=new_r,
        left_receive_base=new_rl,
        right_receive_base=new_rr,
        crease_line_2d=np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d]),
        travel_dir_base=plan.travel_dir_base,
        grasp_edge_span_m=float(np.linalg.norm(new_l - new_r)),
        travel_distance_m=new_travel,
        left_quat_xyzw=plan.left_quat_xyzw,
        right_quat_xyzw=plan.right_quat_xyzw,
    )


def pickup_pose_candidates(
    params: Mapping[str, Any],
    *,
    include_nominal: bool = False,
) -> list[dict[str, Any]]:
    """Generate ordered pickup pose candidates: steep top-down pitches, asymmetric wrists, insets, and clamp."""
    pk = params.get("pickup", {})
    rc = params.get("reach", {})
    nom_pitch = float(pk.get("grasp_pitch_down_deg", 15.0))
    nom_hover = float(pk.get("hover_height_m", 0.06))
    nom_inset = float(pk.get("corner_inset_fraction", 0.15))
    nom_jaw = str(pk.get("jaw_axis_mode", "along_edge"))
    max_cands = int(np.clip(pk.get("max_pose_candidates", rc.get("ik_fallback_max_candidates", 14)), 1, 28))
    raw_pitches = pk.get("pitch_candidates_deg", rc.get("ik_fallback_pitch_deg", (22.0, 30.0, 10.0, 45.0, 60.0)))
    raw_hovers = pk.get("hover_height_candidates_m", (nom_hover, max(0.04, round(nom_hover - 0.015, 4))))
    raw_insets = pk.get("inset_candidates", rc.get("ik_fallback_insets", (0.15, 0.22)))
    allow_asym = bool(pk.get("allow_asymmetric_wrists", True))
    yaw_asym = float(pk.get("asymmetric_yaw_offset_deg", 15.0))

    pitches: list[float] = [nom_pitch]
    for p in raw_pitches:
        if isinstance(p, (int, float)) and math.isfinite(float(p)) and all(abs(float(p) - prev) > 0.25 for prev in pitches):
            pitches.append(float(p))
    hovers: list[float] = [nom_hover]
    for hh in raw_hovers:
        if isinstance(hh, (int, float)) and math.isfinite(float(hh)):
            clamped_h = float(np.clip(float(hh), 0.035, 0.14))
            if all(abs(clamped_h - prev) > 1e-3 for prev in hovers):
                hovers.append(clamped_h)
    insets: list[float] = [nom_inset]
    for ins in raw_insets:
        if isinstance(ins, (int, float)) and math.isfinite(float(ins)):
            clamped = float(np.clip(float(ins), 0.05, 0.35))
            if all(abs(clamped - prev) > 1e-3 for prev in insets):
                insets.append(clamped)

    ordered: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def _add(
        pitch_deg: float,
        inset: float,
        *,
        hover_height_m: float = nom_hover,
        clamp_inward: bool = False,
        left_pitch_deg: float | None = None,
        right_pitch_deg: float | None = None,
        left_yaw_deg: float = 0.0,
        right_yaw_deg: float = 0.0,
        jaw_axis_mode: str = nom_jaw,
    ) -> None:
        lp = pitch_deg if left_pitch_deg is None else left_pitch_deg
        rp = pitch_deg if right_pitch_deg is None else right_pitch_deg
        key = (
            round(lp, 1), round(rp, 1), round(left_yaw_deg, 1), round(right_yaw_deg, 1),
            round(inset, 3), round(hover_height_m, 3), jaw_axis_mode, clamp_inward,
        )
        if key not in seen and len(ordered) < max_cands:
            seen.add(key)
            ordered.append(
                {
                    "pitch_deg": round(0.5 * (lp + rp), 2),
                    "left_pitch_deg": lp,
                    "right_pitch_deg": rp,
                    "left_yaw_deg": left_yaw_deg,
                    "right_yaw_deg": right_yaw_deg,
                    "inset": inset,
                    "hover_height_m": round(hover_height_m, 4),
                    "jaw_axis_mode": jaw_axis_mode,
                    "clamp_inward": clamp_inward,
                }
            )

    if include_nominal:
        _add(nom_pitch, nom_inset)
    else:
        seen.add((round(nom_pitch, 1), round(nom_pitch, 1), 0.0, 0.0, round(nom_inset, 3), round(nom_hover, 3), nom_jaw, False))
    # 1. Lower hover height at nominal pitch (rescues near-torso / post-pull hover Z ceiling).
    for hh in hovers[1:]:
        _add(nom_pitch, nom_inset, hover_height_m=hh)
    # 2. Symmetric pitch sweep (reachable shallow/moderate pitches first, then steeper top-down).
    for p in pitches[1:]:
        _add(p, nom_inset)
    # 3. Larger inset sweep (tighter hand span) before asymmetric / clamped fallbacks.
    for ins in insets[1:]:
        for p in pitches[:3]:
            _add(p, ins)
    # 4. Independent left/right wrist orientations (inward toe-in yaw or asymmetric pitch for left_joint6 relief).
    if allow_asym:
        mod_pitch = min(35.0, max(20.0, nom_pitch + 10.0))
        _add(mod_pitch, nom_inset, left_yaw_deg=yaw_asym, right_yaw_deg=-yaw_asym)
        _add(mod_pitch, nom_inset, left_pitch_deg=min(45.0, mod_pitch + 10.0), right_pitch_deg=nom_pitch)
        _add(35.0, nom_inset, jaw_axis_mode="across_edge")
    # 5. Workspace inward clamp across insets and pitches (using lowest hover clearance).
    low_hover = min(hovers)
    for ins in insets:
        for p in pitches:
            _add(p, ins, hover_height_m=low_hover, clamp_inward=True)
    return ordered


def stationary_candidates(footprint: Any, index: int, direction: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Add hem-preserving alternatives to the ordinary edge pickup sweep."""
    candidates = [c for c in pickup_pose_candidates(params, include_nominal=True) if not c.get("clamp_inward")]
    cfg = params["reach"]
    if not candidates:
        return []
    extra: list[dict[str, Any]] = []
    if direction == "near_to_far" and cfg.get("side_hem_max_fraction"):
        # An edge folded about its midpoint maps a point d from the near
        # corner to a point d from the far corner on the same side hem.
        corners = footprint.corners_base
        lo, hi = float(cfg["min_reachable_nip_x_m"]), float(cfg["max_reachable_nip_x_m"])
        margin = float(params["perception"]["max_edge_error_m"])
        # The second withdrawal extends farther than the receiving hem.
        # Keep space for the entire slide as well as the edge uncertainty.
        if index == 2:
            hi -= max(0.0, float(params["fold2"]["withdraw_local_dx_m"]))
        fraction = 0.0
        for side in ("left", "right"):
            near = float(corners["near_" + side][0])
            far = float(corners["far_" + side][0])
            if far <= near:
                return candidates
            fraction = max(fraction, (lo + margin - near) / (far - near), (far - hi + margin) / (far - near))
        # The X estimate can suggest more inset than the hem permits. Still
        # present the furthest allowed contact to the model in that case.
        fraction = min(fraction, 0.25, float(cfg["side_hem_max_fraction"]))
        if fraction > 0:
            extra = [dict(c, side_hem_fraction=fraction) for c in candidates if c["inset"] == candidates[0]["inset"]]
            if "side_hem_yaw_deg" in cfg:
                left, right = cfg["side_hem_yaw_deg"]
                if corners["near_left"][1] + corners["near_right"][1] > 0:
                    left, right = -right, -left
                extra = [dict(c, left_yaw_deg=left, right_yaw_deg=right) for c in extra] + extra
    pk = params["pickup"]
    if not pk.get("allow_asymmetric_wrists", True):
        return candidates
    if direction != "near_to_far" and cfg.get("lateral_pickup"):
        # Give the cross-body hand the nearer corner. Reflect both arms' roles
        # and angles for the other direction. All offsets are towel-relative.
        pose = cfg["lateral_pickup"]
        near, far = candidates[0]["inset"], pose["inset"]
        yaw, turn = pose["yaw_deg"], pose["carry_yaw_deg"]
        insets = (near, far)
        if direction == "right_to_left":
            yaw, turn = (-yaw[1], -yaw[0]), (-turn[1], -turn[0])
            insets = (far, near)
        lateral = dict(candidates[0], pitch_deg=pose["pitch_deg"], swap_hands=True,
                       left_pitch_deg=pose["pitch_deg"], right_pitch_deg=pose["pitch_deg"],
                       left_yaw_deg=yaw[0], right_yaw_deg=yaw[1], carry_yaw_deg=tuple(turn))
        # A nick or occlusion can invalidate just one contact. Sample one
        # tolerance-width along the hem for each hand independently, keeping
        # its opposite receiving point on the corresponding material line.
        edge = direction.split("_to_")[0]
        c = footprint.corners_base
        span = float(np.linalg.norm(c["far_" + edge] - c["near_" + edge]))
        step = float(params["perception"]["max_edge_error_m"]) / max(span, 1e-8)
        extra = [dict(lateral, hand_insets=insets)]
        for hand in (0, 1):
            adjusted = list(insets)
            adjusted[hand] = max(0.05, adjusted[hand] - step)
            extra.append(dict(lateral, hand_insets=tuple(adjusted)))
        extra.append(dict(lateral, inset=far))
    seed: dict[str, Any] = (extra or candidates)[0]
    # Interleave single-arm changes with different contact/hover geometries.
    # Bound native previews per direction instead of multiplying two grids.
    variants = []
    step = float(cfg["wrist_yaw_step_deg"])
    for delta in (step, -step):
        for side in ("right", "left"):
            key = side + "_yaw_deg"
            variants.append(dict(seed, **{key: seed[key] + delta}))
    for pitch in pk["pitch_candidates_deg"]:
        for side in ("right", "left"):
            key = side + "_pitch_deg"
            if pitch != seed[key]:
                c = dict(seed, **{key: pitch})
                c["pitch_deg"] = (c["left_pitch_deg"] + c["right_pitch_deg"]) / 2
                variants.append(c)
    if extra:
        # X is a ranking hint only. Preserve the standard pickup for nearer cloth.
        preferred = max(pt[0] for pt in footprint.corners_base.values()) > cfg["max_reachable_nip_x_m"]
        front = [extra[0], candidates[0]] if preferred else [candidates[0], extra[0]]
        candidates = [*front, *extra[1:], *candidates[1:]]
    # A missing strip of hem rules out every attitude at that contact.
    # Reserve room for each distinct edge location before varying angles.
    ordered: list[dict[str, Any]] = []
    remaining = []
    contacts = set()
    for choice in candidates:
        key = (choice["inset"], choice.get("hand_insets"), choice.get("side_hem_fraction"), choice.get("swap_hands"))
        if key in contacts:
            remaining.append(choice)
        else:
            ordered.append(choice)
            contacts.add(key)
    # Try both arms for each adjustment before spending another preview
    # on a shared pose. Otherwise the budget can exclude one arm's pitch.
    for group in zip_longest(variants[::2], variants[1::2], remaining):
        for choice in group:
            if choice is not None and choice not in ordered:
                ordered.append(choice)
    return ordered[:int(np.clip(pk["max_pose_candidates"], 1, 28))]


def build_candidate_plan(
    footprint: Any,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    previous_travel_dir_base: np.ndarray | None = None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    apply_reach_clamp: bool = True,
) -> tuple[FoldGeometryPlan, dict[str, Any]]:
    """Build a ``FoldGeometryPlan`` and parameter overlay from a ``pickup_pose_candidates`` entry."""
    cand_params = dict(params)
    cand_pk = dict(params.get("pickup", {}))
    cand_pk.update(
        grasp_pitch_down_deg=candidate["pitch_deg"],
        left_pitch_down_deg=candidate["left_pitch_deg"],
        right_pitch_down_deg=candidate["right_pitch_deg"],
        left_yaw_offset_deg=candidate["left_yaw_deg"],
        right_yaw_offset_deg=candidate["right_yaw_deg"],
        corner_inset_fraction=candidate["inset"],
        side_hem_fraction=candidate.get("side_hem_fraction", 0.0),
        swap_hands=candidate.get("swap_hands", False),
        hand_insets=candidate.get("hand_insets"),
        carry_yaw_deg=candidate.get("carry_yaw_deg", (0.0, 0.0)),
        jaw_axis_mode=candidate["jaw_axis_mode"],
    )
    if candidate.get("hover_height_m") is not None:
        cand_pk["hover_height_m"] = float(candidate["hover_height_m"])
    cand_params["pickup"] = cand_pk
    plan = choose_fold_plan(
        footprint, fold_index, table_plane, cand_params, previous_travel_dir_base=previous_travel_dir_base,
        force_direction=candidate.get("direction"),
    )
    if apply_reach_clamp:
        plan, _ = clamp_fold_plan_reach(plan, table_plane, cand_params)
    if candidate.get("clamp_inward"):
        plan = clamp_plan_grasp_inward(plan, table_plane, workspace_xy, cand_params)
    return plan, cand_params


def plan_fold2_handoff_geometry(
    start_l: np.ndarray,
    start_r: np.ndarray,
    corners_base: Mapping[str, Any],
    table_plane: Any,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute Fold-2 receiving edge, crease, travel direction, and edge alignment from live handoff nips."""
    geom = _load_geometry()
    nips = np.vstack([start_l, start_r])
    start_2d = table_plane.base_to_table_2d(nips)
    hem_2d = start_2d[0] - start_2d[1]
    if float(np.linalg.norm(hem_2d)) < 0.05:
        return {"ok": False, "reason": "bimanual_handoff_span_too_narrow"}
    hem_dir = hem_2d / float(np.linalg.norm(hem_2d))
    fwd_2d = np.array([hem_dir[1], -hem_dir[0]], dtype=np.float64)
    rel = table_plane.base_to_table_2d(np.vstack(list(corners_base.values()))) - start_2d.mean(axis=0)
    if float(rel.mean(axis=0) @ fwd_2d) < 0.0:
        fwd_2d = -fwd_2d
    projs = np.sort(rel @ fwd_2d)
    radius = float(params["verification"]["cloth_patch_radius_m"])
    aligned = bool(np.max(np.abs(projs[:2])) <= radius and np.ptp(projs[2:]) <= radius)
    carry_m = float(np.mean(projs[2:]))
    if carry_m < float(params["fold2"]["min_carry_distance_m"]):
        return {
            "ok": False,
            "reason": "handoff_receiving_hem_too_close",
            "aligned": aligned,
            "projections_m": [round(float(v), 4) for v in projs],
        }
    recv_2d = start_2d + carry_m * fwd_2d[None, :]
    crease_mid = 0.5 * (start_2d.mean(axis=0) + recv_2d.mean(axis=0))
    u_hat, v_hat = table_plane.tangent_basis()
    return {
        "ok": True,
        "aligned": aligned,
        "projections_m": [round(float(v), 4) for v in projs],
        "carry_distance_m": carry_m,
        "receive_left_base": table_plane.table_2d_to_base(recv_2d[0], height_m=0.0),
        "receive_right_base": table_plane.table_2d_to_base(recv_2d[1], height_m=0.0),
        "crease_line_2d": np.vstack([crease_mid - 0.5 * hem_2d, crease_mid + 0.5 * hem_2d]),
        "travel_dir_base": geom.unit_vec3(fwd_2d[0] * u_hat + fwd_2d[1] * v_hat),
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
    pull_dir = -table_plane.tangent_basis()[0]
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
        "proof_lift": pickup_legs["proof_lift"],
        "slide": [wp_lift_slide, wp_pulled, wp_settle],
        "lift_clear": [wp_clear],
        "pull_vector_base": (dist * pull_dir).tolist(),
    }


def nominal_reposition_path(plan: FoldGeometryPlan, distance: float, profile: Any, plane: Any,
                            params: Mapping[str, Any]) -> list[dict[str, Any]]:
    legs = pre_pull_waypoints(plan, distance, profile, plane, params)
    return legs["approach_and_gather"] + legs["proof_lift"] + legs["slide"] + legs["lift_clear"]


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


def _turn_wrist(q: np.ndarray, angle_deg: float, fraction: float, plane: Any) -> np.ndarray:
    """Yaw about the table normal before deriving the palm from the fixed nip."""
    if not angle_deg:
        return q
    geom = _load_geometry()
    yaw = math.radians(angle_deg) * fraction
    return geom.rot_to_quat_xyzw(np.column_stack([
        geom._rodrigues(col, plane.normal, yaw) for col in geom.quat_xyzw_to_rot(q).T
    ]))


def first_fold_hinge_waypoints(
    start_nip_left_base: np.ndarray,
    start_nip_right_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    crease_line_2d: np.ndarray,
    profile: Any,
    table_plane: Any,
    params: Mapping[str, Any],
    *, carry_yaw_deg: tuple[float, float] = (0.0, 0.0),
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
                _turn_wrist(q_left, carry_yaw_deg[0], float(u[k]), table_plane),
                _turn_wrist(q_right, carry_yaw_deg[1], float(u[k]), table_plane),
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
            _turn_wrist(q_left, carry_yaw_deg[0], 1.0, table_plane),
            _turn_wrist(q_right, carry_yaw_deg[1], 1.0, table_plane),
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
    *, carry_yaw_deg: tuple[float, float] = (0.0, 0.0),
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
                _turn_wrist(q_left, carry_yaw_deg[0], 0.5 * float(up_s[k]), table_plane),
                _turn_wrist(q_right, carry_yaw_deg[1], 0.5 * float(up_s[k]), table_plane),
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
    *, carry_yaw_deg: tuple[float, float] = (0.0, 0.0),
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
                _turn_wrist(q_left, carry_yaw_deg[0], 0.5 + 0.5 * float(d[k]), table_plane),
                _turn_wrist(q_right, carry_yaw_deg[1], 0.5 + 0.5 * float(d[k]), table_plane),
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

def predicted_half_corners(corners: Mapping[str, np.ndarray], direction: str) -> dict[str, np.ndarray]:
    """Ideal receiving half for feasibility checks. Execution always re-segments."""
    new = dict(corners)
    for side in ("left", "right"):
        if direction == "near_to_far":
            moving, fixed = f"near_{side}", f"far_{side}"
        else:
            row = "near" if side == "left" else "far"
            start, end = direction.split("_to_")
            moving, fixed = f"{row}_{start}", f"{row}_{end}"
        new[moving] = (corners[moving] + corners[fixed]) / 2
    return new


def nominal_fold_path(plan: FoldGeometryPlan, profile: Any, plane: Any, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Cartesian preview from pickup through withdrawal, before touching cloth."""
    legs = pickup_pinch_waypoints(plan, profile, plane, params)
    path = legs["approach_and_gather"] + legs["proof_lift"]
    quats = plan.left_quat_xyzw, plan.right_quat_xyzw

    def nips(wp: Mapping[str, Any]) -> list[np.ndarray]:
        mid, half = np.asarray(wp["midpoint"]), np.asarray(wp["separation"]) / 2
        return [profile.nip_position_from_palm(p, q) for p, q in zip((mid + half, mid - half), quats)]

    start = nips(path[-1])
    if plan.fold_index == 1:
        carry, lower = first_fold_hinge_waypoints(*start, *quats, plan.crease_line_2d, profile, plane, params, carry_yaw_deg=plan.carry_yaw_deg)
        withdraw = fold1_withdraw_and_lift_waypoints
    else:
        carry, apex = second_fold_s0_carry_waypoints(*start, *quats, plan.crease_line_2d, profile, plane, params, carry_yaw_deg=plan.carry_yaw_deg)
        lower = second_fold_s1_laydown_waypoints(
            *_from_table_3d(apex, plane), plan.left_receive_base, plan.right_receive_base, *quats, profile, plane, params,
            carry_yaw_deg=plan.carry_yaw_deg,
        )
        withdraw = fold2_withdraw_and_lift_waypoints
    quats = np.asarray(lower[-1]["left_quaternion_xyzw"]), np.asarray(lower[-1]["right_quaternion_xyzw"])
    slide, lift = withdraw(*nips(lower[-1]), *quats, plan.travel_dir_base, profile, plane, params)
    return path + carry + lower + slide + lift
