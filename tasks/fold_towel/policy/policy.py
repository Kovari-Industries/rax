"""Unified OpenArm towel-fold Pixel-Code-Policy bundle for Evo v3.

Supports two execution modes inside a single ``rax.policy-bundle/1`` bundle
controlled via ``parameters["mode"]``:
- ``"full_quarter_fold"`` (default): tabletop plane calibration -> zero-SAM
  RGB-D/Lab towel localization -> Fold 1 (edge pickup + proof lift + hinge carry
  + compliant laydown + synchronized dual release + outward withdrawal + half-fold
  verification) -> Fold 2 (re-localization + edge pickup + proof lift + S0
  tensioned carry + pre-lower rigid-wrist PBVS far-hem re-anchoring + S1
  tensioned chord descent + synchronized dual partial release + slide-out + lift
  + 2-frame settled quarter-fold verification).
- ``"fold2_only"``: Stage-1 ``neon-v4-apex`` parity starting directly from an
  already-grasped Fold-2 hem (online wrist cloth appearance lock -> S0 tensioned
  carry -> rigid-wrist PBVS alignment -> S1 laydown -> synchronized dual release
  -> slide-out -> lift -> 2-frame settled verification).

Runs 100% on CPU (Jetson Orin safe; zero SAM 3.1 dependency), strictly through
the RAX MCP ``Context`` interface, respecting ``execute=False`` (dry-run preview
only) vs ``execute=True`` (live motion).
"""
from __future__ import annotations

from collections.abc import Mapping
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


def _load_bundle_module(name: str) -> Any:
    mod_name = f"_towel_fold_bundle_{name}"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling bundle module {name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_sdk(submod: str) -> Any:
    for prefix in ("api", "sdk"):
        try:
            return importlib.import_module(f"{prefix}.{submod}")
        except ImportError:
            continue
    raise ImportError(f"Neither api.{submod} nor sdk.{submod} is importable")


def _make_step_result(
    *,
    step: str,
    ok: bool,
    measured: dict[str, Any],
    why: str = "",
    frames: list[str] | tuple[str, ...] = (),
    observation_ids: list[str] | tuple[str, ...] = (),
) -> Any:
    contract_mod = _import_sdk("policy_contract")
    return contract_mod.PolicyStepResult(
        step=step,
        ok=bool(ok),
        measured=measured,
        why=why,
        frames=tuple(frames),
        observation_ids=tuple(observation_ids),
    )


def _extract_workspace_xy(caps: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    ws = caps.get("workspace")
    if not isinstance(ws, Mapping):
        return None
    if ws.get("frame", "base_link") != "base_link":
        return None
    lo, hi = ws.get("min"), ws.get("max")
    if isinstance(lo, list) and isinstance(hi, list) and len(lo) == 3 and len(hi) == 3:
        return (float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))
    return None


def _station_supports_tool(caps: Mapping[str, Any], tool_name: str) -> bool:
    for entry in caps.get("tools", ()):
        if entry == tool_name:
            return True
        if isinstance(entry, Mapping) and entry.get("name") == tool_name:
            return True
    return False


def _station_supports_micro_dynamics(caps: Mapping[str, Any]) -> bool:
    micro = caps.get("micro_dynamics")
    if isinstance(micro, Mapping):
        if isinstance(micro.get("configured"), bool):
            return bool(micro["configured"])
        if isinstance(micro.get("enabled"), bool):
            return bool(micro["enabled"])
    return _station_supports_tool(caps, "evo_set_impedance")


def _build_contact_stop(
    side: str,
    table_normal: np.ndarray,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    dyn = params.get("dynamics", {})
    # Table contact resists downward motion, so inward normal points into the table (-table_normal).
    inward = (-np.asarray(table_normal, dtype=np.float64)).tolist()
    return {
        "side": side,
        "normal_base": [round(float(v), 6) for v in inward],
        "max_normal_n": float(dyn.get("contact_stop_max_normal_n", 4.0)),
        "min_z_score": float(dyn.get("contact_stop_min_z_score", 3.5)),
        "debounce_ticks": int(dyn.get("contact_stop_debounce_ticks", 3)),
    }


def _maybe_set_impedance(
    ctx: Any,
    *,
    preset: str,
    enabled: bool,
    execute: bool,
    params: Mapping[str, Any],
    trace: list[dict[str, Any]],
) -> None:
    if not enabled or not execute:
        return
    dyn = params.get("dynamics", {})
    valid_for_s = float(dyn.get("impedance_valid_for_s", 12.0))
    for side in ("left", "right"):
        try:
            ctx.value("evo_set_impedance", side=side, preset=preset, valid_for_s=valid_for_s)
            trace.append({"event": "set_impedance", "side": side, "preset": preset})
        except Exception as exc:
            trace.append({"event": "set_impedance_skipped", "side": side, "preset": preset, "reason": str(exc)})


def _preview_action(ctx: Any, action: dict[str, Any], label: str, trace: list[dict[str, Any]]) -> bool:
    resp = ctx.value("evo_preview", action=action)
    ok = bool(resp.get("valid") is True)
    trace.append(
        {
            "event": "preview",
            "label": label,
            "kind": action.get("kind"),
            "valid": ok,
            "reason": resp.get("reason", ""),
        }
    )
    return ok


def _check_station_ready_for_motion(status: Mapping[str, Any]) -> str | None:
    if status.get("feedback_fresh") is not True:
        return "robot_feedback_not_fresh"
    if status.get("armed") is not True:
        return "robot_not_armed"
    if status.get("motion_blocked") is not False:
        return "robot_motion_blocked"
    state = status.get("state")
    if isinstance(state, Mapping) and state.get("fault") is not None:
        return f"robot_active_fault:{state.get('fault')}"
    if status.get("active_action") is not None:
        return f"robot_busy:{status.get('active_action')}"
    return None


def _read_palm_poses(ctx: Any, geom: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fk = ctx.value("evo_fk", links=["left_palm", "right_palm"])
    poses = fk["poses"]
    t_l = geom.pose_to_se3(poses["left_palm"])
    t_r = geom.pose_to_se3(poses["right_palm"])
    q_l = geom.normalize_quat_xyzw(poses["left_palm"]["quaternion_xyzw"])
    q_r = geom.normalize_quat_xyzw(poses["right_palm"]["quaternion_xyzw"])
    return t_l, t_r, q_l, q_r


def _read_gripper_openings(status: Mapping[str, Any], profile: Any) -> tuple[float, float]:
    positions = (status.get("state") or {}).get("positions") or {}
    jl = float(positions.get("left_finger_joint1", profile.joint_closed_rad))
    jr = float(positions.get("right_finger_joint1", profile.joint_closed_rad))
    return (
        profile.joint_rad_to_opening_fraction(jl),
        profile.joint_rad_to_opening_fraction(jr),
    )


def _observe_scene(
    ctx: Any,
    perc: Any,
    workspace: Path | None,
    frames_log: list[str],
    obs_ids: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    obs = ctx.value("evo_observe", include_images=False)
    obs_id = obs.get("observation_id") or obs.get("frame_id") or obs.get("id")
    if isinstance(obs_id, str) and obs_id:
        obs_ids.append(obs_id)
    cams = perc.load_camera_frames_from_observation(obs, workspace)
    for cam_data in cams.values():
        path_str = cam_data.get("path")
        if isinstance(path_str, str) and path_str:
            frames_log.append(path_str)
    return obs, cams


def _calibrate_table_plane(
    cams: Mapping[str, dict[str, Any]],
    perc: Any,
    geom: Any,
    params: Mapping[str, Any],
) -> tuple[Any | None, str]:
    p_cfg = params.get("perception", {})
    preferred = tuple(p_cfg.get("table_plane_cameras", ("base", "left_arm", "right_arm")))
    last_err = "no_rgbd_camera_with_depth"
    for cam_name in preferred:
        entry = cams.get(cam_name)
        if not entry or entry.get("depth") is None or entry.get("camera") is None:
            continue
        try:
            plane = perc.fit_tabletop_plane(entry["depth"], entry["camera"], params)
            if plane.broad_support or bool(p_cfg.get("allow_narrow_plane_support", False)):
                return plane, ""
            last_err = f"{cam_name}:narrow_plane_support"
        except Exception as exc:
            last_err = f"{cam_name}:{exc}"

    if bool(p_cfg.get("allow_rgb_only_fallback_plane", False)):
        fb = p_cfg.get("fallback_table_plane")
        if isinstance(fb, Mapping) and "origin" in fb and "normal" in fb:
            plane = perc.TablePlane(
                origin=np.asarray(fb["origin"], dtype=np.float64).reshape(3),
                normal=geom.unit_vec3(fb["normal"]),
                mad_m=0.0,
                inlier_fraction=1.0,
                span_major_m=1.0,
                span_minor_m=1.0,
                broad_support=True,
                camera="fallback",
                source="configured_rgb_only_fallback",
            )
            return plane, ""
    return None, last_err


def _segment_from_best_camera(
    cams: Mapping[str, dict[str, Any]],
    table_plane: Any,
    perc: Any,
    geom: Any,
    profile: Any,
    palm_se3s: tuple[np.ndarray, np.ndarray],
    openings: tuple[float, float],
    params: Mapping[str, Any],
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
) -> Any | None:
    p_cfg = params.get("perception", {})
    preferred = tuple(p_cfg.get("localize_cameras", ("base", "left_arm", "right_arm")))
    margin_px = float(p_cfg.get("self_mask_margin_px", 3.0))
    for cam_name in preferred:
        entry = cams.get(cam_name)
        if not entry or entry.get("camera") is None:
            continue
        cam = entry["camera"]
        rgb = entry["rgb"]
        polys: list[dict[str, Any]] = []
        for palm_se3, opening in zip(palm_se3s, openings):
            polys.extend(
                geom.project_self_mask_polygons(
                    profile,
                    opening,
                    palm_se3_in_base=palm_se3,
                    camera_to_base_se3=cam.camera_to_base,
                    k_mat=cam.k_mat,
                    distortion=cam.distortion,
                    distortion_model=cam.distortion_model,
                    image_hw=rgb.shape[:2],
                    margin_px=margin_px,
                )
            )
        fp = perc.segment_towel_on_table(
            rgb,
            entry.get("depth"),
            cam,
            table_plane,
            params,
            self_mask_polys=polys,
            workspace_xy=workspace_xy,
        )
        if fp is not None:
            return fp
    return None


def _update_wrist_hem_state(
    detector: Any,
    causal_state: Any,
    cams: Mapping[str, dict[str, Any]],
    palm_se3s: tuple[np.ndarray, np.ndarray],
    openings: tuple[float, float],
    ref_width: float | None,
) -> dict[str, Any]:
    left_entry = cams.get("left_arm") or {}
    right_entry = cams.get("right_arm") or {}
    meas = detector.detect_bimanual_hem(
        left_rgb=left_entry.get("rgb"),
        right_rgb=right_entry.get("rgb"),
        left_cam=left_entry.get("camera"),
        right_cam=right_entry.get("camera"),
        left_palm_se3=palm_se3s[0],
        right_palm_se3=palm_se3s[1],
        left_opening=openings[0],
        right_opening=openings[1],
        ref_slope=causal_state.slope_est,
        ref_width=ref_width,
        allow_close_approach_fallback=True,
    )
    causal_state.update(meas)
    return meas


def _apply_pbvs_hem_reanchor(
    nominal_left_base: np.ndarray,
    nominal_right_base: np.ndarray,
    causal_state: Any,
    table_plane: Any,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply bounded ``neon-v4-apex`` PBVS far-hem correction when visual lock is valid."""
    f2 = params.get("fold2", {})
    min_conf = float(f2.get("pbvs_min_confidence", 0.35))
    max_shift_m = float(f2.get("pbvs_max_correction_m", 0.030))
    dx_rel_l = float(f2.get("dx_rel_from_hem_l_m", -0.004037))
    dx_rel_r = float(f2.get("dx_rel_from_hem_r_m", -0.005126))

    if not causal_state.initialized or causal_state.x0_est is None or causal_state.confidence < min_conf:
        return nominal_left_base, nominal_right_base, {"applied": False, "reason": "low_confidence_or_uninitialized"}

    nom_2d = table_plane.base_to_table_2d(np.vstack([nominal_left_base, nominal_right_base]))
    h_nom = table_plane.height_above(np.vstack([nominal_left_base, nominal_right_base]))
    x0 = float(causal_state.x0_est)
    slope = float(causal_state.slope_est)

    y_l = float(nom_2d[0, 1])
    y_r = float(nom_2d[1, 1])
    if causal_state.y_mid_est is not None and causal_state.y_mid_update_count > 0:
        nom_ymid = 0.5 * (y_l + y_r)
        dy_shift = float(np.clip(float(causal_state.y_mid_est) - nom_ymid, -max_shift_m, max_shift_m))
        y_l += dy_shift
        y_r += dy_shift
    else:
        dy_shift = 0.0

    x_vis_l = x0 + slope * y_l + dx_rel_l
    x_vis_r = x0 + slope * y_r + dx_rel_r
    dx_l = float(np.clip(x_vis_l - float(nom_2d[0, 0]), -max_shift_m, max_shift_m))
    dx_r = float(np.clip(x_vis_r - float(nom_2d[1, 0]), -max_shift_m, max_shift_m))

    adj_2d = np.array(
        [[float(nom_2d[0, 0]) + dx_l, y_l], [float(nom_2d[1, 0]) + dx_r, y_r]],
        dtype=np.float64,
    )
    adj_l = table_plane.table_2d_to_base(adj_2d[0], height_m=float(h_nom[0]))
    adj_r = table_plane.table_2d_to_base(adj_2d[1], height_m=float(h_nom[1]))
    return adj_l, adj_r, {
        "applied": True,
        "dx_l_mm": round(dx_l * 1000.0, 2),
        "dx_r_mm": round(dx_r * 1000.0, 2),
        "dy_mid_mm": round(dy_shift * 1000.0, 2),
        "confidence": round(float(causal_state.confidence), 4),
    }


def _execute_pickup_with_retry(
    *,
    ctx: Any,
    evo: Any,
    plan: Any,
    profile: Any,
    table_plane: Any,
    perc: Any,
    geom: Any,
    traj: Any,
    params: Mapping[str, Any],
    workspace: Path | None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    use_sag: bool,
    has_impedance: bool,
    execute: bool,
    frames_log: list[str],
    obs_ids: list[str],
    trace: list[dict[str, Any]],
    stage_label: str,
) -> tuple[bool, str, Any]:
    """Execute (or dry-run preview) pickup + synchronized dual close + proof lift."""
    pk = params.get("pickup", {})
    max_retries = max(1, int(pk.get("max_retries", 2)))
    open_rad = profile.opening_fraction_to_joint_rad(float(pk.get("open_fraction", 0.72)))
    close_rad = profile.opening_fraction_to_joint_rad(float(pk.get("closed_fraction", 0.021097)))
    full_open_rad = profile.opening_fraction_to_joint_rad(float(pk.get("full_open_fraction", 1.0)))

    legs = traj.pickup_pinch_waypoints(plan, profile, table_plane, params)
    if not execute:
        ok = True
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": open_rad, "retain": False},
            f"{stage_label}_open",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": legs["approach_and_gather"],
                **({"sag_compensation": True} if use_sag else {}),
            },
            f"{stage_label}_approach_gather",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": close_rad, "retain": True},
            f"{stage_label}_close",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": legs["proof_lift"],
                **({"sag_compensation": True} if use_sag else {}),
            },
            f"{stage_label}_proof_lift",
            trace,
        )
        return ok, "" if ok else f"{stage_label}_preview_refused", plan

    cur_plan = plan
    for attempt in range(1, max_retries + 1):
        legs = traj.pickup_pinch_waypoints(cur_plan, profile, table_plane, params)
        evo.set_grip("both", open_rad, retain=False, preview=True)
        _, before_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
        _maybe_set_impedance(
            ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=params, trace=trace
        )
        evo.move_pair("base_link", legs["approach_and_gather"], sag_compensation=use_sag, preview=True)
        evo.set_grip("both", close_rad, retain=True, preview=True)
        _maybe_set_impedance(
            ctx, preset="stiff_carry", enabled=has_impedance, execute=True, params=params, trace=trace
        )
        evo.move_pair("base_link", legs["proof_lift"], sag_compensation=use_sag, preview=True)
        _, after_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)

        ver_cam_name = next(
            (c for c in ("base", "left_arm", "right_arm") if c in before_cams and c in after_cams and after_cams[c].get("camera") is not None),
            None,
        )
        if ver_cam_name is None:
            trace.append({"event": "proof_lift_unverifiable", "stage": stage_label, "attempt": attempt})
            return False, f"{stage_label}_proof_lift_no_calibrated_camera", cur_plan

        proof = perc.verify_proof_lift(
            before_rgb=before_cams[ver_cam_name]["rgb"],
            after_rgb=after_cams[ver_cam_name]["rgb"],
            before_depth=before_cams[ver_cam_name].get("depth"),
            after_depth=after_cams[ver_cam_name].get("depth"),
            camera=after_cams[ver_cam_name]["camera"],
            table_plane=table_plane,
            grasp_points_base=(cur_plan.left_grasp_base, cur_plan.right_grasp_base),
            params=params,
        )
        trace.append({"event": "proof_lift", "stage": stage_label, "attempt": attempt, **proof})
        if proof["ok"]:
            return True, "", cur_plan

        # Bounded self-recovery: release, re-observe, and re-plan pickup once before aborting.
        evo.set_grip("both", full_open_rad, retain=False, preview=True)
        if attempt < max_retries:
            status = ctx.value("evo_status")
            t_l, t_r, _, _ = _read_palm_poses(ctx, geom)
            openings = _read_gripper_openings(status, profile)
            _, retry_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
            fp_retry = _segment_from_best_camera(
                retry_cams, table_plane, perc, geom, profile, (t_l, t_r), openings, params, workspace_xy
            )
            if fp_retry is not None:
                cur_plan = traj.choose_fold_plan(fp_retry, cur_plan.fold_index, table_plane, params)

    return False, f"{stage_label}_proof_lift_failed_after_{max_retries}_attempts", cur_plan


def _execute_fold2_carry_align_release(
    *,
    ctx: Any,
    evo: Any,
    start_nip_l: np.ndarray,
    start_nip_r: np.ndarray,
    receive_nip_l: np.ndarray,
    receive_nip_r: np.ndarray,
    crease_line_2d: np.ndarray,
    travel_dir_base: np.ndarray,
    q_left: np.ndarray,
    q_right: np.ndarray,
    profile: Any,
    table_plane: Any,
    appearance: Any,
    perc: Any,
    geom: Any,
    traj: Any,
    params: Mapping[str, Any],
    workspace: Path | None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    use_sag: bool,
    has_impedance: bool,
    use_contact_stop: bool,
    execute: bool,
    initial_area_m2: float | None,
    expected_final_area_ratio: float,
    fixed_sim_joints: set[str],
    frames_log: list[str],
    obs_ids: list[str],
    trace: list[dict[str, Any]],
) -> tuple[bool, str, dict[str, Any]]:
    """Shared Fold-2 S0 carry -> PBVS wrist hem align -> S1 laydown -> dual release -> slide-out -> verify."""
    f2 = params.get("fold2", {})
    w_cfg = params.get("wrist_hem", {})
    release_open_rad = profile.opening_fraction_to_joint_rad(float(f2.get("release_open_fraction", 0.316456)))
    full_open_rad = profile.opening_fraction_to_joint_rad(float(f2.get("full_open_fraction", 1.0)))

    span_nom = float(np.linalg.norm(start_nip_l - start_nip_r))
    detector = perc.WristHemDetector(profile, appearance, table_plane, params) if appearance is not None else None
    causal = perc.CausalFeatureState(
        default_width_m=float(w_cfg.get("hem_width_nom_m", span_nom)),
        innov_gate_x_m=float(w_cfg.get("innov_gate_x_m", 0.015)),
        innov_gate_yaw_rad=math.radians(float(w_cfg.get("innov_gate_yaw_deg", 3.0))),
        hem_width_tol_m=float(w_cfg.get("hem_width_tol_m", 0.015)),
        y_mid_min_conf=float(w_cfg.get("y_mid_min_conf", 0.50)),
    )
    # Seed initial hem slope from live handoff/grasp hem vector.
    start_2d = table_plane.base_to_table_2d(np.vstack([start_nip_l, start_nip_r]))
    hem_vec = start_2d[0] - start_2d[1]
    handoff_yaw = math.atan2(float(hem_vec[0]), float(hem_vec[1]))
    causal.seed_yaw(handoff_yaw)

    s0_wps, apex_th = traj.second_fold_s0_carry_waypoints(
        start_nip_l, start_nip_r, q_left, q_right, crease_line_2d, profile, table_plane, params
    )
    apex_l_base = table_plane.table_2d_to_base(apex_th[0, :2], height_m=float(apex_th[0, 2]))
    apex_r_base = table_plane.table_2d_to_base(apex_th[1, :2], height_m=float(apex_th[1, 2]))

    contact_stop = (
        _build_contact_stop("left", table_plane.normal, params) if use_contact_stop else None
    )

    if not execute:
        s1_wps = traj.second_fold_s1_laydown_waypoints(
            apex_l_base, apex_r_base, receive_nip_l, receive_nip_r, q_left, q_right, profile, table_plane, params
        )
        end_h = float(f2.get("end_height_m", 0.016)) + float(f2.get("lower_z_offset_m", 0.00225))
        rel_l = table_plane.project_onto_plane(receive_nip_l) + end_h * table_plane.normal
        rel_r = table_plane.project_onto_plane(receive_nip_r) + end_h * table_plane.normal
        slide_wps, lift_wps = traj.fold2_withdraw_and_lift_waypoints(
            rel_l, rel_r, q_left, q_right, travel_dir_base, profile, table_plane, params
        )
        ok = True
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": s0_wps,
                **({"sag_compensation": True} if use_sag else {}),
            },
            "fold2_s0_carry",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": s1_wps,
                **({"sag_compensation": True} if use_sag else {}),
                **({"contact_stop": contact_stop} if contact_stop is not None else {}),
            },
            "fold2_s1_laydown",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": release_open_rad, "retain": False},
            "fold2_s2_partial_release",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "move_pair", "frame": "base_link", "waypoints": slide_wps},
            "fold2_s3_withdraw",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "move_pair", "frame": "base_link", "waypoints": lift_wps},
            "fold2_s4_lift",
            trace,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": full_open_rad, "retain": False},
            "fold2_s5_full_open",
            trace,
        )
        return ok, "" if ok else "fold2_preview_refused", {"causal_state": causal.to_dict(), "pbvs": {"applied": False}}

    # Live S0: carry to tensioned apex above the crease.
    _maybe_set_impedance(ctx, preset="stiff_carry", enabled=has_impedance, execute=True, params=params, trace=trace)
    evo.move_pair("base_link", s0_wps, sag_compensation=use_sag, preview=True)

    # Pre-lower rigid-wrist PBVS observation & causal far-hem re-anchoring.
    pbvs_info: dict[str, Any] = {"applied": False, "reason": "no_wrist_detector"}
    t_l_apex, t_r_apex, q_l_apex, q_r_apex = _read_palm_poses(ctx, geom)
    nip_l_meas = profile.nip_position_from_palm(t_l_apex[:3, 3], q_l_apex)
    nip_r_meas = profile.nip_position_from_palm(t_r_apex[:3, 3], q_r_apex)
    target_l, target_r = receive_nip_l, receive_nip_r

    if detector is not None:
        status_apex = ctx.value("evo_status")
        openings_apex = _read_gripper_openings(status_apex, profile)
        _, cams_apex = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
        meas_hem = _update_wrist_hem_state(
            detector, causal, cams_apex, (t_l_apex, t_r_apex), openings_apex, ref_width=span_nom
        )
        trace.append({"event": "fold2_pre_lower_hem_detect", "mode": meas_hem["mode"], "valid": meas_hem["valid"], "confidence": round(float(meas_hem["confidence"]), 4)})
        target_l, target_r, pbvs_info = _apply_pbvs_hem_reanchor(
            receive_nip_l, receive_nip_r, causal, table_plane, params
        )
        trace.append({"event": "fold2_pbvs_reanchor", **pbvs_info})

    # Live S1: PBVS-reanchored tensioned chord descent with CAD clearance floor & optional contact_stop.
    s1_wps = traj.second_fold_s1_laydown_waypoints(
        nip_l_meas, nip_r_meas, target_l, target_r, q_left, q_right, profile, table_plane, params
    )
    _maybe_set_impedance(ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=params, trace=trace)
    s1_res = evo.move_pair(
        "base_link",
        s1_wps,
        sag_compensation=use_sag,
        contact_stop=contact_stop,
        preview=True,
    )
    trace.append(
        {
            "event": "fold2_s1_complete",
            "action_id": s1_res.get("action_id"),
            "physical_stop_verified": s1_res.get("physical_stop_verified"),
        }
    )

    # Live S2: synchronized dual partial open (release_open_fraction ~ 0.316) to avoid corner drag.
    evo.set_grip("both", release_open_rad, retain=False, preview=True)

    # Live S3 & S4: horizontal slide-out (+27.9 mm) -> vertical lift clear (+40 mm).
    t_l_rel, t_r_rel, q_l_rel, q_r_rel = _read_palm_poses(ctx, geom)
    rel_nip_l = profile.nip_position_from_palm(t_l_rel[:3, 3], q_l_rel)
    rel_nip_r = profile.nip_position_from_palm(t_r_rel[:3, 3], q_r_rel)
    slide_wps, lift_wps = traj.fold2_withdraw_and_lift_waypoints(
        rel_nip_l, rel_nip_r, q_left, q_right, travel_dir_base, profile, table_plane, params
    )
    evo.move_pair("base_link", slide_wps, preview=True)
    evo.move_pair("base_link", lift_wps, preview=True)

    # Live S5: full open + optional configured park posture (skipping any fixed_sim_joints).
    evo.set_grip("both", full_open_rad, retain=False, preview=True)
    park_cfg = params.get("park", {})
    rest_targets = park_cfg.get("rest_targets")
    if bool(park_cfg.get("enabled", False)) and isinstance(rest_targets, Mapping) and rest_targets:
        filtered = {
            str(k): float(v)
            for k, v in rest_targets.items()
            if str(k) not in fixed_sim_joints
        }
        if filtered:
            evo.move_body(filtered, speed_scale=float(park_cfg.get("speed_scale", 0.5)), preview=True)

    # 2 consecutive post-withdrawal settled observations (TASK.md terminal criterion 3).
    settle_s = float(params.get("verification", {}).get("post_release_settle_s", 0.15))
    status_end = ctx.value("evo_status")
    t_l_end, t_r_end, _, _ = _read_palm_poses(ctx, geom)
    openings_end = _read_gripper_openings(status_end, profile)
    _, cams_final_1 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
    if settle_s > 0.0:
        time.sleep(min(settle_s, 1.0))
    _, cams_final_2 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)

    fp_1 = _segment_from_best_camera(
        cams_final_1, table_plane, perc, geom, profile, (t_l_end, t_r_end), openings_end, params, workspace_xy
    )
    fp_2 = _segment_from_best_camera(
        cams_final_2, table_plane, perc, geom, profile, (t_l_end, t_r_end), openings_end, params, workspace_xy
    )
    settled = perc.verify_settled_fold(fp_1, fp_2, initial_area_m2, expected_final_area_ratio, params)
    trace.append({"event": "fold2_terminal_verify", **settled})
    return (
        bool(settled["ok"]),
        str(settled.get("reason", "")),
        {
            "causal_state": causal.to_dict(),
            "pbvs": pbvs_info,
            "final_footprint": None if fp_2 is None else fp_2.to_dict(),
            "terminal_verification": settled,
        },
    )


def _write_trace(output_dir: Path | None, payload: Mapping[str, Any]) -> None:
    if output_dir is None:
        return
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def run_fold_towel(
    ctx: Any,
    parameters: dict[str, Any],
    *,
    execute: bool = False,
    workspace: Path | None = None,
    output_dir: Path | None = None,
    bundle: Any = None,
) -> Any:
    """RAX PolicyBundle entrypoint for OpenArm Evo v3 towel folding (full & fold2-only)."""
    del bundle
    geom = _load_bundle_module("geometry")
    perc = _load_bundle_module("perception")
    traj = _load_bundle_module("trajectories")
    evo_mod = _import_sdk("evo")
    evo = evo_mod.Evo(ctx)

    frames_log: list[str] = []
    obs_ids: list[str] = []
    trace: list[dict[str, Any]] = []

    mode = str(parameters.get("mode", "full_quarter_fold"))
    if mode not in ("full_quarter_fold", "fold2_only"):
        return _make_step_result(
            step="validate_parameters",
            ok=False,
            why=f"unsupported mode {mode!r}; expected 'full_quarter_fold' or 'fold2_only'",
            measured={"mode": mode},
        )

    active_profile_name = str(parameters.get("gripper_profile", "openarm_stock"))
    profiles = parameters.get("gripper_profiles", {})
    if active_profile_name not in profiles:
        return _make_step_result(
            step="validate_parameters",
            ok=False,
            why=f"unknown gripper_profile {active_profile_name!r}",
            measured={"available_profiles": sorted(profiles)},
        )
    profile = geom.OpenArmProfile.from_dict(active_profile_name, profiles[active_profile_name])

    # 1. Read fresh station capabilities, robot status, palm FK, and observation.
    caps = ctx.value("evo_capabilities")
    status = ctx.value("evo_status")
    fixed_sim_joints = {str(j) for j in caps.get("fixed_sim_joints", ())}
    if {"left_finger_joint1", "right_finger_joint1"} & fixed_sim_joints:
        return _make_step_result(
            step="station_check",
            ok=False,
            why="blocked_fixed_sim_gripper: finger_joint1 is configured as fixed/simulated",
            measured={"fixed_sim_joints": sorted(fixed_sim_joints)},
        )
    if execute:
        not_ready = _check_station_ready_for_motion(status)
        if not_ready is not None:
            return _make_step_result(
                step="station_check",
                ok=False,
                why=not_ready,
                measured={"execute": True, "mode": mode},
            )

    workspace_xy = _extract_workspace_xy(caps)
    has_impedance = _station_supports_tool(caps, "evo_set_impedance")
    has_micro = _station_supports_micro_dynamics(caps)
    dyn_cfg = parameters.get("dynamics", {})
    use_sag = bool(dyn_cfg.get("sag_compensation", True))
    use_contact_stop = bool(dyn_cfg.get("use_contact_stop", True)) and has_micro

    t_l0, t_r0, q_l0, q_r0 = _read_palm_poses(ctx, geom)
    openings0 = _read_gripper_openings(status, profile)
    _, cams0 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)

    # 2. Calibrate live tabletop plane in base_link (RGB-D plane fit, zero hardcoded height).
    table_plane, plane_err = _calibrate_table_plane(cams0, perc, geom, parameters)
    if table_plane is None:
        measured = {
            "mode": mode,
            "gripper_profile": active_profile_name,
            "plane_error": plane_err,
            "cameras_seen": sorted(cams0),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="calibrate_table_plane",
            ok=False,
            why=f"table_plane_calibration_failed:{plane_err}",
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )
    trace.append({"event": "table_plane_calibrated", **table_plane.to_dict()})

    # ------------------------------------------------------------------
    # Mode A: Stage-1 neon-v4-apex parity ("fold2_only")
    # ------------------------------------------------------------------
    if mode == "fold2_only":
        start_nip_l = profile.nip_position_from_palm(t_l0[:3, 3], q_l0)
        start_nip_r = profile.nip_position_from_palm(t_r0[:3, 3], q_r0)
        fp_scene = _segment_from_best_camera(
            cams0, table_plane, perc, geom, profile, (t_l0, t_r0), openings0, parameters, workspace_xy
        )
        left_cam_entry = cams0.get("left_arm") or {}
        right_cam_entry = cams0.get("right_arm") or {}
        appearance = perc.lock_cloth_appearance_from_wrists(
            left_cam_entry.get("rgb"),
            right_cam_entry.get("rgb"),
            left_cam_entry.get("camera"),
            right_cam_entry.get("camera"),
            t_l0,
            t_r0,
            openings0[0],
            openings0[1],
            profile,
            table_plane,
            parameters,
            left_depth=left_cam_entry.get("depth"),
            right_depth=right_cam_entry.get("depth"),
        )
        if appearance is None and fp_scene is not None:
            appearance = fp_scene.appearance

        # Determine Fold-2 receiving far hem & crease from live cloth geometry.
        start_2d = table_plane.base_to_table_2d(np.vstack([start_nip_l, start_nip_r]))
        hem_vec_2d = start_2d[0] - start_2d[1]
        hem_span = float(np.linalg.norm(hem_vec_2d))
        if hem_span < 0.05:
            return _make_step_result(
                step="fold2_handoff_check",
                ok=False,
                why="bimanual_handoff_span_too_narrow",
                measured={"hem_span_m": round(hem_span, 4)},
                frames=frames_log,
                observation_ids=obs_ids,
            )
        hem_dir_2d = hem_vec_2d / hem_span
        fwd_2d = np.array([hem_dir_2d[1], -hem_dir_2d[0]], dtype=np.float64)
        if fwd_2d[0] < 0.0:
            fwd_2d = -fwd_2d

        if fp_scene is not None:
            # Project far edge of segmented half-folded cloth along fwd_2d.
            corners_2d = table_plane.base_to_table_2d(
                np.vstack([fp_scene.corners_base["far_left"], fp_scene.corners_base["far_right"]])
            )
            far_proj = float(np.mean((corners_2d - start_2d.mean(axis=0)) @ fwd_2d))
            carry_dist_m = max(far_proj, float(parameters.get("fold2", {}).get("min_carry_distance_m", 0.16)))
        else:
            carry_dist_m = float(parameters.get("fold2", {}).get("nominal_carry_distance_m", 0.36))

        recv_2d = start_2d + carry_dist_m * fwd_2d[None, :]
        crease_mid = 0.5 * (start_2d.mean(axis=0) + recv_2d.mean(axis=0))
        crease_2d = np.vstack([crease_mid - 0.5 * hem_vec_2d, crease_mid + 0.5 * hem_vec_2d])
        recv_l_base = table_plane.table_2d_to_base(recv_2d[0], height_m=0.0)
        recv_r_base = table_plane.table_2d_to_base(recv_2d[1], height_m=0.0)
        u_hat, v_hat = table_plane.tangent_basis()
        travel_dir_base = geom.unit_vec3(fwd_2d[0] * u_hat + fwd_2d[1] * v_hat)

        ok_f2, why_f2, f2_details = _execute_fold2_carry_align_release(
            ctx=ctx,
            evo=evo,
            start_nip_l=start_nip_l,
            start_nip_r=start_nip_r,
            receive_nip_l=recv_l_base,
            receive_nip_r=recv_r_base,
            crease_line_2d=crease_2d,
            travel_dir_base=travel_dir_base,
            q_left=q_l0,
            q_right=q_r0,
            profile=profile,
            table_plane=table_plane,
            appearance=appearance,
            perc=perc,
            geom=geom,
            traj=traj,
            params=parameters,
            workspace=workspace,
            workspace_xy=workspace_xy,
            use_sag=use_sag,
            has_impedance=has_impedance,
            use_contact_stop=use_contact_stop,
            execute=execute,
            initial_area_m2=None if fp_scene is None else fp_scene.area_m2,
            expected_final_area_ratio=0.50,
            fixed_sim_joints=fixed_sim_joints,
            frames_log=frames_log,
            obs_ids=obs_ids,
            trace=trace,
        )
        measured = {
            "mode": mode,
            "execute": execute,
            "gripper_profile": active_profile_name,
            "table_plane": table_plane.to_dict(),
            "appearance": None if appearance is None else appearance.to_dict(),
            "carry_distance_m": round(carry_dist_m, 4),
            "trace_events": len(trace),
            **f2_details,
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="fold2_complete" if execute else "preview_complete",
            ok=ok_f2,
            why=why_f2,
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    # ------------------------------------------------------------------
    # Mode B: Full autonomous quarter-fold ("full_quarter_fold")
    # ------------------------------------------------------------------
    fp_init = _segment_from_best_camera(
        cams0, table_plane, perc, geom, profile, (t_l0, t_r0), openings0, parameters, workspace_xy
    )
    if fp_init is None:
        measured = {
            "mode": mode,
            "gripper_profile": active_profile_name,
            "table_plane": table_plane.to_dict(),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="localize_initial_towel",
            ok=False,
            why="initial_towel_not_detected_on_table",
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )
    trace.append({"event": "initial_towel_localized", **fp_init.to_dict()})

    # Plan Fold 1 along the long axis.
    plan1 = traj.choose_fold_plan(fp_init, 1, table_plane, parameters)
    ok_pk1, why_pk1, plan1 = _execute_pickup_with_retry(
        ctx=ctx,
        evo=evo,
        plan=plan1,
        profile=profile,
        table_plane=table_plane,
        perc=perc,
        geom=geom,
        traj=traj,
        params=parameters,
        workspace=workspace,
        workspace_xy=workspace_xy,
        use_sag=use_sag,
        has_impedance=has_impedance,
        execute=execute,
        frames_log=frames_log,
        obs_ids=obs_ids,
        trace=trace,
        stage_label="fold1_pickup",
    )
    if not ok_pk1:
        measured = {"mode": mode, "execute": execute, "initial_footprint": fp_init.to_dict(), "trace_events": len(trace)}
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="fold1_pickup",
            ok=False,
            why=why_pk1,
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    # Fold 1 hinge carry + compliant laydown + synchronized dual release + outward withdraw.
    pk_lift_h = float(parameters.get("pickup", {}).get("proof_lift_height_m", 0.055))
    if execute:
        t_l1, t_r1, q_l1, q_r1 = _read_palm_poses(ctx, geom)
        f1_start_l = profile.nip_position_from_palm(t_l1[:3, 3], q_l1)
        f1_start_r = profile.nip_position_from_palm(t_r1[:3, 3], q_r1)
    else:
        f1_start_l = plan1.left_grasp_base + pk_lift_h * table_plane.normal
        f1_start_r = plan1.right_grasp_base + pk_lift_h * table_plane.normal
        q_l1, q_r1 = plan1.left_quat_xyzw, plan1.right_quat_xyzw

    f1_carry_wps, f1_lower_wps = traj.first_fold_hinge_waypoints(
        f1_start_l, f1_start_r, q_l1, q_r1, plan1.crease_line_2d, profile, table_plane, parameters
    )
    f1_cfg = parameters.get("fold1", {})
    f1_release_rad = profile.opening_fraction_to_joint_rad(float(f1_cfg.get("release_open_fraction", 0.45)))
    f1_full_open_rad = profile.opening_fraction_to_joint_rad(float(f1_cfg.get("full_open_fraction", 1.0)))
    f1_contact_stop = _build_contact_stop("left", table_plane.normal, parameters) if use_contact_stop else None

    if not execute:
        f1_rel_h = float(f1_cfg.get("release_nip_height_m", 0.016)) + float(f1_cfg.get("lower_z_offset_m", 0.0015))
        f1_rel_l = plan1.left_receive_base + f1_rel_h * table_plane.normal
        f1_rel_r = plan1.right_receive_base + f1_rel_h * table_plane.normal
        f1_slide_wps, f1_lift_wps = traj.fold1_withdraw_and_lift_waypoints(
            f1_rel_l, f1_rel_r, q_l1, q_r1, plan1.travel_dir_base, profile, table_plane, parameters
        )
        ok_p = True
        ok_p &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": f1_carry_wps,
                **({"sag_compensation": True} if use_sag else {}),
            },
            "fold1_carry",
            trace,
        )
        ok_p &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": f1_lower_wps,
                **({"sag_compensation": True} if use_sag else {}),
                **({"contact_stop": f1_contact_stop} if f1_contact_stop is not None else {}),
            },
            "fold1_lower",
            trace,
        )
        ok_p &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": f1_release_rad, "retain": False},
            "fold1_release",
            trace,
        )
        ok_p &= _preview_action(
            ctx,
            {"kind": "move_pair", "frame": "base_link", "waypoints": f1_slide_wps},
            "fold1_withdraw",
            trace,
        )
        ok_p &= _preview_action(
            ctx,
            {"kind": "move_pair", "frame": "base_link", "waypoints": f1_lift_wps},
            "fold1_lift",
            trace,
        )
        measured = {
            "mode": mode,
            "execute": False,
            "gripper_profile": active_profile_name,
            "table_plane": table_plane.to_dict(),
            "initial_footprint": fp_init.to_dict(),
            "fold1_direction": plan1.direction_name,
            "fold1_carry_waypoints": len(f1_carry_wps),
            "trace_events": len(trace),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="preview_complete",
            ok=ok_p,
            why="" if ok_p else "fold1_preview_refused",
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    # Execute Fold 1 live.
    _maybe_set_impedance(ctx, preset="stiff_carry", enabled=has_impedance, execute=True, params=parameters, trace=trace)
    evo.move_pair("base_link", f1_carry_wps, sag_compensation=use_sag, preview=True)
    _maybe_set_impedance(ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=parameters, trace=trace)
    evo.move_pair("base_link", f1_lower_wps, sag_compensation=use_sag, contact_stop=f1_contact_stop, preview=True)
    evo.set_grip("both", f1_release_rad, retain=False, preview=True)

    t_l1r, t_r1r, q_l1r, q_r1r = _read_palm_poses(ctx, geom)
    f1_slide_wps, f1_lift_wps = traj.fold1_withdraw_and_lift_waypoints(
        profile.nip_position_from_palm(t_l1r[:3, 3], q_l1r),
        profile.nip_position_from_palm(t_r1r[:3, 3], q_r1r),
        q_l1,
        q_r1,
        plan1.travel_dir_base,
        profile,
        table_plane,
        parameters,
    )
    evo.move_pair("base_link", f1_slide_wps, preview=True)
    evo.move_pair("base_link", f1_lift_wps, preview=True)
    evo.set_grip("both", f1_full_open_rad, retain=False, preview=True)

    # Verify Fold 1 half-fold (~50% area) and localize for Fold 2.
    status_mid = ctx.value("evo_status")
    t_lm, t_rm, _, _ = _read_palm_poses(ctx, geom)
    openings_mid = _read_gripper_openings(status_mid, profile)
    _, cams_mid_1 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
    _, cams_mid_2 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids)
    fp_mid_1 = _segment_from_best_camera(
        cams_mid_1, table_plane, perc, geom, profile, (t_lm, t_rm), openings_mid, parameters, workspace_xy
    )
    fp_mid_2 = _segment_from_best_camera(
        cams_mid_2, table_plane, perc, geom, profile, (t_lm, t_rm), openings_mid, parameters, workspace_xy
    )
    mid_ver = perc.verify_settled_fold(fp_mid_1, fp_mid_2, fp_init.area_m2, 0.50, parameters)
    trace.append({"event": "fold1_half_fold_verify", **mid_ver})
    if fp_mid_2 is None or not mid_ver["ok"]:
        measured = {
            "mode": mode,
            "execute": True,
            "initial_footprint": fp_init.to_dict(),
            "mid_footprint": None if fp_mid_2 is None else fp_mid_2.to_dict(),
            "fold1_verification": mid_ver,
            "trace_events": len(trace),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="fold1_verify",
            ok=False,
            why=f"fold1_verification_failed:{mid_ver.get('reason', 'unknown')}",
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    # Plan & execute Fold 2 perpendicular to Fold 1.
    plan2 = traj.choose_fold_plan(
        fp_mid_2, 2, table_plane, parameters, previous_travel_dir_base=plan1.travel_dir_base
    )
    ok_pk2, why_pk2, plan2 = _execute_pickup_with_retry(
        ctx=ctx,
        evo=evo,
        plan=plan2,
        profile=profile,
        table_plane=table_plane,
        perc=perc,
        geom=geom,
        traj=traj,
        params=parameters,
        workspace=workspace,
        workspace_xy=workspace_xy,
        use_sag=use_sag,
        has_impedance=has_impedance,
        execute=True,
        frames_log=frames_log,
        obs_ids=obs_ids,
        trace=trace,
        stage_label="fold2_pickup",
    )
    if not ok_pk2:
        measured = {
            "mode": mode,
            "execute": True,
            "initial_footprint": fp_init.to_dict(),
            "mid_footprint": fp_mid_2.to_dict(),
            "trace_events": len(trace),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="fold2_pickup",
            ok=False,
            why=why_pk2,
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    t_l2, t_r2, q_l2, q_r2 = _read_palm_poses(ctx, geom)
    f2_start_l = profile.nip_position_from_palm(t_l2[:3, 3], q_l2)
    f2_start_r = profile.nip_position_from_palm(t_r2[:3, 3], q_r2)

    ok_f2, why_f2, f2_details = _execute_fold2_carry_align_release(
        ctx=ctx,
        evo=evo,
        start_nip_l=f2_start_l,
        start_nip_r=f2_start_r,
        receive_nip_l=plan2.left_receive_base,
        receive_nip_r=plan2.right_receive_base,
        crease_line_2d=plan2.crease_line_2d,
        travel_dir_base=plan2.travel_dir_base,
        q_left=q_l2,
        q_right=q_r2,
        profile=profile,
        table_plane=table_plane,
        appearance=fp_mid_2.appearance,
        perc=perc,
        geom=geom,
        traj=traj,
        params=parameters,
        workspace=workspace,
        workspace_xy=workspace_xy,
        use_sag=use_sag,
        has_impedance=has_impedance,
        use_contact_stop=use_contact_stop,
        execute=True,
        initial_area_m2=fp_init.area_m2,
        expected_final_area_ratio=0.25,
        fixed_sim_joints=fixed_sim_joints,
        frames_log=frames_log,
        obs_ids=obs_ids,
        trace=trace,
    )

    measured = {
        "mode": mode,
        "execute": True,
        "gripper_profile": active_profile_name,
        "table_plane": table_plane.to_dict(),
        "initial_footprint": fp_init.to_dict(),
        "mid_footprint": fp_mid_2.to_dict(),
        "fold1_verification": mid_ver,
        "fold1_direction": plan1.direction_name,
        "fold2_direction": plan2.direction_name,
        "trace_events": len(trace),
        **f2_details,
    }
    _write_trace(output_dir, {"measured": measured, "trace": trace})
    return _make_step_result(
        step="quarter_fold_complete",
        ok=ok_f2,
        why=why_f2,
        measured=measured,
        frames=frames_log,
        observation_ids=obs_ids,
    )
