"""Unified OpenArm towel-fold Pixel-Code-Policy bundle for Evo v3.

Supports three execution modes inside a single ``rax.policy-bundle/1`` bundle
controlled via ``parameters["mode"]``:
- ``"full_quarter_fold"`` (default): tabletop plane calibration -> zero-SAM
  RGB-D/Lab towel localization -> optional near-hem reach-centering pre-pull ->
  Fold 1 (edge pickup + proof lift + hinge carry + compliant laydown +
  synchronized dual release + outward withdrawal + half-fold verification) ->
  Fold 2 (re-localization + edge pickup + proof lift + S0 tensioned carry +
  pre-lower rigid-wrist PBVS far-hem re-anchoring + S1 tensioned chord descent
  + synchronized dual partial release + slide-out + lift + 2-frame settled
  quarter-fold verification).
- ``"fold1_only"``: tabletop plane calibration -> localization -> optional
  pre-pull -> Fold 1 -> half-fold verification (and optional park) without
  continuing into Fold 2.
- ``"fold2_only"``: Stage-1 ``neon-v4-apex`` parity starting directly from an
  already-grasped Fold-2 hem (RGB-D handoff check -> S0 tensioned
  carry -> rigid-wrist PBVS alignment -> S1 laydown -> synchronized dual release
  -> slide-out -> lift -> 2-frame settled verification).

Runs 100% on CPU (Jetson Orin safe; zero SAM 3.1 dependency), strictly through
the RAX MCP ``Context`` interface, respecting ``execute=False`` (dry-run preview
only) vs ``execute=True`` (live motion).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace as dc_replace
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


def _check_gripper_model(
    ctx: Any,
    profile: Any,
    geom: Any,
    *,
    tol_m: float = 0.005,
    params: Mapping[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> str | None:
    """Confirm both pad offsets and jaw travel against Evo's assembled URDF via read-only FK."""
    sides = ("left", "right")
    links = [f"{arm}_palm" for arm in sides]
    links.extend(f"{arm}_{jaw}_finger_pad" for arm in sides for jaw in sides)
    atol = max(float(tol_m), 1e-6)
    tr = trace if trace is not None else []
    for angle, travel in ((profile.joint_closed_rad, 0.0), (profile.joint_open_rad, profile.slide_travel_m)):
        joints = {f"{arm}_finger_joint1": angle for arm in sides}
        try:
            poses = _call_with_busy_retry(
                lambda j=joints: ctx.value("evo_fk", links=links, joints=j),
                params,
                "gripper_model_fk",
                tr,
            )["poses"]
            for arm in sides:
                palm = geom.pose_to_se3(poses[f"{arm}_palm"])
                for jaw, shift in (("left", travel), ("right", -travel)):
                    pad = geom.pose_to_se3(poses[f"{arm}_{jaw}_finger_pad"])
                    actual = palm[:3, :3].T @ (pad[:3, 3] - palm[:3, 3])
                    expected = profile.nip_in_palm_m + np.array([0.0, shift, 0.0])
                    if not np.allclose(actual, expected, rtol=0, atol=atol):
                        return f"gripper_geometry_mismatch:{arm}:{jaw}"
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            return f"gripper_geometry_unavailable:{exc}"
    return None


def _check_dynamics(
    ctx: Any,
    caps: Mapping[str, Any],
    *,
    sag: bool,
    contact: bool,
    strict: bool = False,
    params: Mapping[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> tuple[bool, bool, str | None]:
    """Probe live micro-dynamics; degrade gracefully in bring-up unless ``strict`` is True."""
    if not (sag or contact):
        return False, False, None

    sag_err: str | None = None
    contact_err: str | None = None
    tr = trace if trace is not None else []
    if not _station_supports_tool(caps, "evo_dynamics"):
        if sag:
            sag_err = "micro_dynamics_unavailable"
        if contact:
            contact_err = "micro_dynamics_unavailable"
    else:
        for side in ("left", "right") if sag else ("left",):
            max_attempts = 3 if (contact and side == "left") else 1
            side_contact_err: str | None = None
            for attempt in range(max_attempts):
                try:
                    estimate = _call_with_busy_retry(
                        lambda s=side: ctx.value("evo_dynamics", side=s),
                        params,
                        f"evo_dynamics_{side}",
                        tr,
                    ).get("micro_dynamics")
                except RuntimeError as exc:
                    err = f"micro_dynamics_query_failed:{side}:{exc}"
                    if sag and sag_err is None:
                        sag_err = err
                    if contact and side == "left":
                        side_contact_err = err
                    break
                if not isinstance(estimate, Mapping) or "error" in estimate:
                    err = f"micro_dynamics_unavailable:{side}"
                    if sag and sag_err is None:
                        sag_err = err
                    if contact and side == "left":
                        side_contact_err = err
                    break
                if sag and sag_err is None:
                    prediction = estimate.get("sag_q50_rad")
                    if not isinstance(prediction, list) or len(prediction) != 7 or not all(
                        isinstance(v, (float, int)) and math.isfinite(v) for v in prediction
                    ):
                        sag_err = f"sag_prediction_unavailable:{side}"
                side_contact_err = None
                if contact and side == "left":
                    for key in ("normal_force_n", "normal_force_z"):
                        value = estimate.get(key)
                        if not isinstance(value, (float, int)) or not math.isfinite(value):
                            side_contact_err = f"contact_estimate_unavailable:{side}"
                            break
                if side_contact_err is None:
                    break
                if attempt + 1 < max_attempts:
                    time.sleep(0.05)
            if contact and side == "left" and side_contact_err is not None:
                contact_err = side_contact_err

    eff_sag = sag and (sag_err is None)
    eff_contact = contact and (contact_err is None)
    if trace is not None:
        trace.append(
            {
                "event": "dynamics_check",
                "strict": strict,
                "requested_sag": sag,
                "requested_contact": contact,
                "effective_sag": eff_sag,
                "effective_contact": eff_contact,
                "sag_error": sag_err or "",
                "contact_error": contact_err or "",
            }
        )
        if not strict:
            if sag and not eff_sag:
                trace.append({"event": "dynamics_degraded", "disabled": "sag_compensation", "reason": sag_err or ""})
            if contact and not eff_contact:
                trace.append({"event": "dynamics_degraded", "disabled": "use_contact_stop", "reason": contact_err or ""})

    if strict:
        return eff_sag, eff_contact, sag_err or contact_err
    return eff_sag, eff_contact, None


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
            _call_with_busy_retry(
                lambda s=side: ctx.value("evo_set_impedance", side=s, preset=preset, valid_for_s=valid_for_s),
                params,
                f"set_impedance_{side}",
                trace,
            )
            trace.append({"event": "set_impedance", "side": side, "preset": preset})
        except Exception as exc:
            trace.append({"event": "set_impedance_skipped", "side": side, "preset": preset, "reason": str(exc)})


def _extract_joint_velocity_limits(caps: Mapping[str, Any]) -> dict[str, float]:
    """Read live per-joint velocity caps (rad/s) from ``evo_capabilities``."""
    raw = caps.get("joint_limits")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for name, spec in raw.items():
        if isinstance(spec, Mapping):
            vel = spec.get("velocity")
            if isinstance(vel, (int, float)) and math.isfinite(float(vel)) and float(vel) > 0.0:
                out[str(name)] = float(vel)
    return out


def _effective_speed_scale(
    requested_scale: float,
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
) -> float:
    """Avoid over-throttling moves on stations already capped in supervised mode."""
    scale = float(np.clip(requested_scale, 0.05, 1.0))
    arm_vels = [
        v for k, v in joint_vel_limits.items()
        if k.startswith(("left_joint", "right_joint")) and v > 0.0
    ]
    if not arm_vels:
        return scale
    min_arm_vel = min(arm_vels)
    min_eff = float(params.get("dynamics", {}).get("min_effective_arm_velocity_rad_s", 0.12))
    if min_eff > 0.0:
        scale = max(scale, min(1.0, min_eff / min_arm_vel))
    return float(np.clip(scale, 0.05, 1.0))


def _scale_pair_waypoints(
    waypoints: list[dict[str, Any]],
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Adjust waypoint ``speed_scale`` entries for live station velocity limits."""
    scaled: list[dict[str, Any]] = []
    for wp in waypoints:
        item = dict(wp)
        if "speed_scale" in item and item["speed_scale"] is not None:
            item["speed_scale"] = round(
                _effective_speed_scale(float(item["speed_scale"]), joint_vel_limits, params),
                3,
            )
        scaled.append(item)
    return scaled


def _grip_wait_timeout_s(joint_vel_limits: Mapping[str, float]) -> float:
    """Compute a stop-verification wait timeout compatible with supervised finger speeds."""
    finger_vels = [
        v for k, v in joint_vel_limits.items()
        if "finger" in k and v > 0.0
    ]
    if not finger_vels:
        return 25.0
    return float(np.clip(1.2 / min(finger_vels) + 15.0, 25.0, 60.0))


def _is_horizon_refusal(reason: str) -> bool:
    return "preparation horizon" in reason.lower()


def _is_model_busy_refusal(reason: str) -> bool:
    low = reason.lower()
    if "model busy during control tick" not in low:
        return False
    # Only retry explicit pre-dispatch refusals — never retry ambiguous/dispatched outcomes.
    if any(tok in low for tok in ("accepted", "timeout", "cancelled", "action_id")):
        return False
    return True


def _is_rate_limit_refusal(reason: str) -> bool:
    low = reason.lower()
    return "path acceleration limit" in low or "path velocity limit" in low


def _is_ik_refusal(reason: str) -> bool:
    return "ik target unreachable" in reason.lower()


def _is_self_collision_refusal(reason: str) -> bool:
    return "self collision" in reason.lower().replace("-", " ")


def _is_approach_geometry_refusal(reason: str) -> bool:
    return _is_ik_refusal(reason) or _is_self_collision_refusal(reason)


def _is_tier3_laydown_error(error: str) -> bool:
    """Tier-3 hardware/safety stop conditions that MUST never be bypassed in bring-up."""
    return error.startswith("laydown_interrupted:") or error == "robot_feedback_not_fresh"


def _call_with_busy_retry(
    fn: Any,
    params: Mapping[str, Any] | None,
    label: str,
    trace: list[dict[str, Any]],
) -> Any:
    """Retry transient pre-dispatch ``model busy during control tick`` refusals with bounded backoff."""
    raw_delays = (params or {}).get("dynamics", {}).get("model_busy_backoff_s", (0.05, 0.08, 0.12, 0.15))
    delays = [float(d) for d in raw_delays if isinstance(d, (int, float)) and float(d) >= 0.0]
    attempt = 0
    while True:
        try:
            return fn()
        except RuntimeError as exc:
            # Never retry an already-dispatched EvoActionFailed (carries .result) or non-busy error.
            if hasattr(exc, "result") or not _is_model_busy_refusal(str(exc)) or attempt >= len(delays):
                raise
            delay = delays[attempt]
            attempt += 1
            trace.append({"event": "model_busy_retry", "label": label, "attempt": attempt, "delay_s": round(delay, 4)})
            if delay > 0.0:
                time.sleep(delay)


def _read_status_busy_safe(
    ctx: Any,
    params: Mapping[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
    label: str = "evo_status",
) -> dict[str, Any]:
    return _call_with_busy_retry(
        lambda: ctx.value("evo_status"),
        params,
        label,
        trace if trace is not None else [],
    )


def _execute_set_grip(
    evo: Any,
    side: str,
    position_rad: float,
    *,
    retain: bool,
    wait_timeout_s: float,
    params: Mapping[str, Any],
    label: str,
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    return _call_with_busy_retry(
        lambda: evo.set_grip(side, position_rad, retain=retain, preview=False, wait_timeout_s=wait_timeout_s),
        params,
        label,
        trace,
    )


def _split_body_move_segments(
    cur_positions: Mapping[str, Any],
    targets: Mapping[str, float],
    joint_vel_limits: Mapping[str, float],
    speed_scale: float,
    max_horizon_s: float,
) -> list[dict[str, float]]:
    """Subdivide a large joint-space move so each segment fits inside Evo's preparation horizon."""
    max_dur = 0.0
    for joint, goal in targets.items():
        cur = cur_positions.get(joint)
        vel = joint_vel_limits.get(joint, 0.0)
        if isinstance(cur, (int, float)) and math.isfinite(float(cur)) and vel > 0.0:
            max_dur = max(max_dur, abs(float(goal) - float(cur)) / (vel * max(speed_scale, 0.05)))
    ramp_margin_s = 1.5
    if max_dur + ramp_margin_s <= max_horizon_s:
        return [dict(targets)]
    n_segs = max(2, int(math.ceil((max_dur + ramp_margin_s) / max(max_horizon_s - ramp_margin_s, 5.0))))
    segments: list[dict[str, float]] = []
    for step_idx in range(1, n_segs + 1):
        frac = float(step_idx) / float(n_segs)
        seg: dict[str, float] = {}
        for joint, goal in targets.items():
            cur = cur_positions.get(joint)
            if isinstance(cur, (int, float)) and math.isfinite(float(cur)):
                seg[joint] = round(float(cur) + frac * (float(goal) - float(cur)), 5)
            else:
                seg[joint] = float(goal)
        segments.append(seg)
    return segments


def _preview_action_detailed(
    ctx: Any,
    action: dict[str, Any],
    label: str,
    trace: list[dict[str, Any]],
    params: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    duration_s = None
    try:
        resp = _call_with_busy_retry(
            lambda: ctx.value("evo_preview", action=action),
            params,
            f"{label}_preview",
            trace,
        )
        ok = bool(resp.get("valid") is True)
        reason = str(resp.get("reason", ""))
        duration_s = resp.get("duration_s")
    except RuntimeError as exc:
        ok = False
        reason = str(exc)
    trace.append(
        {
            "event": "preview",
            "label": label,
            "kind": action.get("kind"),
            "valid": ok,
            "reason": reason,
            **({"duration_s": duration_s} if duration_s is not None else {}),
        }
    )
    return ok, reason


def _preview_action(
    ctx: Any,
    action: dict[str, Any],
    label: str,
    trace: list[dict[str, Any]],
    params: Mapping[str, Any] | None = None,
) -> bool:
    ok, _ = _preview_action_detailed(ctx, action, label, trace, params=params)
    return ok


def _execute_move_body_horizon_safe(
    ctx: Any,
    evo: Any,
    targets: Mapping[str, float],
    *,
    speed_scale: float,
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
    label: str,
    trace: list[dict[str, Any]],
    _depth: int = 0,
) -> dict[str, Any]:
    """Execute ``evo_move_body`` with busy retry, rate-limit slowdown, and horizon chunking."""
    dyn = params.get("dynamics", {})
    eff_scale = (
        _effective_speed_scale(speed_scale, joint_vel_limits, params)
        if _depth == 0
        else float(np.clip(speed_scale, 0.05, 1.0))
    )
    max_horizon_s = float(dyn.get("max_action_horizon_s", 22.0))
    max_retries = int(np.clip(dyn.get("rate_limit_max_retries", 4), 1, 6))
    status = _read_status_busy_safe(ctx, params, trace, f"{label}_status")
    cur_pos = (status.get("state") or {}).get("positions") or {}
    chunks = (
        _split_body_move_segments(cur_pos, targets, joint_vel_limits, eff_scale, max_horizon_s)
        if _depth == 0
        else [dict(targets)]
    )
    last_res: dict[str, Any] = {}
    for seg_idx, chunk in enumerate(chunks):
        seg_label = label if len(chunks) == 1 else f"{label}_seg{seg_idx}"
        try:
            last_res = _call_with_busy_retry(
                lambda c=chunk: evo.move_body(c, speed_scale=eff_scale, preview=False, wait_timeout_s=45),
                params,
                seg_label,
                trace,
            )
            continue
        except RuntimeError as exc:
            if hasattr(exc, "result"):
                raise
            reason = str(exc)
            if _is_rate_limit_refusal(reason) and _depth < max_retries:
                factor = float(np.clip(dyn.get("rate_limit_speed_factor", 0.65), 0.25, 0.9))
                min_scale = float(np.clip(dyn.get("rate_limit_min_speed_scale", 0.15), 0.05, 0.5))
                slower_scale = round(max(min_scale, eff_scale * factor), 3)
                if slower_scale < eff_scale - 1e-4:
                    trace.append(
                        {
                            "event": "rate_limit_slowdown",
                            "kind": "move_body",
                            "label": seg_label,
                            "depth": _depth + 1,
                            "speed_scale": slower_scale,
                        }
                    )
                    last_res = _execute_move_body_horizon_safe(
                        ctx,
                        evo,
                        chunk,
                        speed_scale=slower_scale,
                        joint_vel_limits=joint_vel_limits,
                        params=params,
                        label=f"{seg_label}_slow",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    continue
            if _is_horizon_refusal(reason) and _depth < 3:
                cur_now = ((_read_status_busy_safe(ctx, params, trace, f"{seg_label}_split_status").get("state") or {}).get("positions")) or {}
                half = {
                    j: round(0.5 * (float(cur_now[j]) + float(v)), 5)
                    if isinstance(cur_now.get(j), (int, float))
                    else float(v)
                    for j, v in chunk.items()
                }
                trace.append({"event": "horizon_split", "kind": "move_body", "label": seg_label, "depth": _depth + 1})
                _execute_move_body_horizon_safe(
                    ctx,
                    evo,
                    half,
                    speed_scale=eff_scale,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    label=f"{seg_label}_a",
                    trace=trace,
                    _depth=_depth + 1,
                )
                last_res = _execute_move_body_horizon_safe(
                    ctx,
                    evo,
                    chunk,
                    speed_scale=eff_scale,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    label=f"{seg_label}_b",
                    trace=trace,
                    _depth=_depth + 1,
                )
                continue
            raise
    return last_res


def _slow_down_pair_waypoints(
    waypoints: list[dict[str, Any]],
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Reduce speed_scale (or increase explicit duration_s) on rate-limit refusals."""
    dyn = (params or {}).get("dynamics", {})
    factor = float(np.clip(dyn.get("rate_limit_speed_factor", 0.65), 0.25, 0.9))
    min_scale = float(np.clip(dyn.get("rate_limit_min_speed_scale", 0.15), 0.05, 0.5))
    max_dur = float(np.clip(dyn.get("max_action_horizon_s", 22.0), 5.0, 29.0))
    slower: list[dict[str, Any]] = []
    for wp in waypoints:
        item = dict(wp)
        if "duration_s" in item and isinstance(item["duration_s"], (int, float)):
            item["duration_s"] = round(min(max_dur, float(item["duration_s"]) / factor), 3)
        else:
            cur_s = float(item.get("speed_scale", 1.0))
            item["speed_scale"] = round(max(min_scale, cur_s * factor), 3)
        slower.append(item)
    return slower


def _execute_move_pair_horizon_safe(
    ctx: Any,
    evo: Any,
    waypoints: list[dict[str, Any]],
    *,
    geom: Any,
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
    sag_compensation: bool = False,
    contact_stop: dict[str, Any] | None = None,
    label: str = "move_pair",
    trace: list[dict[str, Any]],
    _depth: int = 0,
) -> dict[str, Any]:
    """Execute ``evo_move_pair`` with busy retry, rate-limit backoff/splitting, and horizon splitting."""
    wps = _scale_pair_waypoints(waypoints, joint_vel_limits, params) if _depth == 0 else list(waypoints)
    try:
        return _call_with_busy_retry(
            lambda: evo.move_pair(
                "base_link",
                wps,
                sag_compensation=sag_compensation,
                contact_stop=contact_stop,
                preview=False,
                wait_timeout_s=45,
            ),
            params,
            label,
            trace,
        )
    except RuntimeError as exc:
        if hasattr(exc, "result"):
            raise
        reason = str(exc)
        max_retries = int(np.clip(params.get("dynamics", {}).get("rate_limit_max_retries", 4), 1, 6))
        if _is_rate_limit_refusal(reason) and _depth < max_retries:
            if len(wps) > 1:
                mid = len(wps) // 2
                trace.append(
                    {
                        "event": "rate_limit_split",
                        "kind": "move_pair",
                        "label": label,
                        "depth": _depth + 1,
                        "split": [mid, len(wps) - mid],
                    }
                )
                _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    wps[:mid],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=None,
                    label=f"{label}_r1",
                    trace=trace,
                    _depth=_depth + 1,
                )
                return _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    wps[mid:],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=contact_stop,
                    label=f"{label}_r2",
                    trace=trace,
                    _depth=_depth + 1,
                )
            slower_wps = _slow_down_pair_waypoints(wps, params)
            if slower_wps != wps:
                trace.append(
                    {
                        "event": "rate_limit_slowdown",
                        "kind": "move_pair",
                        "label": label,
                        "depth": _depth + 1,
                        "speed_scale": slower_wps[0].get("speed_scale"),
                        "duration_s": slower_wps[0].get("duration_s"),
                    }
                )
                return _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    slower_wps,
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=contact_stop,
                    label=f"{label}_slow",
                    trace=trace,
                    _depth=_depth + 1,
                )
        if _is_horizon_refusal(reason) and _depth < max_retries:
            if len(wps) > 1:
                mid = len(wps) // 2
                trace.append(
                    {
                        "event": "horizon_split",
                        "kind": "move_pair",
                        "label": label,
                        "depth": _depth + 1,
                        "split": [mid, len(wps) - mid],
                    }
                )
                _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    wps[:mid],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=None,
                    label=f"{label}_p1",
                    trace=trace,
                    _depth=_depth + 1,
                )
                return _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    wps[mid:],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=contact_stop,
                    label=f"{label}_p2",
                    trace=trace,
                    _depth=_depth + 1,
                )
            if _depth < 3:
                t_l, t_r, q_l, q_r = _read_palm_poses(ctx, geom, params=params, trace=trace)
                cur_mid = 0.5 * (t_l[:3, 3] + t_r[:3, 3])
                cur_sep = t_l[:3, 3] - t_r[:3, 3]
                goal = wps[0]
                mid_wp = dict(goal)
                mid_wp["midpoint"] = [
                    round(float(v), 5) for v in (0.5 * (cur_mid + np.asarray(goal["midpoint"], dtype=np.float64)))
                ]
                mid_wp["separation"] = [
                    round(float(v), 5) for v in (0.5 * (cur_sep + np.asarray(goal["separation"], dtype=np.float64)))
                ]
                mid_wp["left_quaternion_xyzw"] = [
                    round(float(v), 6) for v in geom.slerp_xyzw(q_l, goal["left_quaternion_xyzw"], 0.5)
                ]
                mid_wp["right_quaternion_xyzw"] = [
                    round(float(v), 6) for v in geom.slerp_xyzw(q_r, goal["right_quaternion_xyzw"], 0.5)
                ]
                trace.append(
                    {
                        "event": "horizon_bisect_single",
                        "kind": "move_pair",
                        "label": label,
                        "depth": _depth + 1,
                    }
                )
                _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    [mid_wp],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=None,
                    label=f"{label}_h1",
                    trace=trace,
                    _depth=_depth + 1,
                )
                return _execute_move_pair_horizon_safe(
                    ctx,
                    evo,
                    [goal],
                    geom=geom,
                    joint_vel_limits=joint_vel_limits,
                    params=params,
                    sag_compensation=sag_compensation,
                    contact_stop=contact_stop,
                    label=f"{label}_h2",
                    trace=trace,
                    _depth=_depth + 1,
                )
        raise


def _solve_waypoint_arm_joints(
    ctx: Any,
    wp: Mapping[str, Any],
    fixed_sim_joints: set[str],
    params: Mapping[str, Any],
    label: str,
    trace: list[dict[str, Any]],
) -> tuple[dict[str, float] | None, str, dict[str, Any]]:
    """Solve arm joint targets for one ``evo_move_pair`` waypoint via read-only ``evo_ik``."""
    mid = np.asarray(wp["midpoint"], dtype=np.float64).reshape(3)
    sep = np.asarray(wp["separation"], dtype=np.float64).reshape(3)
    left_pose = {
        "position": [round(float(v), 5) for v in (mid + 0.5 * sep)],
        "quaternion_xyzw": [float(v) for v in wp["left_quaternion_xyzw"]],
    }
    right_pose = {
        "position": [round(float(v), 5) for v in (mid - 0.5 * sep)],
        "quaternion_xyzw": [float(v) for v in wp["right_quaternion_xyzw"]],
    }
    try:
        resp = _call_with_busy_retry(
            lambda: ctx.value("evo_ik", frame="base_link", left=left_pose, right=right_pose),
            params,
            label,
            trace,
        )
    except RuntimeError as exc:
        return None, str(exc), {}
    joints = resp.get("joints") if isinstance(resp, Mapping) else None
    if not isinstance(joints, Mapping):
        return None, "ik_missing_joints", {}
    arm_targets: dict[str, float] = {}
    for side in ("left", "right"):
        for idx in range(1, 8):
            jname = f"{side}_joint{idx}"
            if jname in fixed_sim_joints:
                continue
            val = joints.get(jname)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                arm_targets[jname] = round(float(val), 5)
    expected_arm_count = sum(
        1 for side in ("left", "right") for idx in range(1, 8) if f"{side}_joint{idx}" not in fixed_sim_joints
    )
    if len(arm_targets) < expected_arm_count:
        return None, "ik_incomplete_joints", {}
    meta = {
        "min_limit_margin_rad": resp.get("min_limit_margin_rad"),
        "tightest_joint": resp.get("tightest_joint"),
    }
    return arm_targets, "", meta


def _solve_hover_arm_joints(
    ctx: Any,
    wp_hover: Mapping[str, Any],
    fixed_sim_joints: set[str],
    params: Mapping[str, Any],
    label: str,
    trace: list[dict[str, Any]],
) -> dict[str, float] | None:
    """Solve arm joint targets for a free-space hover pose via read-only ``evo_ik``."""
    arm_targets, reason, meta = _solve_waypoint_arm_joints(
        ctx, wp_hover, fixed_sim_joints, params, f"{label}_hover_ik", trace
    )
    if arm_targets is None:
        trace.append({"event": "hover_ik_fallback", "label": label, "reason": reason})
        return None
    trace.append({"event": "hover_ik_solved", "label": label, **meta})
    return arm_targets


def _preview_approach_hover(
    ctx: Any,
    waypoint: dict[str, Any],
    hover_joints: dict[str, float] | None,
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
    sag_compensation: bool,
    label: str,
    trace: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Preview the approach's first trajectory from the current measured robot state."""
    if hover_joints is not None:
        speed = float(waypoint.get("speed_scale", params.get("pickup", {}).get("approach_speed_scale", 1.0)))
        action: dict[str, Any] = {
            "kind": "move_body",
            "targets": hover_joints,
            "speed_scale": _effective_speed_scale(speed, joint_vel_limits, params),
        }
    else:
        action = {
            "kind": "move_pair",
            "frame": "base_link",
            "waypoints": _scale_pair_waypoints([waypoint], joint_vel_limits, params),
            **({"sag_compensation": True} if sag_compensation else {}),
        }
    return _preview_action_detailed(ctx, action, f"{label}_hover", trace, params=params)


def _execute_approach_and_gather(
    ctx: Any,
    evo: Any,
    waypoints: list[dict[str, Any]],
    *,
    geom: Any,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
    sag_compensation: bool,
    has_ik: bool,
    execute: bool,
    label: str,
    trace: list[dict[str, Any]],
    hover_joints_override: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """Move free-space to hover in joint space (via ``evo_ik`` + ``evo_move_body``), then run split Cartesian descend & gather.

    Avoids Cartesian SLERP wrist/elbow acceleration spikes when leaving an overhead
    wrist-viewing posture, verifies path self-collision via ``evo_preview`` before
    joint-space hover dispatch, and avoids sharp 90-deg descend->gather corner blends.
    """
    if not waypoints:
        return True, ""
    wp_hover = waypoints[0]
    hover_speed = float(wp_hover.get("speed_scale", params.get("pickup", {}).get("approach_speed_scale", 1.0)))
    if hover_joints_override is not None:
        hover_joints: dict[str, float] | None = hover_joints_override
    elif has_ik:
        hover_joints = _solve_hover_arm_joints(ctx, wp_hover, fixed_sim_joints, params, label, trace)
    else:
        hover_joints = None

    if not execute and hover_joints is None:
        return _preview_action_detailed(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(waypoints, joint_vel_limits, params),
                **({"sag_compensation": True} if sag_compensation else {}),
            },
            label,
            trace,
            params=params,
        )

    if hover_joints is not None:
        ok_h, reason_h = _preview_approach_hover(
            ctx, wp_hover, hover_joints, joint_vel_limits, params, sag_compensation, label, trace
        )
        if not execute:
            return ok_h, reason_h or ("" if ok_h else f"{label}_hover_preview_refused")
        if not ok_h and not _is_horizon_refusal(reason_h):
            return False, reason_h or f"{label}_hover_preview_refused"

    if hover_joints is not None:
        _execute_move_body_horizon_safe(
            ctx,
            evo,
            hover_joints,
            speed_scale=hover_speed,
            joint_vel_limits=joint_vel_limits,
            params=params,
            label=f"{label}_hover",
            trace=trace,
        )
    else:
        _execute_move_pair_horizon_safe(
            ctx,
            evo,
            [wp_hover],
            geom=geom,
            joint_vel_limits=joint_vel_limits,
            params=params,
            sag_compensation=sag_compensation,
            label=f"{label}_hover",
            trace=trace,
        )
    for leg_idx, wp in enumerate(waypoints[1:], start=1):
        leg_name = "descend" if leg_idx == 1 else ("gather" if leg_idx == 2 else f"leg{leg_idx}")
        _execute_move_pair_horizon_safe(
            ctx,
            evo,
            [wp],
            geom=geom,
            joint_vel_limits=joint_vel_limits,
            params=params,
            sag_compensation=sag_compensation,
            label=f"{label}_{leg_name}",
            trace=trace,
        )
    return True, ""


def _clamp_plan_grasp_inward(
    plan: Any,
    table_plane: Any,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    params: Mapping[str, Any],
    traj: Any,
) -> Any:
    """Pull grasp (and receiving) targets slightly inward inside reachable workspace bounds."""
    rc = params.get("reach", {})
    margin = max(0.005, float(rc.get("ik_fallback_workspace_margin_m", 0.03)))
    min_x = float(rc.get("min_reachable_nip_x_m", 0.42))
    max_x = float(rc.get("max_reachable_nip_x_m", 0.755))
    y_bounds: tuple[float, float] | None = None
    if workspace_xy is not None:
        ws_x0, ws_x1 = float(workspace_xy[0][0]), float(workspace_xy[0][1])
        ws_y0, ws_y1 = float(workspace_xy[1][0]), float(workspace_xy[1][1])
        x_lo = max(min_x, ws_x0 + margin)
        x_hi = min(max_x, ws_x1 - margin)
        if x_lo >= x_hi:
            x_lo, x_hi = min_x, max_x
        y_lo = ws_y0 + margin
        y_hi = ws_y1 - margin
        y_bounds = (y_lo, y_hi) if y_lo < y_hi else (ws_y0, ws_y1)
    else:
        x_lo = min_x + margin
        x_hi = max(x_lo + 0.04, max_x - margin)

    def _clamp_pt(pt: np.ndarray, *, pull_hi_margin: float = 0.0) -> np.ndarray:
        p = np.asarray(pt, dtype=np.float64).copy()
        eff_hi = max(x_lo, x_hi - pull_hi_margin)
        p[0] = float(np.clip(p[0], x_lo, eff_hi))
        if y_bounds is not None:
            p[1] = float(np.clip(p[1], y_bounds[0], y_bounds[1]))
        return table_plane.project_onto_plane(p)

    new_l = _clamp_pt(plan.left_grasp_base, pull_hi_margin=margin)
    new_r = _clamp_pt(plan.right_grasp_base, pull_hi_margin=margin)
    moved = max(
        float(np.linalg.norm(new_l - plan.left_grasp_base)),
        float(np.linalg.norm(new_r - plan.right_grasp_base)),
    )
    if moved < 0.002:
        edge = new_l - new_r
        span = float(np.linalg.norm(edge))
        min_span = 0.08
        if span > min_span + 0.01:
            inward = min(margin, 0.5 * (span - min_span))
            edge_u = edge / span
            new_l = new_l - inward * edge_u
            new_r = new_r + inward * edge_u
        center_x = 0.5 * (x_lo + x_hi)
        cur_mid_x = 0.5 * (float(new_l[0]) + float(new_r[0]))
        delta = np.zeros(3, dtype=np.float64)
        delta[0] = float(np.clip(center_x - cur_mid_x, -margin, margin))
        new_l = table_plane.project_onto_plane(new_l + delta)
        new_r = table_plane.project_onto_plane(new_r + delta)

    new_rl = _clamp_pt(plan.left_receive_base)
    new_rr = _clamp_pt(plan.right_receive_base)
    g_2d = table_plane.base_to_table_2d(np.vstack([new_l, new_r]))
    r_2d = table_plane.base_to_table_2d(np.vstack([new_rl, new_rr]))
    edge_2d = g_2d[0] - g_2d[1]
    if float(np.linalg.norm(edge_2d)) < 0.04:
        return plan
    mid_2d = 0.25 * (g_2d[0] + g_2d[1] + r_2d[0] + r_2d[1])
    new_crease_2d = np.vstack([mid_2d - 0.5 * edge_2d, mid_2d + 0.5 * edge_2d])
    new_travel = float(np.linalg.norm(0.5 * (new_rl + new_rr) - 0.5 * (new_l + new_r)))
    if new_travel < 0.05:
        return plan
    return traj.FoldGeometryPlan(
        fold_index=plan.fold_index,
        direction_name=plan.direction_name,
        left_grasp_base=new_l,
        right_grasp_base=new_r,
        left_receive_base=new_rl,
        right_receive_base=new_rr,
        crease_line_2d=new_crease_2d,
        travel_dir_base=plan.travel_dir_base,
        grasp_edge_span_m=float(np.linalg.norm(new_l - new_r)),
        travel_distance_m=new_travel,
        left_quat_xyzw=plan.left_quat_xyzw,
        right_quat_xyzw=plan.right_quat_xyzw,
    )


def _ik_fallback_candidates(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build bounded, ordered fallback candidates for pickup / pre-pull IK refusals."""
    pk = params.get("pickup", {})
    rc = params.get("reach", {})
    nom_pitch = float(pk.get("grasp_pitch_down_deg", 15.0))
    nom_inset = float(pk.get("corner_inset_fraction", 0.15))
    max_cands = int(np.clip(rc.get("ik_fallback_max_candidates", 12), 1, 24))

    raw_pitches = rc.get("ik_fallback_pitch_deg", (15.0, 10.0, 20.0, 5.0, 25.0, 35.0))
    pitches: list[float] = [nom_pitch]
    for p in raw_pitches:
        if isinstance(p, (int, float)) and math.isfinite(float(p)):
            pf = float(p)
            if all(abs(pf - prev) > 0.25 for prev in pitches):
                pitches.append(pf)

    raw_insets = rc.get("ik_fallback_insets", (0.15, 0.22))
    insets: list[float] = [nom_inset]
    for ins in raw_insets:
        if isinstance(ins, (int, float)) and math.isfinite(float(ins)):
            inf = float(np.clip(float(ins), 0.05, 0.35))
            if all(abs(inf - prev) > 1e-3 for prev in insets):
                insets.append(inf)

    ordered: list[dict[str, Any]] = []
    seen: set[tuple[float, float, bool]] = {(round(nom_pitch, 2), round(nom_inset, 3), False)}

    def _add(pitch_deg: float, inset: float, clamp_inward: bool) -> None:
        key = (round(pitch_deg, 2), round(inset, 3), bool(clamp_inward))
        if key not in seen and len(ordered) < max_cands:
            seen.add(key)
            ordered.append({"pitch_deg": pitch_deg, "inset": inset, "clamp_inward": bool(clamp_inward)})

    # 1. Pitch-only sweep at nominal inset.
    for p in pitches[1:]:
        _add(p, nom_inset, False)
    # 2. Larger inset sweep at nominal then alternate pitches.
    for ins in insets[1:]:
        for p in pitches:
            _add(p, ins, False)
    # 3. Inward workspace clamping at nominal inset, then larger insets and alternate pitches.
    for ins in insets:
        for p in pitches:
            _add(p, ins, True)
    return ordered


def _build_candidate_plan(
    footprint: Any,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    traj: Any,
    *,
    previous_travel_dir_base: np.ndarray | None,
    pitch_deg: float,
    inset: float,
    clamp_inward: bool,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    apply_reach_clamp: bool,
) -> tuple[Any, dict[str, Any]]:
    cand_params = dict(params)
    cand_pk = dict(params.get("pickup", {}))
    cand_pk["grasp_pitch_down_deg"] = float(pitch_deg)
    cand_pk["corner_inset_fraction"] = float(inset)
    cand_params["pickup"] = cand_pk
    cand_plan = traj.choose_fold_plan(
        footprint,
        fold_index,
        table_plane,
        cand_params,
        previous_travel_dir_base=previous_travel_dir_base,
    )
    if apply_reach_clamp:
        cand_plan, _ = traj.clamp_fold_plan_reach(cand_plan, table_plane, cand_params)
    if clamp_inward:
        cand_plan = _clamp_plan_grasp_inward(cand_plan, table_plane, workspace_xy, cand_params, traj)
    return cand_plan, cand_params


def _validate_approach_candidate(
    ctx: Any,
    check_wps: list[dict[str, Any]],
    *,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    params: Mapping[str, Any],
    sag_compensation: bool,
    has_ik: bool,
    execute: bool,
    label: str,
    trace: list[dict[str, Any]],
) -> tuple[bool, str, dict[str, float] | None, dict[str, Any]]:
    if not check_wps:
        return True, "", None, {}
    hover_joints: dict[str, float] | None = None
    hover_meta: dict[str, Any] = {}
    if has_ik:
        hover_joints, reason, hover_meta = _solve_waypoint_arm_joints(
            ctx, check_wps[0], fixed_sim_joints, params, f"{label}_ik0", trace
        )
        if hover_joints is None:
            return False, reason, None, {}
        ok_h, reason_h = _preview_approach_hover(
            ctx, check_wps[0], hover_joints, joint_vel_limits, params, sag_compensation, label, trace
        )
        if not ok_h and not (execute and _is_horizon_refusal(reason_h)):
            return False, reason_h or f"{label}_hover_preview_refused", None, {}
        # Evo preview starts at measured feedback; check endpoint IK for post-hover waypoints.
        for idx, wp in enumerate(check_wps[1:], start=1):
            joints_i, reason_i, _ = _solve_waypoint_arm_joints(
                ctx, wp, fixed_sim_joints, params, f"{label}_ik{idx}", trace
            )
            if joints_i is None:
                return False, reason_i, None, {}
        return True, "", hover_joints, hover_meta

    if execute:
        for idx, wp in enumerate(check_wps):
            ok_w, reason_w = _preview_action_detailed(
                ctx,
                {
                    "kind": "move_pair",
                    "frame": "base_link",
                    "waypoints": _scale_pair_waypoints([wp], joint_vel_limits, params),
                    **({"sag_compensation": True} if sag_compensation else {}),
                },
                f"{label}_leg{idx}",
                trace,
                params=params,
            )
            if not ok_w:
                return False, reason_w, None, {}
        return True, "", None, {}

    ok_p, reason_p = _preview_action_detailed(
        ctx,
        {
            "kind": "move_pair",
            "frame": "base_link",
            "waypoints": _scale_pair_waypoints(check_wps, joint_vel_limits, params),
            **({"sag_compensation": True} if sag_compensation else {}),
        },
        label,
        trace,
        params=params,
    )
    if not ok_p:
        return False, reason_p, None, {}
    return True, "", None, {}


def _sweep_ik_fallback(
    *,
    ctx: Any,
    footprint: Any,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    traj: Any,
    build_legs_fn: Any,
    previous_travel_dir_base: np.ndarray | None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    apply_reach_clamp: bool,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    sag_compensation: bool,
    has_ik: bool,
    execute: bool,
    label: str,
    trace: list[dict[str, Any]],
    reobserved: bool = False,
    include_nominal: bool = False,
) -> tuple[bool, str, Any, dict[str, Any] | None, dict[str, Any] | None, dict[str, float] | None, dict[str, Any]]:
    """Run a bounded read-only ``evo_ik`` + ``evo_preview`` sweep over parameterized pickup alternatives."""
    pk = params.get("pickup", {})
    candidates: list[dict[str, Any]] = []
    if include_nominal:
        candidates.append(
            {
                "pitch_deg": float(pk.get("grasp_pitch_down_deg", 15.0)),
                "inset": float(pk.get("corner_inset_fraction", 0.15)),
                "clamp_inward": False,
            }
        )
    candidates.extend(_ik_fallback_candidates(params))

    last_reason = "ik_no_candidates"
    for idx, cand in enumerate(candidates, start=1):
        try:
            cand_plan, cand_params = _build_candidate_plan(
                footprint,
                fold_index,
                table_plane,
                params,
                traj,
                previous_travel_dir_base=previous_travel_dir_base,
                pitch_deg=cand["pitch_deg"],
                inset=cand["inset"],
                clamp_inward=cand["clamp_inward"],
                workspace_xy=workspace_xy,
                apply_reach_clamp=apply_reach_clamp,
            )
            cand_legs, check_wps = build_legs_fn(cand_plan, cand_params)
        except ValueError as exc:
            last_reason = str(exc)
            continue

        ok, reason, hover_joints, hover_meta = _validate_approach_candidate(
            ctx,
            check_wps,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            params=cand_params,
            sag_compensation=sag_compensation,
            has_ik=has_ik,
            execute=execute,
            label=f"{label}_fb{idx}",
            trace=trace,
        )
        if ok:
            trace.append(
                {
                    "event": "ik_fallback_selected",
                    "stage": label,
                    "candidate_index": idx,
                    "pitch_deg": cand["pitch_deg"],
                    "inset": cand["inset"],
                    "clamp_inward": cand["clamp_inward"],
                    "reobserved": reobserved,
                    "validated_via": "evo_ik+evo_preview" if has_ik else "evo_preview",
                }
            )
            return True, "", cand_plan, cand_params, cand_legs, hover_joints, hover_meta
        last_reason = reason or last_reason
    return False, last_reason, None, None, None, None, {}


def _format_approach_exhausted_why(label: str, reason: str) -> str:
    tag = "ik_unreachable" if _is_ik_refusal(reason) else "no_valid_approach"
    return f"{label}_{tag}:{reason}"


def _preflight_approach_ik(
    *,
    ctx: Any,
    plan: Any,
    legs: dict[str, Any],
    check_wps: list[dict[str, Any]],
    footprint: Any | None,
    fold_index: int,
    table_plane: Any,
    params: Mapping[str, Any],
    traj: Any,
    build_legs_fn: Any,
    reobserve_fn: Any | None,
    previous_travel_dir_base: np.ndarray | None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    apply_reach_clamp: bool,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    sag_compensation: bool,
    has_ik: bool,
    execute: bool,
    label: str,
    trace: list[dict[str, Any]],
) -> tuple[bool, str, Any, dict[str, Any], dict[str, Any], dict[str, float] | None, Any, bool]:
    """Validate endpoint IK and hover trajectory clearance, then sweep geometric alternatives on refusal."""
    if not has_ik:
        return True, "", plan, dict(params), legs, None, footprint, False

    ok, reason, hover_joints, hover_meta = _validate_approach_candidate(
        ctx,
        check_wps,
        fixed_sim_joints=fixed_sim_joints,
        joint_vel_limits=joint_vel_limits,
        params=params,
        sag_compensation=sag_compensation,
        has_ik=True,
        execute=execute,
        label=label,
        trace=trace,
    )
    if ok:
        if hover_joints is not None:
            trace.append({"event": "hover_ik_solved", "label": label, **hover_meta})
        return True, "", plan, dict(params), legs, hover_joints, footprint, False

    if not _is_approach_geometry_refusal(reason) or footprint is None:
        return False, reason, plan, dict(params), legs, None, footprint, False

    ok_fb, reason_fb, cand_plan, cand_params, cand_legs, cand_hover, cand_meta = _sweep_ik_fallback(
        ctx=ctx,
        footprint=footprint,
        fold_index=fold_index,
        table_plane=table_plane,
        params=params,
        traj=traj,
        build_legs_fn=build_legs_fn,
        previous_travel_dir_base=previous_travel_dir_base,
        workspace_xy=workspace_xy,
        apply_reach_clamp=apply_reach_clamp,
        fixed_sim_joints=fixed_sim_joints,
        joint_vel_limits=joint_vel_limits,
        sag_compensation=sag_compensation,
        has_ik=True,
        execute=execute,
        label=label,
        trace=trace,
        reobserved=False,
        include_nominal=False,
    )
    if ok_fb and cand_plan is not None and cand_params is not None and cand_legs is not None:
        if cand_hover is not None:
            trace.append({"event": "hover_ik_solved", "label": label, **cand_meta})
        return True, "", cand_plan, cand_params, cand_legs, cand_hover, footprint, False

    allow_reobs = bool(params.get("reach", {}).get("ik_fallback_reobserve", True))
    if execute and allow_reobs and reobserve_fn is not None:
        fp_new = reobserve_fn()
        trace.append({"event": "ik_fallback_reobserve", "stage": label, "detected": fp_new is not None})
        if fp_new is not None:
            ok_r, reason_r, r_plan, r_params, r_legs, r_hover, r_meta = _sweep_ik_fallback(
                ctx=ctx,
                footprint=fp_new,
                fold_index=fold_index,
                table_plane=table_plane,
                params=params,
                traj=traj,
                build_legs_fn=build_legs_fn,
                previous_travel_dir_base=previous_travel_dir_base,
                workspace_xy=workspace_xy,
                apply_reach_clamp=apply_reach_clamp,
                fixed_sim_joints=fixed_sim_joints,
                joint_vel_limits=joint_vel_limits,
                sag_compensation=sag_compensation,
                has_ik=True,
                execute=execute,
                label=label,
                trace=trace,
                reobserved=True,
                include_nominal=True,
            )
            if ok_r and r_plan is not None and r_params is not None and r_legs is not None:
                if r_hover is not None:
                    trace.append({"event": "hover_ik_solved", "label": label, **r_meta})
                return True, "", r_plan, r_params, r_legs, r_hover, fp_new, True
            reason_fb = reason_r or reason_fb

    trace.append({"event": "ik_fallback_exhausted", "stage": label, "last_reason": reason_fb})
    return False, _format_approach_exhausted_why(label, reason_fb), plan, dict(params), legs, None, footprint, False


def _execute_approach_with_ik_fallback(
    *,
    ctx: Any,
    evo: Any,
    plan: Any,
    legs: dict[str, Any],
    footprint: Any | None,
    fold_index: int,
    table_plane: Any,
    geom: Any,
    traj: Any,
    params: Mapping[str, Any],
    build_legs_fn: Any,
    reobserve_fn: Any | None,
    previous_travel_dir_base: np.ndarray | None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    apply_reach_clamp: bool,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    sag_compensation: bool,
    has_ik: bool,
    execute: bool,
    label: str,
    trace: list[dict[str, Any]],
    hover_joints_override: dict[str, float] | None = None,
    already_reobserved: bool = False,
) -> tuple[bool, str, Any, dict[str, Any], dict[str, Any], Any]:
    """Execute (or preview) approach & gather; on pre-dispatch IK/self-collision refusal, sweep alternatives."""
    try:
        ok, reason = _execute_approach_and_gather(
            ctx,
            evo,
            legs["approach_and_gather"],
            geom=geom,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            params=params,
            sag_compensation=sag_compensation,
            has_ik=has_ik,
            execute=execute,
            label=label,
            trace=trace,
            hover_joints_override=hover_joints_override,
        )
    except RuntimeError as exc:
        if hasattr(exc, "result"):
            raise
        reason = str(exc)
        if hover_joints_override is not None and _is_self_collision_refusal(reason):
            trace.append({"event": "approach_execution_refused", "stage": label, "reason": reason})
            return False, reason, plan, dict(params), legs, footprint
        if not _is_approach_geometry_refusal(reason) or footprint is None:
            raise
        ok = False
    if ok:
        return True, "", plan, dict(params), legs, footprint
    if not _is_approach_geometry_refusal(reason) or footprint is None:
        return False, reason or f"{label}_preview_refused", plan, dict(params), legs, footprint

    # Pre-dispatch IK or self-collision refusal: sweep parameterized fallbacks via read-only model checks.
    ok_fb, reason_fb, cand_plan, cand_params, cand_legs, cand_hover, _ = _sweep_ik_fallback(
        ctx=ctx,
        footprint=footprint,
        fold_index=fold_index,
        table_plane=table_plane,
        params=params,
        traj=traj,
        build_legs_fn=build_legs_fn,
        previous_travel_dir_base=previous_travel_dir_base,
        workspace_xy=workspace_xy,
        apply_reach_clamp=apply_reach_clamp,
        fixed_sim_joints=fixed_sim_joints,
        joint_vel_limits=joint_vel_limits,
        sag_compensation=sag_compensation,
        has_ik=has_ik,
        execute=execute,
        label=label,
        trace=trace,
        reobserved=already_reobserved,
        include_nominal=False,
    )
    new_fp = footprint
    if not ok_fb:
        allow_reobs = bool(params.get("reach", {}).get("ik_fallback_reobserve", True))
        if execute and allow_reobs and not already_reobserved and reobserve_fn is not None:
            fp_new = reobserve_fn()
            trace.append({"event": "ik_fallback_reobserve", "stage": label, "detected": fp_new is not None})
            if fp_new is not None:
                new_fp = fp_new
                ok_fb, reason_r, cand_plan, cand_params, cand_legs, cand_hover, _ = _sweep_ik_fallback(
                    ctx=ctx,
                    footprint=fp_new,
                    fold_index=fold_index,
                    table_plane=table_plane,
                    params=params,
                    traj=traj,
                    build_legs_fn=build_legs_fn,
                    previous_travel_dir_base=previous_travel_dir_base,
                    workspace_xy=workspace_xy,
                    apply_reach_clamp=apply_reach_clamp,
                    fixed_sim_joints=fixed_sim_joints,
                    joint_vel_limits=joint_vel_limits,
                    sag_compensation=sag_compensation,
                    has_ik=has_ik,
                    execute=execute,
                    label=label,
                    trace=trace,
                    reobserved=True,
                    include_nominal=True,
                )
                reason_fb = reason_r or reason_fb

    if not ok_fb or cand_plan is None or cand_params is None or cand_legs is None:
        final_reason = reason_fb or reason or "ik_unreachable"
        trace.append({"event": "ik_fallback_exhausted", "stage": label, "last_reason": final_reason})
        return False, _format_approach_exhausted_why(label, final_reason), plan, dict(params), legs, new_fp

    if execute:
        try:
            ok_run, reason_run = _execute_approach_and_gather(
                ctx,
                evo,
                cand_legs["approach_and_gather"],
                geom=geom,
                fixed_sim_joints=fixed_sim_joints,
                joint_vel_limits=joint_vel_limits,
                params=cand_params,
                sag_compensation=sag_compensation,
                has_ik=has_ik,
                execute=True,
                label=f"{label}_fallback",
                trace=trace,
                hover_joints_override=cand_hover,
            )
        except RuntimeError as exc:
            if hasattr(exc, "result") or not _is_approach_geometry_refusal(str(exc)):
                raise
            ok_run, reason_run = False, str(exc)
            trace.append({"event": "approach_execution_refused", "stage": f"{label}_fallback", "reason": reason_run})
        if not ok_run:
            return False, reason_run, cand_plan, cand_params, cand_legs, new_fp
    return True, "", cand_plan, cand_params, cand_legs, new_fp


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


def _read_palm_poses(
    ctx: Any,
    geom: Any,
    params: Mapping[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fk = _call_with_busy_retry(
        lambda: ctx.value("evo_fk", links=["left_palm", "right_palm"]),
        params,
        "evo_fk_palms",
        trace if trace is not None else [],
    )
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


def _grasp_error(status: Mapping[str, Any], profile: Any, params: Mapping[str, Any]) -> str | None:
    """Retained targets alone do not distinguish a grasp from an open hand."""
    if status.get("feedback_fresh") is not True:
        return "robot_feedback_not_fresh"
    measured = (status.get("state") or {}).get("positions") or {}
    retained = status.get("retained_grips") or {}
    max_gap = float(params["verification"]["max_grasp_aperture_m"])
    for side in ("left", "right"):
        joint = f"{side}_finger_joint1"
        for source, values in (("retained", retained), ("measured", measured)):
            angle = values.get(joint)
            if not isinstance(angle, (float, int)) or not profile.joint_open_rad <= angle <= profile.joint_closed_rad:
                return f"missing_or_invalid_{source}_grip:{side}"
            fraction = profile.joint_rad_to_opening_fraction(angle)
            if profile.opening_fraction_to_aperture_m(fraction) > max_gap:
                return f"open_{source}_grip:{side}"
    return None


def _check_laydown(
    ctx: Any, result: Mapping[str, Any], endpoint: Mapping[str, Any],
    profile: Any, geom: Any, params: Mapping[str, Any], trace: list[dict[str, Any]],
) -> str | None:
    """A verified stop can occur anywhere on the descent and on only one hand."""
    reason = result.get("reason")
    event = {"event": "laydown_check", "action_id": result.get("action_id"), "reason": reason}
    trace.append(event)
    # Evo clears retained grips on a contact stop. Leave recovery to the operator.
    if reason != "completed" or result.get("physical_stop_verified") is not True:
        return f"laydown_interrupted:{reason}"
    grip_error = _grasp_error(
        _read_status_busy_safe(ctx, params, trace, "laydown_status"),
        profile,
        params,
    )
    if grip_error:
        return grip_error
    left, right, q_l, q_r = _read_palm_poses(ctx, geom, params=params, trace=trace)
    mid = np.asarray(endpoint["midpoint"])
    sep = np.asarray(endpoint["separation"])
    limit = float(params["verification"]["max_release_error_m"])
    endpoint_error: str | None = None
    for side, pose, quat, target in (("left", left, q_l, mid + 0.5 * sep), ("right", right, q_r, mid - 0.5 * sep)):
        actual = profile.nip_position_from_palm(pose[:3, 3], quat)
        expected = profile.nip_position_from_palm(target, endpoint[f"{side}_quaternion_xyzw"])
        error = float(np.linalg.norm(actual - expected))
        event[f"{side}_error_m"] = round(error, 5) if math.isfinite(error) else None
        if (not math.isfinite(error) or error > limit) and endpoint_error is None:
            endpoint_error = f"laydown_endpoint_missed:{side}"
    return endpoint_error


def _observe_scene(
    ctx: Any,
    perc: Any,
    workspace: Path | None,
    frames_log: list[str],
    obs_ids: list[str],
    params: Mapping[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    obs = _call_with_busy_retry(
        lambda: ctx.value("evo_observe", include_images=False),
        params,
        "evo_observe",
        trace if trace is not None else [],
    )
    obs_id = obs.get("observation_id") or obs.get("frame_id") or obs.get("id")
    if isinstance(obs_id, str) and obs_id:
        obs_ids.append(obs_id)
    cams = perc.load_camera_frames_from_observation(obs, workspace)
    for cam_data in cams.values():
        path_str = cam_data.get("path")
        if isinstance(path_str, str) and path_str:
            frames_log.append(path_str)
    return obs, cams


def _has_calibrated_camera(cams: Mapping[str, dict[str, Any]], name: str) -> bool:
    entry = cams.get(name)
    return bool(entry and entry.get("camera") is not None)


def _observe_pose_config(
    params: Mapping[str, Any],
    fixed_sim_joints: set[str],
) -> tuple[list[dict[str, float]], float, float]:
    """Read configured table-viewing joint waypoints, filtering any fixed/simulated joints."""
    obs_cfg = params.get("observe", {})
    if not isinstance(obs_cfg, Mapping) or not bool(obs_cfg.get("enabled", False)):
        return [], 0.75, 0.25
    raw_wps = obs_cfg.get("waypoints")
    if not isinstance(raw_wps, list):
        return [], 0.75, 0.25
    waypoints: list[dict[str, float]] = []
    for raw in raw_wps:
        if not isinstance(raw, Mapping):
            continue
        filtered = {
            str(k): float(v)
            for k, v in raw.items()
            if str(k) not in fixed_sim_joints
        }
        if filtered:
            waypoints.append(filtered)
    speed_scale = float(obs_cfg.get("speed_scale", 0.75))
    settle_s = float(obs_cfg.get("settle_s", 0.25))
    return waypoints, speed_scale, settle_s


def _at_observe_pose(
    status: Mapping[str, Any],
    params: Mapping[str, Any],
    fixed_sim_joints: set[str],
) -> bool:
    """Return True if measured joints are already within tolerance of the final observe pose."""
    waypoints, _, _ = _observe_pose_config(params, fixed_sim_joints)
    if not waypoints:
        return False
    positions = (status.get("state") or {}).get("positions")
    if not isinstance(positions, Mapping):
        return False
    target = waypoints[-1]
    obs_cfg = params.get("observe", {})
    tol = float(obs_cfg.get("pose_tolerance_rad", 0.15)) if isinstance(obs_cfg, Mapping) else 0.15
    for joint, goal in target.items():
        cur = positions.get(joint)
        if not isinstance(cur, (int, float)) or not math.isfinite(float(cur)):
            return False
        if abs(float(cur) - goal) > tol:
            return False
    return True


def _move_to_observe_pose(
    ctx: Any,
    evo: Any,
    params: Mapping[str, Any],
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    *,
    execute: bool,
    stage: str,
    trace: list[dict[str, Any]],
    final_only: bool = False,
) -> tuple[bool, bool, str]:
    """Move (or dry-run preview) arms to configured overhead wrist-viewing posture(s)."""
    waypoints, speed_scale, settle_s = _observe_pose_config(params, fixed_sim_joints)
    if not waypoints:
        return False, False, "observe_pose_not_configured"
    steps = waypoints[-1:] if final_only else waypoints
    eff_scale = _effective_speed_scale(speed_scale, joint_vel_limits, params)
    if execute:
        for idx, targets in enumerate(steps):
            _execute_move_body_horizon_safe(
                ctx,
                evo,
                targets,
                speed_scale=eff_scale,
                joint_vel_limits=joint_vel_limits,
                params=params,
                label=f"{stage}_wp{idx}",
                trace=trace,
            )
            trace.append(
                {
                    "event": "observe_pose_move",
                    "stage": stage,
                    "waypoint": idx,
                    "joint_count": len(targets),
                }
            )
        if settle_s > 0.0:
            time.sleep(min(settle_s, 1.0))
        return True, True, ""

    max_horizon_s = float(params.get("dynamics", {}).get("max_action_horizon_s", 22.0))
    cur_pos = ((_read_status_busy_safe(ctx, params, trace, f"{stage}_status").get("state") or {}).get("positions")) or {}
    all_ok = True
    for idx, targets in enumerate(steps):
        chunks = _split_body_move_segments(cur_pos, targets, joint_vel_limits, eff_scale, max_horizon_s)
        all_ok &= _preview_action(
            ctx,
            {"kind": "move_body", "targets": chunks[0], "speed_scale": eff_scale},
            f"{stage}_wp{idx}",
            trace,
            params=params,
        )
    return True, all_ok, "" if all_ok else "observe_pose_preview_refused"


def _calibrate_table_plane(
    cams: Mapping[str, dict[str, Any]],
    perc: Any,
    geom: Any,
    params: Mapping[str, Any],
) -> tuple[Any | None, str]:
    p_cfg = params.get("perception", {})
    preferred = tuple(p_cfg.get("table_plane_cameras", ("base", "left_arm", "right_arm")))
    allow_narrow = bool(p_cfg.get("allow_narrow_plane_support", False))
    errors: list[str] = []

    # 1. Prefer calibrated overhead RGB-D base camera directly when available.
    tried_single: set[str] = set()
    if "base" in preferred:
        base_entry = cams.get("base")
        if base_entry is None:
            errors.append("base:missing")
        elif base_entry.get("camera") is None:
            errors.append("base:uncalibrated")
        elif base_entry.get("depth") is None:
            errors.append("base:no_depth")
        else:
            tried_single.add("base")
            try:
                plane = perc.fit_tabletop_plane(base_entry["depth"], base_entry["camera"], params)
                if plane.broad_support or allow_narrow:
                    return plane, ""
                errors.append("base:narrow_plane_support")
            except Exception as exc:
                errors.append(f"base:{exc}")

    # 2. Pool multiple calibrated RGB-D cameras (e.g. dual wrists) for broad tabletop support.
    rgbd_pairs: list[tuple[Any, np.ndarray]] = []
    for cam_name in preferred:
        entry = cams.get(cam_name)
        if entry and entry.get("depth") is not None and entry.get("camera") is not None:
            rgbd_pairs.append((entry["camera"], entry["depth"]))
    if len(rgbd_pairs) >= 2 and hasattr(perc, "fit_tabletop_plane_multi"):
        try:
            plane = perc.fit_tabletop_plane_multi(rgbd_pairs, params)
            if plane.broad_support or allow_narrow:
                return plane, ""
            errors.append(f"{plane.camera}:narrow_plane_support")
        except Exception as exc:
            errors.append(f"multi:{exc}")

    # 3. Single-camera fallback across preferred RGB-D streams.
    for cam_name in preferred:
        if cam_name in tried_single:
            continue
        entry = cams.get(cam_name)
        if entry is None:
            errors.append(f"{cam_name}:missing")
            continue
        if entry.get("camera") is None:
            if cam_name != "base":
                errors.append(f"{cam_name}:uncalibrated")
            continue
        if entry.get("depth") is None:
            if cam_name != "base":
                errors.append(f"{cam_name}:no_depth")
            continue
        try:
            plane = perc.fit_tabletop_plane(entry["depth"], entry["camera"], params)
            if plane.broad_support or allow_narrow:
                return plane, ""
            errors.append(f"{cam_name}:narrow_plane_support")
        except Exception as exc:
            errors.append(f"{cam_name}:{exc}")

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
    return None, "; ".join(errors) if errors else "no_rgbd_camera_with_depth"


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

    def _self_masks(cam: Any, rgb: np.ndarray) -> list[dict[str, Any]]:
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
        return polys

    # 1. Prefer calibrated overhead base camera when present.
    if "base" in preferred:
        base_entry = cams.get("base")
        if base_entry and base_entry.get("camera") is not None:
            cam = base_entry["camera"]
            rgb = base_entry["rgb"]
            fp = perc.segment_towel_on_table(
                rgb,
                base_entry.get("depth"),
                cam,
                table_plane,
                params,
                self_mask_polys=_self_masks(cam, rgb),
                workspace_xy=workspace_xy,
            )
            if fp is not None:
                return fp

    # 2. Fuse multiple calibrated wrist views on the shared tabletop grid in base_link.
    wrist_views: list[dict[str, Any]] = []
    for cam_name in preferred:
        if cam_name == "base":
            continue
        entry = cams.get(cam_name)
        if not entry or entry.get("camera") is None:
            continue
        cam = entry["camera"]
        rgb = entry["rgb"]
        wrist_views.append(
            {
                "rgb": rgb,
                "depth": entry.get("depth"),
                "camera": cam,
                "self_mask_polys": _self_masks(cam, rgb),
                "has_fk_joint_map": bool((entry.get("meta") or {}).get("fk_joint_map")),
            }
        )
    if len(wrist_views) >= 2 and hasattr(perc, "segment_towel_multi_camera"):
        fp_multi = perc.segment_towel_multi_camera(
            wrist_views, table_plane, params, workspace_xy=workspace_xy
        )
        if fp_multi is not None:
            return fp_multi

    # 3. Single-camera fallback across any remaining calibrated camera.
    for view in wrist_views:
        fp = perc.segment_towel_on_table(
            view["rgb"],
            view.get("depth"),
            view["camera"],
            table_plane,
            params,
            self_mask_polys=view["self_mask_polys"],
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
    footprint: Any | None,
    appearance: Any,
    previous_travel_dir_base: np.ndarray | None,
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
    has_ik: bool,
    execute: bool,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    has_calibrated_base: bool,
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
    grip_wait_s = _grip_wait_timeout_s(joint_vel_limits)

    def _build_pickup_legs(cand_plan: Any, cand_params: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        cand_legs = traj.pickup_pinch_waypoints(cand_plan, profile, table_plane, cand_params)
        return cand_legs, list(cand_legs["approach_and_gather"]) + list(cand_legs["proof_lift"])

    def _reobserve_for_ik() -> Any | None:
        nonlocal appearance
        st_now = _read_status_busy_safe(ctx, params, trace, f"{stage_label}_ik_reobs_status")
        if not has_calibrated_base and not _at_observe_pose(st_now, params, fixed_sim_joints):
            _move_to_observe_pose(
                ctx,
                evo,
                params,
                fixed_sim_joints,
                joint_vel_limits,
                execute=True,
                stage=f"{stage_label}_ik_reobserve",
                trace=trace,
                final_only=True,
            )
            st_now = _read_status_busy_safe(ctx, params, trace, f"{stage_label}_ik_reobs_status2")
        t_lr, t_rr, _, _ = _read_palm_poses(ctx, geom, params=params, trace=trace)
        op_r = _read_gripper_openings(st_now, profile)
        _, reobs_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=params, trace=trace)
        fp_new = _segment_from_best_camera(
            reobs_cams, table_plane, perc, geom, profile, (t_lr, t_rr), op_r, params, workspace_xy
        )
        if fp_new is not None:
            appearance = fp_new.appearance
        return fp_new

    cur_plan = plan
    cur_fp = footprint
    cur_params: dict[str, Any] = dict(params)
    legs, check_wps = _build_pickup_legs(cur_plan, cur_params)

    if not execute:
        ok_ik, why_ik, cur_plan, cur_params, legs, hover_joints, cur_fp, _ = _preflight_approach_ik(
            ctx=ctx,
            plan=cur_plan,
            legs=legs,
            check_wps=check_wps,
            footprint=cur_fp,
            fold_index=cur_plan.fold_index,
            table_plane=table_plane,
            params=cur_params,
            traj=traj,
            build_legs_fn=_build_pickup_legs,
            reobserve_fn=None,
            previous_travel_dir_base=previous_travel_dir_base,
            workspace_xy=workspace_xy,
            apply_reach_clamp=True,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            sag_compensation=use_sag,
            has_ik=has_ik,
            execute=False,
            label=f"{stage_label}_approach_gather",
            trace=trace,
        )
        if not ok_ik:
            return False, why_ik, cur_plan
        ok = True
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": open_rad, "retain": False},
            f"{stage_label}_open",
            trace,
            params=cur_params,
        )
        ok_app, why_app, cur_plan, cur_params, legs, cur_fp = _execute_approach_with_ik_fallback(
            ctx=ctx,
            evo=evo,
            plan=cur_plan,
            legs=legs,
            footprint=cur_fp,
            fold_index=cur_plan.fold_index,
            table_plane=table_plane,
            geom=geom,
            traj=traj,
            params=cur_params,
            build_legs_fn=_build_pickup_legs,
            reobserve_fn=None,
            previous_travel_dir_base=previous_travel_dir_base,
            workspace_xy=workspace_xy,
            apply_reach_clamp=True,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            sag_compensation=use_sag,
            has_ik=has_ik,
            execute=False,
            label=f"{stage_label}_approach_gather",
            trace=trace,
            hover_joints_override=hover_joints,
        )
        ok &= ok_app
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": close_rad, "retain": True},
            f"{stage_label}_close",
            trace,
            params=cur_params,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(legs["proof_lift"], joint_vel_limits, cur_params),
                **({"sag_compensation": True} if use_sag else {}),
            },
            f"{stage_label}_proof_lift",
            trace,
            params=cur_params,
        )
        return ok, "" if ok else (why_app or f"{stage_label}_preview_refused"), cur_plan

    enforce_proof = bool(params.get("verification", {}).get("enforce_proof_lift", False))
    for attempt in range(1, max_retries + 1):
        cur_params = dict(params)
        legs, check_wps = _build_pickup_legs(cur_plan, cur_params)
        ok_ik, why_ik, cur_plan, cur_params, legs, hover_joints, cur_fp, reobs_done = _preflight_approach_ik(
            ctx=ctx,
            plan=cur_plan,
            legs=legs,
            check_wps=check_wps,
            footprint=cur_fp,
            fold_index=cur_plan.fold_index,
            table_plane=table_plane,
            params=cur_params,
            traj=traj,
            build_legs_fn=_build_pickup_legs,
            reobserve_fn=_reobserve_for_ik,
            previous_travel_dir_base=previous_travel_dir_base,
            workspace_xy=workspace_xy,
            apply_reach_clamp=True,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            sag_compensation=use_sag,
            has_ik=has_ik,
            execute=True,
            label=f"{stage_label}_approach_gather",
            trace=trace,
        )
        if not ok_ik:
            return False, why_ik, cur_plan
        _execute_set_grip(
            evo, "both", open_rad, retain=False, wait_timeout_s=grip_wait_s,
            params=cur_params, label=f"{stage_label}_open", trace=trace,
        )
        before_poses = _read_palm_poses(ctx, geom, params=cur_params, trace=trace)
        before_openings = _read_gripper_openings(
            _read_status_busy_safe(ctx, cur_params, trace, f"{stage_label}_before_status"), profile
        )
        _, before_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=cur_params, trace=trace)
        has_rgbd = any(c["camera"] is not None and c["depth"] is not None for c in before_cams.values())
        if not has_rgbd:
            trace.append(
                {
                    "event": "proof_lift_precheck",
                    "stage": stage_label,
                    "attempt": attempt,
                    "ok": False,
                    "reason": "no_rgbd",
                    "enforced": enforce_proof,
                }
            )
            if enforce_proof:
                return False, f"{stage_label}_proof_lift_no_rgbd", cur_plan
        _maybe_set_impedance(
            ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=cur_params, trace=trace
        )
        ok_app, why_app, cur_plan, cur_params, legs, cur_fp = _execute_approach_with_ik_fallback(
            ctx=ctx,
            evo=evo,
            plan=cur_plan,
            legs=legs,
            footprint=cur_fp,
            fold_index=cur_plan.fold_index,
            table_plane=table_plane,
            geom=geom,
            traj=traj,
            params=cur_params,
            build_legs_fn=_build_pickup_legs,
            reobserve_fn=_reobserve_for_ik,
            previous_travel_dir_base=previous_travel_dir_base,
            workspace_xy=workspace_xy,
            apply_reach_clamp=True,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            sag_compensation=use_sag,
            has_ik=has_ik,
            execute=True,
            label=f"{stage_label}_approach_gather",
            trace=trace,
            hover_joints_override=hover_joints,
            already_reobserved=reobs_done,
        )
        if not ok_app:
            return False, why_app, cur_plan
        _execute_set_grip(
            evo, "both", close_rad, retain=True, wait_timeout_s=grip_wait_s,
            params=cur_params, label=f"{stage_label}_close", trace=trace,
        )
        error = _grasp_error(
            _read_status_busy_safe(ctx, cur_params, trace, f"{stage_label}_post_close_status"), profile, cur_params
        )
        trace.append(
            {
                "event": "grasp_check",
                "stage": f"{stage_label}_post_close",
                "attempt": attempt,
                "ok": error is None,
                "reason": error or "",
                "enforced": enforce_proof,
            }
        )
        if error and (enforce_proof or error == "robot_feedback_not_fresh"):
            return False, error, cur_plan
        _maybe_set_impedance(
            ctx, preset="stiff_carry", enabled=has_impedance, execute=True, params=cur_params, trace=trace
        )
        _execute_move_pair_horizon_safe(
            ctx,
            evo,
            legs["proof_lift"],
            geom=geom,
            joint_vel_limits=joint_vel_limits,
            params=cur_params,
            sag_compensation=use_sag,
            label=f"{stage_label}_proof_lift",
            trace=trace,
        )
        after_status = _read_status_busy_safe(ctx, cur_params, trace, f"{stage_label}_post_lift_status")
        error = _grasp_error(after_status, profile, cur_params)
        trace.append(
            {
                "event": "grasp_check",
                "stage": f"{stage_label}_post_lift",
                "attempt": attempt,
                "ok": error is None,
                "reason": error or "",
                "enforced": enforce_proof,
            }
        )
        if error and (enforce_proof or error == "robot_feedback_not_fresh"):
            return False, error, cur_plan
        left, right, q_l, q_r = _read_palm_poses(ctx, geom, params=cur_params, trace=trace)
        _, after_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=cur_params, trace=trace)
        if has_rgbd:
            proof = perc.verify_proof_lift(
                detector=perc.WristHemDetector(profile, appearance, table_plane, cur_params),
                before={"cams": before_cams, "palms": before_poses[:2], "openings": before_openings},
                after={
                    "cams": after_cams,
                    "palms": (left, right),
                    "openings": _read_gripper_openings(after_status, profile),
                },
                grasp_points_base=np.vstack([cur_plan.left_grasp_base, cur_plan.right_grasp_base]),
                nips_base=np.vstack([
                    profile.nip_position_from_palm(left[:3, 3], q_l),
                    profile.nip_position_from_palm(right[:3, 3], q_r),
                ]),
                params=cur_params,
            )
        else:
            proof = {"ok": False, "reason": "no_rgbd"}
        trace.append({"event": "proof_lift", "stage": stage_label, "attempt": attempt, "enforced": enforce_proof, **proof})
        if proof["ok"]:
            return True, "", cur_plan
        if not enforce_proof:
            trace.append(
                {
                    "event": "gate_bypassed",
                    "gate": "proof_lift",
                    "stage": stage_label,
                    "reason": str(proof.get("reason", "proof_lift_not_verified")),
                }
            )
            return True, "", cur_plan

        # Bounded self-recovery: release, re-observe, and re-plan pickup once before aborting.
        _execute_set_grip(
            evo, "both", full_open_rad, retain=False, wait_timeout_s=grip_wait_s,
            params=cur_params, label=f"{stage_label}_retry_open", trace=trace,
        )
        if attempt < max_retries:
            if not has_calibrated_base:
                _move_to_observe_pose(
                    ctx,
                    evo,
                    cur_params,
                    fixed_sim_joints,
                    joint_vel_limits,
                    execute=True,
                    stage=f"{stage_label}_retry_observe",
                    trace=trace,
                    final_only=True,
                )
            status = _read_status_busy_safe(ctx, cur_params, trace, f"{stage_label}_retry_status")
            t_l, t_r, _, _ = _read_palm_poses(ctx, geom, params=cur_params, trace=trace)
            openings = _read_gripper_openings(status, profile)
            _, retry_cams = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=cur_params, trace=trace)
            fp_retry = _segment_from_best_camera(
                retry_cams, table_plane, perc, geom, profile, (t_l, t_r), openings, params, workspace_xy
            )
            if fp_retry is None:
                return False, f"{stage_label}_retry_localization_failed", cur_plan
            cur_fp = fp_retry
            appearance = fp_retry.appearance
            cur_plan = traj.choose_fold_plan(
                fp_retry, cur_plan.fold_index, table_plane, params, previous_travel_dir_base=previous_travel_dir_base
            )
            cur_plan, _ = traj.clamp_fold_plan_reach(cur_plan, table_plane, params)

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
    initial_area_m2: float,
    expected_final_area_ratio: float,
    fixed_sim_joints: set[str],
    joint_vel_limits: Mapping[str, float],
    has_calibrated_base: bool,
    frames_log: list[str],
    obs_ids: list[str],
    trace: list[dict[str, Any]],
) -> tuple[bool, str, dict[str, Any]]:
    """Shared Fold-2 S0 carry -> PBVS wrist hem align -> S1 laydown -> dual release -> slide-out -> verify."""
    f2 = params.get("fold2", {})
    w_cfg = params.get("wrist_hem", {})
    release_open_rad = profile.opening_fraction_to_joint_rad(float(f2.get("release_open_fraction", 0.316456)))
    full_open_rad = profile.opening_fraction_to_joint_rad(float(f2.get("full_open_fraction", 1.0)))
    grip_wait_s = _grip_wait_timeout_s(joint_vel_limits)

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
                "waypoints": _scale_pair_waypoints(s0_wps, joint_vel_limits, params),
                **({"sag_compensation": True} if use_sag else {}),
            },
            "fold2_s0_carry",
            trace,
            params=params,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(s1_wps, joint_vel_limits, params),
                **({"sag_compensation": True} if use_sag else {}),
                **({"contact_stop": contact_stop} if contact_stop is not None else {}),
            },
            "fold2_s1_laydown",
            trace,
            params=params,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": release_open_rad, "retain": False},
            "fold2_s2_partial_release",
            trace,
            params=params,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(slide_wps, joint_vel_limits, params),
            },
            "fold2_s3_withdraw",
            trace,
            params=params,
        )
        ok &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(lift_wps, joint_vel_limits, params),
            },
            "fold2_s4_lift",
            trace,
            params=params,
        )
        ok &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": full_open_rad, "retain": False},
            "fold2_s5_full_open",
            trace,
            params=params,
        )
        return ok, "" if ok else "fold2_preview_refused", {"causal_state": causal.to_dict(), "pbvs": {"applied": False}}

    # Live S0: carry to tensioned apex above the crease.
    _maybe_set_impedance(ctx, preset="stiff_carry", enabled=has_impedance, execute=True, params=params, trace=trace)
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        s0_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=params,
        sag_compensation=use_sag,
        label="fold2_s0_carry",
        trace=trace,
    )

    # Pre-lower rigid-wrist PBVS observation & causal far-hem re-anchoring.
    pbvs_info: dict[str, Any] = {"applied": False, "reason": "no_wrist_detector"}
    t_l_apex, t_r_apex, q_l_apex, q_r_apex = _read_palm_poses(ctx, geom, params=params, trace=trace)
    nip_l_meas = profile.nip_position_from_palm(t_l_apex[:3, 3], q_l_apex)
    nip_r_meas = profile.nip_position_from_palm(t_r_apex[:3, 3], q_r_apex)
    target_l, target_r = receive_nip_l, receive_nip_r

    if detector is not None:
        status_apex = _read_status_busy_safe(ctx, params, trace, "fold2_apex_status")
        openings_apex = _read_gripper_openings(status_apex, profile)
        _, cams_apex = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=params, trace=trace)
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
    s1_res = _execute_move_pair_horizon_safe(
        ctx,
        evo,
        s1_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=params,
        sag_compensation=use_sag,
        contact_stop=contact_stop,
        label="fold2_s1_laydown",
        trace=trace,
    )
    enforce_laydown = bool(params.get("verification", {}).get("enforce_laydown_gate", False))
    error = _check_laydown(ctx, s1_res, s1_wps[-1], profile, geom, params, trace)
    if error:
        if enforce_laydown or _is_tier3_laydown_error(error):
            return False, error, {"laydown": trace[-1]}
        trace.append({"event": "gate_bypassed", "gate": "laydown", "stage": "fold2_laydown", "reason": error})

    # Live S2: synchronized dual partial open (release_open_fraction ~ 0.316) to avoid corner drag.
    _execute_set_grip(
        evo, "both", release_open_rad, retain=False, wait_timeout_s=grip_wait_s,
        params=params, label="fold2_release", trace=trace,
    )

    # Live S3 & S4: horizontal slide-out (+27.9 mm) -> vertical lift clear (+40 mm).
    t_l_rel, t_r_rel, q_l_rel, q_r_rel = _read_palm_poses(ctx, geom, params=params, trace=trace)
    rel_nip_l = profile.nip_position_from_palm(t_l_rel[:3, 3], q_l_rel)
    rel_nip_r = profile.nip_position_from_palm(t_r_rel[:3, 3], q_r_rel)
    slide_wps, lift_wps = traj.fold2_withdraw_and_lift_waypoints(
        rel_nip_l, rel_nip_r, q_left, q_right, travel_dir_base, profile, table_plane, params
    )
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        slide_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=params,
        label="fold2_s3_withdraw",
        trace=trace,
    )
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        lift_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=params,
        label="fold2_s4_lift",
        trace=trace,
    )

    # Live S5: full open + optional configured park (or overhead wrist observe) posture.
    _execute_set_grip(
        evo, "both", full_open_rad, retain=False, wait_timeout_s=grip_wait_s,
        params=params, label="fold2_full_open", trace=trace,
    )
    park_cfg = params.get("park", {})
    rest_targets = park_cfg.get("rest_targets")
    parked = False
    if bool(park_cfg.get("enabled", False)) and isinstance(rest_targets, Mapping) and rest_targets:
        filtered = {
            str(k): float(v)
            for k, v in rest_targets.items()
            if str(k) not in fixed_sim_joints
        }
        if filtered:
            _execute_move_body_horizon_safe(
                ctx,
                evo,
                filtered,
                speed_scale=float(park_cfg.get("speed_scale", 0.5)),
                joint_vel_limits=joint_vel_limits,
                params=params,
                label="fold2_park",
                trace=trace,
            )
            parked = True
    if not parked and not has_calibrated_base:
        _move_to_observe_pose(
            ctx,
            evo,
            params,
            fixed_sim_joints,
            joint_vel_limits,
            execute=True,
            stage="fold2_verify_observe",
            trace=trace,
            final_only=True,
        )

    # 2 consecutive post-withdrawal settled observations (TASK.md terminal criterion 3).
    settle_s = float(params.get("verification", {}).get("post_release_settle_s", 0.15))
    status_end = _read_status_busy_safe(ctx, params, trace, "fold2_end_status")
    t_l_end, t_r_end, _, _ = _read_palm_poses(ctx, geom, params=params, trace=trace)
    openings_end = _read_gripper_openings(status_end, profile)
    _, cams_final_1 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=params, trace=trace)
    if settle_s > 0.0:
        time.sleep(min(settle_s, 1.0))
    _, cams_final_2 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=params, trace=trace)

    fp_1 = _segment_from_best_camera(
        cams_final_1, table_plane, perc, geom, profile, (t_l_end, t_r_end), openings_end, params, workspace_xy
    )
    fp_2 = _segment_from_best_camera(
        cams_final_2, table_plane, perc, geom, profile, (t_l_end, t_r_end), openings_end, params, workspace_xy
    )
    enforce_terminal = bool(params.get("verification", {}).get("enforce_terminal_gate", False))
    settled = perc.verify_settled_fold(fp_1, fp_2, initial_area_m2, expected_final_area_ratio, params)
    trace.append({"event": "fold2_terminal_verify", "enforced": enforce_terminal, **settled})
    fp_final = fp_2 if fp_2 is not None else fp_1
    terminal_ok = bool(settled["ok"])
    terminal_why = str(settled.get("reason", ""))
    if not terminal_ok and fp_final is not None and not enforce_terminal:
        trace.append({"event": "gate_bypassed", "gate": "terminal_verify", "reason": terminal_why})
        terminal_ok = True
        terminal_why = ""
    return (
        terminal_ok,
        terminal_why,
        {
            "causal_state": causal.to_dict(),
            "pbvs": pbvs_info,
            "final_footprint": None if fp_final is None else fp_final.to_dict(),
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
    if mode not in ("full_quarter_fold", "fold1_only", "fold2_only"):
        return _make_step_result(
            step="validate_parameters",
            ok=False,
            why=f"unsupported mode {mode!r}; expected 'full_quarter_fold', 'fold1_only', or 'fold2_only'",
            measured={"mode": mode},
        )

    active_profile_name = str(parameters.get("gripper_profile", ""))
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
    caps = _call_with_busy_retry(
        lambda: ctx.value("evo_capabilities"),
        parameters,
        "evo_capabilities",
        trace,
    )
    status = _read_status_busy_safe(ctx, parameters, trace, "startup_status")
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

    ver_cfg = parameters.get("verification", {})
    verify_urdf = bool(ver_cfg.get("verify_gripper_urdf", False))
    urdf_tol_m = float(ver_cfg.get("gripper_urdf_tol_m", 0.005))
    model_error = _check_gripper_model(ctx, profile, geom, tol_m=urdf_tol_m, params=parameters, trace=trace)
    trace.append(
        {
            "event": "gripper_model_check",
            "ok": model_error is None,
            "reason": model_error or "",
            "enforced": verify_urdf,
            "tol_m": urdf_tol_m,
        }
    )
    if model_error:
        if verify_urdf:
            _write_trace(output_dir, {"measured": {"gripper_profile": active_profile_name}, "trace": trace})
            return _make_step_result(
                step="station_check", ok=False, why=model_error, measured={"gripper_profile": active_profile_name},
            )
        trace.append({"event": "gate_bypassed", "gate": "verify_gripper_urdf", "reason": model_error})
    workspace_xy = _extract_workspace_xy(caps)
    joint_vel_limits = _extract_joint_velocity_limits(caps)
    grip_wait_s = _grip_wait_timeout_s(joint_vel_limits)
    has_impedance = _station_supports_tool(caps, "evo_set_impedance")
    has_ik = _station_supports_tool(caps, "evo_ik")
    dyn_cfg = parameters.get("dynamics", {})
    use_sag = bool(dyn_cfg.get("sag_compensation", True))
    use_contact_stop = bool(dyn_cfg.get("use_contact_stop", False))
    strict_dynamics = bool(dyn_cfg.get("strict_dynamics_check", False))
    use_sag, use_contact_stop, dynamics_error = _check_dynamics(
        ctx,
        caps,
        sag=use_sag,
        contact=use_contact_stop,
        strict=strict_dynamics,
        params=parameters,
        trace=trace,
    )
    if dynamics_error:
        _write_trace(
            output_dir,
            {"measured": {"sag_compensation": use_sag, "use_contact_stop": use_contact_stop}, "trace": trace},
        )
        return _make_step_result(
            step="station_check", ok=False, why=dynamics_error,
            measured={"sag_compensation": use_sag, "use_contact_stop": use_contact_stop},
        )

    t_l0, t_r0, q_l0, q_r0 = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
    openings0 = _read_gripper_openings(status, profile)
    _, cams0 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=parameters, trace=trace)
    has_calibrated_base = _has_calibrated_camera(cams0, "base")
    moved_to_observe = False

    def _refresh_initial_scene() -> None:
        nonlocal status, t_l0, t_r0, q_l0, q_r0, openings0, cams0, has_calibrated_base
        status = _read_status_busy_safe(ctx, parameters, trace, "refresh_scene_status")
        t_l0, t_r0, q_l0, q_r0 = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
        openings0 = _read_gripper_openings(status, profile)
        _, cams0 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=parameters, trace=trace)
        has_calibrated_base = _has_calibrated_camera(cams0, "base")

    # On wrist-only stations (no calibrated overhead base camera), move the arms
    # into the configured overhead wrist-viewing posture before initial table
    # calibration & localization so both wrists get an unobstructed full-table view.
    if (
        mode in ("full_quarter_fold", "fold1_only")
        and execute
        and not has_calibrated_base
        and not _at_observe_pose(status, parameters, fixed_sim_joints)
    ):
        attempted, obs_ok, _ = _move_to_observe_pose(
            ctx,
            evo,
            parameters,
            fixed_sim_joints,
            joint_vel_limits,
            execute=True,
            stage="initial_observe",
            trace=trace,
            final_only=False,
        )
        if attempted and obs_ok:
            moved_to_observe = True
            _refresh_initial_scene()

    # 2. Calibrate live tabletop plane in base_link (RGB-D plane fit, zero hardcoded height).
    table_plane, plane_err = _calibrate_table_plane(cams0, perc, geom, parameters)
    if table_plane is None and mode in ("full_quarter_fold", "fold1_only") and not moved_to_observe:
        attempted, obs_ok, obs_reason = _move_to_observe_pose(
            ctx,
            evo,
            parameters,
            fixed_sim_joints,
            joint_vel_limits,
            execute=execute,
            stage="initial_observe",
            trace=trace,
            final_only=False,
        )
        if attempted:
            if execute and obs_ok:
                moved_to_observe = True
                _refresh_initial_scene()
                table_plane, plane_err = _calibrate_table_plane(cams0, perc, geom, parameters)
            elif not execute:
                measured = {
                    "mode": mode,
                    "execute": False,
                    "gripper_profile": active_profile_name,
                    "plane_error": plane_err,
                    "observe_preview_ok": obs_ok,
                    "cameras_seen": sorted(cams0),
                    "trace_events": len(trace),
                }
                _write_trace(output_dir, {"measured": measured, "trace": trace})
                return _make_step_result(
                    step="calibrate_table_plane",
                    ok=False,
                    why="observe_pose_preview_ok_requires_execute" if obs_ok else obs_reason,
                    measured=measured,
                    frames=frames_log,
                    observation_ids=obs_ids,
                )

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

        def refuse_handoff(reason: str) -> Any:
            _write_trace(output_dir, {"measured": {"mode": mode, "reason": reason}, "trace": trace})
            return _make_step_result(
                step="fold2_handoff_check", ok=False, why=reason, measured={"mode": mode},
                frames=frames_log, observation_ids=obs_ids,
            )

        enforce_handoff = bool(parameters.get("verification", {}).get("enforce_fold2_handoff_gate", False))
        error = _grasp_error(status, profile, parameters)
        trace.append(
            {
                "event": "fold2_handoff_grasp_check",
                "ok": error is None,
                "reason": error or "",
                "enforced": enforce_handoff,
            }
        )
        if error:
            if enforce_handoff or error == "robot_feedback_not_fresh":
                return refuse_handoff(error)
            trace.append({"event": "gate_bypassed", "gate": "fold2_handoff_grasp", "reason": error})
            if execute:
                pk_close_rad = profile.opening_fraction_to_joint_rad(
                    float(parameters.get("pickup", {}).get("closed_fraction", 0.021097))
                )
                _execute_set_grip(
                    evo, "both", pk_close_rad, retain=True, wait_timeout_s=grip_wait_s,
                    params=parameters, label="fold2_handoff_close", trace=trace,
                )
                status = _read_status_busy_safe(ctx, parameters, trace, "fold2_handoff_status")
                openings0 = _read_gripper_openings(status, profile)
        if fp_scene is None:
            return refuse_handoff("missing_handoff_towel")
        # Match the segmented towel, not an arbitrary object between the pads.
        appearance = fp_scene.appearance
        detector = perc.WristHemDetector(profile, appearance, table_plane, parameters)
        nips = np.vstack([start_nip_l, start_nip_r])
        nip_heights = table_plane.height_above(nips)
        verify = parameters["verification"]
        min_lift = float(verify["min_proof_lift_m"])
        radius = float(verify["cloth_patch_radius_m"])
        verified_hands = [False, False]
        for camera in cams0.values():
            heights = detector.grasp_heights(camera, (t_l0, t_r0), openings0, nips, parameters)
            for idx, (h, z) in enumerate(zip(heights, nip_heights)):
                if h is not None and h >= min_lift and z >= min_lift and abs(h - z) <= radius:
                    verified_hands[idx] = True
            if all(verified_hands):
                break
        trace.append(
            {
                "event": "fold2_handoff_lift_check",
                "ok": all(verified_hands),
                "verified_hands": verified_hands,
                "enforced": enforce_handoff,
            }
        )
        if not all(verified_hands):
            if enforce_handoff:
                return refuse_handoff("missing_lifted_cloth_at_handoff")
            trace.append(
                {
                    "event": "gate_bypassed",
                    "gate": "fold2_handoff_lift",
                    "reason": "missing_lifted_cloth_at_handoff",
                }
            )

        # Determine Fold-2 receiving far hem & crease from live cloth geometry.
        start_2d = table_plane.base_to_table_2d(np.vstack([start_nip_l, start_nip_r]))
        hem_vec_2d = start_2d[0] - start_2d[1]
        hem_span = float(np.linalg.norm(hem_vec_2d))
        if hem_span < 0.05:
            return refuse_handoff("bimanual_handoff_span_too_narrow")
        hem_dir_2d = hem_vec_2d / hem_span
        fwd_2d = np.array([hem_dir_2d[1], -hem_dir_2d[0]], dtype=np.float64)
        corners_2d = table_plane.base_to_table_2d(np.vstack(list(fp_scene.corners_base.values())))
        relative = corners_2d - start_2d.mean(axis=0)
        if relative.mean(axis=0) @ fwd_2d < 0:
            fwd_2d = -fwd_2d
        projections = np.sort(relative @ fwd_2d)
        # Both hands must be at the same observed edge. Never extend a short
        # or missing receiving edge with a nominal travel distance.
        edge_aligned = bool(np.max(np.abs(projections[:2])) <= radius and np.ptp(projections[2:]) <= radius)
        trace.append(
            {
                "event": "fold2_handoff_edge_check",
                "ok": edge_aligned,
                "projections_m": [round(float(v), 4) for v in projections],
                "enforced": enforce_handoff,
            }
        )
        if not edge_aligned:
            if enforce_handoff:
                return refuse_handoff("handoff_edge_misaligned")
            trace.append({"event": "gate_bypassed", "gate": "fold2_handoff_edge", "reason": "handoff_edge_misaligned"})
        carry_dist_m = float(np.mean(projections[2:]))
        if carry_dist_m < float(parameters["fold2"]["min_carry_distance_m"]):
            return refuse_handoff("handoff_receiving_hem_too_close")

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
            initial_area_m2=fp_scene.area_m2,
            expected_final_area_ratio=0.50,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            has_calibrated_base=has_calibrated_base,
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
            step=("fold2_complete" if execute else "preview_complete") if ok_f2 else "fold2_failed",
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
    if fp_init is None and not moved_to_observe:
        attempted, obs_ok, obs_reason = _move_to_observe_pose(
            ctx,
            evo,
            parameters,
            fixed_sim_joints,
            joint_vel_limits,
            execute=execute,
            stage="initial_localize_observe",
            trace=trace,
            final_only=False,
        )
        if attempted:
            if execute and obs_ok:
                moved_to_observe = True
                _refresh_initial_scene()
                refit_plane, _ = _calibrate_table_plane(cams0, perc, geom, parameters)
                if refit_plane is not None:
                    table_plane = refit_plane
                    trace.append({"event": "table_plane_recalibrated", **table_plane.to_dict()})
                fp_init = _segment_from_best_camera(
                    cams0, table_plane, perc, geom, profile, (t_l0, t_r0), openings0, parameters, workspace_xy
                )
            elif not execute:
                measured = {
                    "mode": mode,
                    "execute": False,
                    "gripper_profile": active_profile_name,
                    "table_plane": table_plane.to_dict(),
                    "observe_preview_ok": obs_ok,
                    "trace_events": len(trace),
                }
                _write_trace(output_dir, {"measured": measured, "trace": trace})
                return _make_step_result(
                    step="localize_initial_towel",
                    ok=False,
                    why="observe_pose_preview_ok_requires_execute" if obs_ok else obs_reason,
                    measured=measured,
                    frames=frames_log,
                    observation_ids=obs_ids,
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

    # Plan Fold 1 along the long (or preferred symmetric near-to-far) axis.
    plan1 = traj.choose_fold_plan(fp_init, 1, table_plane, parameters)

    # Optional reach-centering pre-pull when the far receiving hem exceeds arm reach.
    pre_pull_m = traj.compute_pre_pull_distance_m(plan1, parameters)
    pre_pull_executed = False
    if pre_pull_m > 0.0:
        pp_params: dict[str, Any] = dict(parameters)
        pp_plan = plan1

        def _build_pre_pull_legs(cand_plan: Any, cand_params: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            cand_pull = traj.compute_pre_pull_distance_m(cand_plan, cand_params)
            if cand_pull <= 0.0:
                rc_c = cand_params.get("reach", {})
                min_x_c = float(rc_c.get("min_reachable_nip_x_m", 0.42))
                near_x_c = min(float(cand_plan.left_grasp_base[0]), float(cand_plan.right_grasp_base[0]))
                cand_pull = min(pre_pull_m, max(0.02, near_x_c - min_x_c))
            cand_legs = traj.pre_pull_waypoints(cand_plan, cand_pull, profile, table_plane, cand_params)
            return cand_legs, list(cand_legs["approach_and_gather"]) + list(cand_legs["slide"][-1:])

        def _reobserve_for_pre_pull() -> Any | None:
            nonlocal fp_init
            if not has_calibrated_base and not _at_observe_pose(
                _read_status_busy_safe(ctx, parameters, trace, "pre_pull_reobs_status"), parameters, fixed_sim_joints
            ):
                _move_to_observe_pose(
                    ctx,
                    evo,
                    parameters,
                    fixed_sim_joints,
                    joint_vel_limits,
                    execute=True,
                    stage="pre_pull_ik_reobserve",
                    trace=trace,
                    final_only=True,
                )
            _refresh_initial_scene()
            fp_new = _segment_from_best_camera(
                cams0, table_plane, perc, geom, profile, (t_l0, t_r0), openings0, parameters, workspace_xy
            )
            if fp_new is not None:
                fp_init = fp_new
            return fp_new

        pp_legs, pp_check_wps = _build_pre_pull_legs(pp_plan, pp_params)
        pk_cfg = parameters.get("pickup", {})
        pp_open_rad = profile.opening_fraction_to_joint_rad(float(pk_cfg.get("open_fraction", 0.72)))
        pp_close_rad = profile.opening_fraction_to_joint_rad(float(pk_cfg.get("closed_fraction", 0.021097)))
        pp_full_open_rad = profile.opening_fraction_to_joint_rad(float(pk_cfg.get("full_open_fraction", 1.0)))
        trace.append(
            {
                "event": "pre_pull_planned",
                "pull_distance_m": round(float(pre_pull_m), 4),
                "far_x_m": round(max(float(plan1.left_receive_base[0]), float(plan1.right_receive_base[0])), 4),
                "near_x_m": round(min(float(plan1.left_grasp_base[0]), float(plan1.right_grasp_base[0])), 4),
                "execute": execute,
            }
        )
        ok_pp_ik, why_pp_ik, pp_plan, pp_params, pp_legs, pp_hover_joints, fp_init, pp_reobs = _preflight_approach_ik(
            ctx=ctx,
            plan=pp_plan,
            legs=pp_legs,
            check_wps=pp_check_wps,
            footprint=fp_init,
            fold_index=1,
            table_plane=table_plane,
            params=pp_params,
            traj=traj,
            build_legs_fn=_build_pre_pull_legs,
            reobserve_fn=_reobserve_for_pre_pull if execute else None,
            previous_travel_dir_base=None,
            workspace_xy=workspace_xy,
            apply_reach_clamp=False,
            fixed_sim_joints=fixed_sim_joints,
            joint_vel_limits=joint_vel_limits,
            sag_compensation=use_sag,
            has_ik=has_ik,
            execute=execute,
            label="pre_pull_approach",
            trace=trace,
        )
        if not ok_pp_ik:
            measured = {
                "mode": mode,
                "execute": execute,
                "initial_footprint": fp_init.to_dict(),
                "pre_pull_distance_m": round(float(pre_pull_m), 4),
                "trace_events": len(trace),
            }
            _write_trace(output_dir, {"measured": measured, "trace": trace})
            return _make_step_result(
                step="pre_pull",
                ok=False,
                why=why_pp_ik,
                measured=measured,
                frames=frames_log,
                observation_ids=obs_ids,
            )
        if not execute:
            ok_pp = True
            ok_pp &= _preview_action(
                ctx,
                {"kind": "set_grip", "side": "both", "position_rad": pp_open_rad, "retain": False},
                "pre_pull_open",
                trace,
                params=pp_params,
            )
            ok_pp_app, why_pp_app, pp_plan, pp_params, pp_legs, fp_init = _execute_approach_with_ik_fallback(
                ctx=ctx,
                evo=evo,
                plan=pp_plan,
                legs=pp_legs,
                footprint=fp_init,
                fold_index=1,
                table_plane=table_plane,
                geom=geom,
                traj=traj,
                params=pp_params,
                build_legs_fn=_build_pre_pull_legs,
                reobserve_fn=None,
                previous_travel_dir_base=None,
                workspace_xy=workspace_xy,
                apply_reach_clamp=False,
                fixed_sim_joints=fixed_sim_joints,
                joint_vel_limits=joint_vel_limits,
                sag_compensation=use_sag,
                has_ik=has_ik,
                execute=False,
                label="pre_pull_approach",
                trace=trace,
                hover_joints_override=pp_hover_joints,
                already_reobserved=pp_reobs,
            )
            ok_pp &= ok_pp_app
            ok_pp &= _preview_action(
                ctx,
                {"kind": "set_grip", "side": "both", "position_rad": pp_close_rad, "retain": True},
                "pre_pull_close",
                trace,
                params=pp_params,
            )
            ok_pp &= _preview_action(
                ctx,
                {
                    "kind": "move_pair",
                    "frame": "base_link",
                    "waypoints": _scale_pair_waypoints(pp_legs["slide"], joint_vel_limits, pp_params),
                    **({"sag_compensation": True} if use_sag else {}),
                },
                "pre_pull_slide",
                trace,
                params=pp_params,
            )
            ok_pp &= _preview_action(
                ctx,
                {"kind": "set_grip", "side": "both", "position_rad": pp_full_open_rad, "retain": False},
                "pre_pull_release",
                trace,
                params=pp_params,
            )
            ok_pp &= _preview_action(
                ctx,
                {
                    "kind": "move_pair",
                    "frame": "base_link",
                    "waypoints": _scale_pair_waypoints(pp_legs["lift_clear"], joint_vel_limits, pp_params),
                },
                "pre_pull_lift_clear",
                trace,
                params=pp_params,
            )
            if not ok_pp:
                measured = {
                    "mode": mode,
                    "execute": False,
                    "initial_footprint": fp_init.to_dict(),
                    "pre_pull_distance_m": round(float(pre_pull_m), 4),
                    "trace_events": len(trace),
                }
                _write_trace(output_dir, {"measured": measured, "trace": trace})
                return _make_step_result(
                    step="pre_pull",
                    ok=False,
                    why=why_pp_app or "pre_pull_preview_refused",
                    measured=measured,
                    frames=frames_log,
                    observation_ids=obs_ids,
                )
            pull_vec = np.asarray(pp_legs["pull_vector_base"], dtype=np.float64)
            shifted_corners = {k: (np.asarray(v, dtype=np.float64) + pull_vec) for k, v in fp_init.corners_base.items()}
            fp_shifted = dc_replace(
                fp_init,
                corners_base=shifted_corners,
                center_base=fp_init.center_base + pull_vec,
            )
            plan1 = traj.choose_fold_plan(fp_shifted, 1, table_plane, parameters)
        else:
            _maybe_set_impedance(
                ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=pp_params, trace=trace
            )
            _execute_set_grip(
                evo, "both", pp_open_rad, retain=False, wait_timeout_s=grip_wait_s,
                params=pp_params, label="pre_pull_open", trace=trace,
            )
            ok_pp_app, why_pp_app, pp_plan, pp_params, pp_legs, fp_init = _execute_approach_with_ik_fallback(
                ctx=ctx,
                evo=evo,
                plan=pp_plan,
                legs=pp_legs,
                footprint=fp_init,
                fold_index=1,
                table_plane=table_plane,
                geom=geom,
                traj=traj,
                params=pp_params,
                build_legs_fn=_build_pre_pull_legs,
                reobserve_fn=_reobserve_for_pre_pull,
                previous_travel_dir_base=None,
                workspace_xy=workspace_xy,
                apply_reach_clamp=False,
                fixed_sim_joints=fixed_sim_joints,
                joint_vel_limits=joint_vel_limits,
                sag_compensation=use_sag,
                has_ik=has_ik,
                execute=True,
                label="pre_pull_approach",
                trace=trace,
                hover_joints_override=pp_hover_joints,
                already_reobserved=pp_reobs,
            )
            if not ok_pp_app:
                measured = {
                    "mode": mode,
                    "execute": True,
                    "initial_footprint": fp_init.to_dict(),
                    "pre_pull_distance_m": round(float(pre_pull_m), 4),
                    "trace_events": len(trace),
                }
                _write_trace(output_dir, {"measured": measured, "trace": trace})
                return _make_step_result(
                    step="pre_pull",
                    ok=False,
                    why=why_pp_app,
                    measured=measured,
                    frames=frames_log,
                    observation_ids=obs_ids,
                )
            _execute_set_grip(
                evo, "both", pp_close_rad, retain=True, wait_timeout_s=grip_wait_s,
                params=pp_params, label="pre_pull_close", trace=trace,
            )
            _execute_move_pair_horizon_safe(
                ctx,
                evo,
                pp_legs["slide"],
                geom=geom,
                joint_vel_limits=joint_vel_limits,
                params=pp_params,
                sag_compensation=use_sag,
                label="pre_pull_slide",
                trace=trace,
            )
            _execute_set_grip(
                evo, "both", pp_full_open_rad, retain=False, wait_timeout_s=grip_wait_s,
                params=pp_params, label="pre_pull_release", trace=trace,
            )
            _execute_move_pair_horizon_safe(
                ctx,
                evo,
                pp_legs["lift_clear"],
                geom=geom,
                joint_vel_limits=joint_vel_limits,
                params=pp_params,
                label="pre_pull_lift_clear",
                trace=trace,
            )
            pre_pull_executed = True
            if not has_calibrated_base:
                _move_to_observe_pose(
                    ctx,
                    evo,
                    parameters,
                    fixed_sim_joints,
                    joint_vel_limits,
                    execute=True,
                    stage="post_pre_pull_observe",
                    trace=trace,
                    final_only=True,
                )
            _refresh_initial_scene()
            fp_pulled = _segment_from_best_camera(
                cams0, table_plane, perc, geom, profile, (t_l0, t_r0), openings0, parameters, workspace_xy
            )
            if fp_pulled is not None:
                fp_init = fp_pulled
                trace.append({"event": "post_pre_pull_towel_localized", **fp_init.to_dict()})
                plan1 = traj.choose_fold_plan(fp_init, 1, table_plane, parameters)

    plan1, clamp1_info = traj.clamp_fold_plan_reach(plan1, table_plane, parameters)
    if clamp1_info is not None:
        trace.append({"event": "fold_reach_clamped", "fold": 1, **clamp1_info})

    ok_pk1, why_pk1, plan1 = _execute_pickup_with_retry(
        ctx=ctx,
        evo=evo,
        plan=plan1,
        footprint=fp_init,
        appearance=fp_init.appearance,
        previous_travel_dir_base=None,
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
        has_ik=has_ik,
        execute=execute,
        fixed_sim_joints=fixed_sim_joints,
        joint_vel_limits=joint_vel_limits,
        has_calibrated_base=has_calibrated_base,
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
        t_l1, t_r1, q_l1, q_r1 = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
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
                "waypoints": _scale_pair_waypoints(f1_carry_wps, joint_vel_limits, parameters),
                **({"sag_compensation": True} if use_sag else {}),
            },
            "fold1_carry",
            trace,
            params=parameters,
        )
        ok_p &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(f1_lower_wps, joint_vel_limits, parameters),
                **({"sag_compensation": True} if use_sag else {}),
                **({"contact_stop": f1_contact_stop} if f1_contact_stop is not None else {}),
            },
            "fold1_lower",
            trace,
            params=parameters,
        )
        ok_p &= _preview_action(
            ctx,
            {"kind": "set_grip", "side": "both", "position_rad": f1_release_rad, "retain": False},
            "fold1_release",
            trace,
            params=parameters,
        )
        ok_p &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(f1_slide_wps, joint_vel_limits, parameters),
            },
            "fold1_withdraw",
            trace,
            params=parameters,
        )
        ok_p &= _preview_action(
            ctx,
            {
                "kind": "move_pair",
                "frame": "base_link",
                "waypoints": _scale_pair_waypoints(f1_lift_wps, joint_vel_limits, parameters),
            },
            "fold1_lift",
            trace,
            params=parameters,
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
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        f1_carry_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=parameters,
        sag_compensation=use_sag,
        label="fold1_carry",
        trace=trace,
    )
    _maybe_set_impedance(ctx, preset="compliant_surface", enabled=has_impedance, execute=True, params=parameters, trace=trace)
    lower = _execute_move_pair_horizon_safe(
        ctx,
        evo,
        f1_lower_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=parameters,
        sag_compensation=use_sag,
        contact_stop=f1_contact_stop,
        label="fold1_lower",
        trace=trace,
    )
    enforce_laydown = bool(parameters.get("verification", {}).get("enforce_laydown_gate", False))
    error = _check_laydown(ctx, lower, f1_lower_wps[-1], profile, geom, parameters, trace)
    if error:
        if enforce_laydown or _is_tier3_laydown_error(error):
            _write_trace(output_dir, {"trace": trace})
            return _make_step_result(
                step="fold1_laydown", ok=False, why=error, measured={"laydown": trace[-1]},
                frames=frames_log, observation_ids=obs_ids,
            )
        trace.append({"event": "gate_bypassed", "gate": "laydown", "stage": "fold1_laydown", "reason": error})
    _execute_set_grip(
        evo, "both", f1_release_rad, retain=False, wait_timeout_s=grip_wait_s,
        params=parameters, label="fold1_release", trace=trace,
    )

    t_l1r, t_r1r, q_l1r, q_r1r = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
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
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        f1_slide_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=parameters,
        label="fold1_withdraw",
        trace=trace,
    )
    _execute_move_pair_horizon_safe(
        ctx,
        evo,
        f1_lift_wps,
        geom=geom,
        joint_vel_limits=joint_vel_limits,
        params=parameters,
        label="fold1_lift",
        trace=trace,
    )
    _execute_set_grip(
        evo, "both", f1_full_open_rad, retain=False, wait_timeout_s=grip_wait_s,
        params=parameters, label="fold1_full_open", trace=trace,
    )

    # Verify Fold 1 half-fold (~50% area) and localize for Fold 2.
    if not has_calibrated_base:
        _move_to_observe_pose(
            ctx,
            evo,
            parameters,
            fixed_sim_joints,
            joint_vel_limits,
            execute=True,
            stage="fold1_verify_observe",
            trace=trace,
            final_only=True,
        )
    status_mid = _read_status_busy_safe(ctx, parameters, trace, "fold1_verify_status")
    t_lm, t_rm, _, _ = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
    openings_mid = _read_gripper_openings(status_mid, profile)
    _, cams_mid_1 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=parameters, trace=trace)
    _, cams_mid_2 = _observe_scene(ctx, perc, workspace, frames_log, obs_ids, params=parameters, trace=trace)
    fp_mid_1 = _segment_from_best_camera(
        cams_mid_1, table_plane, perc, geom, profile, (t_lm, t_rm), openings_mid, parameters, workspace_xy
    )
    fp_mid_2 = _segment_from_best_camera(
        cams_mid_2, table_plane, perc, geom, profile, (t_lm, t_rm), openings_mid, parameters, workspace_xy
    )
    enforce_mid_fold = bool(parameters.get("verification", {}).get("enforce_mid_fold_gate", False))
    mid_ver = perc.verify_settled_fold(fp_mid_1, fp_mid_2, fp_init.area_m2, 0.50, parameters)
    trace.append({"event": "fold1_half_fold_verify", "enforced": enforce_mid_fold, **mid_ver})
    fp_mid = fp_mid_2 if fp_mid_2 is not None else fp_mid_1
    if fp_mid is None or (enforce_mid_fold and not mid_ver["ok"]):
        measured = {
            "mode": mode,
            "execute": True,
            "initial_footprint": fp_init.to_dict(),
            "mid_footprint": None if fp_mid is None else fp_mid.to_dict(),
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
    if not mid_ver["ok"]:
        trace.append(
            {
                "event": "gate_bypassed",
                "gate": "mid_fold",
                "reason": str(mid_ver.get("reason", "unknown")),
            }
        )

    if mode == "fold1_only":
        park_cfg = parameters.get("park", {})
        rest_targets = park_cfg.get("rest_targets")
        if bool(park_cfg.get("enabled", False)) and isinstance(rest_targets, Mapping) and rest_targets:
            park_targets = {
                str(k): float(v)
                for k, v in rest_targets.items()
                if str(k) not in fixed_sim_joints
            }
            if park_targets:
                _execute_move_body_horizon_safe(
                    ctx,
                    evo,
                    park_targets,
                    speed_scale=float(park_cfg.get("speed_scale", 0.5)),
                    joint_vel_limits=joint_vel_limits,
                    params=parameters,
                    label="fold1_park",
                    trace=trace,
                )
        measured = {
            "mode": mode,
            "execute": True,
            "gripper_profile": active_profile_name,
            "table_plane": table_plane.to_dict(),
            "initial_footprint": fp_init.to_dict(),
            "mid_footprint": fp_mid.to_dict(),
            "fold1_verification": mid_ver,
            "fold1_direction": plan1.direction_name,
            "pre_pull_executed": pre_pull_executed,
            "trace_events": len(trace),
        }
        _write_trace(output_dir, {"measured": measured, "trace": trace})
        return _make_step_result(
            step="fold1_complete",
            ok=True,
            why="",
            measured=measured,
            frames=frames_log,
            observation_ids=obs_ids,
        )

    # Plan & execute Fold 2 (symmetric near-to-far when avoid_cross_body_side_fold is enabled).
    plan2 = traj.choose_fold_plan(
        fp_mid, 2, table_plane, parameters, previous_travel_dir_base=plan1.travel_dir_base
    )
    plan2, clamp2_info = traj.clamp_fold_plan_reach(plan2, table_plane, parameters)
    if clamp2_info is not None:
        trace.append({"event": "fold_reach_clamped", "fold": 2, **clamp2_info})
    ok_pk2, why_pk2, plan2 = _execute_pickup_with_retry(
        ctx=ctx,
        evo=evo,
        plan=plan2,
        footprint=fp_mid,
        appearance=fp_mid.appearance,
        previous_travel_dir_base=plan1.travel_dir_base,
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
        has_ik=has_ik,
        execute=True,
        fixed_sim_joints=fixed_sim_joints,
        joint_vel_limits=joint_vel_limits,
        has_calibrated_base=has_calibrated_base,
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
            "mid_footprint": fp_mid.to_dict(),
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

    t_l2, t_r2, q_l2, q_r2 = _read_palm_poses(ctx, geom, params=parameters, trace=trace)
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
        appearance=fp_mid.appearance,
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
        joint_vel_limits=joint_vel_limits,
        has_calibrated_base=has_calibrated_base,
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
        "mid_footprint": fp_mid.to_dict(),
        "fold1_verification": mid_ver,
        "fold1_direction": plan1.direction_name,
        "fold2_direction": plan2.direction_name,
        "pre_pull_executed": pre_pull_executed,
        "trace_events": len(trace),
        **f2_details,
    }
    _write_trace(output_dir, {"measured": measured, "trace": trace})
    return _make_step_result(
        step="quarter_fold_complete" if ok_f2 else "fold2_failed",
        ok=ok_f2,
        why=why_f2,
        measured=measured,
        frames=frames_log,
        observation_ids=obs_ids,
    )
