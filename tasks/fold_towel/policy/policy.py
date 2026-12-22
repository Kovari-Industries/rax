"""Slim, closed-loop OpenArm towel-fold Pixel-Code-Policy bundle for Evo v3.

Supports ``"observe_only"``, ``"full_quarter_fold"``, ``"fold1_only"`` and ``"fold2_only"``
controlled via ``parameters["mode"]`` strictly over the RAX MCP ``Context``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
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
    if mod_name in sys.modules:
        return sys.modules[mod_name]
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


def _contact_stop(side: str, normal: np.ndarray, params: Mapping[str, Any]) -> dict[str, Any]:
    dyn = params.get("dynamics", {})
    return {"side": side, "normal_base": [round(float(-v), 6) for v in np.asarray(normal, dtype=np.float64)],
            "max_normal_n": float(dyn.get("contact_stop_max_normal_n", 4.0)),
            "min_z_score": float(dyn.get("contact_stop_min_z_score", 3.5)),
            "debounce_ticks": int(dyn.get("contact_stop_debounce_ticks", 3))}


def _is_fatal_laydown(error: str) -> bool:
    return error.startswith("laydown_interrupted:") or error == "robot_feedback_not_fresh"


class FoldRunner:
    """Shared-state runner for ``fold_towel`` with unified preview/execute and bring-up gates."""

    def __init__(
        self, ctx: Any, parameters: Mapping[str, Any], *,
        execute: bool, workspace: Path | None, output_dir: Path | None,
    ) -> None:
        self.ctx, self.params = ctx, dict(parameters)
        self.mode = str(self.params.get("mode", "full_quarter_fold"))
        self.execute = bool(execute)
        self.workspace = Path(workspace) if workspace is not None else None
        self.output_dir = Path(output_dir) if output_dir is not None else None

        self.geom = _load_bundle_module("geometry")
        self.perc = _load_bundle_module("perception")
        self.traj = _load_bundle_module("trajectories")
        self.checks = _load_bundle_module("qualification").ApproachChecks(self)
        self.pickup = _load_bundle_module("pickup").StationPickup(self, _contact_stop)
        self.evo_sdk, self.contract = _import_sdk("evo"), _import_sdk("policy_contract")
        self.evo = self.evo_sdk.Evo(ctx)
        self.contact_ik = _import_sdk("contact_ik")

        self.profile_name = str(self.params.get("gripper_profile", "openarm_fine_tip"))
        self.profile: Any = None
        self.caps: dict[str, Any] = {}
        self.status: dict[str, Any] = {}
        self.fixed_sim_joints: set[str] = set()
        self.workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.joint_vel_limits: dict[str, float] = {}
        self.grip_wait_s = 25.0
        self.has_impedance = self.has_ik = self.use_sag = self.use_contact_stop = self.has_calibrated_base = False
        self.table_plane: Any = None
        self.appearance: Any = None
        self.frames_log: list[str] = []
        self.obs_ids: list[str] = []
        self.last_observation: dict[str, Any] = {}
        self.observe_frame: dict[str, Any] = {}
        self.trace: list[dict[str, Any]] = []
        self.measured: dict[str, Any] = {"mode": self.mode, "execute": self.execute, "gripper_profile": self.profile_name}
        self._trace_written = False

    @property
    def dyn(self) -> Mapping[str, Any]:
        return self.params.get("dynamics", {})

    @property
    def backoff(self) -> tuple[float, ...]:
        raw = self.dyn.get("model_busy_backoff_s", (0.05, 0.08, 0.12, 0.15))
        return tuple(float(d) for d in raw if isinstance(d, (int, float)) and float(d) >= 0.0)

    def _motion_kw(self) -> dict[str, Any]:
        return {
            "joint_vel_limits": self.joint_vel_limits,
            "max_horizon_s": float(self.dyn.get("max_action_horizon_s", 22.0)),
            "rate_limit_max_retries": int(self.dyn.get("rate_limit_max_retries", 4)),
            "rate_limit_speed_factor": float(self.dyn.get("rate_limit_speed_factor", 0.65)),
            "rate_limit_min_speed_scale": float(self.dyn.get("rate_limit_min_speed_scale", 0.15)),
            "backoff_s": self.backoff,
        }

    def write_trace(self, measured: Mapping[str, Any] | None = None) -> None:
        if self.output_dir is None:
            return
        if measured is not None:
            self.measured = dict(measured)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {"measured": {**self.measured, "trace_events": len(self.trace)}, "trace": self.trace}
        (self.output_dir / "trace.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        self._trace_written = True

    def result(self, step: str, ok: bool, why: str = "", measured: Mapping[str, Any] | None = None) -> Any:
        data = {**(self.measured if measured is None else measured)}
        data.setdefault("mode", self.mode)
        data.setdefault("execute", self.execute)
        data.setdefault("gripper_profile", self.profile_name)
        readiness = next((e for e in self.trace if e.get("event") == "pickup_readiness"), None)
        if readiness:
            data["pickup_readiness"] = {"ready": readiness["ready"], "reason": readiness["reason"]}
        agreement = next((e for e in self.trace if e.get("event") == "view_agreement"), None)
        if agreement is not None:
            data.setdefault("view_agreement", agreement)
        data["trace_events"] = len(self.trace)
        data["goal_achieved"] = bool(ok and self.mode != "observe_only" and self.execute and not any(ev.get("event") == "gate_bypassed" for ev in self.trace))
        self.write_trace(data)
        return self.contract.PolicyStepResult(step=step, ok=bool(ok), measured=data, why=why, frames=tuple(self.frames_log), observation_ids=tuple(self.obs_ids))

    def gate(self, name: str, ok: bool, reason: str, *, stage: str = "", enforced: bool = False, fatal: bool = False) -> bool:
        if ok:
            return True
        if fatal or enforced:
            return False
        self.trace.append({"event": "gate_bypassed", "gate": name, "stage": stage, "reason": reason})
        return True

    def read_status(self, label: str = "evo_status") -> dict[str, Any]:
        return self.evo.status_safe(backoff_s=self.backoff, label=label, trace=self.trace)

    def read_palms(
        self, label: str = "evo_fk_palms", *, joints: Mapping[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        def _fk() -> dict[str, Any]:
            return self.evo.fk_safe(["left_palm", "right_palm"], joints=joints, backoff_s=self.backoff, label=label, trace=self.trace)

        try:
            reply = _fk()
        except RuntimeError as exc:
            if not self.evo_sdk.is_model_timeout(str(exc), "evo_fk"):
                raise
            delay_s = float(self.dyn.get("palm_fk_timeout_retry_s", 0.25))
            self.trace.append({"event": "palm_fk_timeout_retry", "label": label, "delay_s": delay_s, "reason": str(exc)})
            time.sleep(delay_s)
            reply = _fk()
        poses = reply["poses"]
        return (
            self.geom.pose_to_se3(poses["left_palm"]), self.geom.pose_to_se3(poses["right_palm"]),
            self.geom.normalize_quat_xyzw(poses["left_palm"]["quaternion_xyzw"]),
            self.geom.normalize_quat_xyzw(poses["right_palm"]["quaternion_xyzw"]),
        )

    def set_impedance(self, key: str, *, side: str | None = None) -> None:
        preset = self.dyn.get(key)
        prefix = key.removesuffix("_impedance_preset")
        self.evo.set_impedance_preset(
            str(preset) if preset else None, enabled=self.has_impedance, execute=self.execute,
            required=self.pickup.active, sides=(side,) if side else ("left", "right"),
            valid_for_s=float(self.dyn.get("impedance_valid_for_s", 30.0)),
            kp_scale=self.dyn.get(f"{prefix}_kp_scale"),
            kd_scale=self.dyn.get(f"{prefix}_kd_scale"),
            target_stiffness_xyz_n_m=self.dyn.get(f"{prefix}_stiffness_xyz_n_m"),
            backoff_s=self.backoff, trace=self.trace,
        )

    def record_keyframe(self, tag: str, obs_id: str | None, cams: Mapping[str, dict[str, Any]], **extra: Any) -> None:
        self.trace.append({
            "event": "keyframe", "tag": tag, "observation_id": obs_id,
            "cameras": {k: v["path"] for k, v in cams.items() if isinstance(v.get("path"), str)}, **extra,
        })

    def observe(self, tag: str | None = None, **extra: Any) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        obs = self.evo_sdk.call_with_busy_retry(
            lambda: self.ctx.value("evo_observe", include_images=False),
            backoff_s=self.backoff, label="evo_observe", trace=self.trace,
        )
        self.last_observation = obs
        oid = obs.get("observation_id") or obs.get("frame_id") or obs.get("id")
        if isinstance(oid, str) and oid:
            self.obs_ids.append(oid)
        cams = self.perc.load_camera_frames_from_observation(obs, self.workspace)
        self.frames_log.extend(c["path"] for c in cams.values() if isinstance(c.get("path"), str) and c["path"])
        if tag is not None:
            self.record_keyframe(tag, oid if isinstance(oid, str) else None, cams, **extra)
            if tag == "observe":
                self.observe_frame = self.trace[-1]
        return obs, cams

    def preview_action(
        self, action: Mapping[str, Any], label: str, *, sag: bool = False, contact_stop: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        payload = dict(action)
        kind = payload["kind"]
        if kind == "move_pair":
            payload["frame"] = payload.get("frame", "base_link")
            payload["waypoints"] = self.evo_sdk.scale_pair_waypoints(action["waypoints"], self.joint_vel_limits)
            if sag:
                payload["sag_compensation"] = True
            if contact_stop is not None:
                payload["contact_stop"] = contact_stop
        elif kind == "move_body":
            payload["speed_scale"] = self.evo_sdk.effective_speed_scale(
                float(action.get("speed_scale", 1.0)), self.joint_vel_limits,
            )
        return self.evo.preview_safe(payload, backoff_s=self.backoff, label=label, trace=self.trace, joint_bounds=self.caps.get("joint_bounds"))

    def run_or_preview(
        self, action: Mapping[str, Any], label: str, *, sag: bool = False, contact_stop: dict[str, Any] | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        if self.mode == "observe_only":
            raise RuntimeError("Fold actions are disabled during wrist observation")
        if not self.execute:
            ok, reason = self.preview_action(action, label, sag=sag, contact_stop=contact_stop)
            return ok, reason, {}
        kind = str(action["kind"])
        if kind == "set_grip":
            res = self.evo.set_grip_safe(str(action["side"]), float(action["position_rad"]), retain=bool(action.get("retain", False)), wait_timeout_s=self.grip_wait_s, backoff_s=self.backoff, label=label, trace=self.trace)
            return True, "", res
        if kind == "move_body":
            res = self.evo.move_body_safe(action["targets"], speed_scale=float(action.get("speed_scale", 1.0)), wait_timeout_s=45.0, label=label, trace=self.trace, **self._motion_kw())
            return True, "", res
        if kind == "move_pair":
            kw = self._motion_kw()
            kw["max_action_horizon_s"] = kw.pop("max_horizon_s")
            res = self.evo.move_pair_safe(action["waypoints"], frame=str(action.get("frame", "base_link")), sag_compensation=sag, contact_stop=contact_stop, wait_timeout_s=45.0, slerp_fn=self.geom.slerp_xyzw, label=label, trace=self.trace, **kw)
            return True, "", res
        raise ValueError(f"Unsupported action kind: {kind!r}")

    def _grip(self, opening_fraction: float, label: str, *, retain: bool = False, side: str = "both") -> tuple[bool, str, dict[str, Any]]:
        pos = self.profile.opening_fraction_to_joint_rad(float(opening_fraction))
        return self.run_or_preview({"kind": "set_grip", "side": side, "position_rad": pos, "retain": retain}, label)

    def _pair(self, waypoints: list[dict[str, Any]], label: str, *, sag: bool = False, contact_stop: dict[str, Any] | None = None) -> tuple[bool, str, dict[str, Any]]:
        return self.run_or_preview({"kind": "move_pair", "waypoints": waypoints}, label, sag=sag, contact_stop=contact_stop)

    def move_observe(self, stage: str, *, final_only: bool = False) -> tuple[bool, bool, str]:
        return self.evo.move_to_observe_pose(
            self.params.get("observe"), fixed_sim_joints=self.fixed_sim_joints,
            execute=self.execute, stage=stage, final_only=final_only, trace=self.trace, **self._motion_kw(),
        )

    def _position_wrists(self) -> str | None:
        """Execute only the exact, individually previewed observation waypoints."""
        cfg = self.params["observe"]
        steps, speed, settle = self.evo_sdk.filter_observe_waypoints(cfg, self.fixed_sim_joints)
        arms = {f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)}
        if not steps or any(set(step) != arms for step in steps):
            return "invalid_observation_path"
        for i, targets in enumerate(steps):
            label = f"observe_waypoint_{i + 1}"
            status = self.read_status(label)
            error = self.evo_sdk.check_station_ready(status)
            if error or status.get("retained_grips"):
                return error or "retained_grip"
            ok, why = self.evo.preview_safe(
                {"kind": "move_body", "targets": targets, "speed_scale": speed},
                backoff_s=self.backoff, label=label, trace=self.trace,
            )
            if not ok:
                return why or "observation_preview_refused"
            self.evo.move_body(targets, speed_scale=speed, wait_timeout_s=45)
            time.sleep(settle)
            status = self.read_status(label + "_settled")
            if not self.evo_sdk.at_observe_pose(status, {**cfg, "waypoints": [targets]}):
                return "observation_waypoint_not_reached"
        return None

    def maybe_park(self, label: str) -> bool:
        park_cfg = self.params.get("park", {})
        rest = park_cfg.get("rest_targets")
        if not (self.execute and bool(park_cfg.get("enabled", False)) and isinstance(rest, Mapping) and rest):
            return False
        targets = {str(k): float(v) for k, v in rest.items() if str(k) not in self.fixed_sim_joints}
        if not targets:
            return False
        self.run_or_preview({"kind": "move_body", "targets": targets, "speed_scale": float(park_cfg.get("speed_scale", 0.5))}, label)
        return True

    def segment(self, cams: Mapping[str, dict[str, Any]], palms: tuple[np.ndarray, np.ndarray], openings: tuple[float, float]) -> Any | None:
        evidence: dict[str, Any] = {"event": "view_agreement"}
        fp = self.perc.segment_towel_from_cams(cams, self.table_plane, self.profile, palms, openings, self.params, self.workspace_xy, diagnostics=evidence)
        self.trace.append({**evidence, "ok": fp is not None})
        return fp

    def grasp_error(self, status: Mapping[str, Any]) -> str | None:
        return self.profile.grasp_aperture_error(status, float(self.params["verification"]["max_grasp_aperture_m"]))

    def check_laydown(self, res: Mapping[str, Any], endpoint: Mapping[str, Any]) -> str | None:
        reason = res.get("reason")
        ev: dict[str, Any] = {"event": "laydown_check", "action_id": res.get("action_id"), "reason": reason}
        self.trace.append(ev)
        if reason != "completed" or res.get("physical_stop_verified") is not True:
            return f"laydown_interrupted:{reason}"
        if (err := self.grasp_error(self.read_status("laydown_status"))):
            return err
        t_l, t_r, q_l, q_r = self.read_palms()
        mid, sep, limit = np.asarray(endpoint["midpoint"]), np.asarray(endpoint["separation"]), float(self.params["verification"]["max_release_error_m"])
        ep_err: str | None = None
        for side, pose, quat, tgt in (("left", t_l, q_l, mid + 0.5 * sep), ("right", t_r, q_r, mid - 0.5 * sep)):
            dist = float(np.linalg.norm(self.profile.nip_position_from_palm(pose[:3, 3], quat) - self.profile.nip_position_from_palm(tgt, endpoint[f"{side}_quaternion_xyzw"])))
            ev[f"{side}_error_m"] = round(dist, 5) if math.isfinite(dist) else None
            ev[f"{side}_actual_palm"] = [round(float(v), 5) for v in pose[:3, 3]]
            ev[f"{side}_planned_palm"] = [round(float(v), 5) for v in tgt]
            if (not math.isfinite(dist) or dist > limit) and ep_err is None:
                ep_err = f"laydown_endpoint_missed:{side}"
        return ep_err

    def _preview_hover(self, wp: Mapping[str, Any], hj: dict[str, float] | None, label: str) -> tuple[bool, str]:
        if hj is not None:
            spd = float(wp.get("speed_scale", self.params.get("pickup", {}).get("approach_speed_scale", 1.0)))
            act: dict[str, Any] = {"kind": "move_body", "targets": hj, "speed_scale": self.evo_sdk.effective_speed_scale(spd, self.joint_vel_limits)}
        else:
            act = {"kind": "move_pair", "frame": "base_link", "waypoints": self.evo_sdk.scale_pair_waypoints([wp], self.joint_vel_limits), **({"sag_compensation": True} if self.use_sag else {})}
        return self.evo.preview_safe(act, backoff_s=self.backoff, label=f"{label}_hover", trace=self.trace, joint_bounds=self.caps.get("joint_bounds"))

    def _validate_wps(self, check_wps: list[dict[str, Any]], label: str) -> tuple[bool, str, dict[str, float] | None, dict[str, Any]]:
        if not check_wps:
            return True, "", None, {}
        if self.has_ik:
            bounds = self.caps.get("joint_bounds")
            j0, r0, m0 = self.evo.solve_pair_ik(check_wps[0], fixed_sim_joints=self.fixed_sim_joints, joint_bounds=bounds, backoff_s=self.backoff, label=f"{label}_ik0", trace=self.trace)
            if j0 is None:
                return False, r0, None, {}
            ok_h, rh = self._preview_hover(check_wps[0], j0, label)
            if not ok_h and not (self.execute and self.evo_sdk.is_horizon_refusal(rh)):
                return False, rh or f"{label}_hover_preview_refused", None, {}
            for idx, wp in enumerate(check_wps[1:], start=1):
                ji, ri, _ = self.evo.solve_pair_ik(wp, fixed_sim_joints=self.fixed_sim_joints, joint_bounds=bounds, backoff_s=self.backoff, label=f"{label}_ik{idx}", trace=self.trace)
                if ji is None:
                    return False, ri, None, {}
            return True, "", j0, m0
        for idx, grp in enumerate([[wp] for wp in check_wps] if self.execute else [check_wps]):
            ok_p, rp = self.evo.preview_safe({"kind": "move_pair", "frame": "base_link", "waypoints": self.evo_sdk.scale_pair_waypoints(grp, self.joint_vel_limits), **({"sag_compensation": True} if self.use_sag else {})}, backoff_s=self.backoff, label=f"{label}_leg{idx}" if self.execute else label, trace=self.trace)
            if not ok_p:
                return False, rp, None, {}
        return True, "", None, {}

    def _plan_approach(
        self, plan: Any, footprint: Any | None,
        build_legs_fn: Callable[[Any, Mapping[str, Any]], tuple[dict[str, Any], list[dict[str, Any]]]], *,
        fold_index: int, prev_dir: np.ndarray | None, apply_reach_clamp: bool, label: str,
        reobserve_fn: Callable[[], Any | None] | None, force_sweep: bool = False, already_reobserved: bool = False,
    ) -> tuple[bool, str, Any, dict[str, Any], dict[str, Any], dict[str, float] | None, Any, bool]:
        cur_params = dict(self.params)
        legs, check_wps = build_legs_fn(plan, cur_params)
        if not self.has_ik and not force_sweep:
            return True, "", plan, cur_params, legs, None, footprint, already_reobserved
        reason = ""
        if not force_sweep:
            ok, reason, hj, hm = self._validate_wps(check_wps, label)
            if ok:
                if hj is not None:
                    self.trace.append({"event": "hover_ik_solved", "label": label, **hm})
                return True, "", plan, cur_params, legs, hj, footprint, already_reobserved
            if not self.evo_sdk.is_approach_geometry_refusal(reason) or footprint is None:
                return False, reason, plan, cur_params, legs, None, footprint, already_reobserved

        def _sweep(fp_use: Any, inc_nom: bool, reobs: bool) -> tuple[bool, str, Any, dict[str, Any], dict[str, Any], dict[str, float] | None]:
            last = "ik_no_candidates"
            for idx, cand in enumerate(self.traj.pickup_pose_candidates(self.params, include_nominal=inc_nom), start=1):
                try:
                    cp, cpar = self.traj.build_candidate_plan(fp_use, fold_index, self.table_plane, self.params, cand, previous_travel_dir_base=prev_dir, workspace_xy=self.workspace_xy, apply_reach_clamp=apply_reach_clamp)
                    cl, cw = build_legs_fn(cp, cpar)
                except ValueError as exc:
                    last = str(exc)
                    continue
                ok_c, rc, hj_c, hm_c = self._validate_wps(cw, f"{label}_fb{idx}")
                if ok_c:
                    self.trace.append({"event": "ik_fallback_selected", "stage": label, "candidate_index": idx, "reobserved": reobs, "validated_via": "evo_ik+evo_preview" if self.has_ik else "evo_preview", **cand})
                    if hj_c is not None:
                        self.trace.append({"event": "hover_ik_solved", "label": label, **hm_c})
                    return True, "", cp, cpar, cl, hj_c
                last = rc or last
                if not self.evo_sdk.is_approach_geometry_refusal(last):
                    break
            return False, last, None, {}, {}, None

        if footprint is None:
            return False, reason or f"{label}_no_footprint", plan, cur_params, legs, None, footprint, already_reobserved
        ok_fb, reason_fb, cp, cpar, cl, chj = _sweep(footprint, False, already_reobserved)
        if ok_fb:
            return True, "", cp, cpar, cl, chj, footprint, already_reobserved
        if self.evo_sdk.is_approach_geometry_refusal(reason_fb) and self.execute and not already_reobserved and reobserve_fn is not None and bool(self.params.get("reach", {}).get("ik_fallback_reobserve", True)):
            fp_new = reobserve_fn()
            self.trace.append({"event": "ik_fallback_reobserve", "stage": label, "detected": fp_new is not None})
            if fp_new is not None:
                ok_r, rr, rp, rpar, rl, rhj = _sweep(fp_new, True, True)
                if ok_r:
                    return True, "", rp, rpar, rl, rhj, fp_new, True
                reason_fb, footprint = rr or reason_fb, fp_new
        self.trace.append({"event": "ik_fallback_exhausted", "stage": label, "last_reason": reason_fb})
        tag = "ik_unreachable" if self.evo_sdk.is_ik_refusal(reason_fb) else "no_valid_approach"
        return False, f"{label}_{tag}:{reason_fb}", plan, cur_params, legs, None, footprint, already_reobserved

    def _reobserve_towel(self, stage: str) -> Any | None:
        st = self.read_status(f"{stage}_status")
        if not self.has_calibrated_base and not self.evo_sdk.at_observe_pose(st, self.params.get("observe"), self.fixed_sim_joints):
            self.move_observe(stage, final_only=True)
            st = self.read_status(f"{stage}_status2")
        t_l, t_r, _, _ = self.read_palms()
        _, cams = self.observe()
        fp = self.segment(cams, (t_l, t_r), self.profile.read_openings(st))
        if fp is not None:
            self.appearance = fp.appearance
        return fp

    def _execute_approach(
        self, plan: Any, legs: dict[str, Any], hj: dict[str, float] | None, c_params: Mapping[str, Any],
        build_legs_fn: Callable[[Any, Mapping[str, Any]], tuple[dict[str, Any], list[dict[str, Any]]]], *,
        footprint: Any | None, fold_index: int, prev_dir: np.ndarray | None, apply_reach_clamp: bool,
        reobserve_fn: Callable[[], Any | None] | None, already_reobserved: bool, label: str,
        reposition_m: float = 0.0,
    ) -> tuple[bool, str, Any, dict[str, Any], Any]:
        wps = list(legs["approach_and_gather"])
        if not wps:
            return True, "", plan, legs, footprint
        if hj is not None or c_params["reach"].get("require_full_preview"):
            if hj is None:
                wps[0] = {**wps[0], "speed_scale": min(wps[0]["speed_scale"], c_params["pickup"]["hover_speed_scale"])}
            ok_h, rh = self._preview_hover(wps[0], hj, label)
            if hj is not None and not self.execute:
                return ok_h, rh or ("" if ok_h else f"{label}_hover_preview_refused"), plan, legs, footprint
            if not ok_h and (hj is None or not self.evo_sdk.is_horizon_refusal(rh)):
                return False, f"{label}_{'hover_preview_refused' if hj is None else ('ik_unreachable' if self.evo_sdk.is_ik_refusal(rh) else 'no_valid_approach')}:{rh}", plan, legs, footprint
        if hj is None and not self.execute:
            ok_p, rp, _ = self._pair(wps, label, sag=self.use_sag)
            if c_params["reach"].get("require_full_preview"):
                return ok_p, rp, plan, legs, footprint
            if not ok_p and self.evo_sdk.is_approach_geometry_refusal(rp) and footprint is not None:
                ok_fb, why_fb, plan, _, legs, _, footprint, _ = self._plan_approach(
                    plan, footprint, build_legs_fn, fold_index=fold_index, prev_dir=prev_dir,
                    apply_reach_clamp=apply_reach_clamp, label=label, reobserve_fn=None, force_sweep=True,
                )
                return ok_fb, why_fb, plan, legs, footprint
            return ok_p, rp, plan, legs, footprint

        def _hover(wp0: Mapping[str, Any], joints: dict[str, float] | None, tag: str) -> None:
            if joints is not None:
                self.run_or_preview({"kind": "move_body", "targets": joints, "speed_scale": float(wp0.get("speed_scale", c_params.get("pickup", {}).get("approach_speed_scale", 1.0)))}, tag)
            else:
                self._pair([dict(wp0)], tag, sag=self.use_sag)

        try:
            if self.pickup.active:
                if why := self.pickup.hover(wps[0], label):
                    return False, why, plan, legs, footprint
            else:
                _hover(wps[0], hj, f"{label}_hover")
        except RuntimeError as exc:
            if self.pickup.active:
                raise
            if isinstance((receipt := getattr(exc, "result", None)), Mapping):
                self.checks.record_failed_approach(f"{label}_hover", wps[0], receipt)
                raise
            if self.params["reach"].get("require_full_preview") or not self.evo_sdk.is_approach_geometry_refusal(str(exc)) or footprint is None:
                raise
            ok_fb, why_fb, plan, c_params, legs, fb_hj, footprint, _ = self._plan_approach(
                plan, footprint, build_legs_fn, fold_index=fold_index, prev_dir=prev_dir,
                apply_reach_clamp=apply_reach_clamp, label=label, reobserve_fn=reobserve_fn,
                force_sweep=True, already_reobserved=already_reobserved,
            )
            if not ok_fb:
                return False, why_fb, plan, legs, footprint
            wps = list(legs["approach_and_gather"])
            _hover(wps[0], fb_hj, f"{label}_fb_hover")

        if (miss := self.checks.check_palm_endpoint(f"{label}_hover", wps[0])):
            return False, miss, plan, legs, footprint

        # Close-up wrist hover check before descending to re-center jaws over the live cloth edge.
        if bool(c_params.get("pickup", {}).get("hover_refine_enabled", True)) and self.appearance is not None:
            t_lh, t_rh, _, _ = self.read_palms()
            op_h = self.profile.read_openings(self.read_status(f"{label}_hover_status"))
            _, hover_cams = self.observe(f"{label}_hover", stage=label, planned_grasps={"left": plan.left_grasp_base.tolist(), "right": plan.right_grasp_base.tolist()})
            if c_params["reach"].get("require_full_preview") and not self.has_calibrated_base:
                if (why := self.checks.hover_geometry(hover_cams, plan)):
                    return False, why, plan, legs, footprint
            dl, dr, ref_info = self.perc.refine_grasp_at_hover(
                detector=self.perc.WristHemDetector(self.profile, self.appearance, self.table_plane, c_params),
                cams=hover_cams, palms=(t_lh, t_rh), openings=op_h,
                left_target_base=plan.left_grasp_base, right_target_base=plan.right_grasp_base,
                travel_dir_base=plan.travel_dir_base, params=c_params,
            )
            self.trace.append({"event": "hover_refine", "stage": label, **ref_info})
            if ref_info.get("applied"):
                ref_plan = self.traj.apply_hover_refinement(plan, dl, dr, self.table_plane)
                ref_legs, _ = build_legs_fn(ref_plan, c_params)
                ref_wps = list(ref_legs["approach_and_gather"])
                ok_ref, why_ref = self.checks.preview_post_hover(ref_wps[1:], f"{label}_refined")
                if ok_ref and c_params["reach"].get("require_full_preview"):
                    support = self.perc.plan_support(footprint, ref_plan, self.table_plane, c_params, grasp_only=bool(reposition_m))
                    ok_ref, why_ref = support["ok"], support["reason"]
                    if ok_ref:
                        if reposition_m:
                            path = self.traj.nominal_reposition_path(ref_plan, reposition_m, self.profile, self.table_plane, c_params)
                        else:
                            path = self.traj.nominal_fold_path(ref_plan, self.profile, self.table_plane, c_params)
                        ok_ref, why_ref = self.preview_action({"kind": "move_pair", "waypoints": path[1:]}, f"{label}_refined_full", sag=self.use_sag)
                if ok_ref:
                    plan, legs, wps = ref_plan, ref_legs, ref_wps
                else:
                    self.trace.append({"event": "hover_refine_rejected", "stage": label, "reason": why_ref})
                    if not self.evo_sdk.is_approach_geometry_refusal(why_ref):
                        return False, why_ref, plan, legs, footprint

        if len(wps) > 1:
            ok_path, why_path = self.checks.preview_post_hover(wps[1:], label)
            if not ok_path:
                return False, why_path, plan, legs, footprint
            if self.pickup.active:
                error = self.pickup.touch(wps[1:], label)
                return not error, error, plan, legs, footprint
            self.set_impedance("pickup_impedance_preset")
        for idx, wp in enumerate(wps[1:], start=1):
            leg = f"{label}_{'descend' if idx == 1 else ('gather' if idx == 2 else f'leg{idx}')}"
            if idx > 1:
                ok_leg, why_leg = self.preview_action({"kind": "move_pair", "waypoints": [wp]}, leg, sag=self.use_sag)
                if not ok_leg:
                    return False, why_leg, plan, legs, footprint
            try:
                self._pair([wp], leg, sag=self.use_sag)
            except RuntimeError as exc:
                if isinstance((receipt := getattr(exc, "result", None)), Mapping):
                    self.checks.record_failed_approach(leg, wp, receipt)
                raise
            if (miss := self.checks.check_palm_endpoint(leg, wp)):
                return False, miss, plan, legs, footprint
        return True, "", plan, legs, footprint

    def run_fold2_tail(
        self, start_l: np.ndarray, start_r: np.ndarray, recv_l: np.ndarray, recv_r: np.ndarray,
        crease_2d: np.ndarray, travel_dir: np.ndarray, q_l: np.ndarray, q_r: np.ndarray,
        initial_area_m2: float, expected_ratio: float, *, initial: Any = None, plan: Any = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        f2, w_cfg = self.params.get("fold2", {}), self.params.get("wrist_hem", {})
        span_nom = float(np.linalg.norm(start_l - start_r))
        detector = self.perc.WristHemDetector(self.profile, self.appearance, self.table_plane, self.params) if self.appearance is not None else None
        causal = self.perc.CausalFeatureState(
            default_width_m=float(w_cfg.get("hem_width_nom_m", span_nom)),
            innov_gate_x_m=float(w_cfg.get("innov_gate_x_m", 0.015)),
            innov_gate_yaw_rad=math.radians(float(w_cfg.get("innov_gate_yaw_deg", 3.0))),
            hem_width_tol_m=float(w_cfg.get("hem_width_tol_m", 0.015)),
            y_mid_min_conf=float(w_cfg.get("y_mid_min_conf", 0.50)),
        )
        s2d = self.table_plane.base_to_table_2d(np.vstack([start_l, start_r]))
        causal.seed_yaw(math.atan2(float(s2d[0, 0] - s2d[1, 0]), float(s2d[0, 1] - s2d[1, 1])))

        turn = plan.carry_yaw_deg if plan is not None else (0., 0.)
        s0_wps, apex_th = self.traj.second_fold_s0_carry_waypoints(start_l, start_r, q_l, q_r, crease_2d, self.profile, self.table_plane, self.params, carry_yaw_deg=turn)
        contact = _contact_stop("left", self.table_plane.normal, self.params) if self.use_contact_stop else None
        self.set_impedance("carry_impedance_preset")
        ok_s0, _, _ = self._pair(s0_wps, "fold2_s0_carry", sag=self.use_sag)

        pbvs: dict[str, Any] = {"applied": False, "reason": "dry_run" if not self.execute else "no_wrist_detector"}
        if self.execute:
            t_la, t_ra, q_la, q_ra = self.read_palms()
            nip_la, nip_ra, tgt_l, tgt_r = self.profile.nip_position_from_palm(t_la[:3, 3], q_la), self.profile.nip_position_from_palm(t_ra[:3, 3], q_ra), recv_l, recv_r
            if detector is not None:
                op_a = self.profile.read_openings(self.read_status("fold2_apex_status"))
                _, cams_a = self.observe()
                meas = detector.detect_bimanual_hem(
                    left_rgb=(cams_a.get("left_arm") or {}).get("rgb"), right_rgb=(cams_a.get("right_arm") or {}).get("rgb"),
                    left_cam=(cams_a.get("left_arm") or {}).get("camera"), right_cam=(cams_a.get("right_arm") or {}).get("camera"),
                    left_palm_se3=t_la, right_palm_se3=t_ra, left_opening=op_a[0], right_opening=op_a[1],
                    ref_slope=causal.slope_est, ref_width=span_nom, allow_close_approach_fallback=True,
                )
                causal.update(meas)
                self.trace.append({"event": "fold2_pre_lower_hem_detect", "mode": meas["mode"], "valid": meas["valid"], "confidence": round(float(meas["confidence"]), 4)})
                tgt_l, tgt_r, pbvs = self.perc.apply_pbvs_hem_reanchor(recv_l, recv_r, causal, self.table_plane, self.params)
                self.trace.append({"event": "fold2_pbvs_reanchor", **pbvs})
        else:
            nip_la, nip_ra, tgt_l, tgt_r = self.table_plane.table_2d_to_base(apex_th[0, :2], height_m=float(apex_th[0, 2])), self.table_plane.table_2d_to_base(apex_th[1, :2], height_m=float(apex_th[1, 2])), recv_l, recv_r

        s1_wps = self.traj.second_fold_s1_laydown_waypoints(nip_la, nip_ra, tgt_l, tgt_r, q_l, q_r, self.profile, self.table_plane, self.params, carry_yaw_deg=turn)
        self.set_impedance("laydown_impedance_preset")
        ok_s1, _, s1_res = self._pair(s1_wps, "fold2_s1_laydown", sag=self.use_sag, contact_stop=contact)
        if self.execute and (err := self.check_laydown(s1_res, s1_wps[-1])):
            if not self.gate("laydown", False, err, stage="fold2_laydown", enforced=bool(self.params["verification"].get("enforce_laydown_gate", False)), fatal=_is_fatal_laydown(err)):
                return False, err, {"laydown": self.trace[-1]}

        ok_s2, _, _ = self._grip(float(f2.get("release_open_fraction", 0.316456)), "fold2_s2_partial_release")
        if self.execute:
            t_lr, t_rr, q_lr, q_rr = self.read_palms()
            rel_l, rel_r = self.profile.nip_position_from_palm(t_lr[:3, 3], q_lr), self.profile.nip_position_from_palm(t_rr[:3, 3], q_rr)
        else:
            eh = float(f2.get("end_height_m", 0.016)) + float(f2.get("lower_z_offset_m", 0.00225))
            rel_l, rel_r = self.table_plane.project_onto_plane(recv_l) + eh * self.table_plane.normal, self.table_plane.project_onto_plane(recv_r) + eh * self.table_plane.normal
        q_l, q_r = np.asarray(s1_wps[-1]["left_quaternion_xyzw"]), np.asarray(s1_wps[-1]["right_quaternion_xyzw"])
        slide_wps, lift_wps = self.traj.fold2_withdraw_and_lift_waypoints(rel_l, rel_r, q_l, q_r, travel_dir, self.profile, self.table_plane, self.params)
        ok_s3, _, _ = self._pair(slide_wps, "fold2_s3_withdraw")
        ok_s4, _, _ = self._pair(lift_wps, "fold2_s4_lift")
        ok_s5, _, _ = self._grip(float(f2.get("full_open_fraction", 1.0)), "fold2_s5_full_open")
        if not self.execute:
            ok_p = ok_s0 and ok_s1 and ok_s2 and ok_s3 and ok_s4 and ok_s5
            return ok_p, "" if ok_p else "fold2_preview_refused", {"causal_state": causal.to_dict(), "pbvs": {"applied": False}}

        if not self.maybe_park("fold2_park") and not self.has_calibrated_base:
            self.move_observe("fold2_verify_observe", final_only=True)
        settled, fp_final = self.checks.verify_release("post_fold", initial_area_m2, expected_ratio, initial, plan)
        enforce_t = bool(self.params["verification"].get("enforce_terminal_gate", False))
        self.trace.append({"event": "fold2_terminal_verify", "enforced": enforce_t, **settled})
        ok_t = bool(settled["ok"]) or (fp_final is not None and self.gate("terminal_verify", False, str(settled.get("reason", "")), enforced=enforce_t))
        return ok_t, "" if ok_t else str(settled.get("reason", "")), {
            "causal_state": causal.to_dict(), "pbvs": pbvs,
            "final_footprint": None if fp_final is None else fp_final.to_dict(), "terminal_verification": settled,
        }

    def run(self) -> Any:
        if self.params.get("reach", {}).get("require_full_preview") and (
            self.params["reach"].get("enable_pre_pull") or self.params["reach"].get("allow_laydown_clamp")
        ):
            return self.result("validate_parameters", False, "fixed_scene_requires_unmodified_reach")
        if self.mode not in ("full_quarter_fold", "fold1_only", "fold2_only", "observe_only"):
            return self.result("validate_parameters", False, f"unsupported mode {self.mode!r}")
        try:
            self.profile = self.geom.load_gripper_profile(self.profile_name, params=self.params)
        except (KeyError, ValueError) as exc:
            return self.result("validate_parameters", False, f"unknown gripper_profile {self.profile_name!r}: {exc}")

        self.caps = self.evo_sdk.call_with_busy_retry(lambda: self.ctx.value("evo_capabilities"), backoff_s=self.backoff, label="evo_capabilities", trace=self.trace)
        if (self.execute and self.mode != "observe_only" and self.caps.get("simulated") is False
                and not self.params["reach"].get("require_full_preview")):
            return self.result("station_check", False, "physical_pickup_requires_full_preview")
        self.status = self.read_status("startup_status")
        self.fixed_sim_joints = {str(j) for j in self.caps.get("fixed_sim_joints", ())}
        if {"left_finger_joint1", "right_finger_joint1"} & self.fixed_sim_joints:
            return self.result("station_check", False, "blocked_fixed_sim_gripper: finger_joint1 is configured as fixed/simulated", {"fixed_sim_joints": sorted(self.fixed_sim_joints)})
        if self.execute and (not_ready := self.evo_sdk.check_station_ready(self.status)):
            return self.result("station_check", False, not_ready)

        ver = self.params.get("verification", {})
        urdf_err = self.evo.check_gripper_urdf(self.profile, tol_m=float(ver.get("gripper_urdf_tol_m", 0.005)), backoff_s=self.backoff, trace=self.trace)
        self.trace.append({"event": "gripper_model_check", "ok": urdf_err is None, "reason": urdf_err or "", "enforced": bool(ver.get("verify_gripper_urdf", False))})
        if urdf_err and not self.gate("verify_gripper_urdf", False, urdf_err, enforced=bool(ver.get("verify_gripper_urdf", False))):
            return self.result("station_check", False, urdf_err)

        self.workspace_xy = self.evo_sdk.extract_workspace_xy(self.caps)
        self.joint_vel_limits = self.evo_sdk.extract_joint_velocity_limits(self.caps)
        self.grip_wait_s = self.evo_sdk.grip_wait_timeout_s(self.joint_vel_limits)
        self.has_impedance = self.evo_sdk.station_supports_tool(self.caps, "evo_set_impedance")
        self.has_ik = self.evo_sdk.station_supports_tool(self.caps, "evo_ik")
        station = bool(self.params["reach"].get("require_full_preview"))
        self.use_sag, self.use_contact_stop, dyn_err = self.evo.probe_dynamics(
            self.caps, sag=bool(self.dyn.get("sag_compensation", False)), contact=bool(self.dyn.get("use_contact_stop", False)),
            strict=station or bool(self.dyn.get("strict_dynamics_check", False)), require_calibrated_contact=station,
            backoff_s=self.backoff, trace=self.trace,
        )
        if station:
            error = self.pickup.configuration_error() or dyn_err or ""
            self.trace.append({"event": "pickup_readiness", "ready": not error, "reason": error})
            # A read-only model preview reports missing sensing separately.
            dyn_err = error if self.pickup.active else None
        if dyn_err:
            return self.result("station_check", False, dyn_err, {"sag_compensation": self.use_sag, "use_contact_stop": self.use_contact_stop})

        t_l0, t_r0, q_l0, q_r0, openings0, cams0 = self.checks.capture_scene()
        observe_only = self.mode == "observe_only"
        if error := self.checks.camera_error(cams0):
            return self.result("station_check", False, error)
        self.table_plane, plane_err, can_position = self.checks.initial_plane(cams0)
        if can_position and self.table_plane is None:
            previous = self.last_observation
            if observe_only and self.execute:
                if error := self._position_wrists():
                    return self.result("position_wrists", False, error)
            else:
                attempted, ok_o, obs_why = self.move_observe("initial_observe")
                if not attempted or not self.execute or not ok_o:
                    why = "observe_pose_preview_ok_requires_execute" if attempted and ok_o else obs_why or plane_err
                    return self.result("calibrate_table_plane", False, why, {"plane_error": plane_err, "observe_preview_ok": ok_o, "cameras_seen": sorted(cams0)})
            self.observe_frame["tag"] = "observe_start"
            t_l0, t_r0, q_l0, q_r0, openings0, cams0 = self.checks.capture_scene()
            if observe_only and (error := self.checks.settled_view_error(previous, cams0)):
                return self.result("observe", False, error)
            self.table_plane, plane_err = self.perc.calibrate_table_from_cams(cams0, self.params)
        if self.table_plane is None:
            return self.result("calibrate_table_plane", False, f"table_plane_calibration_failed:{plane_err}", {"plane_error": plane_err, "cameras_seen": sorted(cams0)})
        self.trace.append({"event": "table_plane_calibrated", **self.table_plane.to_dict()})

        return self._run_fold2_only(t_l0, t_r0, q_l0, q_r0, openings0, cams0) if self.mode == "fold2_only" else self._run_from_flat(t_l0, t_r0, openings0, cams0)

    def _run_fold2_only(self, t_l0: np.ndarray, t_r0: np.ndarray, q_l0: np.ndarray, q_r0: np.ndarray, openings0: tuple[float, float], cams0: dict[str, dict[str, Any]]) -> Any:
        start_l, start_r = self.profile.nip_position_from_palm(t_l0[:3, 3], q_l0), self.profile.nip_position_from_palm(t_r0[:3, 3], q_r0)
        fp_scene = self.segment(cams0, (t_l0, t_r0), openings0)
        enforced = bool(self.params["verification"].get("enforce_fold2_handoff_gate", False))
        g_err = self.grasp_error(self.status)
        self.trace.append({"event": "fold2_handoff_grasp_check", "ok": g_err is None, "reason": g_err or "", "enforced": enforced})
        if g_err:
            if not self.gate("fold2_handoff_grasp", False, g_err, enforced=enforced, fatal=(g_err == "robot_feedback_not_fresh")):
                return self.result("fold2_handoff_check", False, g_err)
            if self.execute:
                self._grip(float(self.params["pickup"].get("closed_fraction", 0.021097)), "fold2_handoff_close", retain=True)
                openings0 = self.profile.read_openings(self.read_status("fold2_handoff_status"))
        if fp_scene is None:
            return self.result("fold2_handoff_check", False, "missing_handoff_towel")

        self.appearance = fp_scene.appearance
        verified = self.perc.verify_handoff_lift(cams0, (t_l0, t_r0), openings0, np.vstack([start_l, start_r]), self.profile, self.appearance, self.table_plane, self.params)
        self.trace.append({"event": "fold2_handoff_lift_check", "ok": all(verified), "verified_hands": verified, "enforced": enforced})
        if not self.gate("fold2_handoff_lift", all(verified), "missing_lifted_cloth_at_handoff", enforced=enforced):
            return self.result("fold2_handoff_check", False, "missing_lifted_cloth_at_handoff")

        ho = self.traj.plan_fold2_handoff_geometry(start_l, start_r, fp_scene.corners_base, self.table_plane, self.params)
        if "aligned" in ho:
            self.trace.append({"event": "fold2_handoff_edge_check", "ok": ho["aligned"], "projections_m": ho["projections_m"], "enforced": enforced})
            if not self.gate("fold2_handoff_edge", ho["aligned"], "handoff_edge_misaligned", enforced=enforced):
                return self.result("fold2_handoff_check", False, "handoff_edge_misaligned")
        if not ho["ok"]:
            return self.result("fold2_handoff_check", False, ho["reason"])

        ok_f2, why_f2, details = self.run_fold2_tail(
            start_l, start_r, ho["receive_left_base"], ho["receive_right_base"],
            ho["crease_line_2d"], ho["travel_dir_base"], q_l0, q_r0, fp_scene.area_m2, 0.50,
        )
        return self.result(("fold2_complete" if self.execute else "preview_complete") if ok_f2 else "fold2_failed", ok_f2, why_f2, {"table_plane": self.table_plane.to_dict(), "appearance": self.appearance.to_dict(), "carry_distance_m": round(ho["carry_distance_m"], 4), **details})

    def _reposition_half(self, flat: Any, half: Any, slide: Any) -> tuple[Any, str]:
        """Move a verified half once, then discard every predicted Fold 2 target."""
        ok, why, pickup = self.pickup.run(
            slide.pickup, half, None, "reposition_pickup",
            qualified_overlay=slide.overlay, reposition_m=slide.distance_m,
        )
        if not ok:
            return None, why
        legs = self.traj.pre_pull_waypoints(pickup, slide.distance_m, self.profile, self.table_plane, slide.overlay)
        self.set_impedance("laydown_impedance_preset")
        ok, why = self.preview_action({"kind": "move_pair", "waypoints": legs["slide"] + legs["lift_clear"]},
                                      "reposition_from_lift", sag=self.use_sag)
        if not ok:
            return None, why or "reposition_preview_refused"
        if error := self.grasp_error(self.read_status("reposition_before_slide")):
            return None, error
        for label, path in (("lower", legs["slide"][:1]), ("slide", legs["slide"][1:])):
            _, _, receipt = self._pair(path, "reposition_" + label, sag=self.use_sag)
            if error := self.check_laydown(receipt, path[-1]):
                return None, error
        self._grip(self.params["fold1"]["release_open_fraction"], "reposition_release")
        status = self.read_status("reposition_released")
        if (self.evo_sdk.check_station_ready(status) or status.get("retained_grips")
                or not all(self.profile.opening_fraction_to_aperture_m(x) > self.params["verification"]["max_grasp_aperture_m"]
                           for x in self.profile.read_openings(status))):
            return None, "reposition_release_unconfirmed"
        self._pair(legs["lift_clear"], "reposition_clear", sag=self.use_sag)
        self._grip(self.params["pickup"]["full_open_fraction"], "reposition_full_open")
        if not self.has_calibrated_base:
            self.move_observe("reposition_verify_observe", final_only=True)
        verified, moved = self.checks.verify_release("post_reposition", flat.area_m2, 0.50)
        if verified["ok"] and moved is not None:
            errors = [float(np.linalg.norm(moved.corners_base[k] - point - slide.offset))
                      for k, point in half.corners_base.items()]
            verified["corner_translation_errors_m"] = errors
            if not all(e <= self.params["verification"]["max_settled_drift_m"] for e in errors):
                verified.update(ok=False, reason="reposition_translation_mismatch")
        self.trace.append({"event": "reposition_verify", **verified})
        if not verified["ok"] or moved is None:
            return None, verified.get("reason") or "reposition_unverified"
        return moved, ""

    def _run_pre_pull(self, plan1: Any, fp_init: Any, pre_pull_m: float) -> tuple[bool, str, Any, Any, bool]:
        reobs_pp = (lambda: self._reobserve_towel("pre_pull_ik_reobserve")) if self.execute else None

        def _pp_legs(cp: Any, cpar: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            pull = self.traj.compute_pre_pull_distance_m(cp, cpar)
            if pull <= 0.0:
                pull = min(pre_pull_m, max(0.02, min(float(cp.left_grasp_base[0]), float(cp.right_grasp_base[0])) - float(cpar.get("reach", {}).get("min_reachable_nip_x_m", 0.42))))
            lgs = self.traj.pre_pull_waypoints(cp, pull, self.profile, self.table_plane, cpar)
            return lgs, list(lgs["approach_and_gather"]) + list(lgs["slide"][-1:]) + list(lgs["lift_clear"])

        self.trace.append({"event": "pre_pull_planned", "pull_distance_m": round(float(pre_pull_m), 4), "far_x_m": round(max(float(plan1.left_receive_base[0]), float(plan1.right_receive_base[0])), 4), "near_x_m": round(min(float(plan1.left_grasp_base[0]), float(plan1.right_grasp_base[0])), 4), "execute": self.execute})
        ok_pp, why_pp, pp_plan, pp_par, pp_legs, pp_hj, fp_init, pp_reobs = self._plan_approach(plan1, fp_init, _pp_legs, fold_index=1, prev_dir=None, apply_reach_clamp=False, label="pre_pull_approach", reobserve_fn=reobs_pp)
        if not ok_pp:
            return False, why_pp, plan1, fp_init, False
        pk = self.params["pickup"]
        self.set_impedance("pickup_impedance_preset")
        ok_o, _, _ = self._grip(float(pk.get("open_fraction", 0.72)), "pre_pull_open")
        ok_a, why_a, pp_plan, pp_legs, fp_init = self._execute_approach(pp_plan, pp_legs, pp_hj, pp_par, _pp_legs, footprint=fp_init, fold_index=1, prev_dir=None, apply_reach_clamp=False, reobserve_fn=reobs_pp, already_reobserved=pp_reobs, label="pre_pull_approach")
        if not ok_a:
            return False, why_a, plan1, fp_init, False
        ok_c, _, _ = self._grip(float(pk.get("closed_fraction", 0.021097)), "pre_pull_close", retain=True)
        ok_s, _, _ = self._pair(pp_legs["slide"], "pre_pull_slide", sag=self.use_sag)
        ok_r, _, _ = self._grip(float(pk.get("full_open_fraction", 1.0)), "pre_pull_release")
        ok_l, _, _ = self._pair(pp_legs["lift_clear"], "pre_pull_lift_clear")
        if not self.execute:
            if not (ok_o and ok_a and ok_c and ok_s and ok_r and ok_l):
                return False, "pre_pull_preview_refused", plan1, fp_init, False
            pv = np.asarray(pp_legs["pull_vector_base"], dtype=np.float64)
            shifted = dc_replace(fp_init, corners_base={k: np.asarray(v, dtype=np.float64) + pv for k, v in fp_init.corners_base.items()}, center_base=fp_init.center_base + pv)
            return True, "", self.traj.choose_fold_plan(shifted, 1, self.table_plane, self.params), fp_init, False
        if (fp_pulled := self._reobserve_towel("post_pre_pull_observe")) is not None:
            fp_init = fp_pulled
            self.trace.append({"event": "post_pre_pull_towel_localized", **fp_init.to_dict()})
            plan1 = self.traj.choose_fold_plan(fp_init, 1, self.table_plane, self.params)
        return True, "", plan1, fp_init, True

    def _run_from_flat(self, t_l0: np.ndarray, t_r0: np.ndarray, openings0: tuple[float, float], cams0: dict[str, dict[str, Any]]) -> Any:
        fp_init = self.checks.localize_initial_towel(t_l0, t_r0, openings0, cams0)
        if fp_init is None:
            evidence = self.trace[-1]
            return self.result("localize_initial_towel", False, evidence.get("reason", "no_consistent_calibrated_towel_view"), {"table_plane": self.table_plane.to_dict(), "view_agreement": evidence})

        self.appearance = fp_init.appearance
        self.trace.append({"event": "initial_towel_localized", **fp_init.to_dict()})
        self.observe_frame["corners_base"] = {k: v.tolist() for k, v in fp_init.corners_base.items()}
        if self.mode == "observe_only":
            return self.checks.observation_result(fp_init)

        plan1 = self.traj.choose_fold_plan(fp_init, 1, self.table_plane, self.params)
        self.observe_frame.update(
            planned_grasps={"left": plan1.left_grasp_base.tolist(), "right": plan1.right_grasp_base.tolist()},
            planned_receives={"left": plan1.left_receive_base.tolist(), "right": plan1.right_receive_base.tolist()},
        )

        pre_pull_m, pre_pull_done = self.traj.compute_pre_pull_distance_m(plan1, self.params), False
        if pre_pull_m > 0.0:
            ok_pp, why_pp, plan1, fp_init, pre_pull_done = self._run_pre_pull(plan1, fp_init, pre_pull_m)
            if not ok_pp:
                return self.result("pre_pull", False, why_pp, {"initial_footprint": fp_init.to_dict(), "pre_pull_distance_m": round(float(pre_pull_m), 4)})

        plan1, clamp1 = self.traj.clamp_fold_plan_reach(plan1, self.table_plane, self.params)
        if clamp1 is not None:
            self.trace.append({"event": "fold_reach_clamped", "fold": 1, **clamp1})

        ok_pk1, why_pk1, plan1 = self.pickup.run(plan1, fp_init, None, "fold1_pickup")
        if not ok_pk1:
            return self.result("fold1_pickup", False, why_pk1, {"initial_footprint": fp_init.to_dict()})
        if not self.execute and self.params["reach"].get("require_full_preview"):
            return self.result("preview_complete", True, "", {"table_plane": self.table_plane.to_dict(), "initial_footprint": fp_init.to_dict(), "fold1_direction": plan1.direction_name, "fold1_carry_waypoints": int(self.params["fold1"].get("carry_waypoints", 14)), "predicted_reposition_m": self.checks.predicted_reposition_m})

        if self.execute:
            tl1, tr1, ql1, qr1 = self.read_palms()
            f1_l, f1_r = self.profile.nip_position_from_palm(tl1[:3, 3], ql1), self.profile.nip_position_from_palm(tr1[:3, 3], qr1)
        else:
            lh = float(self.params["pickup"].get("proof_lift_height_m", 0.055))
            f1_l, f1_r, ql1, qr1 = plan1.left_grasp_base + lh * self.table_plane.normal, plan1.right_grasp_base + lh * self.table_plane.normal, plan1.left_quat_xyzw, plan1.right_quat_xyzw

        f1_carry, f1_lower = self.traj.first_fold_hinge_waypoints(f1_l, f1_r, ql1, qr1, plan1.crease_line_2d, self.profile, self.table_plane, self.params, carry_yaw_deg=plan1.carry_yaw_deg)
        f1_cfg = self.params["fold1"]
        f1_contact = _contact_stop("left", self.table_plane.normal, self.params) if self.use_contact_stop else None
        self.set_impedance("carry_impedance_preset")
        ok_c1, _, _ = self._pair(f1_carry, "fold1_carry", sag=self.use_sag)
        self.set_impedance("laydown_impedance_preset")
        ok_l1, _, lower_res = self._pair(f1_lower, "fold1_lower", sag=self.use_sag, contact_stop=f1_contact)
        if self.execute and (l1_err := self.check_laydown(lower_res, f1_lower[-1])):
            if not self.gate("laydown", False, l1_err, stage="fold1_laydown", enforced=bool(self.params["verification"].get("enforce_laydown_gate", False)), fatal=_is_fatal_laydown(l1_err)):
                return self.result("fold1_laydown", False, l1_err, {"laydown": self.trace[-1]})
        ok_r1, _, _ = self._grip(float(f1_cfg.get("release_open_fraction", 0.45)), "fold1_release")
        if self.execute:
            tl1r, tr1r, ql1r, qr1r = self.read_palms()
            rel1_l, rel1_r = self.profile.nip_position_from_palm(tl1r[:3, 3], ql1r), self.profile.nip_position_from_palm(tr1r[:3, 3], qr1r)
        else:
            rh = float(f1_cfg.get("release_nip_height_m", 0.016)) + float(f1_cfg.get("lower_z_offset_m", 0.0015))
            rel1_l, rel1_r = plan1.left_receive_base + rh * self.table_plane.normal, plan1.right_receive_base + rh * self.table_plane.normal
        ql1, qr1 = np.asarray(f1_lower[-1]["left_quaternion_xyzw"]), np.asarray(f1_lower[-1]["right_quaternion_xyzw"])
        f1_slide, f1_lift = self.traj.fold1_withdraw_and_lift_waypoints(rel1_l, rel1_r, ql1, qr1, plan1.travel_dir_base, self.profile, self.table_plane, self.params)
        ok_w1, _, _ = self._pair(f1_slide, "fold1_withdraw")
        ok_u1, _, _ = self._pair(f1_lift, "fold1_lift")
        if not self.execute:
            ok_p = ok_c1 and ok_l1 and ok_r1 and ok_w1 and ok_u1
            return self.result("preview_complete", ok_p, "" if ok_p else "fold1_preview_refused", {"table_plane": self.table_plane.to_dict(), "initial_footprint": fp_init.to_dict(), "fold1_direction": plan1.direction_name, "fold1_carry_waypoints": len(f1_carry)})
        self._grip(float(f1_cfg.get("full_open_fraction", 1.0)), "fold1_full_open")

        if not self.has_calibrated_base:
            self.move_observe("fold1_verify_observe", final_only=True)
        mid_ver, fp_mid = self.checks.verify_release("post_fold1", fp_init.area_m2, 0.50, fp_init, plan1)
        enforce_m = bool(self.params["verification"].get("enforce_mid_fold_gate", False))
        self.trace.append({"event": "fold1_half_fold_verify", "enforced": enforce_m, **mid_ver})
        if fp_mid is None or not self.gate("mid_fold", bool(mid_ver["ok"]), str(mid_ver.get("reason", "unknown")), enforced=enforce_m):
            return self.result("fold1_verify", False, f"fold1_verification_failed:{mid_ver.get('reason', 'unknown')}", {"initial_footprint": fp_init.to_dict(), "mid_footprint": None if fp_mid is None else fp_mid.to_dict(), "fold1_verification": mid_ver})

        if self.mode == "fold1_only":
            self.maybe_park("fold1_park")
            return self.result("fold1_complete", True, "", {"table_plane": self.table_plane.to_dict(), "initial_footprint": fp_init.to_dict(), "mid_footprint": fp_mid.to_dict(), "fold1_verification": mid_ver, "fold1_direction": plan1.direction_name, "pre_pull_executed": pre_pull_done})

        self.appearance = fp_mid.appearance
        plan2, clamp2 = self.traj.clamp_fold_plan_reach(self.traj.choose_fold_plan(fp_mid, 2, self.table_plane, self.params, previous_travel_dir_base=plan1.travel_dir_base), self.table_plane, self.params)
        if clamp2 is not None:
            self.trace.append({"event": "fold_reach_clamped", "fold": 2, **clamp2})
        overlay, reposition_m = None, 0.0
        if self.pickup.active and plan1.direction_name == "near_to_far" and mid_ver["ok"]:
            direct, overlay, reason = self.checks.pickup_plan(fp_mid, 2, plan1.travel_dir_base)
            if direct is not None:
                plan2 = direct
            else:
                slide, why = self.checks.reposition_plan(fp_init, fp_mid, plan1, reason, predicted=False)
                if slide is None:
                    return self.result("fold2_pickup", False, f"fold_path_unqualified:{why}", {"mid_footprint": fp_mid.to_dict()})
                moved, why = self._reposition_half(fp_init, fp_mid, slide)
                if moved is None:
                    return self.result("reposition_half", False, why, {"mid_footprint": fp_mid.to_dict()})
                fp_mid, overlay, reposition_m = moved, None, slide.distance_m
                self.appearance = moved.appearance
                plan2 = self.traj.choose_fold_plan(moved, 2, self.table_plane, self.params, previous_travel_dir_base=plan1.travel_dir_base)
        ok_pk2, why_pk2, plan2 = self.pickup.run(plan2, fp_mid, plan1.travel_dir_base, "fold2_pickup", qualified_overlay=overlay)
        if not ok_pk2:
            return self.result("fold2_pickup", False, why_pk2, {"initial_footprint": fp_init.to_dict(), "mid_footprint": fp_mid.to_dict()})

        tl2, tr2, ql2, qr2 = self.read_palms()
        ok_f2, why_f2, f2_details = self.run_fold2_tail(
            self.profile.nip_position_from_palm(tl2[:3, 3], ql2), self.profile.nip_position_from_palm(tr2[:3, 3], qr2),
            plan2.left_receive_base, plan2.right_receive_base, plan2.crease_line_2d, plan2.travel_dir_base, ql2, qr2, fp_init.area_m2, 0.25, initial=fp_mid, plan=plan2,
        )
        return self.result(
            "quarter_fold_complete" if ok_f2 else "fold2_failed", ok_f2, why_f2,
            {"table_plane": self.table_plane.to_dict(), "initial_footprint": fp_init.to_dict(), "mid_footprint": fp_mid.to_dict(), "fold1_verification": mid_ver, "fold1_direction": plan1.direction_name, "fold2_direction": plan2.direction_name, "pre_pull_executed": pre_pull_done, "reposition_m": reposition_m, **f2_details},
        )


def run_fold_towel(
    ctx: Any, parameters: Mapping[str, Any], *,
    execute: bool = False, workspace: Path | None = None, output_dir: Path | None = None, bundle: Any = None,
) -> Any:
    """Compiled policy entrypoint: executes (or dry-run previews) OpenArm towel folding."""
    del bundle
    runner = FoldRunner(ctx, parameters, execute=execute, workspace=workspace, output_dir=output_dir)
    try:
        return runner.run()
    finally:
        if not runner._trace_written:
            runner.write_trace()
