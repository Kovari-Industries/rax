"""Scene, path, endpoint and post-release checks for a fixed towel placement."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace as dc_replace
import math
import time
from typing import Any

import numpy as np
from scipy.spatial import KDTree


@dataclass(frozen=True)
class Reposition:
    pickup: Any
    overlay: dict[str, Any]
    distance_m: float
    offset: np.ndarray


def contact_stop(side: str, normal: np.ndarray, params: Mapping[str, Any]) -> dict[str, Any]:
    dyn = params.get("dynamics", {})
    return {"side": side, "normal_base": [round(float(-v), 6) for v in np.asarray(normal, dtype=np.float64)],
            "max_normal_n": float(dyn.get("contact_stop_max_normal_n", 4.0)),
            "min_z_score": float(dyn.get("contact_stop_min_z_score", 3.5)),
            "debounce_ticks": int(dyn.get("contact_stop_debounce_ticks", 3))}


def contact_error(receipt: Mapping[str, Any], guard: Mapping[str, Any] | None, phase: str) -> str:
    """A verified physical stop is necessary, even for an expected touchdown."""
    if receipt.get("state") != "succeeded" or receipt.get("physical_stop_verified") is not True:
        return "unverified_pickup_stop"
    sample = receipt.get("contact_stop")
    reason = receipt.get("reason")
    if reason == "completed" and sample is None:
        return ""
    if guard is None or reason != "contact_detected" or phase != "descend":
        return f"unexpected_pickup_stop:{phase}:{reason}"
    if not isinstance(sample, Mapping) or sample.get("side") != guard["side"]:
        return "unverified_contact_sample"
    if sample.get("force_source") == "dynamics_overlay":
        sigma = sample.get("uncertainty_n")
        if type(sigma) not in (float, int) or not math.isfinite(sigma) or sigma < 0:
            return "unverified_contact_uncertainty"
    elif sample.get("ridge_adapted") is not True or sample.get("force_source") not in (None, "micro_dynamics"):
        return "unverified_contact_sample"
    for key, limit in (("normal_force_n", "max_normal_n"), ("z_score", "min_z_score"),
                       ("consecutive_hits", "debounce_ticks")):
        value = sample.get(key)
        if key == "consecutive_hits" and type(value) is not int:
            return "invalid_contact_sample:consecutive_hits"
        if type(value) not in (float, int) or not math.isfinite(value) or value < guard[limit]:
            return f"invalid_contact_sample:{key}"
    return ""


def seat_hands(waypoints, sides, target, move):
    """Descend each open hand independently, then gather at its own measured height."""
    descend, gather = waypoints
    heights = {}
    for phase, wp in (("descend", descend), ("gather", gather)):
        for side in sides:
            point = target(wp, side, heights.get(side, 0.0))
            error, height = move(point, side, phase)
            if error:
                return error
            if not math.isfinite(height):
                return f"invalid_hand_height:{side}"
            heights[side] = height
    return ""


def seating_target(wp, side, profile, origin, normal, floor):
    """Project the paired plan onto one hand and preserve measured early touchdown."""
    sign = 1 if side == "left" else -1
    pos = np.asarray(wp["midpoint"]) + sign * 0.5 * np.asarray(wp["separation"])
    quat = np.asarray(wp[f"{side}_quaternion_xyzw"])
    clearance = profile.hand_min_table_clearance(pos, quat, origin, normal)
    pos = pos + max(0., floor - clearance) * np.asarray(normal)
    return {side: {"position": pos.tolist(), "quaternion_xyzw": quat.tolist(),
                   "contact_in_palm_m": list(map(float, profile.nip_in_palm_m))},
            "speed_scale": wp["speed_scale"]}


def seating_endpoint(target, pos, quat, profile, origin, normal, limit, floor):
    """Use the same measured wrist, contact and whole-hand CAD tests on both pickup paths."""
    error = float(np.linalg.norm(np.asarray(pos) - target["position"]))
    nip_error = float(np.linalg.norm(profile.nip_position_from_palm(pos, quat)
                                     - profile.nip_position_from_palm(target["position"], target["quaternion_xyzw"])))
    height = float(profile.hand_min_table_clearance(pos, quat, origin, normal))
    why = ""
    if not (error <= limit and nip_error <= limit):
        why = "endpoint_missed"
    elif not (height >= floor or math.isclose(height, floor, rel_tol=1e-12)):
        why = "clearance_lost"
    return why, height, error, nip_error


class ApproachChecks:
    def __init__(self, runner: Any, *, supported_strip_m: float | None = None, ridge: bool = False) -> None:
        self.runner = runner
        self.ridge = ridge
        self.supported_strip_m = supported_strip_m
        self.predicted_reposition_m = 0.0

    def capture_scene(self) -> tuple[Any, ...]:
        # Snapshot alignment needs the measured status and FK next to this capture.
        r = self.runner
        r.status = r.read_status("refresh_scene_status")
        poses = r.read_palms()
        _, cams = r.observe("observe")
        r.has_calibrated_base = bool(cams.get("base") and cams["base"].get("camera") is not None)
        return *poses, r.profile.read_openings(r.status), cams

    def camera_error(self, cams: Mapping[str, Any]) -> str | None:
        r = self.runner
        if r.mode == "observe_only":
            if r.status.get("retained_grips"):
                return "retained_grip"
            for name in ("left_arm", "right_arm"):
                camera = cams.get(name, {})
                meta = camera.get("meta", {})
                if (camera.get("camera") is None or camera.get("depth") is None
                        or not meta.get("geometry_validated") or not isinstance(meta.get("capture_us"), int)):
                    return f"calibrated_wrist_rgbd_required:{name}"
        for name, camera in cams.items():
            if "fk_joint_map" in (camera.get("meta") or {}):
                return f"unsupported_wrist_joint_map:{name}"
        return None

    def initial_plane(self, cams: Mapping[str, Any]) -> tuple[Any, str, bool]:
        """Return the fit, diagnostics, and whether setup motion is available."""
        r = self.runner
        cfg = r.params.get("observe") or {}
        at_view = r.evo_sdk.at_observe_pose(r.status, cfg, r.fixed_sim_joints)
        can_position = r.mode != "fold2_only" and not at_view and bool(cfg.get("enabled"))
        # Never fit a strip of floor or furniture to decide if hanging wrists need to move.
        if (r.mode == "observe_only" and not at_view) or (can_position and not r.has_calibrated_base):
            return None, "observation_pose_required", can_position
        plane, why = r.perc.calibrate_table_from_cams(cams, r.params)
        return plane, why, can_position

    def settled_view_error(self, previous: Mapping[str, Any], cams: Mapping[str, Any]) -> str | None:
        r = self.runner
        if not self.distinct_observations(previous, r.last_observation):
            r.observe_frame["tag"] = "stale_observation"
            return "independent_observations_required"
        if error := self.camera_error(cams) or r.evo_sdk.check_station_ready(r.status):
            return error
        if not r.evo_sdk.at_observe_pose(r.status, r.params["observe"]):
            return "observation_pose_not_reached"
        return None

    def observation_result(self, initial: Any) -> Any:
        r = self.runner
        details = {"table_plane": r.table_plane.to_dict(), "initial_footprint": initial.to_dict()}
        confirmed, error = self.repeat_localization(initial, details=details)
        if error:
            return r.result("confirm_scene", False, error, details)
        plan, _, reason = self.qualified_plan(initial, 1, None, confirmed=confirmed)
        details["reach_preview"] = {
            "ok": plan is not None and not reason, "reason": reason, "first_fold_ok": plan is not None,
            "first_direction": plan.direction_name if plan is not None else None,
            "second_fold_predicted": bool(plan and not reason and r.params["reach"].get("preview_predicted_second_fold", True)),
            "predicted_reposition_m": self.predicted_reposition_m,
        }
        return r.result("observation_complete", True, measured=details)

    @staticmethod
    def distinct_observations(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
        if not first.get("observation_id") or not second.get("observation_id") or first["observation_id"] == second["observation_id"]:
            return False
        cameras = first.get("cameras") or {}
        other = second.get("cameras") or {}
        calibrated = [k for k, v in cameras.items() if v.get("geometry_validated")]
        return bool(calibrated) and all(
            k in other and other[k].get("geometry_validated") and
            isinstance(cameras[k].get("capture_us"), int) and isinstance(other[k].get("capture_us"), int)
            and other[k]["capture_us"] > cameras[k]["capture_us"] for k in calibrated
        )

    def localize_initial_towel(self, t_l: Any, t_r: Any, openings: tuple[float, float], cams: dict[str, dict[str, Any]]) -> Any:
        """Segment initial flat towel, retrying fresh stationary captures on transient view disagreement."""
        r = self.runner
        fp = r.segment(cams, (t_l, t_r), openings)
        retries = max(0, int((r.params.get("observe") or {}).get("initial_localize_retries", 2))) if r.execute else 0
        for attempt in range(1, retries + 1):
            if fp is not None:
                break
            prev_obs = r.last_observation
            evidence = r.trace[-1] if r.trace else {}
            r.trace.append({"event": "initial_localize_retry", "attempt": attempt, "reason": evidence.get("reason", "")})
            time.sleep(min(0.5, max(0.0, float((r.params.get("observe") or {}).get("settle_s", 0.3)))))
            t_l, t_r, _, _, openings, cams = self.capture_scene()
            if not self.distinct_observations(prev_obs, r.last_observation):
                break
            if self.camera_error(cams) or r.evo_sdk.check_station_ready(r.status):
                break
            refit, _ = r.perc.calibrate_table_from_cams(cams, r.params)
            if refit is not None:
                r.table_plane = refit
            fp = r.segment(cams, (t_l, t_r), openings)
        return fp

    def _confirm_view(self, references: tuple[Any, ...], details: dict[str, Any] | None, *,
                      slide_offset: np.ndarray | None = None) -> tuple[Any, str]:
        r = self.runner
        previous = r.last_observation
        status = r.read_status("confirm_scene")
        if r.execute and (error := r.evo_sdk.check_station_ready(status)):
            return None, error
        palms = r.read_palms()[:2]
        obs, cams = r.observe("confirm_scene")
        if not self.distinct_observations(previous, obs):
            return None, "independent_observations_required"
        if error := self.camera_error(cams):
            return None, error
        current = r.segment(cams, palms, r.profile.read_openings(status))
        if current is None:
            return None, "unconfirmed_towel_view"
        paired = not r.has_calibrated_base and r.params["perception"].get("require_view_agreement")
        if paired and any(fp.rgb_corners_base is None for fp in (*references, current)):
            return None, "missing_wrist_rgb_edges"
        corners = [fp.rgb_corners_base if paired else fp.corners_base for fp in (*references, current)]
        shifts = {key: max(float(np.linalg.norm(point - ref[key])) for ref in corners[:-1])
                  for key, point in corners[-1].items()}
        tolerance = r.params["perception"]["max_edge_error_m"]
        repeat = {"source": "wrist_rgb" if paired else "footprint", "corner_shifts_m": shifts,
                  "max_corner_shift_m": max(shifts.values()), "tolerance_m": tolerance}
        if details is not None:
            details["repeat_localization"] = repeat
        r.trace.append({"event": "repeat_localization", **repeat})
        if not all(shift <= tolerance for shift in shifts.values()):
            return None, "unstable_towel_edges"
        if slide_offset is not None and not self.slide_supported(current, slide_offset, cams):
            return None, "unconfirmed_table_support"
        return current, ""

    def repeat_localization(self, initial: Any, *, details: dict[str, Any] | None = None) -> tuple[tuple[Any, ...], str]:
        """After a noisy pair, require two new views consistent with the original and each other."""
        current, error = self._confirm_view((initial,), details)
        if error != "unstable_towel_edges":
            return (() if error else (current,)), error
        self.runner.trace.append({"event": "retry_localization", "reason": error})
        first, error = self._confirm_view((initial,), details)
        if error:
            return (), error
        second, error = self._confirm_view((initial, first), details)
        return (() if error else (first, second)), error

    def pickup_plan(self, initial: Any, index: int, previous: np.ndarray | None) -> tuple[Any, dict[str, Any], str]:
        """Retry once from measured geometry, requiring support in both independent views."""
        r = self.runner
        plan, overlay, why = self.qualified_plan(initial, index, previous)
        if not r.execute or (plan is None and not self._retryable(why)):
            return plan, overlay, why
        views, error = self.repeat_localization(initial)
        if error:
            return None, {}, error
        if plan is not None:
            for view in views:
                support = r.perc.plan_support(view, plan, r.table_plane, r.params)
                r.trace.append({"event": "confirmed_hem_support", "fold": index, **support})
                if not support["ok"]:
                    why = support["reason"]
                    break
            else:
                return plan, overlay, ""
        r.trace.append({"event": "fold_replan", "fold": index, "reason": why})
        return self.qualified_plan(views[-1], index, previous, confirmed=(initial, *views[:-1]))

    def _retryable(self, reason: str) -> bool:
        sdk = self.runner.evo_sdk
        # Only classify pre-dispatch preview failures. A rate-limited path
        # remains rejected, but another wrist pose may meet the original limits.
        return (sdk.is_approach_geometry_refusal(reason) or sdk.is_horizon_refusal(reason)
                or sdk.is_rate_limit_refusal(reason) or "joint soft limit" in reason.lower()
                or "contact error or joint bounds" in reason
                or reason in ("unsupported_hem", "no_supported_fold", "hover_clearance"))

    def _release_evidence(self, status: Mapping[str, Any], poses: tuple[Any, ...]) -> dict[str, Any]:
        r = self.runner
        v = r.params["verification"]
        opening = r.profile.read_openings(status)
        clearance = [
            r.profile.hand_min_table_clearance(t[:3, 3], q, r.table_plane.origin, r.table_plane.normal)
            for t, q in zip(poses[:2], poses[2:])
        ]
        reason = ""
        if r.evo_sdk.check_station_ready(status):
            reason = "release_feedback_unavailable"
        elif status.get("retained_grips") or not all(x >= v["min_release_open_fraction"] for x in opening):
            reason = "grippers_not_open"
        elif not all(h >= v["min_retracted_pad_height_m"] for h in clearance):
            reason = "grippers_not_clear"
        return {"ok": not reason, "reason": reason, "open_fractions": opening, "pad_clearances_m": clearance}

    def _surface_evidence(self, footprint: Any, cams: Mapping[str, Any]) -> dict[str, Any]:
        """Use raw RGB-D inside the fitted footprint, including points rejected by segmentation."""
        r = self.runner
        cfg = r.params["verification"]
        samples = []
        for name in r.params["perception"].get("localize_cameras", cams):
            view = cams.get(name)
            if not view or not view.get("camera") or view.get("depth") is None:
                continue
            pts, _ = view["camera"].backproject_depth_to_base(view["depth"], stride=4)
            rel = pts - footprint.center_base
            inside = (np.abs(rel @ footprint.long_axis_base) <= 0.4 * footprint.length_m) & (
                np.abs(rel @ footprint.short_axis_base) <= 0.4 * footprint.width_m
            )
            if inside.any():
                samples.append(r.table_plane.height_above(pts[inside]))
        if not samples or sum(map(len, samples)) < cfg["min_cloth_samples"]:
            return {"ok": False, "reason": "missing_fold_depth"}
        low, high = np.percentile(np.concatenate(samples), (5, 95))
        ok = bool(abs(high) <= cfg["max_fold_height_m"] and high - low <= cfg["max_fold_height_spread_m"])
        return {"ok": ok, "reason": "" if ok else "uneven_fold_surface",
                "height_p95_m": float(high), "height_spread_m": float(high - low)}

    def verify_release(
        self, tag: str, flat_area: float, ratio: float, initial: Any = None, plan: Any = None,
    ) -> tuple[dict[str, Any], Any]:
        r = self.runner
        status = r.read_status(f"{tag}_status")
        poses = r.read_palms()
        openings = r.profile.read_openings(status)
        first, cams1 = r.observe()
        time.sleep(min(1.0, max(0.0, float(r.params["verification"]["post_release_settle_s"]))))
        second, cams2 = r.observe(tag)
        if not self.distinct_observations(first, second):
            return {"ok": False, "reason": "independent_observations_required"}, None
        fp1, fp2 = (r.segment(cams, poses[:2], openings) for cams in (cams1, cams2))
        result = r.perc.verify_settled_fold(fp1, fp2, flat_area, ratio, r.params)
        if r.params["reach"].get("require_full_preview"):
            release = self._release_evidence(status, poses)
            result["release"] = release
            if not release["ok"]:
                result.update(ok=False, reason=release["reason"])
            if result["ok"]:
                surfaces = [self._surface_evidence(fp1, cams1), self._surface_evidence(fp2, cams2)]
                result["surfaces"] = surfaces
                for surface in surfaces:
                    if not surface["ok"]:
                        result.update(ok=False, reason=surface["reason"])
                        break
            if plan is not None:
                self.check_receiving_half(result, initial, fp2, plan)
        return result, fp2 if fp2 is not None else fp1

    def check_receiving_half(self, verified: dict[str, Any], initial: Any, final: Any, plan: Any) -> None:
        if not verified["ok"] or not self.runner.params["reach"].get("require_full_preview"):
            return
        predicted = self.runner.traj.predicted_half_corners(initial.corners_base, plan.direction_name)
        # The crease and receiving edge must be on the planned side. Allow for
        # segmentation error and imperfect cloth alignment after release.
        expected_center = np.mean(list(predicted.values()), axis=0)
        error = float(np.linalg.norm(expected_center - final.center_base))
        verified["receiving_center_error_m"] = error
        if not error <= self.runner.params["verification"]["max_receiving_center_error_m"]:
            verified.update(ok=False, reason="wrong_receiving_half")

    def hover_geometry(
        self, cams: Mapping[str, Any], plan: Any, *, sides: tuple[str, ...] = ("left", "right"),
    ) -> str | None:
        """Check for pose-dependent disagreement before a wrist-guided descent."""
        r = self.runner
        cfg = r.params["perception"]
        limit = float(cfg["multi_cam_max_registration_disagreement_m"])
        for side in sides:
            name, point = side + "_arm", getattr(plan, side + "_grasp_base")
            view = cams.get(name) or {}
            camera, depth = view.get("camera"), view.get("depth")
            if camera is None or depth is None:
                return f"hover_depth_unavailable:{name}"
            try:
                local = r.perc.fit_tabletop_plane(depth, camera, r.params)
            except ValueError:
                return f"hover_plane_unavailable:{name}"
            grasp = r.table_plane.project_onto_plane(point)
            gap = abs(float(local.height_above(grasp)))
            r.trace.append({"event": "hover_plane_check", "camera": name,
                            "height_gap_m": gap, "limit_m": limit})
            if not gap < limit:
                return f"hover_plane_disagreement:{name}"
        return None

    def preview_post_hover(self, waypoints: list[dict[str, Any]], label: str, first_leg: str = "descend") -> tuple[bool, str]:
        """Check the first action and the path through gather from the stopped hover."""
        ok, reason = self.runner.preview_action({"kind": "move_pair", "waypoints": waypoints[:1]}, f"{label}_{first_leg}", sag=self.runner.use_sag)
        if ok and len(waypoints) > 1:
            return self.runner.preview_action({"kind": "move_pair", "waypoints": waypoints}, f"{label}_through_gather", sag=self.runner.use_sag)
        return ok, reason

    def _record_approach_fk(
        self, event: dict[str, Any], waypoint: Mapping[str, Any],
        palms: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        t_l, t_r, q_l, q_r = palms
        mid, sep = np.asarray(waypoint["midpoint"]), np.asarray(waypoint["separation"])
        for side, target, measured, quat in (
            ("left", mid + 0.5 * sep, t_l, q_l), ("right", mid - 0.5 * sep, t_r, q_r),
        ):
            actual = measured[:3, 3]
            event[f"{side}_planned_palm"] = target.tolist()
            event[f"{side}_actual_palm"] = actual.tolist()
            event[f"{side}_error_m"] = float(np.linalg.norm(actual - target))
            event[f"{side}_planned_quaternion_xyzw"] = waypoint[f"{side}_quaternion_xyzw"]
            event[f"{side}_actual_quaternion_xyzw"] = quat.tolist()
        self.runner.trace.append(event)

    def record_failed_approach(self, label: str, waypoint: Mapping[str, Any], receipt: Mapping[str, Any]) -> None:
        self.runner.trace.append({
            "event": "approach_action_failed", "stage": label, "reason": receipt.get("reason"),
            "waypoint": waypoint, "receipt": receipt,
        })
        joints = (receipt.get("final_state") or {}).get("positions")
        if receipt.get("physical_stop_verified") is True and joints:
            try:
                palms = self.runner.read_palms(f"{label}_stopped_fk", joints=joints)
            except RuntimeError as exc:
                self.runner.trace.append({"event": "approach_stopped_fk_unavailable", "stage": label, "reason": str(exc)})
            else:
                self._record_approach_fk({"event": "approach_stopped_fk", "stage": label}, waypoint, palms)

    def check_palm_endpoint(self, label: str, wp: Mapping[str, Any]) -> str | None:
        limit = self.runner.params["verification"].get("max_palm_error_m")
        if limit is None:
            return None
        ev: dict[str, Any] = {"event": "approach_fk", "stage": label}
        self._record_approach_fk(ev, wp, self.runner.read_palms(f"{label}_fk"))
        for side in ("left", "right"):
            if not ev[f"{side}_error_m"] <= float(limit):
                return f"{label}_endpoint_missed:{side}"
        return None

    def retry_pickup_params(self, base_params: Mapping[str, Any], attempt: int) -> dict[str, Any]:
        """Step pickup touch height and aperture slightly tighter on proof-lift retries."""
        if attempt <= 1:
            return dict(base_params)
        out = dict(base_params)
        pk = dict(base_params.get("pickup", {}))
        step = attempt - 1
        z_step = max(0.0, float(pk.get("retry_z_step_m", 0.002)))
        touch_m = max(0.004, float(pk.get("touch_nip_height_m", 0.0095)) - z_step * step)
        open_f = max(0.30, float(pk.get("open_fraction", 0.45)) - 0.05 * step)
        pk.update(
            touch_nip_height_m=round(touch_m, 5),
            open_fraction=round(open_f, 4),
        )
        out["pickup"] = pk
        self.runner.trace.append({
            "event": "pickup_retry_params", "attempt": attempt,
            "touch_nip_height_m": pk["touch_nip_height_m"],
            "pickup_pad_clearance_floor_m": pk["pickup_pad_clearance_floor_m"],
            "open_fraction": pk["open_fraction"],
        })
        return out

    def slide_supported(self, half: Any, offset: np.ndarray, cams: Mapping[str, Any]) -> bool:
        """Require depth coverage across the newly occupied strip, including both corners."""
        r = self.runner
        plane = r.table_plane
        tolerance = r.params["perception"]["max_edge_error_m"]
        corners = half.corners_base
        # A rotated towel sweeps a side edge as well as the near crease.
        edges = []
        for a, b in (("near_left", "near_right"), ("near_left", "far_left"), ("near_right", "far_right")):
            span = math.ceil(np.linalg.norm(corners[b] - corners[a]) / tolerance)
            edges.append(np.linspace(corners[a], corners[b], span + 1))
        edge = np.concatenate(edges)
        length = np.linalg.norm(offset)
        extent = length + r.params["verification"]["max_settled_drift_m"]
        steps = math.ceil(extent / tolerance)
        grid = np.concatenate([edge + fraction * offset for fraction in np.linspace(0, extent / length, steps + 1)])
        points = []
        for name in r.params["perception"].get("localize_cameras", cams):
            view = cams.get(name) or {}
            if view.get("camera") is not None and view.get("depth") is not None:
                xyz, _ = view["camera"].backproject_depth_to_base(view["depth"], stride=2)
                points.append(xyz[np.abs(plane.height_above(xyz)) <= tolerance])
        if not points:
            return False
        distances, _ = KDTree(plane.base_to_table_2d(np.concatenate(points))).query(plane.base_to_table_2d(grid))
        return bool(np.all(distances <= tolerance))

    def preview_candidate(self, plan: Any, overlay: dict[str, Any], label: str, *,
                          slide_m: float = 0.) -> tuple[Any, str]:
        """Rank the approach through proof, then check the full fold or supported slide."""
        r = self.runner
        plane, profile = r.table_plane, r.profile
        path = (r.traj.nominal_reposition_path(plan, slide_m, profile, plane, overlay) if slide_m
                else r.traj.nominal_fold_path(plan, profile, plane, overlay))

        def preview(full_path):
            checked = full_path[:4] if r.mode == "pickup_only" else full_path
            return r.preview_action({"kind": "move_pair", "waypoints": checked}, label, sag=r.use_sag)

        if not r.has_ik:
            ok, why = preview(path)
            return (plan, "") if ok else (None, why or "preview_refused")

        pk = overlay["pickup"]
        # The grasp attitude defines the CAD clearance floor and gather direction.
        # Allow orientation slack in free space only. The three contact phases
        # keep their exact geometry when converted back to move_pair.
        targets = []
        for index, wp in enumerate(path[:4]):
            mid, half = np.asarray(wp["midpoint"]), np.asarray(wp["separation"]) / 2
            pair = {}
            for side, pos in (("left", mid + half), ("right", mid - half)):
                pair[side] = {"position": pos.tolist(), "quaternion_xyzw": wp[side + "_quaternion_xyzw"]}
                if index == 0:
                    pair[side]["orientation_tolerance_rad"] = pk["hover_orientation_tolerance_rad"]
            targets.append(pair)
        height = pk["hover_height_m"]
        forward = plane.tangent_basis()[0]
        shifts = [height * (advance * forward + (scale - 1.) * plane.normal)
                  for advance, scale in pk["hover_variants"] if scale * height > pk["proof_lift_height_m"]]

        def retryable(reason):
            return (r.evo_sdk.is_approach_geometry_refusal(reason) or "joint soft limit" in reason.lower()
                    or r.evo_sdk.is_horizon_refusal(reason) or r.evo_sdk.is_rate_limit_refusal(reason))

        options = []
        reason = "hover_clearance"
        for delta in [np.zeros(3), *shifts]:
            hover = {s: dict(pose, position=(np.asarray(pose["position"]) + delta).tolist())
                     for s, pose in targets[0].items()}
            try:
                solved = r.contact_ik.resolve_contact_path(
                    r.evo, [hover, *targets[1:]], contact_in_palm_m={s: profile.nip_in_palm_m for s in hover},
                    max_contact_error_m=pk["ik_contact_tolerance_m"], trace=r.trace)
            except RuntimeError as exc:
                reason = str(exc)
                if not retryable(reason):
                    return None, reason
                continue
            hover = solved["waypoints"][0]
            if not all(profile.hand_min_table_clearance(pose["position"], pose["quaternion_xyzw"],
                                                         plane.origin, plane.normal) >= pk["pickup_pad_clearance_floor_m"]
                       for pose in hover.values()):
                reason = "hover_clearance"
                continue
            left, right = (np.asarray(hover[s]["position"]) for s in ("left", "right"))
            selected = dict(path[0], midpoint=((left + right) / 2).tolist(), separation=(left - right).tolist(),
                            left_quaternion_xyzw=hover["left"]["quaternion_xyzw"],
                            right_quaternion_xyzw=hover["right"]["quaternion_xyzw"])
            options.append((selected, solved["metrics"]))

        # Evo chooses joint branches. Only RAX knows which hover translations
        # and which continuation are safe for this table and observed towel.
        for selected, metrics in sorted(options, key=lambda x: -x[1]["min_limit_margin_rad"]):
            ok, reason = preview([selected, *path[1:]])
            if ok:
                r.trace.append({"event": "contact_path_selected", **metrics})
                return dc_replace(plan, selected_hover=selected), ""
            if not retryable(reason):
                break
        return None, reason or "preview_refused"

    def reposition_plan(
        self, flat: Any, half: Any, first: Any, refusal: str, *, predicted: bool,
    ) -> tuple[Reposition | None, str]:
        """Search from the new near crease only after a perpendicular reach refusal."""
        r = self.runner
        cfg = r.params["reach"]
        if (first.direction_name != "near_to_far" or not r.evo_sdk.is_ik_refusal(refusal)
                or not cfg.get("require_full_preview") or not cfg.get("reposition_half_distances_m")):
            return None, refusal
        if not predicted:
            if half.contour_2d is None:
                return None, "missing_contour"
            expected = r.traj.predicted_half_corners(flat.corners_base, first.direction_name)
            if not all(np.linalg.norm(half.corners_base[k] - pt) <= r.params["verification"]["max_receiving_center_error_m"]
                       for k, pt in expected.items()):
                return None, "unconfirmed_folded_crease"
        forward = r.table_plane.tangent_basis()[0]
        # Leave both corners inside the original near boundary, allowing for measurement error.
        margin = r.params["perception"]["max_edge_error_m"] + r.params["verification"]["max_settled_drift_m"]
        limit = min(float((half.corners_base[k] - flat.corners_base[k]) @ forward)
                    for k in ("near_left", "near_right")) - margin
        if self.supported_strip_m is not None:
            limit = min(limit, self.supported_strip_m - margin)
        for distance in sorted(set(cfg["reposition_half_distances_m"])):
            if not margin < distance <= limit:
                continue
            offset = -distance * forward
            contour = None if predicted else half.contour_2d - np.array([distance, 0], dtype=np.float32)
            shifted = dc_replace(half, corners_base={k: v + offset for k, v in half.corners_base.items()},
                                 center_base=half.center_base + offset, contour_2d=contour, rgb_corners_base=None)
            second, _, why = self.qualified_plan(shifted, 2, first.travel_dir_base, predicted=True)
            if second is None:
                if not self._retryable(why):
                    return None, why
                continue
            for cand in r.traj.stationary_candidates(half, 1, "near_to_far", r.params):
                if cand.get("side_hem_fraction"):
                    continue
                plan, overlay = r.traj.build_candidate_plan(
                    half, 1, r.table_plane, r.params, dict(cand, direction="near_to_far"), apply_reach_clamp=False,
                )
                if not predicted:
                    support = r.perc.plan_support(half, plan, r.table_plane, r.params, grasp_only=True)
                    if not support["ok"]:
                        r.trace.append({"event": "reposition_refused", **support})
                        continue
                plan, why = self.preview_candidate(plan, overlay, "reposition_full", slide_m=distance)
                if plan is None:
                    if not self._retryable(why):
                        return None, why or "preview_refused"
                    continue
                if not predicted and r.execute:
                    view, error = self._confirm_view((half,), None, slide_offset=offset)
                    if error:
                        return None, error
                    if not r.perc.plan_support(view, plan, r.table_plane, r.params, grasp_only=True)["ok"]:
                        return None, "unconfirmed_crease"
                r.trace.append({"event": "reposition_qualified", "predicted": predicted,
                                "distance_m": distance, "second_direction": second.direction_name})
                return Reposition(plan, overlay, distance, offset), ""
        return None, refusal

    def _accept(self, plan: Any, overlay: dict[str, Any], event: dict[str, Any], deferred: str = "") -> tuple[Any, dict[str, Any], str]:
        r = self.runner
        if plan.fold_index == 1:
            self.predicted_reposition_m = event.get("predicted_reposition_m", 0.0)
            frame = next((ev for ev in reversed(r.trace) if ev.get("tag") == "observe"), None)
            if frame is not None:
                frame["planned_grasps"] = {"left": plan.left_grasp_base.tolist(), "right": plan.right_grasp_base.tolist()}
                frame["planned_receives"] = {"left": plan.left_receive_base.tolist(), "right": plan.right_receive_base.tolist()}
        r.trace.append({"event": "fold_path_qualified", **event, "deferred_second_reason": deferred})
        return plan, overlay, deferred

    def qualified_plan(
        self, fp: Any, index: int, previous: np.ndarray | None, *, predicted: bool = False, confirmed: tuple[Any, ...] = (),
    ) -> tuple[Any, dict[str, Any], str]:
        """Prefer two accepted paths. A prediction can never authorize a pickup."""
        r = self.runner
        cfg = r.params["reach"]
        axis_limit = math.sin(math.radians(r.params["verification"]["max_axis_error_deg"]))
        last = "no_supported_fold"
        fallback = None
        slide_option = None
        non_ik = ""
        reach_refusal = ""
        # Try the long fold first, leaving a wider span for the second pickup.
        c = fp.corners_base
        lateral = ["left_to_right", "right_to_left"]
        if c["near_left"][1] + c["near_right"][1] > 0:
            lateral.reverse()
        wide = np.linalg.norm(c["near_left"] - c["near_right"]) > np.linalg.norm(c["far_left"] - c["near_left"])
        directions = [*lateral, "near_to_far"] if wide else ["near_to_far", *lateral]
        for direction in directions:
            for cand in r.traj.stationary_candidates(fp, index, direction, r.params):
                plan, overlay = r.traj.build_candidate_plan(
                    fp, index, r.table_plane, r.params, {**cand, "direction": direction}, apply_reach_clamp=False,
                )
                if self.ridge and not predicted:
                    plan, overlay = r.traj.ridge_pickup(plan, r.table_plane, overlay)
                if previous is not None and abs(float(plan.travel_dir_base @ previous)) > axis_limit:
                    break
                event: dict[str, Any] = {"fold": index, "direction": direction, "predicted": predicted, **cand}
                if not predicted or fp.contour_2d is not None:
                    for view in (fp, *confirmed):
                        evidence = r.perc.plan_support(
                            view, plan, r.table_plane, r.params, grasp_only=(r.mode == "pickup_only"),
                        )
                        event.update(evidence)
                        if not evidence["ok"]:
                            break
                    if not event["ok"]:
                        last = event["reason"]
                        r.trace.append({"event": "fold_path_refused", **event})
                        continue
                plan, last = self.preview_candidate(plan, overlay, f"fold{index}_{direction}_full")
                if plan is None:
                    r.trace.append({"event": "fold_path_refused", **event, "ok": False, "reason": last})
                    if not self._retryable(last):
                        return None, {}, last or "preview_refused"
                    if r.evo_sdk.is_ik_refusal(last):
                        reach_refusal = last
                    else:
                        non_ik = last
                    continue
                if index == 1 and r.mode in ("full_quarter_fold", "observe_only") and cfg.get("preview_predicted_second_fold", r.mode == "observe_only"):
                    corners = r.traj.predicted_half_corners(c, direction)
                    half = dc_replace(fp, corners_base=corners, center_base=np.mean(list(corners.values()), axis=0),
                                      contour_2d=None, rgb_corners_base=None)
                    second, _, last = self.qualified_plan(half, 2, plan.travel_dir_base, predicted=True)
                    if second is None:
                        if not self._retryable(last):
                            return None, {}, last
                        if direction == "near_to_far" and r.evo_sdk.is_ik_refusal(last):
                            slide_option = (plan, overlay, event, half, last)
                        # The predicted half is identical for every wrist pose on this axis.
                        if fallback is None and cfg.get("allow_first_fold_without_prediction"):
                            fallback = (plan, overlay, event, last)
                        break
                return self._accept(plan, overlay, event)
        if slide_option is not None:
            plan, overlay, event, half, reason = slide_option
            slide, why = self.reposition_plan(fp, half, plan, reason, predicted=True)
            if slide is not None:
                fallback = (plan, overlay, dict(event, predicted_reposition_m=slide.distance_m), "")
            elif not self._retryable(why):
                return None, {}, why
        if fallback is not None:
            # Other directions may have taken time to search. Revalidate the
            # whole first path from current joints before selecting it alone.
            plan, overlay, _, _ = fallback
            path = r.traj.nominal_fold_path(plan, r.profile, r.table_plane, overlay)
            ok, reason = r.preview_action({"kind": "move_pair", "waypoints": path}, "fold1_recheck", sag=r.use_sag)
            if not ok:
                return None, {}, reason or "preview_refused"
            return self._accept(*fallback)
        return None, {}, (non_ik or reach_refusal or last) if index == 2 else last


def preview_rgb(
    ctx: Any, *, observation: Mapping[str, Any], table_origin: Any, table_normal: Any,
    first_fold: Mapping[str, Any] | None = None, settled: bool = False, supported_strip_m: float = 0.,
    table_corners_px: Any = None, ridge: bool = False, pickup_only: bool = False,
) -> dict[str, Any]:
    """Preview from a registered head frame inside a generated task workspace. No actuation."""
    from importlib import import_module
    import json
    from pathlib import Path
    from types import SimpleNamespace

    contact_ik, evo = import_module("api.contact_ik"), import_module("api.evo")
    geometry, perception, trajectories = (
        import_module("api.task_planner." + name) for name in ("geometry", "perception", "trajectories")
    )

    measured: dict[str, Any] = {"preview_only": True, "observation_id": observation.get("observation_id"), "trace": []}

    def result(ok, reason):
        return {"ok": ok, "why": reason, "measured": measured}

    meta = (observation.get("cameras") or {}).get("base") or {}
    state = meta.get("capture_time_state") or {}
    capture = meta.get("capture_us")
    if not (measured["observation_id"] and meta.get("geometry_validated") is True
            and type(capture) is int and capture > 0 and state.get("positions")):
        return result(False, "registered_head_frame_required")
    measured["cameras"] = {"base": {"geometry_validated": True, "capture_us": capture}}
    if first_fold is not None and (settled is not True or first_fold.get("phase") != "fold1"
                                   or not ApproachChecks.distinct_observations(first_fold, measured)):
        return result(False, "fresh_settled_half_required")
    if not math.isfinite(supported_strip_m) or supported_strip_m < 0:
        return result(False, "invalid_supported_strip")
    origin = np.asarray(table_origin, dtype=float)
    normal = geometry.unit_vec3(table_normal)
    if origin.shape != (3,) or not np.isfinite(origin).all() or normal[2] <= 0:
        return result(False, "invalid_table_registration")
    plane = perception.TableFrame(origin, normal)
    params = json.loads(Path(__file__).with_name("parameters.json").read_text())
    profile = geometry.load_gripper_profile(params["gripper_profile"], params=params)
    model = evo.Evo(ctx)
    caps = ctx.value("evo_capabilities")
    if not evo.station_supports_tool(caps, "evo_ik"):
        return result(False, "missing_evo_ik")
    if table_corners_px is not None:
        camera = import_module("api.perception.camera")
        try:
            meta = camera.register_head_pitch(model, meta, table_corners_px, normal,
                                              caps["model"]["limits"]["neck_pitch_joint"])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            return result(False, f"head_registration_failed:{exc}")
        measured["registration_override"] = meta["registration_override"]
    elif (meta.get("calibration") or {}).get("parent_link") == "head_link" and not meta.get("neck_pitch_registration"):
        return result(False, "head_table_corners_required")
    measured["camera_to_base"] = meta["camera_to_base"]
    # Use the recorded arm and head geometry from this exposure for self-masking.
    poses = model.fk_safe(["left_palm", "right_palm"], joints=state["positions"])["poses"]
    palms = tuple(geometry.pose_to_se3(poses[s + "_palm"]) for s in ("left", "right"))
    cams = perception.load_camera_frames_from_observation({"cameras": {"base": meta}}, Path.cwd())
    fp = perception.segment_towel_from_cams(cams, plane, profile, palms, profile.read_openings({"state": state}),
                                           params, evo.extract_workspace_xy(caps))
    if fp is None:
        return result(False, "no_supported_rgb_footprint")
    measured["corners_base"] = {k: p.tolist() for k, p in fp.corners_base.items()}
    limits = evo.extract_joint_velocity_limits(caps)

    def preview(action, label, *, sag):
        payload = dict(action, frame="base_link", waypoints=evo.scale_pair_waypoints(action["waypoints"], limits))
        if sag:
            payload["sag_compensation"] = True
        return model.preview_safe(payload, label=label, trace=measured["trace"], joint_bounds=caps.get("joint_bounds"))

    runner = SimpleNamespace(params=params, table_plane=plane, profile=profile, perc=perception, traj=trajectories,
                             evo=model, evo_sdk=evo, caps=caps, has_ik=True, contact_ik=contact_ik, execute=False,
                             preview_action=preview, mode="pickup_only" if pickup_only else "observe_only",
                             use_sag=params["dynamics"]["sag_compensation"], trace=measured["trace"])
    checks = ApproachChecks(runner, supported_strip_m=supported_strip_m, ridge=ridge)
    previous = None if first_fold is None else geometry.unit_vec3(first_fold["travel_dir_base"])
    plan, overlay, reason = checks.qualified_plan(fp, 1 if first_fold is None else 2, previous)
    distance = 0.
    if plan is None and not pickup_only and first_fold is not None and supported_strip_m > 0:
        flat = SimpleNamespace(corners_base={k: np.asarray(v) for k, v in first_fold["corners_base"].items()})
        first = SimpleNamespace(direction_name=first_fold["direction"], travel_dir_base=previous)
        slide, reason = checks.reposition_plan(flat, fp, first, reason, predicted=False)
        if slide is not None:
            plan, overlay, distance = slide.pickup, slide.overlay, slide.distance_m
    if plan is None:
        return result(False, reason)
    path = (trajectories.nominal_reposition_path(plan, distance, profile, plane, overlay) if distance
            else trajectories.nominal_fold_path(plan, profile, plane, overlay))
    if pickup_only:
        path = path[:4]
    previewed = evo.scale_pair_waypoints(path, limits)
    measured.update(direction=plan.direction_name, travel_dir_base=plan.travel_dir_base.tolist(),
                    ridge=bool(ridge and not distance), pickup_only=bool(pickup_only),
                    table_normal=normal.tolist(), table_origin=origin.tolist(),
                    sag_compensation=runner.use_sag,
                    gripper_profile=params["gripper_profile"], open_fraction=overlay["pickup"]["open_fraction"],
                    closed_fraction=overlay["pickup"]["closed_fraction"],
                    impedance={key: params["dynamics"][key] for key in
                               ("pickup_impedance_preset", "carry_impedance_preset", "impedance_valid_for_s")},
                    contact_guards={side: contact_stop(side, normal, params) for side in ("left", "right")},
                    max_palm_error_m=params["verification"]["max_palm_error_m"],
                    max_grasp_aperture_m=params["verification"]["max_grasp_aperture_m"],
                    hover_speed_scale=overlay["pickup"]["hover_speed_scale"],
                    pickup_pad_clearance_floor_m=params["pickup"]["pickup_pad_clearance_floor_m"],
                    predicted_reposition_m=checks.predicted_reposition_m, reposition_m=distance,
                    deferred_second_reason=reason, phase="reposition" if distance else f"fold{plan.fold_index}",
                    pickup={"approach_and_gather": previewed[:3], "proof_lift": previewed[3:4]},
                    preview_waypoints=previewed)
    return result(True, "")
