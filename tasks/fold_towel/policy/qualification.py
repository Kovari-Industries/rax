"""Scene, path, endpoint and post-release checks for a fixed towel placement."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace as dc_replace
import math
import time
from typing import Any

import numpy as np


class ApproachChecks:
    def __init__(self, runner: Any) -> None:
        self.runner = runner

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
        if r.execute:
            # Arm motion and wrist transformations must use the same physical model.
            rules = (r.caps.get("model") or {}).get("arm_joint_calibration") or {}
            for name, camera in cams.items():
                expected = (camera.get("meta") or {}).get("fk_joint_map") or {}
                if any(rules.get(joint) != rule for joint, rule in expected.items()):
                    return f"wrist_arm_calibration_mismatch:{name}"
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
            "second_fold_predicted": plan is not None and not reason,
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

    def _confirm_view(self, references: tuple[Any, ...], details: dict[str, Any] | None) -> tuple[Any, str]:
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
                or sdk.is_rate_limit_refusal(reason) or reason in ("unsupported_hem", "no_supported_fold"))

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

    def _accept(self, plan: Any, overlay: dict[str, Any], event: dict[str, Any], deferred: str = "") -> tuple[Any, dict[str, Any], str]:
        r = self.runner
        if plan.fold_index == 1:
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
                if previous is not None and abs(float(plan.travel_dir_base @ previous)) > axis_limit:
                    break
                event: dict[str, Any] = {"fold": index, "direction": direction, "predicted": predicted, **cand}
                if not predicted:
                    for view in (fp, *confirmed):
                        evidence = r.perc.plan_support(view, plan, r.table_plane, r.params)
                        event.update(evidence)
                        if not evidence["ok"]:
                            break
                    if not event["ok"]:
                        last = event["reason"]
                        r.trace.append({"event": "fold_path_refused", **event})
                        continue
                path = r.traj.nominal_fold_path(plan, r.profile, r.table_plane, overlay)
                ok, last = r.preview_action({"kind": "move_pair", "waypoints": path}, f"fold{index}_{direction}_full", sag=r.use_sag)
                if not ok:
                    r.trace.append({"event": "fold_path_refused", **event, "ok": False, "reason": last})
                    if not self._retryable(last):
                        return None, {}, last or "preview_refused"
                    continue
                if index == 1 and r.mode in ("full_quarter_fold", "observe_only") and cfg.get("preview_predicted_second_fold", True):
                    half = dc_replace(fp, corners_base=r.traj.predicted_half_corners(c, direction))
                    second, _, last = self.qualified_plan(half, 2, plan.travel_dir_base, predicted=True)
                    if second is None:
                        if not self._retryable(last):
                            return None, {}, last
                        # The predicted half is identical for every wrist pose on this axis.
                        if fallback is None and cfg.get("allow_first_fold_without_prediction"):
                            fallback = (plan, overlay, event, last)
                        break
                return self._accept(plan, overlay, event)
        if fallback is not None:
            # Other directions may have taken time to search. Revalidate the
            # whole first path from current joints before selecting it alone.
            plan, overlay, _, _ = fallback
            path = r.traj.nominal_fold_path(plan, r.profile, r.table_plane, overlay)
            ok, reason = r.preview_action({"kind": "move_pair", "waypoints": path}, "fold1_recheck", sag=r.use_sag)
            if not ok:
                return None, {}, reason or "preview_refused"
            return self._accept(*fallback)
        return None, {}, last
