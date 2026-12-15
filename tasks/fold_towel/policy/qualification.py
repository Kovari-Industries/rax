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

    def repeat_localization(self, initial: Any, plan: Any) -> str | None:
        r = self.runner
        previous = r.last_observation
        status = r.read_status("confirm_scene")
        palms = r.read_palms()[:2]
        obs, cams = r.observe("confirm_scene")
        if not self.distinct_observations(previous, obs):
            return "independent_observations_required"
        current = r.segment(cams, palms, r.profile.read_openings(status))
        if current is None:
            return "unconfirmed_towel_view"
        delta = max(float(np.linalg.norm(v - current.corners_base[k])) for k, v in initial.corners_base.items())
        support = r.perc.plan_support(current, plan, r.table_plane, r.params)
        r.trace.append({"event": "repeat_localization", "max_corner_shift_m": delta, **support})
        if not delta <= r.params["perception"]["max_edge_error_m"]:
            return "unstable_towel_edges"
        return None if support["ok"] else support["reason"]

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

    def hover_geometry(self, cams: Mapping[str, Any], plan: Any) -> str | None:
        """Check for pose-dependent disagreement before a wrist-guided descent."""
        r = self.runner
        cfg = r.params["perception"]
        limit = float(cfg["multi_cam_max_registration_disagreement_m"])
        for name, point in (("left_arm", plan.left_grasp_base), ("right_arm", plan.right_grasp_base)):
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

    def qualified_plan(self, fp: Any, index: int, previous: np.ndarray | None, *, predicted: bool = False) -> tuple[Any, dict[str, Any], str]:
        """Search stationary solutions, checking both fold axes before opening the grippers."""
        cfg = self.runner.params["reach"]
        v = self.runner.params["verification"]
        lo, hi = float(cfg["min_reachable_nip_x_m"]), float(cfg["max_reachable_nip_x_m"])
        last = "no_supported_fold"
        for direction in ("near_to_far", "left_to_right", "right_to_left"):
            for cand in self.runner.traj.pickup_pose_candidates(self.runner.params, include_nominal=True):
                if cand.get("clamp_inward"):
                    continue
                plan, overlay = self.runner.traj.build_candidate_plan(
                    fp, index, self.runner.table_plane, self.runner.params, {**cand, "direction": direction}, apply_reach_clamp=False,
                )
                if previous is not None and abs(float(plan.travel_dir_base @ previous)) > math.sin(math.radians(v["max_axis_error_deg"])):
                    break
                points = (plan.left_grasp_base, plan.right_grasp_base, plan.left_receive_base, plan.right_receive_base)
                evidence = {} if predicted else self.runner.perc.plan_support(fp, plan, self.runner.table_plane, self.runner.params)
                if not all(lo <= pt[0] <= hi for pt in points):
                    last = "outside_nip_reach"
                elif evidence.get("ok") is False:
                    last = evidence["reason"]
                else:
                    path = self.runner.traj.nominal_fold_path(plan, self.runner.profile, self.runner.table_plane, overlay)
                    ok, last = self.runner.preview_action({"kind": "move_pair", "waypoints": path}, f"fold{index}_{direction}_full", sag=self.runner.use_sag)
                    if ok and index == 1 and self.runner.mode == "full_quarter_fold":
                        half = dc_replace(fp, corners_base=self.runner.traj.predicted_half_corners(fp.corners_base, direction))
                        second, _, last = self.qualified_plan(half, 2, plan.travel_dir_base, predicted=True)
                        if second is None:
                            # The predicted receiving footprint is independent of wrist attitude.
                            if not self.runner.evo_sdk.is_approach_geometry_refusal(last) and last not in ("outside_nip_reach", "no_supported_fold"):
                                return None, {}, last
                            break
                    if ok:
                        if index == 1:
                            frame = next((ev for ev in reversed(self.runner.trace) if ev.get("tag") == "observe"), None)
                            if frame is not None:
                                frame["planned_grasps"] = {"left": plan.left_grasp_base.tolist(), "right": plan.right_grasp_base.tolist()}
                                frame["planned_receives"] = {"left": plan.left_receive_base.tolist(), "right": plan.right_receive_base.tolist()}
                        self.runner.trace.append({"event": "fold_path_qualified", "fold": index, "predicted": predicted,
                                           "direction": direction, **cand, **evidence})
                        return plan, overlay, ""
                    if not self.runner.evo_sdk.is_approach_geometry_refusal(last):
                        return None, {}, last
                self.runner.trace.append({"event": "fold_path_refused", "fold": index, "direction": direction,
                                   "predicted": predicted, "inset": cand["inset"], **evidence, "reason": last})
        return None, {}, last
