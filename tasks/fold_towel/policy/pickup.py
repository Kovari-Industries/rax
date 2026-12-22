"""Guarded station pickup. Evo monitors one force channel per path."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from typing import Any

import numpy as np

SIDES = ("left", "right")


class StationPickup:
    def __init__(self, runner: Any) -> None:
        self.r = runner
        self.holding: set[str] = set()
        self.seat_contact = False

    def require_retention(self, status: Mapping[str, Any]) -> None:
        if not self.holding:
            return
        r = self.r
        error = r.evo_sdk.check_station_ready(status) or r.profile.grasp_aperture_error(
            status, r.params["verification"]["max_grasp_aperture_m"], sides=tuple(sorted(self.holding)))
        if error:
            r.trace.append({"event": "grasp_invalidated", "reason": error, "hands": sorted(self.holding)})
            raise RuntimeError(f"grasp_invalidated:{error}")

    def grip(self, side: str, pos: float, retain: bool, label: str) -> tuple[bool, str, dict[str, Any]]:
        if self.active and self.holding:
            self.require_retention(self.r.read_status(label + "_retention"))
        result = self.r.run_or_preview({"kind": "set_grip", "side": side, "position_rad": pos, "retain": retain}, label)
        if self.active and result[0]:
            changed = set(SIDES) if side == "both" else {side}
            if retain:
                self.holding.update(changed)
            else:
                self.holding.difference_update(changed)
        return result

    @property
    def active(self) -> bool:
        return bool(self.r.execute and self.r.mode != "observe_only" and self.r.params["reach"]["require_full_preview"])

    def configuration_error(self) -> str:
        r = self.r
        if not r.has_impedance or not r.dyn.get("pickup_impedance_preset"):
            return "pickup_impedance_required"
        if not r.evo_sdk.station_supports_tool(r.caps, "evo_follow_path"):
            return "guarded_pickup_path_required"
        if self.active and not r.use_contact_stop and r.dyn.get("auto_contact_seating"):
            _, self.seat_contact, why = r.evo.probe_dynamics(
                r.caps, sag=False, contact=True, require_calibrated_contact=True, strict=True,
                backoff_s=r.backoff, trace=r.trace,
            )
            r.trace.append({"event": "contact_seating", "enabled": self.seat_contact, "reason": why})
        return ""

    def force_error(self) -> str:
        r = self.r
        if not (r.dyn.get("use_contact_stop") or self.seat_contact):
            return ""
        _, enabled, why = r.evo.probe_dynamics(
            r.caps, sag=False, contact=True, strict=True, require_calibrated_contact=True,
            backoff_s=r.backoff, trace=r.trace,
        )
        return "" if enabled else why or "pickup_contact_unavailable"

    def _path(self, wp: Mapping[str, Any], side: str, min_height: float = 0.0) -> dict[str, Any]:
        r = self.r
        floor = max(min_height, float(r.params["pickup"]["pickup_pad_clearance_floor_m"]))
        return r.qualification.seating_target(wp, side, r.profile, r.table_plane.origin, r.table_plane.normal, floor)

    def _preview(self, path: list[dict[str, Any]], label: str, guard: dict[str, Any] | None = None) -> str:
        r = self.r
        action: dict[str, Any] = {"kind": "follow_path", "frame": "base_link", "waypoints": path}
        if guard is not None:
            action["contact_stop"] = guard
        if r.use_sag:
            action["sag_compensation"] = True
        ok, reason = r.preview_action(action, label)
        return "" if ok else reason or f"{label}_preview_refused"

    def _move(self, waypoint: dict[str, Any], side: str, phase: str, stage: str) -> tuple[str, float]:
        r = self.r
        label = f"{stage}_{side}_{phase}"
        guarded = r.dyn.get("use_contact_stop") or (self.seat_contact and phase in ("descend", "gather"))
        guard = r.qualification.contact_stop(side, r.table_plane.normal, r.params) if guarded else None
        if why := self._preview([waypoint], label, guard):
            return why, 0.0
        status = r.read_status(label)
        if why := r.evo_sdk.check_station_ready(status):
            return why, 0.0
        self.require_retention(status)
        if why := self.force_error():
            return why, 0.0
        if phase in ("descend", "gather"):
            # Every physical stop withdraws the previous impedance target.
            r.set_impedance("pickup_impedance_preset", side=side)
        try:
            receipt = r.evo.follow_path("base_link", [waypoint], contact_stop=guard,
                                        sag_compensation=r.use_sag, wait_timeout_s=45.0)
        except RuntimeError as exc:
            r.trace.append({"event": "pickup_action_failed", "stage": label, "receipt": getattr(exc, "result", None)})
            raise
        if why := r.qualification.contact_error(receipt, guard, phase):
            r.trace.append({"event": "pickup_interrupted", "stage": label, "reason": why, "receipt": receipt})
            return why, 0.0
        poses = r.read_palms(label + "_fk")
        i = SIDES.index(side)
        pos, quat = poses[i][:3, 3], poses[i + 2]
        target = waypoint[side]
        why, height, error, nip_error = r.qualification.seating_endpoint(
            target, pos, quat, r.profile, r.table_plane.origin, r.table_plane.normal,
            r.params["verification"]["max_palm_error_m"], r.params["pickup"]["pickup_pad_clearance_floor_m"])
        delta_mm = [round(float(a - p) * 1000.0, 2) for a, p in zip(pos, target["position"])]
        dyn_rec = receipt.get("dynamics") if isinstance(receipt.get("dynamics"), Mapping) else {}
        ep_ev: dict[str, Any] = {
            "event": "pickup_endpoint", "stage": label, "side": side, "phase": phase,
            "contact": receipt.get("contact_stop"), "palm_error_m": error, "nip_error_m": nip_error,
            "delta_xyz_mm": delta_mm, "hand_clearance_m": height, "target": target, "actual_palm": pos.tolist(),
        }
        if dyn_rec.get("tracking_rms_rad") is not None:
            ep_ev["tracking_rms_rad"] = dyn_rec.get("tracking_rms_rad")
        if dyn_rec.get("peak_effort_nm") is not None:
            ep_ev["peak_effort_nm"] = dyn_rec.get("peak_effort_nm")
        r.trace.append(ep_ev)
        return (f"{label}_{why}:{side}" if why else ""), height

    def hover(self, wp: Mapping[str, Any], stage: str, sides: Sequence[str] = SIDES) -> str:
        for side in sides:
            target = self._path(wp, side)
            target["speed_scale"] = min(target["speed_scale"], self.r.params["pickup"]["hover_speed_scale"])
            error, _ = self._move(target, side, "hover", stage)
            if error:
                return error
        return ""

    def touch(self, wps: Sequence[dict[str, Any]], stage: str, sides: Sequence[str] = SIDES) -> str:
        return self.r.qualification.seat_hands(
            wps, sides, self._path, lambda point, side, phase: self._move(point, side, phase, stage),
        )

    def _sample(self, before: Mapping[str, Any], plan: Any, label: str) -> dict[str, Any]:
        r = self.r
        status = r.read_status(label)
        if error := r.evo_sdk.check_station_ready(status) or r.grasp_error(status):
            return {"ok": False, "reason": error}
        poses = r.read_palms()
        prev = r.last_observation
        obs, cams = r.observe(label)
        if not r.checks.distinct_observations(prev, obs) or r.checks.camera_error(cams):
            return {"ok": False, "reason": "independent_calibrated_proof_required"}
        after = {"cams": cams, "palms": poses[:2], "openings": r.profile.read_openings(status)}
        proof = r.perc.verify_proof_lift(
            detector=r.perc.WristHemDetector(r.profile, r.appearance, r.table_plane, r.params),
            before=before, after=after,
            grasp_points_base=np.vstack([plan.left_grasp_base, plan.right_grasp_base]),
            nips_base=np.vstack([r.profile.nip_position_from_palm(poses[i][:3, 3], poses[i+2]) for i in range(2)]),
            params=r.params,
        )
        r.trace.append({"event": "pickup_confirmation", "stage": label, **proof})
        return proof

    def _classify(self, proof: Mapping[str, Any]) -> str:
        points = proof.get("points", [])
        if len(points) != 2 or [p.get("index") for p in points] != [0, 1]:
            return "unknown"
        held = [SIDES[i] for i, pt in enumerate(points) if pt["ok"]]
        if len(held) == 2:
            return "both"
        # A borderline lift is not evidence of an empty hand.
        if any(not p["ok"] and not abs(p["lift_m"]) <= self.r.params["perception"]["max_edge_error_m"] for p in points):
            return "unknown"
        return held[0] if held else "empty"

    def confirm(self, proof: Mapping[str, Any], before: Mapping[str, Any], plan: Any, stage: str) -> str:
        state = self._classify(proof)
        if state == "unknown":
            return state
        time.sleep(self.r.params["verification"]["post_release_settle_s"])
        again = self._sample(before, plan, stage + "_settled_grip")
        return state if self._classify(again) == state else "unknown"

    def _free_hem_visible(self, cams: Mapping[str, Any], plan: Any, free: str) -> bool:
        r = self.r
        index = SIDES.index(free)
        # Restrict support to a tolerance-sized patch at the original contact.
        # The retained hand makes a fresh flat-rectangle fit invalid.
        radius = r.params["perception"]["max_edge_error_m"]
        params = dict(r.params, verification=dict(r.params["verification"], cloth_patch_radius_m=radius))
        detector = r.perc.WristHemDetector(r.profile, r.appearance, r.table_plane, params)
        palms = r.read_palms()[:2]
        openings = r.profile.read_openings(r.read_status("retry_hem"))
        points = np.vstack([plan.left_grasp_base, plan.right_grasp_base])
        for frame in cams.values():
            height = detector.grasp_heights(frame, palms, openings, points, params)[index]
            if height is not None and abs(height - float(r.table_plane.height_above(points[index]))) <= radius:
                return True
        return False

    def recover(self, held: str, before: Mapping[str, Any], plan: Any, params: Mapping[str, Any],
                stage: str, attempt: int, limit: int) -> str:
        """Re-acquire only the measured empty hand. Never open a retained hand on ambiguous evidence."""
        r = self.r
        free = "right" if held == "left" else "left"
        index = SIDES.index(held)
        for number in range(attempt + 1, limit + 1):
            label = f"{stage}_retry_{number}"
            cfg = r.checks.retry_pickup_params(params, number)
            inspection = r.traj.pickup_pinch_waypoints(plan, r.profile, r.table_plane, cfg)["approach_and_gather"][0]
            plan, cfg = r.traj.ridge_pickup(plan, r.table_plane, cfg, sides=(free,))
            legs = r.traj.pickup_pinch_waypoints(plan, r.profile, r.table_plane, cfg)
            wps = legs["approach_and_gather"]
            lift = legs["proof_lift"][0]
            if why := self._preview([self._path(w, free) for w in [inspection, *wps, lift]], label + "_free_path"):
                return why
            # Keep the held wrist fixed during recovery. Check the new free
            # wrist's carry, laydown and withdrawal before reopening the jaw.
            tail = r.traj.nominal_fold_path(plan, r.profile, r.table_plane, cfg)[3:]
            ok, why = r.preview_action({"kind": "move_pair", "waypoints": tail}, label + "_continuation", sag=r.use_sag)
            if not ok:
                return why or "retry_continuation_refused"
            r.trace.append({"event": "recover_partial_grasp", "held": held, "retry": free, "attempt": number})
            r._grip(cfg["pickup"]["open_fraction"], label + "_open", side=free)
            if why := self.hover(inspection, label + "_inspect", (free,)):
                return why
            # The empty hand is now open. Check retention on the other side
            # and require fresh local evidence at both points before descent.
            status = r.read_status(label + "_support")
            if why := r.profile.grasp_aperture_error(status, cfg["verification"]["max_grasp_aperture_m"], sides=(held,)):
                return why
            prev = r.last_observation
            obs, cams = r.observe(label + "_support")
            if not r.checks.distinct_observations(prev, obs) or r.checks.camera_error(cams):
                return "retry_observation_invalid"
            poses = r.read_palms()
            nips = np.vstack([r.profile.nip_position_from_palm(poses[i][:3, 3], poses[i+2]) for i in range(2)])
            visible = r.perc.verify_handoff_lift(cams, poses[:2], r.profile.read_openings(status), nips,
                                                 r.profile, r.appearance, r.table_plane, cfg)
            if not r.has_calibrated_base and (why := r.checks.hover_geometry(cams, plan, sides=(free,))):
                return why
            free_visible = self._free_hem_visible(cams, plan, free)
            r.trace.append({"event": "retry_visibility", "held_visible": visible[index], "free_visible": free_visible})
            if not visible[index] or not free_visible:
                return "retry_hem_or_hold_unconfirmed"
            # Turn at clearance height only after inspecting the raised edge from
            # the original hover. The steep wrist can occlude that patch.
            if why := self.hover(wps[0], label, (free,)):
                return why
            if why := self.touch(wps[1:], label, (free,)):
                return why
            r._grip(cfg["pickup"]["closed_fraction"], label + "_close", side=free, retain=True)
            if why := r.grasp_error(r.read_status(label + "_close")):
                return why
            r.set_impedance("carry_impedance_preset", side=free)
            error, _ = self._move(self._path(lift, free), free, "proof_lift", label)
            if error:
                return error
            if miss := r.checks.check_palm_endpoint(label + "_lift", lift):
                return miss
            proof = self._sample(before, plan, label + "_proof")
            state = self.confirm(proof, before, plan, label)
            if state == "both":
                return ""
            if state != held:
                return "retained_grasp_changed"
        return f"{stage}_partial_grasp:{held}"

    def run(self, plan: Any, footprint: Any | None, prev_dir: np.ndarray | None, stage: str, *,
            qualified_overlay: dict[str, Any] | None = None, reposition_m: float = 0.0) -> tuple[bool, str, Any]:
        r = self.r
        pk = r.params.get("pickup", {})
        max_retries = 1 if not r.execute or reposition_m else max(1, int(pk.get("max_retries", 2)))
        enforced = self.active or bool(r.params.get("verification", {}).get("enforce_proof_lift", False))
        reobs_fn = (lambda: r._reobserve_towel(f"{stage}_ik_reobserve")) if r.execute else None

        def _legs(cp: Any, cpar: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            lgs = r.traj.pickup_pinch_waypoints(cp, r.profile, r.table_plane, cpar)
            return lgs, list(lgs["approach_and_gather"]) + list(lgs["proof_lift"])

        cur_plan, cur_fp = plan, footprint
        for attempt in range(1, max_retries + 1):
            if attempt == 1 and qualified_overlay is not None:
                cpar, hj, reobs = qualified_overlay, None, False
            elif r.params["reach"].get("require_full_preview"):
                cur_plan, cpar, why = r.checks.pickup_plan(cur_fp, plan.fold_index, prev_dir)
                if cur_plan is None:
                    return False, f"fold_path_unqualified:{why}", plan
                hj, reobs = None, False
            else:
                ok_ik, why_ik, cur_plan, cpar, legs, hj, cur_fp, reobs = r._plan_approach(
                    cur_plan, cur_fp, _legs, fold_index=cur_plan.fold_index, prev_dir=prev_dir,
                    apply_reach_clamp=True, label=f"{stage}_approach_gather", reobserve_fn=reobs_fn,
                )
                if not ok_ik:
                    return False, why_ik, cur_plan
            base_params = cpar
            cpar = r.checks.retry_pickup_params(base_params, attempt)
            if self.active and attempt > 1:
                # The previous supported gather can leave a raised hem. Re-enter
                # from above only after two empty proofs and fresh localization.
                cur_plan, cpar = r.traj.ridge_pickup(cur_plan, r.table_plane, cpar)
                r.trace.append({"event": "ridge_reentry", "stage": stage, "attempt": attempt})
            legs, _ = _legs(cur_plan, cpar)
            if self.active and attempt > 1:
                path = r.traj.nominal_fold_path(cur_plan, r.profile, r.table_plane, cpar)
                ok, why = r.preview_action({"kind": "move_pair", "waypoints": path}, stage + "_retry_full", sag=r.use_sag)
                if not ok:
                    return False, why, cur_plan

            ok_o, why_o, _ = r._grip(float(cpar["pickup"].get("open_fraction", pk.get("open_fraction", 0.45))), f"{stage}_open")
            before_palms, before_ops, before_cams, has_rgbd = None, (0.0, 0.0), {}, False
            if r.execute:
                before_palms = r.read_palms()[:2]
                before_ops = r.profile.read_openings(r.read_status(f"{stage}_before_status"))
                _, before_cams = r.observe()
                has_rgbd = any(c["camera"] is not None and c["depth"] is not None for c in before_cams.values())
                if not has_rgbd:
                    r.trace.append({"event": "proof_lift_precheck", "stage": stage, "attempt": attempt, "ok": False, "reason": "no_rgbd", "enforced": enforced})
                    if enforced:
                        return False, f"{stage}_proof_lift_no_rgbd", cur_plan

            ok_a, why_a, cur_plan, legs, cur_fp = r._execute_approach(
                cur_plan, legs, hj, cpar, _legs, footprint=cur_fp, fold_index=cur_plan.fold_index,
                prev_dir=prev_dir, apply_reach_clamp=True, reobserve_fn=reobs_fn, already_reobserved=reobs, label=f"{stage}_approach_gather",
                reposition_m=reposition_m,
            )
            if not ok_a:
                return False, why_a, cur_plan

            if self.active:
                # Recheck the paired lift from the actual two seated poses before closing.
                ok, why = r.preview_action({"kind": "move_pair", "waypoints": legs["proof_lift"]},
                                           stage + "_before_close", sag=r.use_sag)
                if not ok:
                    return False, why or "proof_lift_preview_refused", cur_plan
            ok_c, why_c, _ = r._grip(float(pk.get("closed_fraction", 0.021097)), f"{stage}_close", retain=True)
            if r.execute:
                g_err = r.grasp_error(r.read_status(f"{stage}_post_close_status"))
                r.trace.append({"event": "grasp_check", "stage": f"{stage}_post_close", "attempt": attempt, "ok": g_err is None, "reason": g_err or "", "enforced": enforced})
                if g_err and (enforced or g_err == "robot_feedback_not_fresh"):
                    return False, g_err, cur_plan
                r.set_impedance("carry_impedance_preset")

            if self.active:
                if error := self.force_error():
                    return False, error, cur_plan
                ok, why = r.preview_action({"kind": "move_pair", "waypoints": legs["proof_lift"]}, stage + "_proof_lift", sag=r.use_sag)
                if not ok:
                    return False, why, cur_plan
            ok_l, why_l, _ = r._pair(legs["proof_lift"], f"{stage}_proof_lift", sag=r.use_sag)
            if not r.execute:
                ok_all = ok_o and ok_a and ok_c and ok_l
                return ok_all, "" if ok_all else (why_o or why_a or why_c or why_l or f"{stage}_preview_refused"), cur_plan

            before = {"cams": before_cams, "palms": before_palms, "openings": before_ops}
            if self.active:
                if miss := r.checks.check_palm_endpoint(stage + "_lift", legs["proof_lift"][-1]):
                    return False, miss, cur_plan
                proof = self._sample(before, cur_plan, stage + "_post_lift")
                state = self.confirm(proof, before, cur_plan, stage)
                r.trace.append({"event": "proof_lift", "stage": stage, "attempt": attempt, **proof,
                                   "state": state, "ok": state == "both"})
                if state == "both":
                    return True, "", cur_plan
                if state == "unknown":
                    return False, proof.get("reason") or "pickup_hold_unconfirmed", cur_plan
                if state != "empty":
                    why = self.recover(state, before, cur_plan, base_params, stage, attempt, max_retries)
                    return not why, why, cur_plan
            else:
                after_st = r.read_status(f"{stage}_post_lift_status")
                g_err2 = r.grasp_error(after_st)
                r.trace.append({"event": "grasp_check", "stage": f"{stage}_post_lift", "attempt": attempt, "ok": g_err2 is None, "reason": g_err2 or "", "enforced": enforced})
                if g_err2 and (enforced or g_err2 == "robot_feedback_not_fresh"):
                    return False, g_err2, cur_plan

                tl, tr, ql, qr = r.read_palms()
                _, after_cams = r.observe(f"{stage}_post_lift", stage=stage)
                proof = r.perc.verify_proof_lift(
                    detector=r.perc.WristHemDetector(r.profile, r.appearance, r.table_plane, cpar),
                    before=before,
                    after={"cams": after_cams, "palms": (tl, tr), "openings": r.profile.read_openings(after_st)},
                    grasp_points_base=np.vstack([cur_plan.left_grasp_base, cur_plan.right_grasp_base]),
                    nips_base=np.vstack([r.profile.nip_position_from_palm(tl[:3, 3], ql), r.profile.nip_position_from_palm(tr[:3, 3], qr)]),
                    params=cpar,
                ) if has_rgbd else {"ok": False, "reason": "no_rgbd"}
                r.trace.append({"event": "proof_lift", "stage": stage, "attempt": attempt, "enforced": enforced, **proof})
                if r.gate("proof_lift", bool(proof["ok"]), str(proof.get("reason", "proof_lift_not_verified")), stage=stage, enforced=enforced):
                    return True, "", cur_plan

            if attempt < max_retries:
                if self.active and (error := self.force_error()):
                    return False, error, cur_plan
                r._grip(float(pk.get("full_open_fraction", 1.0)), f"{stage}_retry_open")
                fp_retry = r._reobserve_towel(f"{stage}_retry_observe")
                if fp_retry is None:
                    return False, f"{stage}_retry_localization_failed", cur_plan
                cur_fp = fp_retry
                cur_plan, _ = r.traj.clamp_fold_plan_reach(
                    r.traj.choose_fold_plan(fp_retry, cur_plan.fold_index, r.table_plane, r.params, previous_travel_dir_base=prev_dir),
                    r.table_plane, r.params,
                )
        return False, f"{stage}_proof_lift_failed_after_{max_retries}_attempts", cur_plan
