"""Generate a shallow pickup and half-fold from measured material and pad landmarks."""

import cv2
import numpy as np

from .towel_planner import plan_half_fold
from .towel_evidence import ReleaseEvidence, landing_gaps
from .towel_pixel_policy import footprint_overlap, SIDES


def rotation(xyzw):
    x, y, z, w = xyzw
    if not np.isclose(np.linalg.norm(xyzw), 1, atol=0.001):
        raise ValueError("invalid camera or palm quaternion")
    return np.eye(3) + 2 * np.array(
        [
            [-y * y - z * z, x * y - z * w, x * z + y * w],
            [x * y + z * w, -x * x - z * z, y * z - x * w],
            [x * z - y * w, y * z + x * w, -x * x - y * y],
        ]
    )


def localize(gray, depth, meta, template, palm, mount):
    """Match a unique patch and unproject registered depth at its center."""
    patch = np.asarray(template, np.uint8)
    if np.std(patch) < 8:
        raise ValueError("landmark patch lacks contrast")
    scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    h, w = patch.shape
    scores[max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = -1
    if peak < 0.88 or peak - scores.max() < 0.04:
        return None
    uv = [x + w // 2, y + h // 2]
    sx, sy = meta["width"] / gray.shape[1], meta["height"] / gray.shape[0]
    u, v = round(uv[0] * sx), round(uv[1] * sy)
    z = depth[v - 1 : v + 2, u - 1 : u + 2]
    valid = z[z > 0]
    if z.shape != (3, 3) or z[1, 1] <= 0 or len(valid) < 5 or np.ptp(valid) > 0.008:
        return None
    xy = cv2.undistortPoints(
        np.float64([[[u, v]]]), np.reshape(meta["k"], (3, 3)), np.float64(meta["distortion"])
    ).ravel()
    optical = np.r_[xy, 1.0] * np.median(valid)
    local = rotation(mount["rotation"]) @ optical + mount["translation"]
    base = rotation(palm["quaternion_xyzw"]) @ local + palm["position"]
    return base.tolist()


def between(tip, upper, stitch):
    span = upper - tip
    length = np.linalg.norm(span)
    if length < 0.002:
        return False
    fraction = (stitch - tip) @ span / length**2
    return -0.12 <= fraction <= 1.12 and np.linalg.norm(stitch - tip - fraction * span) <= 0.007


def at_pad(points, arm, insertion_bonus_m=0.0):
    """Check the marked material against the tip or the measured pad span on a deeper retry."""
    corner, tip = "near_" + arm, arm + "_tip"
    if corner not in points or tip not in points:
        return False
    near, tip = np.asarray(points[corner]), np.asarray(points[tip])
    gap = np.linalg.norm(near - tip)
    if gap <= 0.015:
        return True
    upper = points.get(arm + "_upper")
    return (upper is not None and gap <= 0.015 + insertion_bonus_m
            and between(tip, np.asarray(upper), near))


def table_contact(references, measured):
    """Compare torque against reviewed table and free-space samples at similar q and dq."""

    def vec(sample, key):
        value = np.asarray(sample[key], float)
        return value if value.shape == (7,) and np.isfinite(value).all() else None

    current = [vec(measured, k) for k in ("q_rad", "dq_rad_s", "torque_nm")]
    if any(v is None for v in current):
        return None
    q, dq, torque = current
    groups = {"free": [], "table": []}
    for ref in references:
        rq, rv, rt = [vec(ref["sample"], k) for k in ("q_rad", "dq_rad_s", "torque_nm")]
        if (
            all(v is not None for v in (rq, rv, rt))
            and max(abs(rq - q)) < 0.08
            and max(abs(rv - dq)) < 0.06
        ):
            groups[ref["surface"]].append(rt)
    if min(len(group) for group in groups.values()) < 2:
        return None
    free, seated = (np.median(groups[k], axis=0) for k in ("free", "table"))
    axis = seated - free
    scale = np.linalg.norm(axis)
    if scale < 0.03:
        return None
    direction = axis / scale
    a, b = (np.asarray(groups[k]) @ direction for k in ("free", "table"))
    if a.max() >= b.min():
        return None
    response = torque @ direction
    return bool(b.min() - 0.1 * scale <= response <= b.max() + 0.25 * scale)


def joint_step(side, positions, tip, displacement, fk, start_palm=None, *, max_step_m=0.020):
    """Translate the observed pad using a local damped joint update and Evo FK."""
    names = [f"{side}_joint{i}" for i in range(1, 8)]

    def palm(q):
        return fk(q)[side + "_palm"]

    start = palm(positions) if start_palm is None else start_palm
    offset = rotation(start["quaternion_xyzw"]).T @ (tip - start["position"])

    def point(q):
        pose = palm(q)
        return pose["position"] + rotation(pose["quaternion_xyzw"]) @ offset

    jac = np.column_stack(
        [(point({**positions, k: positions[k] + 0.001}) - tip) / 0.001 for k in names]
    )
    direction = np.asarray(displacement)
    distance = np.linalg.norm(direction)
    desired = direction * min(1.0, max_step_m / max(distance, 1e-9))
    delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.03**2 * np.eye(3), desired)
    delta *= min(1.0, 0.08 / max(np.max(abs(delta)), 1e-9))
    if jac.dot(delta) @ desired < 0.20 * (desired @ desired):
        raise ValueError("poor local motion authority in requested direction")
    return {k: float(d) for k, d in zip(names, delta)}


class GeometryFold:
    """Closed-loop alternative when the station has calibrated metric landmarks.

    Each call uses a fresh exposure. Only an acknowledged and measured command
    can advance the program. Cloth landmarks keep their material identities.
    """

    def __init__(self, jaw_settings, *, recover=False):
        self.allow_recovery = recover
        self.jaws = jaw_settings
        self.reset()

    def reset(self, *, insertion_bonus_m=0.0):
        self.insertion_bonus_m = float(np.clip(insertion_bonus_m, 0, 0.012))
        self.phase = 0
        self.steps = [
            (a, s)
            for a in SIDES
            for s in ("open", "hover", "seat", "insert", "close", "lift", "pull")
        ]
        self.initial = self.plan = self.previous = self.pending = self.inspection = None
        self.count = 0
        self.failure = None
        self.last_stamp = 0
        self.recovery = None
        self.release_index = 0
        self.retry_side = None
        self.release_evidence = ReleaseEvidence()

    def predict(self, obs, fk):
        if self.pending:
            raise ValueError("pending measured action")
        if self.failure:
            return self.failure
        if self.recovery:
            return self.recover(obs, fk)
        if obs["capture_us"] <= self.last_stamp:
            return dict(outcome="new_observation_required")
        pts = {k: np.asarray(v, float) for k, v in obs["points"].items()}
        if any(p.shape != (3,) or not np.all(np.isfinite(p)) for p in pts.values()):
            return dict(outcome="invalid_landmarks")
        if self.initial is None:
            corners_needed = {"near_left", "near_right", "far_right", "far_left", "table"}
            if not corners_needed <= pts.keys():
                return dict(outcome="landmarks_unseen", missing=sorted(corners_needed - pts.keys()))
            if obs["outline"] is None:
                return dict(outcome="flat_towel_unseen")
            corners = [pts[k] for k in ("near_left", "near_right", "far_right", "far_left")]
            line = [(corners[0] + corners[3]) / 2, (corners[1] + corners[2]) / 2]
            self.plan = plan_half_fold(
                [v.tolist() for v in corners],
                [v.tolist() for v in line],
                {s: pts["near_" + s].tolist() for s in SIDES},
                test_lift_m=0.012,
                release_gap_m=0.003,
            )
            self.initial = (pts.copy(), obs["outline"])
            self.steps.extend([("pair", "carry")] * len(self.plan.contacts))
            self.steps += [
                ("left", "release"),
                ("right", "release"),
                ("pair", "withdraw"),
                ("pair", "inspect"),
            ]
        side, phase = self.steps[self.phase]
        first, outline = self.initial
        if self.release_evidence.windows:
            self.release_evidence.observe(phase, obs)
        needed = set()
        if phase not in ("open", "release", "inspect"):
            arms = SIDES if side == "pair" else (side,)
            needed.update(arm + "_tip" for arm in arms)
        if phase in ("hover", "seat", "insert", "lift", "pull", "release"):
            needed.add("table")
        if phase in ("hover", "seat", "insert", "close", "lift", "pull"):
            needed.add("near_" + side)
        if phase == "close":
            needed.add(side + "_upper")
        if phase in ("release", "inspect"):
            needed.update(("near_left", "near_right"))
        if self.allow_recovery and phase == "carry" and self.phase == self.steps.index(("left", "release")) - 1:
            needed.add("table")
        if phase == "inspect":
            needed.update(("far_left", "far_right"))
        for arm in SIDES:
            if self.steps.index((arm, "close")) < self.phase <= self.steps.index((arm, "release")):
                needed.update(("near_" + arm, arm + "_tip"))
        if not needed <= pts.keys():
            return dict(
                outcome="landmarks_unseen", phase=phase, missing=sorted(needed - pts.keys())
            )
        # Recheck retained material on every exposure, including time spent in hold.
        for arm in SIDES:
            closed = (
                self.steps.index((arm, "close")) < self.phase <= self.steps.index((arm, "release"))
            )
            if closed and not at_pad(pts, arm, self.insertion_bonus_m):
                return dict(outcome="retention_lost", arm=arm, phase=phase)

        def proposal(action):
            return dict(
                outcome="propose", phase=phase, side=side, action=action, observation_id=obs["id"]
            )

        def no_motion(reason):
            return dict(outcome=reason, phase=phase, side=side)

        if phase in ("open", "close", "release"):
            if phase == "close" and not between(
                pts[side + "_tip"], pts[side + "_upper"], pts["near_" + side]
            ):
                return no_motion("insertion_unconfirmed")
            if phase == "release" and any(
                abs(pts["near_" + s][2] - pts["table"][2]) > 0.009 for s in SIDES
            ):
                return no_motion("laydown_unconfirmed")
            if phase == "release" and "near_mid" in pts:
                middle_gap = landing_gaps(first, pts)["mid"]
                if abs(middle_gap) > .030 or abs(pts["near_mid"][2] - pts["table"][2]) > .009:
                    return no_motion("hem_laydown_unconfirmed")
            angle = self.jaws[side]["close" if phase == "close" else "open"]
            return proposal(
                dict(
                    tool="evo_set_grip",
                    arguments=dict(side=side, position_rad=angle, retain=phase == "close"),
                )
            )
        if phase == "inspect":
            contour = obs.get("cloth_contour", obs["outline"])
            if contour is None:
                return no_motion("landmarks_unseen")
            iou = footprint_overlap(outline, contour)
            gap = max(np.linalg.norm(pts["near_" + s] - pts["far_" + s]) for s in SIDES)
            if iou < 0.80 or gap > 0.030:
                return dict(
                    outcome="alignment_unconfirmed", phase=phase, footprint_iou=iou, max_corner_gap_m=float(gap)
                )
            current = np.array([pts["near_left"], pts["near_right"]])
            if self.inspection is None:
                self.inspection = (obs["capture_us"], current)
                return dict(outcome="observe_next", phase=phase)
            stamp, last = self.inspection
            if obs["capture_us"] - stamp < 250_000:
                return dict(outcome="observe_next", phase=phase)
            stable = np.max(np.linalg.norm(current - last, axis=1)) <= 0.003
            if not stable:
                self.inspection = (obs["capture_us"], current)
            return dict(
                outcome="folded" if stable else "settling_unconfirmed",
                settled=bool(stable),
                hands_clear=all(arm + "_tip" in pts and
                                pts[arm + "_tip"][2] >= max(p[2] for k, p in pts.items()
                                    if k.startswith(("near_", "far_"))) + .030 and
                                abs(obs["positions"][arm + "_finger_joint1"] - self.jaws[arm]["open"]) <= .06
                                for arm in SIDES),
                hem_gap_m=landing_gaps(first, pts),
                release_windows=self.release_evidence.windows,
                release_verdict=self.release_evidence.verdict(),
                footprint_iou=iou,
                max_corner_gap_m=float(gap),
            )
        if phase == "carry":
            idx = self.phase - self.steps.index(("pair", "carry"))
            targets = {s: np.array(self.plan.contacts[idx][s]) for s in SIDES}
            if self.allow_recovery and idx == len(self.plan.contacts) - 1:
                # Correct alignment while the two jaws still retain the moving layer.
                for arm in SIDES:
                    near = pts["near_" + arm]
                    far = pts.get("far_" + arm, first["far_" + arm])
                    offset = far[:2] - near[:2]
                    gap = np.linalg.norm(offset)
                    lifted = near[2] - pts["table"][2] >= 0.009
                    if lifted and gap > 0.12:
                        return no_motion("alignment_unconfirmed")
                    if not lifted and gap > 0.030:
                        return no_motion("cloth_supported_before_alignment")
                    targets[arm][:2] = pts[arm + "_tip"][:2]
                    if lifted and gap > 0.006:
                        targets[arm][2] = pts[arm + "_tip"][2]
                        targets[arm][:2] += offset
        elif phase == "withdraw":
            top = max([pts.get("table", first["table"])[2]] +
                      [p[2] for k, p in pts.items() if k.startswith(("near_", "far_"))])
            targets = {s: np.r_[pts[s + "_tip"][:2], max(top + .045, pts[s + "_tip"][2])] for s in SIDES}
        else:
            near = pts["near_" + side]
            far = pts.get("far_" + side, first["far_" + side])
            direction = far - near
            direction[2] = 0
            if np.linalg.norm(direction) < 0.001:
                return no_motion("alignment_unconfirmed")
            direction /= np.linalg.norm(direction)
            other = "near_" + ("right" if side == "left" else "left")
            outward = near - pts.get(other, first[other])
            outward[2] = 0
            if np.linalg.norm(outward) < 0.001:
                return no_motion("alignment_unconfirmed")
            outward /= np.linalg.norm(outward)
            z = pts["table"][2]
            aim = near.copy()
            if phase in ("hover", "seat"):
                aim = pts["near_" + side] - 0.020 * direction
                aim[2] = z + (0.030 if phase == "hover" else 0.0)
            elif phase == "insert":
                aim += (0.008 + self.insertion_bonus_m) * direction
                aim[2] = z
                tip = pts[side + "_tip"]
                if abs(tip[2] - z) > 0.003 or (
                    not self.count and obs.get("contact", {}).get(side) is not True
                ):
                    return no_motion("bare_table_contact_unconfirmed")
            else:
                aim += (0.008 + self.insertion_bonus_m) * direction
                if self.previous is not None:
                    # Once retained, the measured pad offset moves with the cloth.
                    old = self.previous["points"]
                    aim[:2] = near[:2] + np.subtract(old[side + "_tip"], old["near_" + side])[:2]
                aim[2] = z + 0.012
                if phase == "pull":
                    # Subtract travel already measured in this pull. The cloth moves with the pad.
                    travel = near - self.previous["points"]["near_" + side] if self.previous else np.zeros(3)
                    aim += outward * max(0.0, 0.015 - travel @ outward)
            targets = {side: aim}
        errors = {s: point - pts[s + "_tip"] for s, point in targets.items()}
        tolerance = 0.002 if phase in ("seat", "insert") else 0.004
        err = max(np.linalg.norm(v) for v in errors.values())
        if err <= tolerance:
            if phase == "seat" and obs.get("contact", {}).get(side) is not True:
                return no_motion("bare_table_contact_unconfirmed")
            if phase in ("lift", "pull"):
                if self.previous is None:
                    return no_motion("proof_motion_unobserved")
                travel = pts["near_" + side] - self.previous["points"]["near_" + side]
                achieved = travel[2] if phase == "lift" else travel @ outward
                if achieved < 0.008:
                    return no_motion("material_travel_unconfirmed")
            self.advance()
            return dict(outcome="observe_next", phase=phase)
        deltas = {}
        for arm, disp in errors.items():
            if np.linalg.norm(disp) > tolerance:
                deltas.update(joint_step(arm, obs["positions"], pts[arm + "_tip"], disp, fk))
                if phase == "withdraw":
                    break  # Observe the released hem before lifting the other hand.
        return proposal(dict(tool="evo_move_joints", deltas_rad=deltas))

    def clear_pending(self):
        self.pending = None

    def resume_after_pause(self, obs):
        self.clear_pending()
        if self.steps[self.phase][1] in ("withdraw", "inspect"):
            self.failure = self.inspection = self.recovery = None
        else:
            self.start_recovery("post_cooldown")

    def holding_arms(self, obs):
        """Include the jaw in a close command until its retention is confirmed."""
        if self.recovery:
            relevant = SIDES if self.retry_side else SIDES[self.release_index:]
            return [arm for arm in relevant
                    if abs(obs["positions"][arm + "_finger_joint1"] - self.jaws[arm]["open"]) > 0.06]
        return [arm for arm in SIDES if (arm, "release") in self.steps and
                self.steps.index((arm, "close")) <= self.phase <= self.steps.index((arm, "release"))]

    def start_recovery(self, reason):
        """Re-establish support and release both jaws before planning a new pickup."""
        if reason in ("retention_lost", "retention_unconfirmed", "tracking_timeout_slip",
                      "material_travel_unconfirmed", "insertion_unconfirmed"):
            self.insertion_bonus_m = min(0.012, self.insertion_bonus_m + 0.004)
        side, phase = self.steps[self.phase]
        self.retry_side = (side if side == "right" and phase in ("seat", "insert", "close", "lift", "pull")
                           and reason in ("insertion_unconfirmed", "retention_unconfirmed",
                                          "material_travel_unconfirmed", "retention_lost") else None)
        self.recovery = reason
        self.pending = self.failure = self.previous = None
        self.release_index = 0

    def recover(self, obs, fk):
        pts = {k: np.asarray(v, float) for k, v in obs["points"].items()}
        if any(p.shape != (3,) or not np.isfinite(p).all() for p in pts.values()):
            return dict(outcome="invalid_landmarks", phase="recover")
        needed = {"table", "near_left", "near_right", "left_tip", "right_tip"}
        if not needed <= pts.keys() or obs["capture_us"] <= self.last_stamp:
            return dict(outcome="recovery_view_required", phase="recover")
        z = pts["table"][2]
        if self.retry_side and (not at_pad(pts, "left", self.insertion_bonus_m) or
                                abs(obs["positions"]["left_finger_joint1"] - self.jaws["left"]["open"]) <= .06):
            self.retry_side = None
            self.release_index = 0
        arms = (self.retry_side,) if self.retry_side else SIDES
        for arm in arms:
            corner = np.asarray(pts["near_" + arm])
            tip = np.asarray(pts[arm + "_tip"])
            if abs(corner[2] - z) <= 0.009:
                continue
            if corner[2] < z or not at_pad(pts, arm, self.insertion_bonus_m):
                return dict(outcome="support_unconfirmed", phase="recover", side=arm)
            delta = joint_step(arm, obs["positions"], tip, [0, 0, z - corner[2]], fk)
            return dict(outcome="propose", phase="recover_lower", side=arm, observation_id=obs["id"],
                        action=dict(tool="evo_move_joints", deltas_rad=delta))
        while self.release_index < len(arms):
            arm = arms[self.release_index]
            if abs(obs["positions"][arm + "_finger_joint1"] - self.jaws[arm]["open"]) <= 0.06:
                self.release_index += 1
                continue
            return dict(outcome="propose", phase="recover_open", side=arm, observation_id=obs["id"],
                        action=dict(tool="evo_set_grip", arguments=dict(side=arm, retain=False,
                                    position_rad=self.jaws[arm]["open"])))
        if self.retry_side:
            self.phase = self.steps.index((self.retry_side, "open"))
            self.recovery = self.retry_side = None
            self.count = 0
            self.release_index = 0
            return dict(outcome="observe_next", phase="reacquire_corner")
        self.reset(insertion_bonus_m=self.insertion_bonus_m)
        return dict(outcome="observe_next", phase="reacquire_flat_towel")

    def advance(self):
        self.phase += 1
        self.count = 0
        self.previous = None

    def on_action_issued(self, proposal, before, action_id):
        if self.pending or not action_id or proposal["observation_id"] != before["id"]:
            raise ValueError("unmatched issued action")
        self.release_evidence.observe(proposal["phase"], before)
        self.pending = proposal, before, action_id

    def on_result(self, after, result):
        if self.pending is None:
            raise ValueError("no issued action to evaluate")
        prop, before, ident = self.pending
        self.pending = None
        phase, side = prop["phase"], prop["side"]
        if after["capture_us"] > before["capture_us"] and after["id"] != before["id"]:
            self.release_evidence.observe(phase, after)
        self.last_stamp = after["capture_us"]
        self.count += 1
        outcome = "achieved"
        timeout = (self.allow_recovery and result.get("state") == "failed"
                   and result.get("reason") == "target tracking timeout"
                   and result.get("physical_stop_verified") is True)
        jaw_tolerance = 0.06 if self.allow_recovery else 0.02
        if (
            result.get("action_id") != ident
            or not result.get("physical_stop_verified")
            or (result.get("state") != "succeeded" and not timeout)
        ):
            outcome = "action_unconfirmed"
        elif after["capture_us"] <= before["capture_us"] or after["id"] == before["id"]:
            outcome = "unmatched_exposure"
        elif timeout and phase in ("close", "lift", "pull", "carry"):
            if phase in ("lift", "pull") and self.previous is None:
                self.previous = before
            return "tracking_timeout_holding"
        elif timeout:
            action = prop["action"]
            deltas = action.get("deltas_rad", {})
            if deltas:
                moved = any(abs(after["positions"][k] - before["positions"][k]) >= 0.0005
                            for k in deltas)
                at_goal = all(abs(after["positions"][k] - before["positions"][k] - d) <= 0.004
                              for k, d in deltas.items())
                tips = [arm + "_tip" for arm in SIDES if any(k.startswith(arm + "_") for k in deltas)]
                tip_moved = any(k in after["points"] and k in before["points"] and
                                np.linalg.norm(np.subtract(after["points"][k], before["points"][k])) >= 0.0005
                                for k in tips)
                if tip_moved or (not tips and (moved or at_goal)):
                    return "tracking_timeout_progress"
            else:
                key = side + "_finger_joint1"
                error = abs(after["positions"][key] - self.jaws[side]["open"])
                if error <= jaw_tolerance:
                    if phase == "recover_open":
                        self.release_index += 1
                    else:
                        self.advance()
                    return "achieved"
                if error < abs(before["positions"][key] - self.jaws[side]["open"]) - 0.0005:
                    return "tracking_timeout_progress"
            outcome = "tracking_timeout_no_progress"
        elif phase in ("hover", "seat", "insert", "withdraw"):
            moving = [a+"_tip" for a in SIDES if any(k.startswith(a+"_") for k in prop["action"]["deltas_rad"])]
            if any(k not in after["points"] for k in moving):
                outcome = "tip_unseen"
            elif any(np.linalg.norm(np.subtract(after["points"][k], before["points"][k])) < .0005 for k in moving):
                outcome = "no_measured_motion"
        elif phase == "recover_open":
            if abs(after["positions"][side + "_finger_joint1"] - self.jaws[side]["open"]) <= jaw_tolerance:
                self.release_index += 1
            else:
                outcome = "jaw_opening_unconfirmed"
        elif phase == "recover_lower":
            if (side + "_tip" not in after["points"] or side + "_tip" not in before["points"]
                    or after["points"][side + "_tip"][2] >= before["points"][side + "_tip"][2] - .0005):
                outcome = "recovery_no_progress"
        elif self.count > 30 and not self.allow_recovery:
            outcome = "phase_budget_exhausted"
        elif phase in ("open", "release", "close"):
            target = prop["action"]["arguments"]["position_rad"]
            error = abs(after["positions"][side + "_finger_joint1"] - target)
            if phase != "close" and error > jaw_tolerance:
                outcome = "jaw_opening_unconfirmed"
            elif phase == "close" and error > 0.06:
                outcome = "closure_unconfirmed"
            else:
                self.advance()
        elif phase in ("lift", "pull", "carry"):
            for arm in SIDES if side == "pair" else (side,):
                names = ("near_" + arm, arm + "_tip")
                if any(k not in row["points"] for row in (before, after) for k in names):
                    outcome = "retention_unseen"
                    break
                cloth, tip = [np.subtract(after["points"][k], before["points"][k]) for k in names]
                moving = any(k.startswith(arm + "_") for k in prop["action"]["deltas_rad"])
                if np.linalg.norm(cloth - tip) > 0.004 or (moving and np.linalg.norm(tip) < 0.0005):
                    outcome = "retention_unconfirmed"
                    break
            if self.previous is None:
                self.previous = before
        if outcome != "achieved":
            self.failure = dict(outcome=outcome, phase=phase, action_id=ident)
        return outcome
