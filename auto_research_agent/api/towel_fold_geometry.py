"""Generate a shallow pickup and half-fold from measured material and pad landmarks."""

import cv2
import numpy as np

from .towel_planner import plan_half_fold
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


def joint_step(side, positions, tip, displacement, fk):
    """Translate the observed pad using a local damped joint update and Evo FK."""
    names = [f"{side}_joint{i}" for i in range(1, 8)]

    def palm(q):
        return fk(q)[side + "_palm"]

    start = palm(positions)
    offset = rotation(start["quaternion_xyzw"]).T @ (tip - start["position"])

    def point(q):
        pose = palm(q)
        return pose["position"] + rotation(pose["quaternion_xyzw"]) @ offset

    jac = np.column_stack(
        [(point({**positions, k: positions[k] + 0.001}) - tip) / 0.001 for k in names]
    )
    direction = np.asarray(displacement)
    distance = np.linalg.norm(direction)
    desired = direction * min(1.0, 0.020 / max(distance, 1e-9))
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

    def __init__(self, jaw_settings):
        self.jaws = jaw_settings
        self.reset()

    def reset(self):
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

    def predict(self, obs, fk):
        if self.failure:
            return self.failure
        if self.pending:
            raise ValueError("pending measured action")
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
        needed = set()
        if phase not in ("open", "release", "inspect"):
            arms = SIDES if side == "pair" else (side,)
            needed.update(arm + "_tip" for arm in arms)
        if phase in ("hover", "seat", "insert", "lift", "pull", "release"):
            needed.add("table")
        if phase in ("hover", "seat", "close", "lift", "pull"):
            needed.add("near_" + side)
        if phase == "close":
            needed.add(side + "_upper")
        if phase in ("release", "inspect"):
            needed.update(("near_left", "near_right"))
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
            if closed and np.linalg.norm(pts["near_" + arm] - pts[arm + "_tip"]) > 0.015:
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
            angle = self.jaws[side]["close" if phase == "close" else "open"]
            return proposal(
                dict(
                    tool="evo_set_grip",
                    arguments=dict(side=side, position_rad=angle, retain=phase == "close"),
                )
            )
        if phase == "inspect":
            iou = footprint_overlap(outline, obs["outline"])
            gap = max(np.linalg.norm(pts["near_" + s] - pts["far_" + s]) for s in SIDES)
            if iou < 0.80 or gap > 0.030:
                return dict(
                    outcome="alignment_unconfirmed", footprint_iou=iou, max_corner_gap_m=float(gap)
                )
            current = np.array([pts["near_left"], pts["near_right"]])
            if self.inspection is None:
                self.inspection = (obs["capture_us"], current)
                return dict(outcome="observe_next", phase=phase)
            stamp, last = self.inspection
            if obs["capture_us"] - stamp < 250_000:
                return dict(outcome="observe_next", phase=phase)
            stable = np.max(np.linalg.norm(current - last, axis=1)) <= 0.003
            return dict(
                outcome="folded" if stable else "settling_unconfirmed",
                footprint_iou=iou,
                max_corner_gap_m=float(gap),
            )
        if phase == "carry":
            idx = self.phase - self.steps.index(("pair", "carry"))
            targets = {s: np.array(self.plan.contacts[idx][s]) for s in SIDES}
        elif phase == "withdraw":
            targets = {s: first["far_" + s] + [0, 0, 0.045] for s in SIDES}
        else:
            near, far = first["near_" + side], first["far_" + side]
            direction = far - near
            direction[2] = 0
            direction /= np.linalg.norm(direction)
            outward = near - first["near_" + ("right" if side == "left" else "left")]
            outward[2] = 0
            outward /= np.linalg.norm(outward)
            z = pts["table"][2]
            aim = near.copy()
            if phase in ("hover", "seat"):
                aim = pts["near_" + side] - 0.020 * direction
                aim[2] = z + (0.030 if phase == "hover" else 0.0)
            elif phase == "insert":
                aim += 0.008 * direction
                aim[2] = z
                tip = pts[side + "_tip"]
                if abs(tip[2] - z) > 0.003 or (
                    not self.count and obs.get("contact", {}).get(side) is not True
                ):
                    return no_motion("bare_table_contact_unconfirmed")
            else:
                aim += 0.008 * direction
                aim[2] = z + 0.012
                if phase == "pull":
                    aim += outward * 0.015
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
        return proposal(dict(tool="evo_move_joints", deltas_rad=deltas))

    def advance(self):
        self.phase += 1
        self.count = 0
        self.previous = None

    def on_action_issued(self, proposal, before, action_id):
        if self.pending or not action_id or proposal["observation_id"] != before["id"]:
            raise ValueError("unmatched issued action")
        self.pending = proposal, before, action_id

    def on_result(self, after, result):
        if self.pending is None:
            raise ValueError("no issued action to evaluate")
        prop, before, ident = self.pending
        self.pending = None
        phase, side = prop["phase"], prop["side"]
        self.last_stamp = after["capture_us"]
        self.count += 1
        outcome = "achieved"
        if (
            result.get("action_id") != ident
            or not result.get("physical_stop_verified")
            or result.get("state") != "succeeded"
        ):
            outcome = "action_unconfirmed"
        elif after["capture_us"] <= before["capture_us"] or after["id"] == before["id"]:
            outcome = "unmatched_exposure"
        elif self.count > 30:
            outcome = "phase_budget_exhausted"
        elif phase in ("open", "release", "close"):
            target = prop["action"]["arguments"]["position_rad"]
            error = abs(after["positions"][side + "_finger_joint1"] - target)
            if phase != "close" and error > 0.02:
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
