"""A causal keyframe policy for the Evo half-fold. No robot or model connection."""

import math

import numpy as np


SIDES = ("left", "right")
PHASES = tuple(
    f"{s}.{p}"
    for s in SIDES
    for p in ("approach", "open", "seat", "insert", "close", "lift", "pull")
) + (
    "carry",
    "lower",
    "release.left",
    "release.right",
    "withdraw",
)
JOINTS = tuple(f"{s}_joint{i}" for s in SIDES for i in range(1, 8))
JAWS = tuple(f"{s}_finger_joint1" for s in SIDES)
APPROACH_INCREMENT_RAD = 0.14
WAYPOINT_TOLERANCE_RAD = 0.055


def relative_action(tool, args, positions, phase):
    """Fit an issued command relative to its measured starting pose."""
    side, _, skill = phase.partition(".")
    if phase.startswith("release."):
        side, skill = skill, "open"
    if skill in ("open", "close"):
        if (
            tool not in ("evo_set_grip", "evo_gripper")
            or args["side"] != side
            or args.get("retain", False) is not (skill == "close")
        ):
            raise ValueError("jaw command disagrees with phase")
        target = float(args["position_rad"])
        if not math.isfinite(target):
            raise ValueError("nonfinite jaw target")
        return dict(tool=tool, arguments=dict(args, position_rad=target))
    if tool != "evo_move_joints":
        raise ValueError("expected an issued relative arm move")
    allowed = set(JOINTS) if side not in SIDES else {k for k in JOINTS if k.startswith(side + "_")}
    if not args["targets"] or not args["targets"].keys() <= allowed:
        raise ValueError("wrong arm in motion example")
    delta = {k: v - positions[k] for k, v in args["targets"].items()}
    if not all(math.isfinite(x) for x in delta.values()):
        raise ValueError("nonfinite joint delta")
    return dict(tool=tool, deltas_rad=delta)


def arguments(action, positions):
    if "deltas_rad" in action:
        return {"targets": {k: positions[k] + v for k, v in action["deltas_rad"].items()}}
    return dict(action["arguments"])


def distance(a, b):
    """Largest normalized view or encoder mismatch. All modalities must agree."""
    if a["serials"] != b["serials"]:
        return math.inf
    d = max(abs(a["positions"][k] - b["positions"][k]) for k in JOINTS + JAWS) / 0.10
    for name, scale in (
        ("head", 15.0),
        ("left", 15.0),
        ("right", 15.0),
        ("left_depth", 65.0),
        ("right_depth", 65.0),
    ):
        diff = np.abs(np.asarray(a[name], dtype=float) - b[name])
        d = max(d, float(np.sqrt(np.mean(diff**2))) / scale)
    return d


def footprint_overlap(initial, final):
    """Head-view IoU with the far half in rectified tabletop coordinates."""
    import cv2

    corners = np.asarray(initial, dtype=np.float32)
    observed = np.asarray(final, dtype=np.float32)
    if (corners.shape != (4, 2) or observed.ndim != 2 or observed.shape[1] != 2
            or len(observed) < 3 or not np.isfinite(observed).all()):
        return 0.0
    near_l, near_r, far_r, far_l = corners
    expected = np.float32([(near_l + far_l) / 2, (near_r + far_r) / 2, far_r, far_l])
    if not cv2.isContourConvex(observed):
        # Preserve inward folds in the measured contour. Both shapes use the
        # same affine map so this also works with normalized image coordinates.
        all_points = np.vstack((expected, observed))
        origin = all_points.min(axis=0)
        scale = 510 / np.maximum(np.ptp(all_points, axis=0), 1e-9)
        masks = []
        for polygon in (expected, observed):
            mask = np.zeros((512, 512), np.uint8)
            cv2.fillPoly(mask, [np.rint((polygon-origin)*scale).astype(np.int32)], 1)
            masks.append(mask)
        return float(np.sum(masks[0] & masks[1]) / max(1, np.sum(masks[0] | masks[1])))
    intersect, _ = cv2.intersectConvexConvex(expected, observed)
    union = cv2.contourArea(expected) + cv2.contourArea(observed) - intersect
    return float(intersect / union) if union > 0 else 0.0


class Policy:
    """One action per decision. Only the executor calls on_action_issued."""

    def __init__(self, examples, approach_route=()):
        self.examples = examples
        self.route = approach_route
        self.reset()

    def reset(self):
        self.index = 0
        self.waypoint = None
        self.initial_outline = None
        self.pending = None
        self.issued = []
        self.last_ns = 0
        self.terminal = None

    def clear_pending(self):
        self.pending = None

    def approach(self, obs):
        """Join the measured route and drive one arm at a time from fresh encoders."""
        if self.waypoint is None:
            # Join the nearest demonstrated segment, including when resuming mid-segment.
            live = np.array([obs["positions"][k] for k in JOINTS])
            nearest = []
            for i, step in enumerate(self.route):
                a, b = [
                    np.array([step[t]["positions"][k] for k in JOINTS]) for t in ("before", "after")
                ]
                segment = b - a
                fraction = np.clip((live - a) @ segment / max(segment @ segment, 1.0e-9), 0, 1)
                nearest.append((float(max(abs(live - (a + fraction * segment)))), i))
            error, i = min(nearest)
            # Far from the demonstration, raise the working hand before moving
            # the observer. A tucked observer alone is not evidence of a raised hand.
            self.waypoint = i if error <= 0.40 else 0
        while self.waypoint < len(self.route):
            step = self.route[self.waypoint]
            names = step["joints"]
            errors = {k: step["after"]["positions"][k] - obs["positions"][k] for k in names}
            largest = max(map(abs, errors.values()))
            if largest <= WAYPOINT_TOLERANCE_RAD:
                self.waypoint += 1
                continue
            scale = min(1.0, APPROACH_INCREMENT_RAD / largest)
            return dict(
                outcome="propose",
                phase="left.approach",
                waypoint=step["name"],
                example=step["action_id"],
                observation_id=obs["id"],
                action=dict(
                    tool="evo_move_joints",
                    deltas_rad={k: v * scale for k, v in errors.items() if abs(v) > 0.012},
                ),
            )
        # Report how the side view changed, including after a camera reposition.
        expected = self.route[-1]["after"]
        rgb = np.subtract(obs["right"], expected["right"], dtype=float)
        depth = np.subtract(obs["right_depth"], expected["right_depth"], dtype=float)
        self.index += 1
        return dict(
            outcome="observe_next",
            phase="left.approach",
            side_rgb_rmse=float(np.sqrt(np.mean(rgb**2))),
            side_depth_rmse_mm=float(np.sqrt(np.mean(depth**2))),
            camera_serials_match=obs["serials"] == expected["serials"],
        )

    def predict(self, obs):
        if self.terminal:
            return self.terminal
        if self.pending:
            raise ValueError("an issued action still needs a measured outcome")
        if obs["capture_us"] < self.last_ns:
            raise ValueError("observation precedes last measured outcome")
        if self.initial_outline is None:
            if obs["outline"] is None:
                return {"outcome": "flat_towel_unseen"}
            self.initial_outline = obs["outline"]
        if self.index == len(PHASES):
            overlap = footprint_overlap(self.initial_outline, obs["outline"])
            self.terminal = dict(
                outcome="footprint_matches" if overlap >= 0.80 else "alignment_unconfirmed",
                phase="inspect",
                footprint_iou=overlap,
            )
            return self.terminal
        phase = PHASES[self.index]
        if phase == "left.approach" and self.route:
            return self.approach(obs)
        if phase.endswith(".open"):
            side = phase.split(".")[0]
            key = side + "_finger_joint1"
            # Use the aperture that actually preceded a retained closure. A
            # tracking timeout on the original opening is not an aperture.
            closures = [
                e
                for e in self.examples
                if e["phase"] == side + ".close"
                and e["effect"] == "achieved"
                and e["action"]["arguments"].get("retain")
                and e["before"]["positions"][key] < e["after"]["positions"][key] - 0.02
            ]
            if closures:
                example = max(closures, key=lambda e: e["before"]["positions"][key])
                aperture = example["before"]["positions"][key]
                current = obs["positions"][key]
                if current <= aperture + 0.02:
                    self.index += 1
                    return dict(outcome="observe_next", phase=phase, measured_opening_rad=current)
                # The recorded left jaw moved 0.051 rad on a partial opening.
                target = max(aperture, current - 0.05)
                return dict(
                    outcome="propose",
                    phase=phase,
                    observation_id=obs["id"],
                    example=example["id"],
                    opening_target_rad=aperture,
                    action=dict(
                        tool="evo_set_grip",
                        arguments=dict(side=side, retain=False, position_rad=target),
                    ),
                )
        if phase == "left.pull":
            stitch = obs.get("left_stitch")
            if stitch is None or stitch["gap_px"] > 6:
                return dict(outcome="grasp_unconfirmed_before_pull", phase=phase)
        samples = [e for e in self.examples if e["phase"] == phase and e["effect"] == "achieved"]
        if not samples:
            return dict(outcome="missing_demonstrated_action", phase=phase)
        score, example = min(((distance(obs, e["before"]), e) for e in samples), key=lambda p: p[0])
        if score > 1:
            return dict(outcome="start_view_or_pose_unmatched", phase=phase)
        return dict(
            outcome="propose",
            phase=phase,
            example=example["id"],
            action=example["action"],
            observation_id=obs["id"],
        )

    def on_action_issued(self, proposal, before, action_id):
        if (
            self.pending
            or not action_id
            or proposal != self.predict(before)
            or proposal["outcome"] != "propose"
        ):
            raise ValueError("issued action must match current proposal")
        self.pending = (proposal, before)
        self.issued.append(action_id)

    def evaluate(self, phase, before, after, action, result):
        """Score the causal transition, also usable on historical off-policy actions."""
        if (
            after["id"] == before["id"]
            or after["capture_us"] <= before["capture_us"]
            or before["serials"] != after["serials"]
        ):
            return "unmatched_exposure"
        if not result.get("physical_stop_verified"):
            return "stop_unverified"
        if action["tool"] in ("evo_gripper", "evo_set_grip") and not action["arguments"].get(
            "retain", False
        ):
            grip = action["arguments"]
            if (
                abs(after["positions"][grip["side"] + "_finger_joint1"] - grip["position_rad"])
                > 0.02
            ):
                return "jaw_opening_unconfirmed"
        if result.get("state") != "succeeded":
            return "action_" + str(result.get("state", "unknown"))
        # A separated stitch falsifies a grasp even if the joint trajectory succeeded.
        if phase in ("left.lift", "left.pull"):
            old, new = before.get("left_stitch"), after.get("left_stitch")
            if old is None or new is None:
                return "stitch_unseen"
            if old["gap_px"] > 6:
                return "grasp_unconfirmed_before_motion"
            if new["gap_px"] > 6:
                return "cloth_slipped"
            if phase == "left.lift":
                camera_motion = max(
                    abs(after["positions"][k] - before["positions"][k])
                    for k in JOINTS
                    if k.startswith("right_")
                )
                pad_up = old["tip_y_px"] - new["tip_y_px"]
                hem_up = old["stitch_y_px"] - new["stitch_y_px"]
                if camera_motion > 0.005 or min(pad_up, hem_up) < 2 or abs(pad_up - hem_up) > 4:
                    return "lift_unconfirmed"
                return "achieved"
        refs = [e for e in self.examples if e["phase"] == phase]
        # Look at the actual exposure. A negative example can veto a visually similar success.
        scores = [(distance(after, e["after"]), e["effect"]) for e in refs]
        positive = min((d for d, effect in scores if effect == "achieved"), default=math.inf)
        negative = min((d for d, effect in scores if effect != "achieved"), default=math.inf)
        if positive > 1 or positive + 0.05 >= negative:
            return "effect_unconfirmed"
        return "achieved"

    def on_result(self, after, result):
        if not self.pending or result.get("action_id") != self.issued[-1]:
            raise ValueError("unmatched action result")
        proposal, before = self.pending
        if "opening_target_rad" in proposal:
            side = proposal["action"]["arguments"]["side"]
            key = side + "_finger_joint1"
            opened = before["positions"][key] - after["positions"][key]
            fresh = (
                after["id"] != before["id"]
                and after["capture_us"] > before["capture_us"]
                and before["serials"] == after["serials"]
            )
            stopped = result.get("physical_stop_verified") is True and (
                result.get("state") == "succeeded"
                or (
                    result.get("state") == "failed"
                    and result.get("reason") == "target tracking timeout"
                )
            )
            self.pending = None
            self.last_ns = after["capture_us"]
            if fresh and stopped and opened >= 0.01:
                if after["positions"][key] <= proposal["opening_target_rad"] + 0.02:
                    self.index += 1
                return "achieved"
            self.terminal = dict(
                outcome="jaw_opening_unconfirmed",
                phase=proposal["phase"],
                action_id=result["action_id"],
                measured_travel_rad=opened,
            )
            return self.terminal["outcome"]
        if "waypoint" in proposal:
            step = self.route[self.waypoint]
            keys = list(proposal["action"]["deltas_rad"])

            def error(sample):
                return max(
                    abs(step["after"]["positions"][k] - sample["positions"][k]) for k in keys
                )

            progress = error(before) - error(after)
            tracking_timeout = (
                result.get("state") == "failed"
                and result.get("reason") == "target tracking timeout"
            )
            measured = (
                result.get("physical_stop_verified") is True
                and (result.get("state") == "succeeded" or tracking_timeout)
                and after["id"] != before["id"]
                and after["capture_us"] > before["capture_us"]
                and after["serials"] == before["serials"]
            )
            self.pending = None
            self.last_ns = after["capture_us"]
            if measured:
                if progress >= 0.012 or error(after) <= WAYPOINT_TOLERANCE_RAD:
                    return "achieved"
                # Small residuals at intermediate stops can be carried into the
                # next increment. A stalled full lift supplies no clearance evidence.
                if self.waypoint + 1 < len(self.route) and error(after) < APPROACH_INCREMENT_RAD:
                    self.waypoint += 1
                    return "waypoint_skipped_no_progress"
            effect = "approach_progress_unconfirmed"
            self.terminal = dict(
                outcome=effect,
                phase=proposal["phase"],
                waypoint=step["name"],
                action_id=self.issued[-1],
                measured_progress_rad=progress,
            )
            return effect
        effect = self.evaluate(proposal["phase"], before, after, proposal["action"], result)
        self.pending = None
        self.last_ns = after["capture_us"]
        if effect == "achieved":
            self.index += 1
        else:
            self.terminal = dict(outcome=effect, phase=proposal["phase"], action_id=self.issued[-1])
        return effect
