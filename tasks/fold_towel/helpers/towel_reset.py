"""Stage a towel with measured landmarks and the public Evo tools.

Metric points and reach bounds use base_link (+X away from the front edge).
The head outline and reference_outline use the same rectified image coordinates.
"""

import math
import time

import cv2
import numpy as np

from scipy.spatial.transform import Rotation

from sdk.evo import Evo
from sdk.evo_kinematics import apply_wrist_model_map, arm_joints, finite_difference_jacobian
from .towel_phases import PhaseBudget, PhaseExpired
from .towel_pixel_policy import SIDES
from .towel_planner import rectangle

CORNERS = ("near_left", "near_right", "far_right", "far_left")
# Allow a full heat trip and a second cooling interval before yielding the open receipt.
COOLDOWN_WAIT_S = 2 * 30 * 60
# Nominal Evo v3 URDF arm joint bounds used to back resting arms off hard stops at startup/reset.
NOMINAL_ARM_LIMITS = {
    "left_joint1": (-1.396263, 1.396263),
    "left_joint2": (-0.2, 1.396263),
    "left_joint3": (-1.570796, 1.570796),
    "left_joint4": (-0.087266, 1.8326),
    "left_joint5": (-1.570796, 1.570796),
    "left_joint6": (-1.570796, 1.570796),
    "left_joint7": (-1.570796, 1.570796),
    "right_joint1": (-1.396263, 1.396263),
    "right_joint2": (-1.396263, 0.2),
    "right_joint3": (-1.570796, 1.570796),
    "right_joint4": (-1.8326, 0.087266),
    "right_joint5": (-1.570796, 1.570796),
    "right_joint6": (-1.570796, 1.570796),
    "right_joint7": (-1.570796, 1.570796),
}


class CooldownPending(TimeoutError):
    pass


def _point(value, size):
    point = np.asarray(value, dtype=float)
    if point.shape != (size,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite measured point")
    return point


def _bounds(bounds):
    """Accept x/y intervals or (xmin, xmax, ymin, ymax)."""
    rows = [bounds["x"], bounds["y"]] if isinstance(bounds, dict) else bounds
    limits = np.array(rows, dtype=float).reshape(2, 2)
    if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Invalid metric reach bounds")
    return limits


def bounds_center(bounds, *, front_margin_m=0.025):
    limits = _bounds(bounds)
    limits[0, 0] += front_margin_m
    return limits.mean(axis=1)


def staging_center(corners, bounds, placement_index, front_margin_m=0.045):
    """Choose different reachable centers using the measured footprint at its current yaw."""
    polygon = np.asarray(corners, float)
    center = polygon.mean(axis=0)
    limits = _bounds(bounds)
    limits[0, 0] += front_margin_m
    low = limits[:, 0] + center - polygon.min(axis=0)
    high = limits[:, 1] + center - polygon.max(axis=0)
    if np.any(high < low):
        raise ValueError("needs_reposition: towel footprint exceeds fixed-base reach")
    fractions = ((.5, .5), (.25, .75), (.75, .25), (.25, .25), (.75, .75))
    return low + (high - low) * fractions[placement_index % len(fractions)]


def _shape(outline):
    poly = np.asarray(outline, np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
        raise ValueError("Invalid towel outline")
    area = cv2.contourArea(poly)
    _, (w, h), _ = cv2.minAreaRect(poly)
    return area, area / max(w * h, 1e-12)


def assess_towel(obs, *, reach_bounds=None, front_margin_m=0.045, min_area_frac=0.06,
                 expected_aspect=None):
    """Return placement evidence. Metric nudges require metric corner measurements."""
    pts = obs.get("points", {})
    marks = [_point(pts[k], 3) for k in CORNERS if k in pts]
    outline = obs.get("outline")
    if outline is not None and np.size(outline) == 0:
        outline = None
    metric = len(marks) == 4
    polygon = np.array(marks)[:, :2] if metric else None
    if outline is not None:
        area, fill = _shape(obs.get("cloth_contour", outline))
    elif metric:
        area, fill = _shape(polygon)
    else:
        area = fill = 0
    corners = polygon if metric else outline
    report = dict(state="absent", centroid_xy=None, yaw_rad=None, corners=[],
                  coordinate_frame="base_link" if metric else "rectified_image",
                  out_of_bounds_vector_xy=[0.0, 0.0], reason="no cloth outline or material points")
    if corners is not None:
        xy = np.asarray(corners, float)
        edge = xy[1] - xy[0]
        report.update(corners=xy.tolist(), centroid_xy=xy.mean(axis=0).tolist(),
                      yaw_rad=float(np.arctan2(edge[1], edge[0])))
    elif marks:
        report.update(coordinate_frame="base_link", centroid_xy=np.mean(marks, axis=0)[:2].tolist())

    def classified(state, reason):
        return {**report, "state": state, "reason": reason}

    margins = obs.get("table_margins_m")
    if margins is not None:
        # Only move inward. All four margins come from the measured contour.
        required = dict(front=front_margin_m, far=.035, left=.035, right=.035)
        deficit = {k: max(0., limit - float(margins[k])) for k, limit in required.items()}
        if (deficit["front"] and deficit["far"]) or (deficit["left"] and deficit["right"]):
            return classified("needs_reposition", "no translation can clear opposite table edges")
        if any(deficit.values()):
            report["out_of_bounds_vector_xy"] = [deficit["front"]-deficit["far"], deficit["right"]-deficit["left"]]
            return classified("flat_out_of_bounds", "observed cloth inside a table edge margin")
    if obs.get("folded") is True or obs.get("visual_verdict") == "folded":
        return classified("folded", "fold seen in the current view")
    if outline is None and not marks and not obs.get("cloth_visible"):
        return report
    level = not marks or np.ptp(np.array(marks)[:, 2]) <= 0.010
    if (metric and level and np.linalg.norm(marks[0] - marks[1]) > 0.030 and
            max(np.linalg.norm(marks[i] - marks[3-i]) for i in (0, 1)) <= 0.030):
        return classified("folded", "both material corners overlap their far corners")
    ref = obs.get("reference_outline")
    if level and outline is not None and ref is not None and fill >= 0.76:
        ref_area, _ = _shape(ref)
        if 0.34 <= area / max(ref_area, 1e-12) <= 0.66:
            return classified("folded", "rectangular footprint is about half the reference area")
    rectangular = level and corners is not None and fill >= 0.76
    if metric:
        try:
            rectangle([p.tolist() for p in marks])
        except ValueError:
            rectangular = False
    if outline is None and obs.get("cloth_visible"):
        rectangular = False
    if outline is not None:
        image_area = obs.get("image_area")
        if image_area is None and np.min(outline) >= 0 and np.max(outline) <= 1:
            image_area = 1.0
        if image_area:
            rectangular &= area >= min_area_frac * image_area
    if not rectangular:
        return classified("crumpled", "visible cloth lacks a flat rectangular boundary")
    if expected_aspect is None:
        expected_aspect = obs.get("expected_aspect")
    if expected_aspect and len(corners) == 4:
        # Width of the near edge divided by depth along the fold direction.
        ratio = np.linalg.norm(xy[1]-xy[0]) / max(np.linalg.norm(xy[-1]-xy[0]), 1e-12)
        if 1.65 <= ratio / expected_aspect <= 2.5:
            return classified("folded", "depth is about half the expected depth")
    bounds = reach_bounds if reach_bounds is not None else obs.get("reach_bounds")
    shift = np.zeros(2)
    if bounds is not None:
        if not metric:
            return classified("flat_out_of_bounds", "metric corners needed to confirm reach")
        limits = _bounds(bounds)
        limits[0, 0] += front_margin_m
        low, high = limits[:, 0] - polygon.min(axis=0), limits[:, 1] - polygon.max(axis=0)
        if np.any(low > high + 1e-9):
            return classified("needs_reposition", "towel footprint exceeds fixed-base reach")
        shift = np.where(low > 0, low, np.minimum(0, high))
    margin = obs.get("bare_front_margin_m")
    if margin is not None and margin < front_margin_m:
        shift[0] = max(shift[0], front_margin_m - margin)
    if np.any(np.abs(shift) > 1e-9):
        report["out_of_bounds_vector_xy"] = shift.tolist()
        return classified("flat_out_of_bounds", "corner or bare front strip outside reach bounds")
    return classified("flat_reachable", "flat rectangular footprint inside observed work area")


def tracking_timeout(result):
    return (result.get("state") == "failed" and result.get("reason") == "target tracking timeout"
            and result.get("physical_stop_verified") is True)


MAX_DISPATCH_AGE_NS = 1_000_000_000
MAX_JOINT_DRIFT_RAD = 0.02
MAX_CARRIAGE_DRIFT_M = 0.005


def check_dispatch(trial, before, wrists, *, preview_positions=None, clock=None):
    """Require current images and a measured pose that still matches the decision."""
    status = trial.value("evo_status")
    positions = (status.get("state") or {}).get("positions", {})
    captured = before.get("body_positions")
    if (not isinstance(captured, dict) or not captured or type(before.get("capture_us")) is not int
            or any(type(wrists.get(side, {}).get("capture_ns")) is not int for side in SIDES)):
        return positions, {}, "missing camera times or captured joint positions"
    if clock is None and hasattr(trial, "sample_clocks"):
        wall_ns, monotonic_ns = trial.sample_clocks()
    else:
        clock = clock or time
        wall_ns, monotonic_ns = clock.time_ns(), clock.monotonic_ns()
    ages_ns = {side: monotonic_ns - wrists[side]["capture_ns"] for side in SIDES}
    ages_ns["head"] = wall_ns - before["capture_us"] * 1000
    detail = dict(
        stage="before_preview" if preview_positions is None else "after_preview",
        image_age_s={camera: age / 1e9 for camera, age in ages_ns.items()},
        feedback_fresh=status.get("feedback_fresh"),
        native_owner=status.get("owner"),
    )
    if not status.get("recording"):
        return positions, detail, "recorder_inactive"
    if status.get("feedback_fresh") is not True or status.get("active_action") is not None:
        return positions, detail, "fresh idle robot feedback is unavailable"
    if any(not 0 <= age <= MAX_DISPATCH_AGE_NS for age in ages_ns.values()):
        return positions, detail, "camera exposures are stale or future-dated"

    angular_drift = 0.0
    carriage_drift = 0.0
    for joint, reference in captured.items():
        current = positions.get(joint)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (current, reference)):
            return positions, detail, f"invalid measured position for {joint}"
        drift = abs(current - reference)
        if preview_positions is not None:
            drift = max(drift, abs(current - preview_positions[joint]))
        if joint == "carriage_joint":
            carriage_drift = drift
        else:
            angular_drift = max(angular_drift, drift)
    detail.update(pose_drift_rad=angular_drift, carriage_drift_m=carriage_drift)
    if angular_drift > MAX_JOINT_DRIFT_RAD or carriage_drift > MAX_CARRIAGE_DRIFT_M:
        return positions, detail, "measured pose changed since capture or preview"
    return positions, detail, None


class ResetDispatchRefused(ValueError):
    """Discard the current reset plan before taking another exposure."""


def preview_and_execute(ctx, tool, arguments, *, scales=(1.0, 0.5, 0.25), before=None):
    """Return (completed, terminal result or refusal, reason). Never replay a timed-out move."""
    base = None
    adjust_joints = "deltas_rad" in arguments or (tool == "evo_move_joints" and len(scales) > 1)

    def checked_pose(preview_positions=None):
        positions, _, reason = check_dispatch(ctx, before, before.get("wrists", {}),
                                              preview_positions=preview_positions)
        if reason:
            raise ResetDispatchRefused(reason)
        return dict(positions)

    if adjust_joints and before is None:
        base = ctx.value("evo_status")["state"]["positions"]
    previous = None
    result = {}
    for scale in scales:
        if not 0 < scale <= 1:
            raise ValueError("Invalid preview scale")
        if before is not None:
            preview_positions = checked_pose()
            if adjust_joints:
                base = preview_positions
        request = dict(arguments)
        if base is not None:
            delta = request.pop("deltas_rad", None)
            if delta is None:
                delta = {k: v - base[k] for k, v in request["targets"].items()}
            request["targets"] = {k: base[k] + scale * v for k, v in delta.items()}
        if "waypoints" in request:
            request["waypoints"] = [{**p, "duration_s": p["duration_s"] / scale}
                                    for p in request["waypoints"]]
        if "duration_s" in request:
            request["duration_s"] /= scale
        if request == previous:
            continue
        previous = request
        try:
            result = ctx.value("evo_preview", action={"kind": tool.removeprefix("evo_"), **request})
        except (RuntimeError, ValueError) as exc:
            result = dict(reason=str(exc))
        if result.get("valid") is not True:
            continue
        if before is not None:
            checked_pose(preview_positions)
        try:
            limits = getattr(ctx, "phase_budget", None)
            if limits:
                limits.check()
            receipt = ctx.value(tool, **request)
            timeout = min(40., max(.001, limits.remaining())) if limits else 40.
            result = Evo(ctx).wait(receipt, timeout_s=timeout)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            return False, getattr(exc, "result", {}), str(exc)
        ok = result.get("state") == "succeeded" and result.get("physical_stop_verified") is True
        return ok, result, "" if ok else str(result.get("reason", "physical stop unconfirmed"))
    return False, result, str(result.get("reason", result))


def _bounded(vector, maximum):
    return vector * min(1.0, maximum / max(np.linalg.norm(vector), 1e-12))


class ResetViewUnavailable(ValueError):
    """A post-action observation could not establish the effect."""


class ResetEffectFailed(ValueError):
    def __init__(self, message, after):
        super().__init__(message)
        self.after = after


def _joint_translate(ctx, side, positions, fk, displacement, move, joint_step_fn=None, observe_fn=None):
    """Follow a straight palm translation at fixed orientation using measured joint feedback."""
    names = arm_joints(side)
    link = side + "_palm"
    current = ctx.value("evo_status")["state"]["positions"]
    if max(abs(current[n] - positions[n]) for n in names) > .02:
        raise RuntimeError("Arm pose changed before the joint-space translation")
    positions = current
    start = fk(positions)[link]
    origin = _point(start["position"], 3)
    goal = origin + displacement
    orientation = Rotation.from_quat(start["quaternion_xyzw"])
    direction = displacement / max(np.linalg.norm(displacement), 1e-12)
    previous = np.inf
    for _ in range(96):
        pose = fk(positions)[link]
        point = _point(pose["position"], 3)
        error = goal - point
        distance = np.linalg.norm(error)
        angle = (orientation * Rotation.from_quat(pose["quaternion_xyzw"]).inv()).as_rotvec()
        if np.linalg.norm(np.cross(point - origin, direction)) > .005 or np.linalg.norm(angle) > .05:
            raise RuntimeError("Measured palm left the planned straight path")
        if distance <= .0025:
            return positions
        if distance >= previous - .0001:
            raise RuntimeError("Mapped joint step made no measured progress")
        previous = distance
        if joint_step_fn is None:
            jac = finite_difference_jacobian(fk, positions, side)
            twist = np.r_[_bounded(error, .012), angle]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + .015**2 * np.eye(6), twist)
        else:
            delta = joint_step_fn(side, positions, point, error, fk)
            dq = _point([delta[n] for n in names], 7)
        dq *= min(1., .065 / max(np.max(abs(dq)), 1e-12))
        targets = {n: float(positions[n] + d) for n, d in zip(names, dq)}
        projected = fk({**positions, **targets})[link]
        expected = _point(projected["position"], 3)
        if (np.linalg.norm(np.cross(expected - origin, direction)) > .004 or
                np.linalg.norm(expected - goal) >= distance or
                (orientation * Rotation.from_quat(projected["quaternion_xyzw"]).inv()).magnitude() > .04):
            raise RuntimeError("No bounded joint step along the requested path")
        ok, _, reason = move(ctx, "evo_move_joints", dict(targets=targets))
        if not ok:
            raise RuntimeError(reason)
        if observe_fn is not None:
            frame = observe_fn()
            positions = frame.get("body_positions", frame["positions"])
        else:
            positions = ctx.value("evo_status")["state"]["positions"]
    raise RuntimeError("Mapped joint step budget exhausted")


def _ironing_stroke(obs, table_bounds, edge_clearance_m):
    pts = obs["points"]
    z = _point(pts["table"], 3)[2]
    bounds = table_bounds if table_bounds is not None else obs.get("table_bounds")
    if bounds is None or not np.isfinite(edge_clearance_m) or edge_clearance_m < .055:
        raise ValueError("Need measured table bounds and at least 55 mm clearance")
    table = _bounds(bounds)
    low, high = table[:, 0] + edge_clearance_m, table[:, 1] - edge_clearance_m
    if obs.get("reach_bounds") is not None:
        reach = _bounds(obs["reach_bounds"])
        low, high = np.maximum(low, reach[:, 0]), np.minimum(high, reach[:, 1])
    center = (_point(pts["center"], 3) if "center" in pts else
              np.mean([_point(pts[k], 3) for k in CORNERS], axis=0))
    curled = (_point(pts["wrinkle"], 3) if "wrinkle" in pts else
              max((_point(pts[k], 3) for k in CORNERS), key=lambda p: p[2]))
    if "wrinkle" not in pts and curled[2] < z + .009:
        raise ValueError("Need a measured wrinkle or raised corner")
    if np.any(center[:2] < low) or np.any(center[:2] > high):
        raise ValueError("Towel center outside clear ironing area")
    # Keep the entire stroke in the clear rectangle. Leave pad separation at the pin.
    end = np.clip(curled[:2], low, high)
    travel = end - center[:2]
    span = np.linalg.norm(travel)
    if span <= .070:
        raise ValueError("Insufficient room for two pads and an outward stroke")
    start = center[:2] + .060 * travel / span
    return center, start, end


def _manipulate(ctx, obs, fk, jaws, mode, delta=None, step_fn=None, observe_fn=None,
                wrist_model_map=None, joint_step_fn=None, table_bounds=None, edge_clearance_m=.055):
    """Use linear palm paths with the measured pad offset and fixed wrist orientation."""
    pts = obs["points"]
    z = _point(pts["table"], 3)[2]
    move = step_fn or preview_and_execute

    def command(tool, **request):
        ok, _, reason = move(ctx, tool, request)
        if not ok:
            raise RuntimeError(reason)

    def model_fk(q):
        return fk(apply_wrist_model_map(q, wrist_model_map)) if wrist_model_map else fk(q)

    def measure(frame):
        nonlocal positions
        positions = frame.get("body_positions", frame["positions"])
        poses = model_fk(positions)
        tips = {s: _point(frame["points"][s + "_tip"], 3) for s in SIDES}
        offsets = {s: _point(poses[s + "_palm"]["position"], 3) - tips[s] for s in SIDES}
        return poses, tips, offsets

    positions = {}
    poses, tips, offsets = measure(obs)

    def measured(required, joints=()):
        while True:
            try:
                frame = observe_fn()
                if (set(required) <= frame["points"].keys() and set(joints) <= frame["positions"].keys()
                        and all(np.shape(frame["points"][k]) == (3,) and np.isfinite(frame["points"][k]).all()
                                for k in required)):
                    return frame
            except TimeoutError:
                raise
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
            budget = getattr(ctx, "phase_budget", None)
            if not budget or not budget.take("ambiguity"):
                raise ResetViewUnavailable("reset effect unseen after motion")

    def go(s, target):
        nonlocal poses, tips, offsets, positions
        pose = dict(position=(target + offsets[s]).tolist(),
                    quaternion_xyzw=poses[s + "_palm"]["quaternion_xyzw"])
        mapped = bool(set(arm_joints(s)).intersection(wrist_model_map or ()))
        if mapped:
            start = poses[s + "_palm"]
            pad = Rotation.from_quat(start["quaternion_xyzw"]).inv().apply(tips[s] - start["position"])
            positions = _joint_translate(ctx, s, positions, model_fk, target - tips[s], move, joint_step_fn, observe_fn)
            poses = model_fk(positions)
        else:
            command("evo_follow_path", frame="base_link", waypoints=[{s: pose, "duration_s": 3.0}])
        if observe_fn is None:
            if mapped:
                actual = poses[s + "_palm"]
                tips[s] = actual["position"] + Rotation.from_quat(actual["quaternion_xyzw"]).apply(pad)
                offsets[s] = actual["position"] - tips[s]
            else:
                tips[s] = target.copy()
            return
        frame = measured([arm + "_tip" for arm in SIDES])
        poses, tips, offsets = measure(frame)
        if np.linalg.norm(tips[s] - target) > .012:
            raise ResetEffectFailed("reset hand did not reach the requested point", frame.get("id"))

    def grip(s, retain):
        nonlocal poses, tips, offsets
        command("evo_set_grip", side=s, retain=retain,
                position_rad=jaws[s]["close" if retain else "open"])
        if observe_fn is not None:
            poses, tips, offsets = measure(measured([arm + "_tip" for arm in SIDES]))

    if mode == "iron":
        stroke = _ironing_stroke(obs, table_bounds, edge_clearance_m)
    # A failed move can leave material in either jaw. Establish support before release.
    closed = [s for s in SIDES if abs(obs["positions"][s + "_finger_joint1"] - jaws[s]["open"]) > 0.06]
    material = {k: _point(pts[k], 3) for k in CORNERS if k in pts}
    for s in closed:
        nearby = [k for k, p in material.items() if np.linalg.norm(p - tips[s]) <= 0.018]
        if nearby and max(material[k][2] for k in nearby) > z + 0.009:
            go(s, tips[s] + [0, 0, z + 0.003 - min(material[k][2] for k in nearby)])
            if observe_fn is not None:
                frame = measured(["table", *nearby])
                supported = frame["points"]
                if any(abs(supported[k][2] - supported["table"][2]) > 0.009 for k in nearby):
                    raise ResetEffectFailed("cloth above support before reset release", frame.get("id"))
        elif not nearby and len(material) < 4 and tips[s][2] > z + 0.009 and not obs.get("hands_clear"):
            raise ValueError("need visible cloth before opening a raised jaw")
    for s in closed:
        grip(s, False)
    if closed and observe_fn is not None:
        obs = measured(["table", *(arm + "_tip" for arm in SIDES)], [s + "_finger_joint1" for s in closed])
        if any(abs(obs["positions"][s + "_finger_joint1"] - jaws[s]["open"]) > 0.06 for s in closed):
            raise ResetEffectFailed("reset jaw did not open", obs.get("id"))
        pts = obs["points"]
        z = _point(pts["table"], 3)[2]
        poses, tips, offsets = measure(obs)
        if mode == "iron":
            stroke = _ironing_stroke(obs, table_bounds, edge_clearance_m)
        expected = {"unfold": "folded", "flatten": "crumpled"}
        if mode in expected and assess_towel(obs)["state"] != expected[mode]:
            return
    if mode == "release":
        return
    if mode == "iron":
        center, start, end = stroke
        iron = min(SIDES, key=lambda s: np.linalg.norm(tips[s][:2] - end))
        anchor = next(s for s in SIDES if s != iron)
        for s in (anchor, iron):
            command("evo_set_grip", side=s, position_rad=jaws[s]["close"], retain=False)
            if observe_fn is not None and s == anchor:
                poses, tips, offsets = measure(measured([arm + "_tip" for arm in SIDES]))
        if observe_fn is not None:
            frame = measured([s + "_tip" for s in SIDES], [s + "_finger_joint1" for s in SIDES])
            if any(abs(frame["positions"][s + "_finger_joint1"] - jaws[s]["close"]) > .04 for s in SIDES):
                raise ResetEffectFailed("Closed pad position unconfirmed before ironing", frame.get("id"))
            poses, tips, offsets = measure(frame)
        for s, xy in ((anchor, center[:2]), (iron, start)):
            if tips[s][2] < z + .065:
                go(s, np.r_[tips[s][:2], z + .065])
            go(s, np.r_[xy, z + .065])
            go(s, np.r_[xy, z + .002])
        go(iron, np.r_[end, z + .002])
        go(iron, tips[iron] + [0, 0, .060])
        go(anchor, tips[anchor] + [0, 0, .060])
        return
    if mode == "withdraw":
        for s in SIDES:
            if tips[s][2] < z + 0.045:
                go(s, np.r_[tips[s][:2], z + 0.05])
        return

    names = [k for k in CORNERS if k in pts and (mode != "unfold" or k.startswith("near_"))]
    if not names:
        raise ValueError("need a visible metric cloth point")
    candidates = names
    if mode == "flatten":
        raised = [k for k in names if pts[k][2] - z >= .009]
        if raised:
            candidates = raised
    options = [(s, k) for k in candidates for s in SIDES]
    if mode == "nudge":
        # Contact the trailing edge so the sweep travels into the cloth.
        trailing = min(np.dot(pts[k][:2], delta) for k in names)
        options = [(s, k) for s, k in options if np.dot(pts[k][:2], delta) <= trailing + 1e-6]
    if obs.get("reach_bounds") is not None:
        limits = _bounds(obs["reach_bounds"])
        options = [(side, k) for side, k in options if
                   np.all(np.asarray(pts[k][:2]) >= limits[:, 0]) and
                   np.all(np.asarray(pts[k][:2]) <= limits[:, 1])]
        if not options:
            raise ValueError("needs_reposition: no supported contact in fixed-base reach")
    side, mark = min(options, key=lambda sk: np.linalg.norm(tips[sk[0]] - pts[sk[1]]))
    point = _point(pts[mark], 3)
    if mode == "unfold":
        other_side = "right" if mark == "near_left" else "left"
        other = pts.get("near_" + other_side, pts.get("far_" + other_side))
        edge = _point(other, 3)[:2] - point[:2]
        direction = np.array([-edge[1], edge[0]])
        if direction[0] > 0:
            direction *= -1
        if np.linalg.norm(direction) < 0.01:
            raise ValueError("folded upper edge direction unconfirmed")
        reference = obs.get("flat_reference")
        if reference:
            # The held and stationary corners coincide after the fold. Use the
            # measured flat edge length and current span to recover its direction.
            flat_edge = np.subtract(reference[mark], reference[mark.replace("near_", "far_")])[:2]
            old_span = np.subtract(reference["far_right"], reference["far_left"])[:2]
            new_span = np.subtract(pts["far_right"], pts["far_left"])[:2]
            if min(np.linalg.norm(old_span), np.linalg.norm(new_span)) < .01:
                raise ValueError("stationary edge unseen during unfold")
            angle = np.arctan2(new_span[1], new_span[0]) - np.arctan2(old_span[1], old_span[0])
            c, s = np.cos(angle), np.sin(angle)
            target = pts[mark.replace("near_", "far_")][:2] + np.array([[c, -s], [s, c]]) @ flat_edge
            delta = target - point[:2]
        else:
            if "flat_depth_m" in obs:
                depth = float(obs["flat_depth_m"])
                if not np.isfinite(depth) or depth <= 0:
                    raise ValueError("Invalid unfolded towel depth")
            else:
                outline = np.asarray(obs.get("outline"), float)
                if outline.shape != (4, 2) or not np.isfinite(outline).all():
                    raise ValueError("Need the folded footprint or measured unfolded depth")
                depth = (2 * np.linalg.norm(edge) * np.linalg.norm(outline[0] - outline[-1])
                         / max(np.linalg.norm(outline[1] - outline[0]), 1e-9))
            delta = direction / np.linalg.norm(direction) * depth
    elif mode == "flatten":
        center = np.mean([pts[k][:2] for k in names], axis=0)
        direction = point[:2] - center
        if np.linalg.norm(direction) < 0.005:
            raise ValueError("wrinkle direction unconfirmed")
        # Extend towards the measured or calibrated flat footprint.
        flat = obs.get("flat_reference")
        if flat and all(k in flat for k in CORNERS):
            radii = [np.asarray(flat[k][:2]) for k in CORNERS]
            radius = np.linalg.norm(np.asarray(flat[mark][:2]) - np.mean(radii, axis=0))
        elif obs.get("flat_depth_m"):
            radius = np.hypot(float(obs["flat_depth_m"]), np.linalg.norm(
                np.subtract(pts.get("near_left", point), pts.get("near_right", point))[:2])) / 2
        else:
            radius = max(np.linalg.norm(pts[k][:2] - center) for k in names)
        delta = _bounded(direction / np.linalg.norm(direction) * max(point[2] - z, radius - np.linalg.norm(direction), 0.), .060)
        if np.linalg.norm(delta) < .005:
            raise ValueError("no measured spreading travel")

    if obs.get("reach_bounds") is not None:
        limits = _bounds(obs["reach_bounds"])
        limits[0, 0] += .045
        end = point[:2] + delta
        if mode == "flatten":
            delta = np.clip(end, limits[:, 0], limits[:, 1]) - point[:2]
        elif mode == "unfold" and np.any((end < limits[:, 0]) | (end > limits[:, 1])):
            raise ValueError("needs_reposition: unfolded layer exceeds fixed-base reach")
    if mode == "flatten" and obs.get("table_bounds") is not None:
        table = _bounds(obs["table_bounds"])
        low, high = table[:, 0] + .055, table[:, 1] - .055
        if obs.get("reach_bounds") is not None:
            low, high = np.maximum(low, limits[:, 0]), np.minimum(high, limits[:, 1])
        if np.any(high < low):
            raise ValueError("needs_reposition: no reachable spreading area inside the table margins")
        stroke = np.clip(point[:2] + delta, low, high) - point[:2]
        if np.linalg.norm(stroke) < .005 or np.linalg.norm(stroke) > .060 + 1e-9 or stroke @ delta <= 0:
            raise ValueError("needs_reposition: no outward stroke inside the table margins")
        delta = stroke
    clearance = max(point[2], z) + 0.04
    # Enter a grasp from outside the edge at the height of the selected layer.
    edge_normal = delta / max(np.linalg.norm(delta), 1e-9)
    if mode == "unfold":
        edge_normal = -edge_normal
    entry = point[:2] if mode == "nudge" else point[:2] + 0.010 * edge_normal
    if tips[side][2] < clearance - 0.005:
        go(side, np.r_[tips[side][:2], clearance])
    go(side, np.r_[entry, clearance])
    go(side, np.r_[entry, max(z, point[2])])
    if mode != "nudge":
        go(side, np.r_[point[:2] - 0.004 * edge_normal, max(z, point[2])])
        grip(side, True)
        go(side, np.r_[tips[side][:2], clearance])
        if observe_fn is not None:
            far = mark.replace("near_", "far_")
            required = [mark, side + "_tip", "table"] + ([far] if mode == "unfold" else [])
            frame = measured(required)
            points = frame["points"]
            if (points[mark][2] < point[2] + 0.009 or
                    np.linalg.norm(np.subtract(points[mark], points[side + "_tip"])) > 0.018):
                raise ResetEffectFailed("reset grasp did not retain the corner", frame.get("id"))
            if mode == "unfold" and points[far][2] > points["table"][2] + 0.009:
                raise ResetEffectFailed("stationary layer lifted with the upper corner", frame.get("id"))
    end = point[:2] + delta
    go(side, np.r_[end, z + (0.002 if mode == "nudge" else 0.04)])
    if mode != "nudge":
        go(side, np.r_[end, z + 0.003])
        if observe_fn is not None:
            frame = measured([mark, "table"])
            if abs(frame["points"][mark][2] - frame["points"]["table"][2]) > 0.009:
                raise ResetEffectFailed("reset corner did not reach support", frame.get("id"))
        grip(side, False)
    go(side, np.r_[end, z + 0.05])


def anchor_and_iron(ctx, obs, fk, *, jaws, table_bounds=None, edge_clearance_m=.055,
                    step_fn=None, observe_fn=None, wrist_model_map=None):
    """Pin the center with closed pads and iron outward toward a measured wrinkle."""
    return _manipulate(ctx, obs, fk, jaws, "iron", step_fn=step_fn, observe_fn=observe_fn,
                       table_bounds=table_bounds, edge_clearance_m=edge_clearance_m, wrist_model_map=wrist_model_map)


def unfold_folded(ctx, obs, fk, *, jaws, step_fn=None, observe_fn=None, wrist_model_map=None):
    """Pick a near material corner from the upper layer and return it to the open half."""
    return _manipulate(ctx, obs, fk, jaws, "unfold", step_fn=step_fn, observe_fn=observe_fn, wrist_model_map=wrist_model_map)


def nudge_towel_in_bounds(ctx, obs, fk, delta_xy, *, jaws, max_step_m=0.06, step_fn=None, observe_fn=None, wrist_model_map=None):
    """Sweep the trailing edge on the table, then withdraw vertically."""
    if not np.isfinite(max_step_m) or max_step_m <= 0:
        raise ValueError("Need a positive nudge limit")
    delta = _bounded(_point(delta_xy, 2), max_step_m)
    if np.linalg.norm(delta) < 1e-6:
        raise ValueError("Need a measured direction to recenter")
    return _manipulate(ctx, obs, fk, jaws, "nudge", delta, step_fn=step_fn, observe_fn=observe_fn,
                       wrist_model_map=wrist_model_map)


def flatten_crumpled(ctx, obs, fk, *, jaws, step_fn=None, observe_fn=None, wrist_model_map=None):
    """Lift a visible point and spread it away from the center before laydown."""
    return _manipulate(ctx, obs, fk, jaws, "flatten", step_fn=step_fn, observe_fn=observe_fn,
                       wrist_model_map=wrist_model_map)


def _hands_clear(obs):
    if "hands_clear" in obs:
        return obs["hands_clear"] is True
    pts = obs.get("points", {})
    if not all(k in pts for k in ("table", "left_tip", "right_tip")):
        return False
    top = max(pts[k][2] for k in ("table", *CORNERS) if k in pts)
    return all(pts[s + "_tip"][2] >= top + 0.03 for s in SIDES)


def open_and_clear(obs, jaws):
    return _hands_clear(obs) and all(
        side + "_finger_joint1" in obs.get("positions", {}) and
        abs(obs["positions"][side + "_finger_joint1"] - jaw["open"]) <= .06
        for side, jaw in jaws.items())


def observe_start(observe, bounds, jaws, limits):
    """Read the first placement. Only reset can change it."""
    while True:
        try:
            limits.enter("observe")
            obs = observe()
            limits.check()
            placement = assess_towel(obs, reach_bounds=bounds)
            if placement["state"] == "flat_reachable" and open_and_clear(obs, jaws):
                return dict(outcome="ready", observation_id=obs["id"], measured_placement=placement)
            if placement["state"] in ("folded", "crumpled", "needs_reposition", "flat_out_of_bounds"):
                return dict(outcome="start_requires_reset", measured_placement=placement)
        except PhaseExpired:
            return dict(outcome="start_deadline")
        except (OSError, KeyError, RuntimeError, ValueError):
            pass
        try:
            if not limits.take("ambiguity"):
                return dict(outcome="start_unconfirmed")
        except PhaseExpired:
            return dict(outcome="start_deadline")


def active_status(ctx, limits=None):
    wait_s = min(COOLDOWN_WAIT_S, max(0., limits.remaining())) if limits else COOLDOWN_WAIT_S
    deadline = time.monotonic() + wait_s
    budget = ctx.value("status")["towel_campaign"]
    while budget["cooldown"]:
        if time.monotonic() >= deadline:
            raise CooldownPending("host cooldown still active")
        time.sleep(min(5., max(0., deadline-time.monotonic())))
        budget = ctx.value("status")["towel_campaign"]
    return budget


# Jetson-105 parked encoder pose, with the left elbow inside the nominal model limit.
_REST_RAD = dict(left=(.036,-.039,-.168,.033,-.171,-.014,.184),
                 right=(.017,-.038,-.092,-.014,.027,.066,-.309))


def thermal_rest_needed(thermal, max_c=58., min_headroom_c=12.):
    if thermal is None:
        return False
    if not np.isfinite([thermal["max_c"], thermal["headroom_c"], max_c, min_headroom_c]).all():
        raise ValueError("Thermal headroom requires finite temperatures")
    return thermal["max_c"] >= max_c or thermal["headroom_c"] <= min_headroom_c


def ensure_thermal_headroom(ctx, *, max_c=58.0, resume_c=46.0, min_headroom_c=12.0,
                            rest_targets=None, step_fn=None, sleep_fn=time.sleep, max_wait_s=180.0,
                            wrist_model_map=None, obs=None, jaws=None, observe_fn=None):
    """Park one arm at a time. Resume only after a measured cool reading."""
    def snapshot():
        campaign = ctx.value("status").get("towel_campaign") or {}
        if campaign.get("cooldown"):
            raise CooldownPending("Host cooldown active during thermal rest")
        return campaign.get("thermal")

    thermal = snapshot()
    if not thermal_rest_needed(thermal, max_c, min_headroom_c):
        return dict(cooled=False)
    if not np.isfinite([max_c, resume_c, min_headroom_c, max_wait_s]).all() or max_wait_s < 0:
        raise ValueError("Invalid thermal rest limits")
    move = step_fn or preview_and_execute
    palms = [s + "_palm" for s in SIDES]

    def raw_fk(q):
        return ctx.value("evo_fk", joints=q, links=palms)["poses"]

    def fk(q):
        return raw_fk(apply_wrist_model_map(q, wrist_model_map))

    park_poses = {s: dict(zip(arm_joints(s), _REST_RAD[s])) for s in SIDES}
    for key, value in (rest_targets or {}).items():
        side = key if key in SIDES else key.partition("_")[0]
        overrides = value if key in SIDES else {key: value}
        if (side not in SIDES or not isinstance(overrides, dict) or
                overrides.keys() - park_poses[side].keys() or not np.isfinite(list(overrides.values())).all()):
            raise ValueError("Rest targets must be finite encoder angles for the named arm")
        park_poses[side].update(overrides)

    def table_clearance(frame):
        if frame is None or frame.get("table_bounds") is None:
            return None
        points = frame["points"]
        # Validate both arms before the first release or lift. An unseen tip
        # must only cause another observation, even when the other arm is clear.
        missing = {"table", "left_tip", "right_tip"} - points.keys()
        if missing:
            raise ValueError("Thermal park landmarks unseen: " + ", ".join(sorted(missing)))
        tips = {s: _point(points[s + "_tip"], 3) for s in SIDES}
        return _bounds(frame["table_bounds"]), _point(points["table"], 3)[2] + .04, tips

    clearance = table_clearance(obs)
    if obs is not None and jaws and any(
            abs(obs["positions"][s + "_finger_joint1"] - jaws[s]["open"]) > .06 for s in SIDES):
        _manipulate(ctx, obs, raw_fk, jaws, "release", step_fn=move, observe_fn=observe_fn,
                    wrist_model_map=wrist_model_map)
        if observe_fn is not None:
            obs = observe_fn()
            clearance = table_clearance(obs)

    def measured():
        return ctx.value("evo_status")["state"]["positions"]

    q = measured()
    poses = fk(q)
    rest_poses = fk({**q, **park_poses["left"], **park_poses["right"]})
    def extension(side):
        palm = side + "_palm"
        return np.linalg.norm(np.subtract(poses[palm]["position"], rest_poses[palm]["position"])[:2])
    order = sorted(SIDES, key=extension, reverse=True)
    for side in order:
        link = side + "_palm"
        park = park_poses[side]
        def rest_error(q):
            return max(abs(q[n] - v) for n, v in park.items())
        if rest_error(q) <= .025:
            continue
        q = _joint_translate(ctx, side, q, fk, np.array([0., 0., .065]), move, observe_fn=observe_fn)
        # Check the encoder-space park path against the measured tabletop when available.
        if clearance is not None:
            bounds, floor, tips = clearance
            initial = poses[link]
            offset = Rotation.from_quat(initial["quaternion_xyzw"]).inv().apply(
                tips[side] - initial["position"])
            for fraction in np.linspace(0, 1, 33):
                intermediate = {n: q[n] + fraction * (v - q[n]) for n, v in park.items()}
                pose = fk({**q, **intermediate})[link]
                point = _point(pose["position"], 3) + Rotation.from_quat(pose["quaternion_xyzw"]).apply(offset)
                if np.all((point[:2] >= bounds[:, 0]-.03) & (point[:2] <= bounds[:, 1]+.03)) and point[2] < floor:
                    raise RuntimeError("Thermal park path lacks tabletop clearance")
        # Confirm the park from measured encoders before moving the other arm.
        ok, _, reason = move(ctx, "evo_move_joints", dict(targets=park))
        if not ok:
            raise RuntimeError(reason)
        if observe_fn is not None:
            frame = observe_fn()
            q = frame.get("body_positions", frame["positions"])
        else:
            q = measured()
        if rest_error(q) > .025:
            raise RuntimeError(f"Thermal rest pose unconfirmed for {side}")

    budget = getattr(ctx, "phase_budget", None)
    deadline = time.monotonic() + max_wait_s
    while True:
        thermal = snapshot()
        if thermal is not None and thermal["max_c"] <= resume_c and thermal["headroom_c"] > min_headroom_c:
            return dict(cooled=True, max_c=thermal["max_c"])
        if budget:
            budget.check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Thermal rest timed out before confirmed cooling")
        sleep_fn(min(2., remaining, budget.remaining() if budget else remaining))


def ensure_robot_ready(ctx, obs=None, *, trigger_margin_rad=0.03, target_margin_rad=0.12,
                       nominal_limits=None, step_fn=None, observe_fn=None):
    """Move any arm joint resting near/past its nominal URDF limit cleanly into safe interior bounds."""
    positions = None
    if isinstance(obs, dict):
        positions = obs.get("body_positions") or obs.get("positions")
    if not isinstance(positions, dict):
        positions = ctx.value("evo_status").get("state", {}).get("positions", {})
    if not isinstance(positions, dict):
        return dict(adjusted=False, moved_joints={}, results={})

    limits = {}
    source = NOMINAL_ARM_LIMITS if nominal_limits is None else nominal_limits
    for joint, bounds in source.items():
        if isinstance(bounds, dict):
            limits[joint] = (float(bounds["lower"]), float(bounds["upper"]))
        else:
            limits[joint] = (float(bounds[0]), float(bounds[1]))

    arm_present = [j for j in limits if j in positions]
    if not arm_present:
        return dict(adjusted=False, moved_joints={}, results={})

    move = step_fn or preview_and_execute
    moved = {}
    results = {}
    def adjustments(side, positions):
        targets = {}
        for idx in range(1, 8):
            joint = f"{side}_joint{idx}"
            if joint not in positions or joint not in limits:
                continue
            q = float(positions[joint])
            lo, hi = limits[joint]
            span = hi - lo
            trig = min(trigger_margin_rad, 0.2 * span)
            targ = min(target_margin_rad, 0.25 * span)
            if q < lo + trig:
                targets[joint] = round(lo + targ, 6)
            elif q > hi - trig:
                targets[joint] = round(hi - targ, 6)
        return targets

    for side in SIDES:
        targets = adjustments(side, positions)
        if targets and moved and observe_fn is not None:
            frame = observe_fn()
            targets = adjustments(side, frame.get("body_positions", frame["positions"]))
        if targets:
            ok, res, reason = move(ctx, "evo_move_joints", {"targets": targets})
            if not ok:
                raise RuntimeError(f"startup/reset arm adjustment failed on {side}: {reason}")
            moved.update(targets)
            results[side] = res
    return dict(adjusted=bool(moved), moved_joints=moved, results=results)


def autonomous_reset(ctx, observe_fn, fk, *, jaws, reach_bounds=None, target_xy=None,
                     max_attempts=4, guarded=True, reason="between_trials", wrist_model_map=None,
                     rest_targets=None, flatten_method="spread"):
    """Verify each intervention on new exposures. Only a guarded reset owns a reset receipt."""
    try:
        return _reset(ctx, observe_fn, fk, jaws, reach_bounds, target_xy, max_attempts, guarded, reason,
                      wrist_model_map, rest_targets, flatten_method)
    except CooldownPending as exc:
        # Stage 2 prohibits reset_finish during cooldown. Resume the same receipt after rearm.
        return dict(outcome="cooldown", reason=str(exc))


def reset_errors(state, obs, shift):
    """Comparable errors in metres. Negative spans decrease as the towel opens."""
    points = obs.get("points", {})
    if state == "folded":
        errors = {}
        for side in SIDES:
            near, far = "near_" + side, "far_" + side
            if near in points and far in points:
                errors[side] = -np.linalg.norm(np.subtract(points[near][:2], points[far][:2]))
        return errors
    if state == "crumpled":
        errors = {k: abs(points[k][2] - points["table"][2]) for k in (*CORNERS, "wrinkle")
                  if k in points and "table" in points}
        if all(k in points for k in CORNERS):
            area, _ = _shape([points[k][:2] for k in CORNERS])
            errors["footprint"] = -np.sqrt(area)
        return errors
    return {"translation": np.linalg.norm(shift)}


def _reset(ctx, observe_fn, fk, jaws, reach_bounds, target_xy, max_attempts, guarded, reason,
           wrist_model_map, rest_targets, flatten_method):
    if flatten_method not in ("spread", "anchor_and_iron"):
        raise ValueError("Unknown flatten method")
    if type(max_attempts) is not int or max_attempts < 0:
        raise ValueError("max_attempts must be a nonnegative integer")
    limits = PhaseBudget()
    limits.enter("reset")
    ctx.phase_budget = limits
    budget = active_status(ctx, limits)
    if guarded and budget.get("reset"):
        evidence = dict(reason="interrupted reset", reset_verdict="unknown", attempts=0, observations=[])
        ctx.value("towel_reset_finish", outcome="aborted", evidence=evidence)
        return dict(outcome="operator_needed", **evidence)
    if guarded:
        try:
            ctx.value("towel_reset_start", reason=reason)
        except (RuntimeError, ValueError):
            if not ctx.value("status")["towel_campaign"]["cooldown"]:
                raise
            budget = active_status(ctx, limits)
            limits.check()
            ctx.value("towel_reset_start", reason=reason)
    remaining_key = "reset_remaining_s" if guarded else "remaining_active_s"
    previous = None
    evidence = dict(reason=reason, observations=[], attempts=0, reset_verdict="unknown", phase_budget=limits.visits)
    last_stamp = -1
    seen = set()
    pause_count = budget.get("pauses_completed")
    robot_checked = False

    decision_frame = None
    step_completed = False

    def observe():
        nonlocal last_stamp, pause_count, budget, decision_frame
        limits.check()
        budget = active_status(ctx, limits)
        if budget[remaining_key] <= 0:
            raise TimeoutError("active time expired")
        if budget.get("pauses_completed") != pause_count:
            pause_count = budget.get("pauses_completed")
            raise ValueError("new observation required after cooldown")
        obs = observe_fn()
        limits.check()
        if obs["id"] in seen or obs["capture_us"] <= last_stamp:
            raise ValueError("new exposure required")
        seen.add(obs["id"])
        last_stamp = obs["capture_us"]
        decision_frame = obs
        return obs

    def move(context, tool, arguments):
        # Bind both checks to the exposure used to plan this step.
        nonlocal step_completed
        if decision_frame is None:
            raise ResetDispatchRefused("missing reset observation")
        result = preview_and_execute(context, tool, arguments, before=decision_frame)
        step_completed |= result[0]
        return result

    # Allow a fresh confirmation after the last physical attempt (plus one startup arm adjustment).
    remaining = max_attempts + 3
    while remaining > 0:
        remaining -= 1
        intervening = False
        step_completed = False
        try:
            limits.enter("reset")
            obs = observe()
            if thermal_rest_needed(budget.get("thermal")):
                rest = ensure_thermal_headroom(ctx, rest_targets=rest_targets, wrist_model_map=wrist_model_map,
                                               obs=obs, jaws=jaws, observe_fn=observe, step_fn=move)
                if rest["cooled"]:
                    evidence.setdefault("thermal_rests", []).append(rest)
                    obs = observe()
            placement = assess_towel(obs, reach_bounds=reach_bounds)
            if guarded and (reason.startswith("after_trial_") or reason == "start_state_recovery") and placement["state"] != "absent":
                required = {"table", "left_tip", "right_tip"}
                if required - obs.get("points", {}).keys() or not any(k in obs["points"] for k in CORNERS):
                    raise ValueError("reset contact and support landmarks unseen")
            if placement["state"] != "absent" and not robot_checked:
                adj = ensure_robot_ready(ctx, obs=obs, step_fn=move, observe_fn=observe)
                robot_checked = True
                if adj["adjusted"]:
                    evidence.setdefault("robot_adjustments", []).append(adj["moved_joints"])
                    remaining += 1
                    continue
            state = placement["state"]
            evidence["observations"].append(dict(id=obs["id"], state=state))
            evidence["measured_placement"] = placement
            delta = placement["out_of_bounds_vector_xy"]
            if state == "needs_reposition":
                evidence["reset_verdict"] = "failed"
                evidence["reason"] = placement["reason"]
                break
            desired_xy = target_xy
            if (state == "flat_reachable" and desired_xy is None and reach_bounds is not None
                    and "placement_index" in obs):
                desired_xy = staging_center(placement["corners"], reach_bounds, obs["placement_index"])
            if state == "flat_reachable" and desired_xy is not None:
                if placement["coordinate_frame"] != "base_link":
                    raise ValueError("metric placement needed for a target")
                delta = _point(desired_xy, 2) - placement["centroid_xy"]
            if state == "flat_reachable" and np.linalg.norm(delta) <= 0.006 and open_and_clear(obs, jaws):
                limits.enter("verify_start")
                confirm = observe()
                checked = assess_towel(confirm, reach_bounds=reach_bounds)
                evidence["observations"].append(dict(id=confirm["id"], state=checked["state"]))
                if (checked["state"] == state and open_and_clear(confirm, jaws) and
                        (desired_xy is None or np.linalg.norm(np.subtract(desired_xy, checked["centroid_xy"])) <= 0.006)):
                    budget = active_status(ctx, limits)
                    if budget[remaining_key] <= 0:
                        raise TimeoutError("active time expired")
                    if budget.get("pauses_completed") != pause_count:
                        pause_count = budget.get("pauses_completed")
                        continue
                    ready = dict(evidence, measured_placement=checked, reset_verdict="confirmed", hands_clear=True,
                                 reason="flat reachable towel and clear hands in two fresh views")
                    if guarded:
                        ctx.value("towel_reset_finish", outcome="ready", evidence=ready)
                    return dict(outcome="ready", **ready)
                if not limits.take("ambiguity"):
                    evidence["reason"] = "next placement verification inconclusive"
                    break
                continue
            if state == "absent":
                if not limits.take("ambiguity"):
                    recent = evidence["observations"][-2:]
                    if len(recent) == 2 and all(v["state"] == "absent" for v in recent):
                        evidence.update(reason="towel absent in consecutive fresh views", reset_verdict="failed")
                    else:
                        evidence["reason"] = "towel presence unconfirmed"
                    break
                continue
            # A smaller residual is progress along a staged translation. Repeating
            # an ineffective intervention spends the single reset retry.
            errors = reset_errors(state, obs, delta)
            if previous and previous[0] == state:
                common = errors.keys() & previous[1].keys()
                if not common:
                    if limits.take("ambiguity"):
                        continue
                    evidence["reason"] = "no common material landmarks to verify reset progress"
                    break
                if not any(errors[k] < previous[1][k] - .003 for k in common):
                    evidence["contradiction"] = dict(effect="reset_no_progress", before=previous[2],
                                                     after=obs["id"], phase="reset")
                    if not limits.take("retry"):
                        evidence.update(reason="reset effect failed after retry", reset_verdict="failed")
                        break
            if evidence["attempts"] >= max_attempts:
                evidence["reason"] = "reset move budget exhausted"
                break
            previous = (state, errors, obs["id"])
            evidence["attempts"] += 1
            intervening = True
            options = dict(jaws=jaws, observe_fn=observe, step_fn=move)
            if wrist_model_map:
                options["wrist_model_map"] = wrist_model_map
            if state == "folded":
                unfold_folded(ctx, obs, fk, **options)
            elif state == "crumpled":
                flatten = anchor_and_iron if flatten_method == "anchor_and_iron" else flatten_crumpled
                flatten(ctx, obs, fk, **options)
            elif state == "flat_out_of_bounds" or np.linalg.norm(delta) > 0.006:
                nudge_towel_in_bounds(ctx, obs, fk, delta, **options)
            else:
                _manipulate(ctx, obs, fk, jaws, "withdraw", observe_fn=observe, step_fn=move, wrist_model_map=wrist_model_map)
        except ResetDispatchRefused as exc:
            if intervening and not step_completed:
                evidence["attempts"] -= 1  # No physical step was issued for this attempt.
            evidence.setdefault("dispatch_refusals", []).append(dict(observation=decision_frame["id"], reason=str(exc)))
            evidence["reason"] = str(exc)
            previous = None
            if limits.remaining() <= 0 or not limits.take("ambiguity"):
                break
            continue  # A new exposure and placement assessment precede the next preview.
        except ResetEffectFailed as exc:
            evidence["contradiction"] = dict(effect=str(exc), before=obs["id"], after=exc.after, phase="reset")
            if limits.remaining() <= 0 or not limits.take("retry"):
                evidence.update(reason=str(exc), reset_verdict="failed")
                break
            previous = None
        except CooldownPending:
            raise
        except TimeoutError as exc:
            evidence["reason"] = str(exc)
            break
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            evidence["reason"] = str(exc)
            if intervening or "needs_reposition" in str(exc) or isinstance(exc, (RuntimeError, OSError)):
                break
            try:
                if not limits.take("ambiguity"):
                    break
            except PhaseExpired:
                evidence["reason"] = "reset deadline expired"
                break
    if evidence["reason"] == reason:
        evidence["reason"] = "fresh observations did not confirm placement within the reset budget"
    if guarded:
        budget = active_status(ctx, limits)
        if budget[remaining_key] <= 0:
            evidence["reason"] = "reset active time expired"
        ctx.value("towel_reset_finish", outcome="operator_needed", evidence=evidence)
    return dict(outcome="operator_needed", **evidence)
