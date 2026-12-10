"""Elevator primitives using calibrated wrist views and measured point clouds.

Arm motion uses Evo tools; base goals use RAX tools backed by Evo actions. Configure each arm's measured viewing posture,
pressing-tip transform, and panel offsets before physical use. This module never
arms the robot, changes limits, or guesses missing calibration.
"""
from dataclasses import dataclass
import math
import time

import numpy as np

from sdk.base import Base, PrimitiveError, PrimitiveResult
from sdk.evo import Evo
from sdk.geometry import as_vector, positive_number, rotate_vector, unit_vector


@dataclass(frozen=True)
class ArmProfile:
    side: str
    view_joints: dict
    press_quaternion_xyzw: tuple
    tip_in_palm_m: tuple
    calibration_id: str
    elbow_joint: str
    minimum_elbow_bend_rad: float
    lateral_offset_m: float = 0.0
    search_joints: tuple = ()

    def validate(self):
        if self.side not in {"left", "right"} or not self.calibration_id:
            raise ValueError("arm profile needs a side and calibration identity")
        required = {f"{self.side}_joint{i}" for i in range(1, 8)}
        if self.elbow_joint not in required:
            raise ValueError("elbow joint must belong to this arm")
        positive_number(self.minimum_elbow_bend_rad, "minimum_elbow_bend_rad")
        for pose in (self.view_joints, *self.search_joints):
            if set(pose) != required:
                raise ValueError("viewing posture must name exactly the arm joints")
            as_vector(pose.values(), 7)
            if abs(pose[self.elbow_joint]) < self.minimum_elbow_bend_rad:
                raise ValueError("viewing posture does not bend the elbow enough")
        rotate_vector(self.tip_in_palm_m, self.press_quaternion_xyzw)
        as_vector((self.lateral_offset_m,), 1)


@dataclass(frozen=True)
class ElevatorSettings:
    arms: tuple
    panel_id: str
    # Physical press point relative to label-box center, in box widths/heights.
    press_offsets: dict
    viewing_carriage_m: float
    panel_standoff_m: float
    prepress_gap_m: float = 0.04
    approach_step_m: float = 0.04
    approach_budget_m: float = 0.4
    retract_gap_m: float = 0.08
    stroke_m: float = 0.01
    dwell_s: float = 0.25
    segment_s: float = 3.0
    position_tolerance_m: float = 0.015
    max_geometry_uncertainty_m: float = 0.03
    max_observation_age_s: float = 5.0
    min_score: float = 0.6
    search_turns_rad: tuple = ()
    max_search_rotation_rad: float = math.pi

    def validate(self):
        if not self.arms or len({p.side for p in self.arms}) != len(self.arms) or not self.panel_id:
            raise ValueError("specify unique arm profiles and the panel identity")
        for arm in self.arms:
            arm.validate()
        for label, offset in self.press_offsets.items():
            if not isinstance(label, str) or not label:
                raise ValueError("panel offset labels must be exact nonempty strings")
            as_vector(offset, 2)
        as_vector((self.viewing_carriage_m,), 1)
        for name in ("panel_standoff_m", "prepress_gap_m", "approach_step_m", "approach_budget_m",
                     "retract_gap_m", "stroke_m", "dwell_s", "segment_s", "position_tolerance_m",
                     "max_geometry_uncertainty_m", "max_observation_age_s", "max_search_rotation_rad"):
            positive_number(getattr(self, name), name)
        if self.stroke_m > 0.03 or self.dwell_s > 2 or self.segment_s > 29.9 or not 0 < self.min_score <= 1:
            raise ValueError("press settings exceed supported bounds")
        if self.prepress_gap_m <= self.max_geometry_uncertainty_m or self.retract_gap_m <= self.prepress_gap_m:
            raise ValueError("press and retract gaps must exceed measurement uncertainty")
        as_vector(self.search_turns_rad, len(self.search_turns_rad))
        if sum(abs(x) for x in self.search_turns_rad) > self.max_search_rotation_rad:
            raise ValueError("search turns exceed their total angle budget")


@dataclass(frozen=True)
class ButtonObservation:
    label: str
    panel_id: str
    camera: str
    observation_id: str
    capture_us: int
    position: tuple
    normal: tuple
    uncertainty_m: float
    image_error: float
    scene_pose: tuple
    score: float


@dataclass(frozen=True)
class ArmSelection:
    side: str | None
    outcome: str
    candidates: tuple
    observation: ButtonObservation | None = None
    carriage_target_m: float | None = None


class Elevator:
    def __init__(self, context, settings, *, cancelled=None):
        settings.validate()
        self.context, self.settings = context, settings
        self.base = Base(context, cancelled=cancelled)
        self.evo = Evo(context)
        self.profiles = {p.side: p for p in settings.arms}
        self.evidence = []
        self._selected = None
        self._contact = None
        self._last_stop_us = 0
        tools = {t["name"] for t in self.base.capabilities.get("tools", [])}
        if "evo_follow_path" not in tools:
            raise PrimitiveError("checked Cartesian paths are unavailable")

    def _require_button_detector(self):
        if not self.base.capabilities.get("scene", {}).get("button_detection"):
            raise PrimitiveError("button detector is not configured")

    def _run(self, tool, **args):
        self.base.check_cancel()
        result = self.evo.execute(tool, cancelled=self.base.cancelled, **args)
        self._last_stop_us = time.time_ns()//1000
        self.evidence.append({"tool": tool, "action_id": result["action_id"],
                              "physical_stop_verified": result["physical_stop_verified"]})
        return result

    def _state(self):
        state = self.context.value("evo_status")
        if not state.get("feedback_fresh") or state.get("motion_blocked"):
            raise PrimitiveError("measured robot state is unavailable", self.evidence)
        return state["state"]

    def _profile(self, side):
        if side not in self.profiles:
            raise ValueError("requested arm has no configured profile")
        return self.profiles[side]

    def _palm(self, side, joints=None):
        args = {"links": [side+"_palm"]}
        if joints is not None:
            args["joints"] = joints
        pose = self.context.value("evo_fk", **args)["poses"][side+"_palm"]
        as_vector(pose["position"], 3)
        rotate_vector((0, 0, 0), pose["quaternion_xyzw"])
        return pose

    def _tip(self, side, joints=None):
        pose = self._palm(side, joints)
        return as_vector(pose["position"], 3) + rotate_vector(self._profile(side).tip_in_palm_m, pose["quaternion_xyzw"])

    def _pose_for_tip(self, side, tip):
        profile = self._profile(side)
        offset = rotate_vector(profile.tip_in_palm_m, profile.press_quaternion_xyzw)
        return {"position": (as_vector(tip, 3) - offset).tolist(),
                "quaternion_xyzw": list(profile.press_quaternion_xyzw)}

    def _path(self, side, tip, *, duration_s=None):
        tip_vec = as_vector(tip, 3)
        pose = self._pose_for_tip(side, tip_vec)
        self._run("evo_follow_path", frame="base_link", waypoints=[{
            "duration_s": duration_s or self.settings.segment_s, side: pose}])
        measured = self._tip(side)
        if float(np.linalg.norm(measured - tip_vec)) > self.settings.position_tolerance_m:
            raise PrimitiveError("pressing tip did not reach the measured target", self.evidence)
        return measured

    def stow_arms(self):
        if self._contact is not None:
            raise PrimitiveError("retract before changing the travel posture", self.evidence)
        travel = dict(self.base.settings["travel_joints"])
        arm_targets = {k: v for k, v in travel.items() if k.startswith(("left_joint", "right_joint"))}
        if arm_targets:
            self._run("evo_move_joints", targets=arm_targets)
        if "hip_pitch_joint" in travel:
            self._run("evo_move_hip", pitch_rad=travel["hip_pitch_joint"])
        if "carriage_joint" in travel:
            self._run("evo_move_carriage", position_m=travel["carriage_joint"])
        if "neck_yaw_joint" in travel or "neck_pitch_joint" in travel:
            positions = self._state()["positions"]
            self._run(
                "evo_move_neck",
                yaw_rad=travel.get("neck_yaw_joint", positions["neck_yaw_joint"]),
                pitch_rad=travel.get("neck_pitch_joint", positions["neck_pitch_joint"]),
            )
        for side in ("left", "right"):
            finger = f"{side}_finger_joint1"
            if finger in travel:
                self._run("evo_gripper", side=side, position_rad=travel[finger])
        measured = self._state()["positions"]
        for joint, target in travel.items():
            if abs(measured[joint]-target) > self.base.capabilities["joint_limits"][joint]["tolerance"]:
                raise PrimitiveError("travel posture was not reached", self.evidence)
        self._selected = None
        return PrimitiveResult("stow_arms", "succeeded", tuple(self.evidence))

    def orient_base_to_panel(self, panel_hint=None):
        if self._contact is not None:
            raise PrimitiveError("retract the arm before a base turn", self.evidence)
        self.stow_arms()
        if panel_hint is not None:
            # A caller may supply a known bearing for coarse acquisition. It is
            # only a rotation request; the runtime still checks the swept path.
            self.base.rotate_base(float(as_vector((panel_hint,), 1)[0]))
        turns = iter(self.settings.search_turns_rad)
        while self.base.observe_scene().get("panel") is None:
            try:
                angle = next(turns)
            except StopIteration:
                raise PrimitiveError("panel not found within the configured base search", self.evidence) from None
            self.base.rotate_base(angle)
        return self.base.align_base_angle()

    def prepare_button_view(self, arms=None):
        if self._contact is not None:
            raise PrimitiveError("retract before changing the viewing posture", self.evidence)
        sides = tuple(arms or self.profiles)
        if not sides or any(s not in self.profiles for s in sides):
            raise ValueError("unknown viewing arm")
        self._run("evo_move_carriage", position_m=self.settings.viewing_carriage_m)
        for side in sides:
            profile = self._profile(side)
            self._run("evo_move_joints", targets=dict(profile.view_joints))
            self._verify_view(side, profile.view_joints)
        return PrimitiveResult("prepare_button_view", "succeeded", tuple(self.evidence))

    def _verify_view(self, side, targets):
        state = self._state()["positions"]
        profile = self._profile(side)
        if abs(state[profile.elbow_joint]) < profile.minimum_elbow_bend_rad:
            raise PrimitiveError("measured elbow is not in a viewing posture", self.evidence)
        for joint, value in targets.items():
            if abs(state[joint]-value) > self.base.capabilities["joint_limits"][joint]["tolerance"]:
                raise PrimitiveError("viewing posture not reached", self.evidence)

    def _fresh_button(self, button):
        self.base.check_cancel()
        if button.panel_id != self.settings.panel_id or not 0 <= time.time()-button.capture_us/1e6 <= self.settings.max_observation_age_s:
            raise PrimitiveError("button observation is stale or belongs to another panel", self.evidence)
        if button.capture_us <= self._last_stop_us:
            raise PrimitiveError("button capture predates the last motion", self.evidence)
        scene = self.base.observe_scene()
        a, b = as_vector(button.scene_pose, 3), as_vector(scene["pose"], 3)
        if float(np.linalg.norm(a[:2] - b[:2])) > self.settings.position_tolerance_m or abs(math.atan2(math.sin(a[2]-b[2]), math.cos(a[2]-b[2]))) > self.base.settings["angle_tolerance_rad"]:
            raise PrimitiveError("base moved after button observation", self.evidence)

    def observe_button(self, label, side):
        self._require_button_detector()
        profile = self._profile(side)
        if label not in self.settings.press_offsets:
            raise PrimitiveError("the panel has no calibrated press offset for this label")
        self.base.check_cancel()
        observation = self.context.value("rax_detect_buttons", camera=side+"_arm", score_threshold=self.settings.min_score)
        self.base.check_cancel()
        camera = observation.get("cameras", {}).get(side+"_arm", {})
        stamp = camera.get("capture_us")
        if type(stamp) is not int or stamp <= self._last_stop_us or not 0 <= time.time()-stamp/1e6 <= self.settings.max_observation_age_s:
            raise PrimitiveError("detector did not return a fresh post-motion wrist capture", self.evidence)
        if camera.get("geometry_validated") is not True:
            raise PrimitiveError("wrist-camera calibration is unavailable", self.evidence)
        scene = observation.get("scene", {})
        if scene.get("frame") != "base_link" or abs(scene.get("capture_us", 0)-stamp)/1e6 > self.base.settings["max_skew_s"]:
            raise PrimitiveError("button and point cloud are not from the same robot state", self.evidence)
        plane = scene.get("panel")
        if not plane:
            raise PrimitiveError("panel plane is unavailable", self.evidence)
        uncertainty = plane["uncertainty_m"]
        if not 0 < uncertainty <= self.settings.max_geometry_uncertainty_m:
            raise PrimitiveError("panel geometry is too uncertain", self.evidence)
        candidates = [d for d in observation.get("detections", []) if d.get("text") == label
                      and d.get("text_readable") is True and d.get("score", 0) >= self.settings.min_score]
        if len(candidates) != 1:
            return None  # Missing and ambiguous labels never become press targets.
        detection = candidates[0]
        x0, y0, x1, y1 = as_vector(detection["box"], 4).tolist()
        width, height = camera["width"], camera["height"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise PrimitiveError("invalid detected label box", self.evidence)
        du, dv = self.settings.press_offsets[label]
        pixel = ((x0+x1)/2+du*(x1-x0), (y0+y1)/2+dv*(y1-y0))
        ray = self.context.value("rax_camera_ray", observation_id=observation["observation_id"], camera=side+"_arm", pixel=list(pixel))
        if ray.get("frame") != "base_link" or ray.get("capture_us") != stamp:
            raise PrimitiveError("ray does not identify the detected capture", self.evidence)
        origin, direction, normal = as_vector(ray["origin"], 3), unit_vector(ray["direction"], 3), unit_vector(plane["normal"], 3)
        denominator = float(np.dot(direction, normal))
        if denominator < 0.2:
            raise PrimitiveError("wrist view is too oblique to the panel", self.evidence)
        distance = float(np.dot(as_vector(plane["point"], 3) - origin, normal)) / denominator
        if distance <= 0:
            raise PrimitiveError("button plane is behind the wrist camera", self.evidence)
        point = origin + direction * distance
        surface = ray.get("surface", {})
        if surface.get("capture_us") != scene["capture_us"] or surface.get("support_points", 0) < 6:
            raise PrimitiveError("press pixel has no synchronized local depth support", self.evidence)
        if float(np.linalg.norm(as_vector(surface["position"], 3) - point)) > self.settings.position_tolerance_m:
            raise PrimitiveError("local depth and the panel projection disagree", self.evidence)
        point_tuple = tuple(point.tolist())
        normal_tuple = tuple(normal.tolist())
        scene_pose_tuple = tuple(as_vector(scene["pose"], 3).tolist())
        button = ButtonObservation(label, self.settings.panel_id, side+"_arm", observation["observation_id"], stamp,
                                   point_tuple, normal_tuple, uncertainty, math.hypot(pixel[0]/width-.5, pixel[1]/height-.5),
                                   scene_pose_tuple, detection["score"])
        self.evidence.append({"observation_id": button.observation_id, "camera": button.camera,
                              "label": label, "calibration_id": profile.calibration_id, "point": point_tuple})
        return button

    def search_button(self, label, arm="auto"):
        self._require_button_detector()
        sides = tuple(self.profiles) if arm == "auto" else (self._profile(arm).side,)
        if label not in self.settings.press_offsets:
            raise PrimitiveError("unknown panel press offset")
        self.prepare_button_view(sides)
        turns = iter(self.settings.search_turns_rad)
        while True:
            stations = max((len(self.profiles[s].search_joints) for s in sides), default=0)
            for index in range(stations+1):
                # Finish all arm motion before taking either capture.
                for side in sides:
                    profile = self.profiles[side]
                    if index:
                        if index > len(profile.search_joints):
                            continue
                        posture = profile.search_joints[index-1]
                        self._run("evo_move_joints", targets=dict(posture))
                        self._verify_view(side, posture)
                found = []
                for side in sides:
                    button = self.observe_button(label, side)
                    if button is not None:
                        found.append(button)
                if found:
                    return tuple(found)
            try:
                angle = next(turns)
            except StopIteration:
                raise PrimitiveError("button not found within the configured viewing search", self.evidence) from None
            self.stow_arms()
            self.base.rotate_base(angle)
            self.prepare_button_view(sides)

    def _carriage_target(self, button, side):
        state = self._state()["positions"]
        current = state["carriage_joint"]
        tip = self._tip(side)
        limits = self.base.capabilities["model"]["limits"]["carriage_joint"]
        probe = 0.005 if current+0.005 <= limits["upper"] else -0.005
        shifted = self._tip(side, {"carriage_joint": current+probe})
        derivative = (shifted[2]-tip[2])/probe
        if abs(derivative) < 0.5:
            raise PrimitiveError("carriage height direction is not established", self.evidence)
        target = current+(button.position[2]-tip[2])/derivative
        if not limits["lower"] <= target <= limits["upper"]:
            raise PrimitiveError("button is outside carriage travel", self.evidence)
        return target

    def select_press_arm(self, observations, preference="auto"):
        if preference != "auto":
            self._profile(preference)
        candidates, feasible = [], []
        for side in self.profiles:
            if preference not in ("auto", side):
                continue
            button = next((b for b in observations if b.camera == side+"_arm"), None)
            if button is None:
                candidates.append({"side": side, "feasible": False, "reason": "no readable wrist detection"})
                continue
            try:
                self._fresh_button(button)
                carriage = self._carriage_target(button, side)
                pos = as_vector(button.position, 3)
                normal = as_vector(button.normal, 3)
                pre = pos - normal * self.settings.prepress_gap_m
                tip_targets = (
                    pre,
                    pos + normal * self.settings.stroke_m,
                    pos - normal * self.settings.retract_gap_m,
                )
                preview = self.context.value(
                    "evo_preview", include_trajectory=True,
                    action={"kind": "follow_path", "frame": "base_link",
                            "waypoints": [{"duration_s": self.settings.segment_s,
                                           side: self._pose_for_tip(side, tip), "carriage_position_m": carriage}
                                          for tip in tip_targets]},
                )
                if preview.get("valid") is not True:
                    raise PrimitiveError("approach preview refused")
                points = preview.get("plan", {}).get("points", [])
                joints = [p.get("positions", {}) for p in points]
                limits = self.base.capabilities["model"]["limits"]
                margins = [min(q-limits[n]["lower"], limits[n]["upper"]-q) for sample in joints for n, q in sample.items()
                           if n.startswith(side+"_joint") and n in limits]
                if not margins or min(margins) <= 0:
                    raise PrimitiveError("joint-limit margin is unavailable")
                travel = float(np.linalg.norm(self._tip(side) - pre))
                candidate = {"side": side, "feasible": True, "joint_margin_rad": min(margins),
                             "tip_travel_m": travel, "image_error": button.image_error,
                             "carriage_target_m": carriage}
                candidates.append(candidate)
                feasible.append(((travel, -min(margins), button.image_error, side), button, carriage))
            except (ValueError, RuntimeError) as error:
                candidates.append({"side": side, "feasible": False, "reason": str(error)})
        if not feasible:
            return ArmSelection(None, "reposition_required", tuple(candidates))
        _, button, carriage = min(feasible, key=lambda x: x[0])
        side = button.camera.removesuffix("_arm")
        return ArmSelection(side, "selected", tuple(candidates), button, carriage)

    def _look(self, label, side):
        button = self.observe_button(label, side)
        if button is None:
            raise PrimitiveError("selected button was lost or became ambiguous", self.evidence)
        return button

    def prepare_press_arm(self, selection):
        if selection.side is None:
            raise PrimitiveError("no arm has a feasible approach", selection.candidates)
        if self._contact is not None:
            raise PrimitiveError("retract before selecting another arm", self.evidence)
        side = selection.side
        # Previews can take time. Acquire a new image before movement.
        button = self._look(selection.observation.label, side)
        if math.dist(button.position, selection.observation.position) > button.uncertainty_m+self.settings.position_tolerance_m:
            raise PrimitiveError("button changed after arm selection", self.evidence)
        self._fresh_button(button)
        # Allow for the full tip sweep when the palm changes orientation.
        tip = self._tip(side)
        tip_in_palm = as_vector(self._profile(side).tip_in_palm_m, 3)
        if (
            float(np.dot(as_vector(button.position, 3) - tip, as_vector(button.normal, 3)))
            <= self.settings.prepress_gap_m + button.uncertainty_m + 2 * float(np.linalg.norm(tip_in_palm))
        ):
            raise PrimitiveError("insufficient gap for press-posture preparation", self.evidence)
        self._path(side, tip)
        self._selected = side
        return self._look(button.label, side)

    def align_carriage_height(self, label, side):
        if self._contact is not None:
            raise PrimitiveError("retract before moving the carriage", self.evidence)
        for _ in range(8):
            button = self._look(label, side)
            if abs(button.position[2]-self._tip(side)[2]) <= self.settings.position_tolerance_m:
                return button
            target = self._carriage_target(button, side)
            current = self._state()["positions"]["carriage_joint"]
            target = current+max(-0.15, min(0.15, target-current))
            self._run("evo_move_carriage", position_m=target)
        raise PrimitiveError("carriage height did not converge", self.evidence)

    def align_arm_to_button(self, label, side):
        button = self.align_carriage_height(label, side)
        tip = self._tip(side)
        pos, normal = as_vector(button.position, 3), as_vector(button.normal, 3)
        gap = float(np.dot(pos - tip, normal))
        if gap <= self.settings.prepress_gap_m+button.uncertainty_m:
            raise PrimitiveError("insufficient gap for aim correction", self.evidence)
        target = pos - normal * gap
        self._path(side, target)
        return self._look(label, side)

    def approach_button(self, label, side, standoff_m=None):
        if self._selected != side:
            raise PrimitiveError("prepare the selected arm before approach")
        gap_target = self.settings.prepress_gap_m if standoff_m is None else positive_number(standoff_m, "standoff_m")
        travelled = 0.0
        for _ in range(40):
            button = self._look(label, side)
            tip = self._tip(side)
            pos, normal = as_vector(button.position, 3), as_vector(button.normal, 3)
            delta = pos - tip
            gap = float(np.dot(delta, normal))
            if gap < gap_target-button.uncertainty_m:
                raise PrimitiveError("arm is closer to the panel than the approach target", self.evidence)
            lateral = delta - normal * gap
            if float(np.linalg.norm(lateral)) > self.settings.position_tolerance_m:
                self.align_arm_to_button(label, side)
                continue
            # Target gap includes uncertainty. No minimum inward step can overshoot it.
            remaining = gap-gap_target-button.uncertainty_m
            if remaining <= self.settings.position_tolerance_m:
                self._contact = {"side": side, "label": label, "point": button.position,
                                 "normal": button.normal, "pose": button.scene_pose,
                                 "carriage": self._state()["positions"]["carriage_joint"], "stage": "prepress"}
                return button
            step = min(self.settings.approach_step_m, remaining)
            if travelled+step > self.settings.approach_budget_m:
                raise PrimitiveError("arm approach travel budget exceeded", self.evidence)
            before = tip
            # Preserve a retraction reference if an inward action fails part way.
            self._contact = {"side": side, "label": label, "point": button.position,
                             "normal": button.normal, "pose": button.scene_pose,
                             "carriage": self._state()["positions"]["carriage_joint"], "stage": "approaching"}
            self._path(side, tip + normal * step)
            travelled += float(np.linalg.norm(before - self._tip(side)))
        raise PrimitiveError("button approach did not converge", self.evidence)

    def _contact_state(self, side):
        contact = self._contact
        if contact is None or contact["side"] != side:
            raise PrimitiveError("no verified approach exists for this arm")
        state = self._state()
        pose = as_vector(self.base.observe_scene()["pose"], 3)
        contact_pose = as_vector(contact["pose"], 3)
        if float(np.linalg.norm(pose[:2] - contact_pose[:2])) > self.settings.position_tolerance_m or abs(math.atan2(math.sin(pose[2]-contact_pose[2]), math.cos(pose[2]-contact_pose[2]))) > self.base.settings["angle_tolerance_rad"]:
            raise PrimitiveError("base moved during contact stage", self.evidence)
        if abs(state["positions"]["carriage_joint"]-contact["carriage"]) > self.settings.position_tolerance_m:
            raise PrimitiveError("carriage moved during contact stage", self.evidence)
        return contact

    def press_button(self, label, side, *, stroke_m=None, dwell_s=None, allow_repeat=False):
        contact = self._contact_state(side)
        allowed_stages = ("prepress", "press_attempted") if allow_repeat else ("prepress",)
        if contact["label"] != label or contact["stage"] not in allowed_stages:
            raise PrimitiveError("press must follow a fresh approach and cannot be repeated automatically")
        stroke = self.settings.stroke_m if stroke_m is None else positive_number(stroke_m, "stroke_m")
        dwell = self.settings.dwell_s if dwell_s is None else positive_number(dwell_s, "dwell_s")
        if stroke > self.settings.stroke_m or dwell > self.settings.dwell_s:
            raise ValueError("press exceeds configured stroke or dwell")
        button = self._look(label, side)
        self._fresh_button(button)
        if math.dist(button.position, contact["point"]) > button.uncertainty_m+self.settings.position_tolerance_m:
            raise PrimitiveError("button geometry changed before pressing")
        # The requested stroke is beyond the measured button surface. The total
        # movement also includes the verified positive approach gap.
        target = as_vector(button.position, 3) + as_vector(button.normal, 3) * stroke
        contact["stage"] = "press_attempted"  # Never retry after an uncertain action.
        self._path(side, target)
        until = time.monotonic()+dwell
        while time.monotonic() < until:
            self.base.check_cancel()
            self._contact_state(side)
            time.sleep(min(0.05, max(0, until-time.monotonic())))
        return PrimitiveResult("press_button", "stroke_complete_unconfirmed", tuple(self.evidence))

    def retract_arm(self, side, clearance_m=None):
        contact = self._contact_state(side)
        gap = self.settings.retract_gap_m if clearance_m is None else positive_number(clearance_m, "clearance_m")
        if gap < self.settings.retract_gap_m:
            raise ValueError("retraction cannot reduce the configured clearance")
        tip = self._tip(side)
        contact_normal = as_vector(contact["normal"], 3)
        current_gap = float(np.dot(as_vector(contact["point"], 3) - tip, contact_normal))
        target = tip - contact_normal * max(0.0, gap - current_gap)
        self._path(side, target)
        self._contact = None
        return PrimitiveResult("retract_arm", "succeeded", tuple(self.evidence), {"clearance_m": gap})

    def verify_button_activation(self, label, side):
        # The shipped detector has no activation field. Preserve this explicit
        # outcome until a measured light-state or elevator signal is integrated.
        button = self.observe_button(label, side)
        return PrimitiveResult("verify_button_activation", "unknown", tuple(self.evidence),
                               {"button_visible": button is not None})

    def press_elevator_button(self, label, arm="auto", *, panel_bearing_rad=None):
        self._require_button_detector()
        if label not in self.settings.press_offsets:
            raise PrimitiveError("unknown calibrated press point")
        self.orient_base_to_panel(panel_bearing_rad)
        self.base.align_base_distance(self.settings.panel_standoff_m)
        observations = self.search_button(label, arm)
        selection = self.select_press_arm(observations, arm)
        if selection.side is None:
            raise PrimitiveError("base or arm repositioning is required", selection.candidates)
        side = selection.side
        # Lateral base adjustment requires compact arms, then fresh wrist search.
        offset = self.profiles[side].lateral_offset_m
        scene, _, point, normal = self.base.target()
        tangent = np.array([-normal[1], normal[0], 0.0], dtype=np.float64)
        desired = float(np.dot(as_vector(selection.observation.position, 3), tangent)) - offset
        if abs(desired) > self.base.settings["position_tolerance_m"]:
            self.stow_arms()
            self.base.translate_base(desired * float(tangent[0]), desired * float(tangent[1]))
            observations = self.search_button(label, side)
            selection = self.select_press_arm(observations, side)
        self.prepare_press_arm(selection)
        self.align_arm_to_button(label, side)
        self.approach_button(label, side)
        self.press_button(label, side)
        self.retract_arm(side)
        activation = self.verify_button_activation(label, side)
        self.stow_arms()
        return PrimitiveResult("press_elevator_button", "stroke_complete_unconfirmed",
                               tuple(self.evidence+self.base.evidence), {"arm": side, "activation": activation.outcome})

    def observe_doorway(self):
        return self.base.observe_scene().get("doorway")

    def wait_for_door_open(self, doorway_id=None, timeout_s=30):
        return self.base.wait_for_door_open(doorway_id, timeout_s)

    def align_to_doorway(self, doorway_id=None, *, staging_gap_m):
        self.stow_arms()
        return self.base.align_to_doorway(doorway_id, staging_gap_m=staging_gap_m)

    def _traverse(self, direction, doorway_id, goal_depth_m):
        if self._contact is not None:
            raise PrimitiveError("retract before navigation")
        positive_number(goal_depth_m, "goal_depth_m")
        extent = self.base.settings["footprint"][0]+self.base.settings["margin_m"]
        if goal_depth_m <= extent:
            raise ValueError("goal must put the complete robot beyond the doorway")
        self.stow_arms()
        door = self.base.wait_for_door_open(doorway_id)
        door = self.base.align_to_doorway(door["id"], staging_gap_m=extent+0.15)
        _, door, center, normal = self.base.target("doorway", door["id"])
        goal = center + normal * goal_depth_m
        result = self.base.translate_base(float(goal[0]), float(goal[1]), doorway_id=door["id"])
        if result.measured.get("crossing_state") != "after":
            raise PrimitiveError("full robot clearance of the threshold is unconfirmed", self.base.evidence)
        return PrimitiveResult("navigate_"+direction+"_elevator", "succeeded",
                               tuple(self.evidence+self.base.evidence),
                               {"location": "inside" if direction == "into" else "outside", **result.measured})

    def navigate_into_elevator(self, doorway_id=None, *, goal_depth_m):
        return self._traverse("into", doorway_id, goal_depth_m)

    def navigate_out_of_elevator(self, doorway_id=None, *, goal_depth_m):
        return self._traverse("out_of", doorway_id, goal_depth_m)
