"""Filter Evo tools and validate joint targets against the station profile."""
import copy

from .client import EvoRefused
from .contract import BY_NAME, MOTION, OPTIONAL_CAPABILITY_TOOLS, slim_tool_schema


class StationProfile:
    def __init__(self, options, *, include_depth=True):
        self._fixed_sim_joints = options.fixed_sim_joints
        self._joint_bounds = options.joint_bounds
        self._include_depth = bool(include_depth)
        self._allowed_actions = None
        self.schemas = dict(BY_NAME)
        self._scene_configured = None
        self._sam_configured = None

    def check(self, name, arguments):
        self._check_allowed_actions(name, arguments)
        self._check_fixed_sim_joints(name, arguments)
        self._check_joint_bounds(name, arguments)

    def _tool_allowed(self, name):
        if not self._include_depth and name == "evo_pixel_to_position":
            return False
        if self._allowed_actions is not None:
            if name in MOTION and name.removeprefix("evo_") not in self._allowed_actions:
                return False
            if name == "rax_move_base" and "drive" not in self._allowed_actions:
                return False
        if self._scene_configured is False and name in (
            "rax_scene", "rax_base_preview", "rax_move_base", "rax_detect_buttons", "rax_camera_ray"
        ):
            return False
        if self._sam_configured is False and name.startswith("evo_sam_"):
            return False
        return True

    def tools(self):
        schema_actions = frozenset(name.removeprefix("evo_") for name in self.schemas if name in MOTION)
        allowed = schema_actions if self._allowed_actions is None else (self._allowed_actions & schema_actions)
        return [
            slim_tool_schema(tool, allowed_actions=allowed)
            for tool in self.schemas.values()
            if self._tool_allowed(tool["name"])
        ]

    def full_tools(self):
        return [copy.deepcopy(tool) for tool in self.schemas.values() if self._tool_allowed(tool["name"])]

    def _check_fixed_sim_joints(self, name, arguments):
        if not self._fixed_sim_joints:
            return
        if name == "evo_preview":
            action = arguments.get("action")
            if isinstance(action, dict) and isinstance(action.get("kind"), str):
                self._check_fixed_sim_joints("evo_" + action["kind"], action)
            return
        blocked = set()
        if name == "evo_move_carriage" and "carriage_joint" in self._fixed_sim_joints:
            blocked.add("carriage_joint")
        elif name in ("evo_gripper", "evo_set_grip"):
            side = arguments.get("side")
            sides = ("left", "right") if side == "both" else (side,)
            blocked |= {f"{s}_finger_joint1" for s in sides} & self._fixed_sim_joints
        elif name == "evo_move_neck":
            blocked |= {"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints
        elif name in ("evo_drive", "rax_move_base"):
            blocked |= {"drivetrain", "base"} & self._fixed_sim_joints
        elif name in ("evo_move_body", "evo_move_joints"):
            targets = arguments.get("targets")
            if isinstance(targets, dict):
                blocked |= set(targets) & self._fixed_sim_joints
        elif name in ("evo_probe_surface", "evo_normal_slide"):
            side = arguments.get("side")
            if side in ("left", "right"):
                blocked |= {f"{side}_joint{i}" for i in range(1, 8)} & self._fixed_sim_joints
        elif name == "evo_move_eef":
            for side in ("left", "right"):
                if arguments.get(side) is not None:
                    blocked |= {f"{side}_joint{i}" for i in range(1, 8)} & self._fixed_sim_joints
        elif name in ("evo_follow_path", "evo_move_pair"):
            if name == "evo_move_pair":
                blocked |= {f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)} & self._fixed_sim_joints
            for wp in arguments.get("waypoints") or ():
                if not isinstance(wp, dict):
                    continue
                if name == "evo_follow_path":
                    for side in ("left", "right"):
                        if wp.get(side) is not None:
                            blocked |= {f"{side}_joint{i}" for i in range(1, 8)} & self._fixed_sim_joints
                if "carriage_position_m" in wp and "carriage_joint" in self._fixed_sim_joints:
                    blocked.add("carriage_joint")
                if "neck_yaw_pitch_rad" in wp and ({"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints):
                    blocked |= {"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints
        if blocked:
            names = ", ".join(sorted(blocked))
            raise EvoRefused(
                f"{names} configured as fixed/simulated on this station "
                "(backend_options.fixed_sim_joints); do not command simulated joints"
            )

    def _check_joint_bounds(self, name, arguments):
        if not self._joint_bounds:
            return
        if name == "evo_preview":
            action = arguments.get("action")
            if isinstance(action, dict) and isinstance(action.get("kind"), str):
                self._check_joint_bounds("evo_" + action["kind"], action)
            return
        commanded = {}
        if name in ("evo_move_body", "evo_move_joints"):
            targets = arguments.get("targets")
            if isinstance(targets, dict):
                commanded.update(targets)
        elif name == "evo_move_carriage" and "position_m" in arguments:
            commanded["carriage_joint"] = arguments["position_m"]
        elif name == "evo_move_neck":
            if "yaw_rad" in arguments:
                commanded["neck_yaw_joint"] = arguments["yaw_rad"]
            if "pitch_rad" in arguments:
                commanded["neck_pitch_joint"] = arguments["pitch_rad"]
        elif name in ("evo_gripper", "evo_set_grip"):
            side = arguments.get("side")
            sides = ("left", "right") if side == "both" else (side,) if side in ("left", "right") else ()
            for s in sides:
                commanded[f"{s}_finger_joint1"] = arguments["position_rad"]
        elif name in ("evo_follow_path", "evo_move_pair"):
            for wp in arguments.get("waypoints") or ():
                if not isinstance(wp, dict):
                    continue
                if "carriage_position_m" in wp:
                    commanded["carriage_joint"] = wp["carriage_position_m"]
                if "neck_yaw_pitch_rad" in wp and len(wp["neck_yaw_pitch_rad"]) == 2:
                    commanded["neck_yaw_joint"] = wp["neck_yaw_pitch_rad"][0]
                    commanded["neck_pitch_joint"] = wp["neck_yaw_pitch_rad"][1]
                for joint, val in list(commanded.items()):
                    if joint in self._joint_bounds:
                        lo, hi = self._joint_bounds[joint]
                        if not lo <= float(val) <= hi:
                            raise EvoRefused(
                                f"{joint}={float(val):+.4f} exceeds configured backend_options.joint_bounds [{lo:+.4f}, {hi:+.4f}]"
                            )
                commanded.clear()
            return
        violations = []
        for joint, val in sorted(commanded.items()):
            if joint in self._joint_bounds:
                lo, hi = self._joint_bounds[joint]
                if not lo <= float(val) <= hi:
                    violations.append(f"{joint}={float(val):+.4f} outside [{lo:+.4f}, {hi:+.4f}]")
        if violations:
            raise EvoRefused(
                "target exceeds configured backend_options.joint_bounds: " + "; ".join(violations)
            )

    def merge_ik_joint_bounds(self, arguments):
        """Intersect caller ``evo_ik``/``evo_move_eef`` ``joint_bounds`` with active-arm station bounds."""
        caller = arguments.get("joint_bounds")
        if not self._joint_bounds:
            return caller
        active_sides = tuple(side for side in ("left", "right") if arguments.get(side) is not None)
        active_joints = {f"{side}_joint{i}" for side in active_sides for i in range(1, 8)} if active_sides else None
        merged = {
            k: [lo, hi]
            for k, (lo, hi) in self._joint_bounds.items()
            if active_joints is None or k in active_joints
        }
        if isinstance(caller, dict):
            for joint, bounds in caller.items():
                lo, hi = float(bounds[0]), float(bounds[1])
                if joint in self._joint_bounds:
                    slo, shi = self._joint_bounds[joint]
                    lo = max(lo, slo)
                    hi = min(hi, shi)
                    if not lo < hi:
                        raise EvoRefused(
                            f"{joint} joint_bounds intersection with station bounds is empty"
                        )
                merged[joint] = [lo, hi]
        return merged or None

    def _check_allowed_actions(self, name, arguments):
        if name == "evo_preview" and self._allowed_actions is not None:
            action = arguments.get("action")
            kind = action.get("kind") if isinstance(action, dict) else None
            if isinstance(kind, str) and kind not in self._allowed_actions:
                raise EvoRefused(
                    f"action {kind!r} is not permitted by this station profile "
                    f"(allowed_actions={sorted(self._allowed_actions)})"
                )
            return
        if not self._tool_allowed(name):
            if not self._include_depth and name == "evo_pixel_to_position":
                raise EvoRefused("evo_pixel_to_position is disabled in the rgb-only observation profile")
            if self._allowed_actions is not None and (
                name in MOTION or name == "rax_move_base"
            ):
                raise EvoRefused(
                    f"{name} is not permitted by this station profile "
                    f"(allowed_actions={sorted(self._allowed_actions)})"
                )
            raise EvoRefused(f"{name} is not configured on this station profile")

    def apply_capabilities(self, value):
        schemas = {name: tool for name, tool in BY_NAME.items() if name not in OPTIONAL_CAPABILITY_TOOLS}
        for tool in value.get("tools", ()):
            if isinstance(tool, str):
                tool = BY_NAME.get(tool)
            if (isinstance(tool, dict) and tool.get("name") in OPTIONAL_CAPABILITY_TOOLS
                    and tool.get("inputSchema", {}).get("type") == "object"):
                schemas[tool["name"]] = copy.deepcopy(tool)
        self.schemas = schemas
        allowed = value.get("allowed_actions")
        if isinstance(allowed, list) and all(isinstance(a, str) for a in allowed):
            self._allowed_actions = frozenset(allowed)
        elif "allowed_actions" in value and allowed is None:
            self._allowed_actions = None
        for attr, key in (
            ("_scene_configured", "scene"),
            ("_sam_configured", "sam"),
        ):
            section = value.get(key)
            if isinstance(section, dict) and isinstance(section.get("configured"), bool):
                setattr(self, attr, section["configured"])
        value["tools"] = [{"name": t["name"], "description": t.get("description", t["name"])} for t in self.tools()]
        if self._fixed_sim_joints:
            value["fixed_sim_joints"] = sorted(self._fixed_sim_joints)
        model_bounds = (value.get("model") or {}).get("joint_bounds")
        if isinstance(model_bounds, dict) and model_bounds:
            merged = dict(self._joint_bounds)
            for joint, limits in model_bounds.items():
                if (
                    isinstance(joint, str)
                    and isinstance(limits, (list, tuple))
                    and len(limits) == 2
                ):
                    lo, hi = float(limits[0]), float(limits[1])
                    if joint in merged:
                        lo = max(lo, merged[joint][0])
                        hi = min(hi, merged[joint][1])
                    if lo < hi:
                        merged[joint] = (lo, hi)
            self._joint_bounds = merged
        if self._joint_bounds:
            value["joint_bounds"] = {k: [lo, hi] for k, (lo, hi) in sorted(self._joint_bounds.items())}
