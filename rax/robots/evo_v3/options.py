"""Operator settings for the Evo socket, camera artifacts, and station limits."""
from collections.abc import Mapping
import math
from pathlib import Path

ARM_JOINTS = frozenset(f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8))
DEFAULTS = {
    "control_socket": str(Path.home() / ".local/evo/agent/agent.sock"),
    "socket_timeout_s": 5.0,
    "inline_image_max_dim": 768,
    "wrist_captures": None,
    "fixed_sim_joints": None,
    "joint_bounds": None,
}


def arm_directions(model: Mapping) -> dict[str, float]:
    """Read Evo's encoder direction conventions. RAX never shifts joint zeros."""
    if not isinstance(model, Mapping):
        raise ValueError("Invalid Evo model")
    rules = model.get("arm_joint_calibration", {})
    if not isinstance(rules, dict):
        raise ValueError("Invalid Evo arm directions")
    directions = {}
    for joint, rule in rules.items():
        if (joint not in ARM_JOINTS or not isinstance(rule, dict)
                or rule.keys() - {"scale", "offset"}):
            raise ValueError(f"Invalid Evo arm direction for {joint}")
        scale, offset = rule.get("scale", 1), rule.get("offset", 0)
        if type(scale) not in (int, float) or scale not in (-1, 1) or type(offset) not in (int, float) or offset != 0:
            raise ValueError(f"Only arm direction signs are supported. Check Evo scale and offset for {joint}.")
        directions[joint] = scale
    return directions


class EvoOptions:
    """Validate operator options once, including station limits and wrist calibration."""
    def __init__(self, options):
        unknown = set(options) - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"unknown Evo options: {sorted(unknown)}")
        self.values = {**DEFAULTS, **options}
        max_dim = self.values["inline_image_max_dim"]
        if max_dim is not None and (type(max_dim) is not int or max_dim < 0):
            raise ValueError("inline_image_max_dim must be a nonnegative integer or null")
        path = self.values["control_socket"]
        timeout = self.values["socket_timeout_s"]
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("control_socket must be an absolute operator path")
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= 30
        ):
            raise ValueError("invalid socket_timeout_s")
        wrist_cfg = self.values.get("wrist_captures")
        if wrist_cfg is not None:
            from .wrist_captures import validate_wrist_captures
            self.wrist_captures = validate_wrist_captures(wrist_cfg)
        else:
            self.wrist_captures = None
        fixed_sim = self.values.get("fixed_sim_joints")
        if fixed_sim is not None:
            if (
                not isinstance(fixed_sim, (list, tuple))
                or not all(isinstance(j, str) and j.strip() for j in fixed_sim)
            ):
                raise ValueError("fixed_sim_joints must be a list of nonempty joint names")
            self.fixed_sim_joints = frozenset(fixed_sim)
        else:
            self.fixed_sim_joints = frozenset()
        joint_bounds = self.values.get("joint_bounds")
        if joint_bounds is not None:
            if not isinstance(joint_bounds, dict):
                raise ValueError("joint_bounds must be an object mapping joint names to [lower, upper]")
            parsed_bounds = {}
            for joint, limits in joint_bounds.items():
                if (
                    not isinstance(joint, str)
                    or not joint.strip()
                    or not isinstance(limits, (list, tuple))
                    or len(limits) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in limits)
                    or not float(limits[0]) < float(limits[1])
                ):
                    raise ValueError(f"joint_bounds[{joint!r}] must be [lower, upper] with finite lower < upper")
                parsed_bounds[joint] = (float(limits[0]), float(limits[1]))
            self.joint_bounds = parsed_bounds
        else:
            self.joint_bounds = {}
