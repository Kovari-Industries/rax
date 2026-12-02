"""Measured-joint FK derivatives. Twists use linear then angular base-frame axes."""
import numpy as np
from scipy.spatial.transform import Rotation


def arm_joints(side):
    if side not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    return tuple(f"{side}_joint{i}" for i in range(1, 8))


def apply_wrist_model_map(positions, model_map):
    """Convert encoder coordinates to model coordinates without changing the input."""
    result = dict(positions)
    for joint, rule in (model_map or {}).items():
        if joint not in result:
            continue
        scale, offset = float(rule.get("scale", 1)), float(rule.get("offset", 0))
        if not np.isfinite([scale, offset, result[joint]]).all() or scale == 0:
            raise ValueError(f"Invalid model map for {joint}")
        result[joint] = scale * result[joint] + offset
    return result


def finite_difference_jacobian(fk_fn, positions, side, link=None, eps=1e-4, *, wrist_model_map=None):
    """Differentiate FK about measured joints. fk_fn(q) returns poses keyed by link."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a positive FK increment")
    link = link or side + "_palm"

    def pose(joint, increment):
        q = {**positions, joint: positions[joint] + increment}
        p = fk_fn(apply_wrist_model_map(q, wrist_model_map))[link]
        return np.asarray(p["position"], float), Rotation.from_quat(p["quaternion_xyzw"])

    columns = []
    for joint in arm_joints(side):
        plus, rp = pose(joint, eps)
        minus, rm = pose(joint, -eps)
        columns.append(np.r_[plus - minus, (rp * rm.inv()).as_rotvec()] / (2 * eps))
    jac = np.column_stack(columns)
    if jac.shape != (6, 7) or not np.isfinite(jac).all():
        raise ValueError("Invalid FK pose for Jacobian")
    return jac
