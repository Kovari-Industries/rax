"""Estimate fingertip positions from raised RGB-D observations at one jaw opening."""

import numpy as np


def _rigid(transform):
    pose = np.asarray(transform, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0)):
        raise ValueError("Expected a rigid palm pose in the observation frame")
    return pose


def fit_at_opening(samples, *, max_jaw_delta_rad=0.015, distinct_pose_rad=0.015):
    """Give each measured arm pose one vote. Validate against each omitted pose."""
    tolerances = np.asarray([max_jaw_delta_rad, distinct_pose_rad], dtype=float)
    if not np.isfinite(tolerances).all() or tolerances.min() <= 0 or not samples:
        raise ValueError("Need raised observations and positive tolerances")
    roles = sorted(samples[0]["tips"])
    if not roles:
        raise ValueError("Need observed fingertip landmarks")
    groups = []
    jaws = []
    for sample in samples:
        q = np.asarray(sample["arm_rad"], dtype=float)
        jaw = float(sample["jaw_rad"])
        pose = _rigid(sample["palm"])
        if q.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(jaw):
            raise ValueError("Expected measured arm and jaw encoders")
        tips = np.asarray([sample["tips"][role] for role in roles], dtype=float)
        if tips.shape != (len(roles), 3) or not np.isfinite(tips).all():
            raise ValueError("Expected finite 3D tip observations")
        local = (tips - pose[:3, 3]) @ pose[:3, :3]
        nearest = min(groups, key=lambda g: np.max(abs(g[0] - q)), default=None)
        if nearest is None or np.max(abs(nearest[0] - q)) > distinct_pose_rad:
            groups.append((q, [local]))
        else:
            nearest[1].append(local)
        jaws.append(jaw)
    if np.ptp(jaws) > max_jaw_delta_rad:
        raise ValueError("The calibration views use different jaw openings")
    if len(groups) < 3:
        raise ValueError("Need at least three distinct measured arm poses")
    views = np.asarray([np.median(locals_, axis=0) for _, locals_ in groups])
    offsets = np.median(views, axis=0)
    errors = np.asarray([abs(view - np.median(np.delete(views, i, axis=0), axis=0))
                         for i, view in enumerate(views)])
    return {
        "samples": len(samples), "poses": len(groups), "jaw_rad": float(np.median(jaws)),
        "max_jaw_delta_rad": max_jaw_delta_rad,
        "tips": {k: {"offset_m": offsets[i].tolist(),
                     "heldout_max_axis_error_m": errors[:, i].max(axis=0).tolist()}
                 for i, k in enumerate(roles)},
    }


def project(fit, palm, jaw_rad):
    """Project the fitted tips using the measured palm pose and jaw encoder."""
    if not np.isfinite(jaw_rad) or abs(jaw_rad - fit["jaw_rad"]) > fit["max_jaw_delta_rad"]:
        return {}
    pose = _rigid(palm)
    return {name: (pose[:3, :3] @ tip["offset_m"] + pose[:3, 3]).tolist()
            for name, tip in fit["tips"].items()}
