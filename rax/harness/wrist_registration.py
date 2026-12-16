"""Fit relative wrist registration from stationary RGB-D landmarks for offline replay.

Run from the checkout with python -m rax.harness.wrist_registration. Input is
a recorded observation and a JSON object keyed by left_arm and right_arm.
Each side supplies matched points_base_m and a support plane (normal and
origin_m) estimated independently in that camera's recorded base coordinates.
The two views alone cannot establish absolute base registration.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rax.robots.evo_v3.wrist_captures import compose_pose

WRISTS = ("left_arm", "right_arm")


def _pose(pose):
    t = np.asarray(pose["position"], dtype=float)
    q = np.asarray(pose["quaternion_xyzw"], dtype=float)
    if t.shape != (3,) or q.shape != (4,) or not np.all(np.isfinite(t)) or not np.isclose(np.linalg.norm(q), 1):
        raise ValueError("Invalid rigid pose")
    return Rotation.from_quat(q).as_matrix(), t


def _correction(x):
    return {"position": x[3:6].tolist(), "quaternion_xyzw": Rotation.from_rotvec(x[:3]).as_quat().tolist()}


def _check_mount(cam, device, name):
    if (cam.get("serial") != device["serial"] or cam.get("palm_link") != device["palm_link"]
            or cam.get("fk_joint_map", {}) != device["fk_joint_map"]
            or not cam.get("geometry_validated") or not cam.get("registered")):
        raise ValueError(f"Wrist calibration identity mismatch for {name}")
    old = _pose(cam["camera_in_palm"])
    expected = _pose(device["camera_in_palm"])
    if not all(np.allclose(a, b, atol=1e-8, rtol=0) for a, b in zip(old, expected)):
        raise ValueError(f"Wrist mount changed for {name}")


def _plane_in_camera(sample, rotation, origin):
    normal = np.asarray(sample["normal"], dtype=float)
    plane = np.asarray(sample["origin_m"], dtype=float)
    if (normal.shape != (3,) or plane.shape != (3,) or not np.all(np.isfinite(plane))
            or not np.isclose(np.linalg.norm(normal), 1) or normal[2] <= 0):
        raise ValueError("Expected a finite support point and an upward unit plane normal")
    return normal @ rotation, (plane - origin) @ rotation


def fit_pair(observation, landmarks):
    """Minimize paired 3D error, allowing more depth noise along each optical ray."""
    views = []
    devices = {}
    rules = {}
    for name in WRISTS:
        meta = observation["cameras"][name]
        if not meta.get("serial") or not meta.get("geometry_validated") or not meta.get("registered"):
            raise ValueError(f"Expected calibrated registered RGB-D for {name}")
        rotation, origin = _pose(meta["camera_to_base"])
        _pose(meta["camera_in_palm"])
        sample = landmarks[name]
        xyz = np.asarray(sample["points_base_m"], dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 6 or not np.all(np.isfinite(xyz)):
            raise ValueError("Need at least six finite landmarks")
        # Require landmarks away from the support plane as well as on it.
        if np.linalg.svd(xyz - xyz.mean(0), compute_uv=False)[-1] < 0.025:
            raise ValueError("Insufficient 3D landmark coverage")
        optical = (xyz - origin) @ rotation
        if (optical[:, 2] <= 0).any():
            raise ValueError("Landmark behind the camera")
        views.append((rotation, origin, optical, *_plane_in_camera(sample, rotation, origin)))
        devices[name] = {key: meta[key] for key in ("serial", "camera_in_palm", "palm_link")}
        devices[name]["fk_joint_map"] = meta.get("fk_joint_map", {})
        for joint, rule in devices[name]["fk_joint_map"].items():
            if rules.setdefault(joint, rule) != rule:
                raise ValueError(f"Conflicting joint calibration for {joint}")
    count = len(views[0][2])
    if len(views[1][2]) != count or devices[WRISTS[0]]["serial"] == devices[WRISTS[1]]["serial"]:
        raise ValueError("Expected paired landmarks from distinct cameras")

    # Different wrist angles constrain the common transform that a single
    # stereo pair leaves ambiguous. Use only the stationary support surface.
    extra = []
    poses = landmarks.get("additional_planes", [])
    seen = {observation.get("observation_id")}
    for pose in poses:
        if not pose.get("observation_id") or pose["observation_id"] in seen:
            raise ValueError("Expected distinct additional plane captures")
        seen.add(pose["observation_id"])
        for i, name in enumerate(WRISTS):
            cam = pose["cameras"][name]
            _check_mount(cam, devices[name], name)
            rotation, origin = _pose(cam["camera_to_base"])
            plane = _plane_in_camera(pose["planes"][name], rotation, origin)
            extra.append((i, rotation, origin, *plane))

    def residual(x, *, raw=False):
        pts, normals, centers = [], [], []
        updates = [_pose(_correction(x[6*i:6*i+6])) for i in range(len(views))]
        for i, (rotation, origin, optical, normal, center) in enumerate(views):
            delta, offset = updates[i]
            r = rotation @ delta
            t = origin + rotation @ offset
            rays = optical @ r.T
            if not raw:
                depth_error = x[12 + count*i:12 + count*(i+1)]
                rays -= depth_error[:, None] * rays / np.linalg.norm(rays, axis=1)[:, None]
            pts.append(rays + t)
            normals.append(r @ normal)
            centers.append(r @ center + t)
        diff = pts[0] - pts[1]
        if raw:
            return np.linalg.norm(diff, axis=1)
        # Express tilt at the scale of the work surface. Weak symmetric priors
        # keep the common frame near its original pose and the table near level.
        up = np.mean(normals, axis=0)
        prior = x[:12] * np.tile([0.06]*3 + [0.13]*3, 2)
        # Apply soft L1 loss to each entire landmark residual. Keep the
        # mount priors quadratic so a large translation stays expensive.
        squared = np.sum(diff**2, axis=1, keepdims=True)
        diff *= np.sqrt(2 / (1 + np.sqrt(1 + squared / 0.003**2)))
        plane_errors = []
        center = np.mean(centers, axis=0)
        for i, rotation, origin, normal, point in extra:
            delta, offset = updates[i]
            r = rotation @ delta
            t = origin + rotation @ offset
            # Shorter lever arm for the small visible patch under a low wrist.
            plane_errors.extend((r @ normal - up) * 0.13)
            plane_errors.append((r @ point + t - center) @ up)
        gap = (centers[0] - centers[1]) @ up
        return np.r_[plane_errors, diff.ravel(), (normals[0]-normals[1])*0.4,
                     up[:2]*0.4, 2*gap, prior, x[12:]*0.22]

    start = np.zeros(12 + 2*count)
    result = least_squares(residual, start)
    if not result.success:
        raise ValueError("Wrist registration did not converge")
    for i, name in enumerate(WRISTS):
        device = devices[name]
        delta = _correction(result.x[6*i:6*i+6])
        device["optical_correction"] = delta
        device["candidate_camera_in_palm"] = compose_pose(device["camera_in_palm"], delta)
    return {
        "schema": "rax.wrist-registration/1", "scope": "relative_replay_only",
        "reference_observation_id": observation.get("observation_id"),
        "additional_observation_ids": [pose["observation_id"] for pose in poses],
        "arm_joint_calibration": rules, "devices": devices,
        "raw_landmark_errors_before_m": residual(start, raw=True).tolist(),
        "raw_landmark_errors_after_m": residual(result.x, raw=True).tolist(),
    }


def refine_pairs(candidate, captures):
    """Refine a prior 3D fit using corresponding stationary marks at different wrist angles.

    Each capture contains observation_id, cameras (as recorded using the
    candidate mounts), and points_base_m keyed by wrist. The order of the
    marks must be identical across captures. A line alone does not determine
    two absolute poses, so keep a tight prior on both optical corrections.
    """
    if candidate.get("schema") != "rax.wrist-registration/1" or candidate.get("scope") != "relative_replay_only":
        raise ValueError("Expected a relative wrist registration")
    if len(captures) < 2:
        raise ValueError("Need multiple stationary captures")
    devices = candidate["devices"]
    if not devices[WRISTS[0]]["serial"] or devices[WRISTS[0]]["serial"] == devices[WRISTS[1]]["serial"]:
        raise ValueError("Expected distinct cameras")
    seen = set()
    poses = []
    count = None
    for capture in captures:
        key = capture.get("observation_id")
        if not key or key in seen:
            raise ValueError("Expected distinct capture IDs")
        seen.add(key)
        pair = []
        for name in WRISTS:
            camera = capture["cameras"][name]
            device = devices[name]
            mount = compose_pose(device["camera_in_palm"], device["optical_correction"])
            _check_mount(camera, {**device, "camera_in_palm": mount}, name)
            rotation, origin = _pose(camera["camera_to_base"])
            xyz = np.asarray(capture["points_base_m"][name], dtype=float)
            if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 6 or not np.isfinite(xyz).all()
                    or (count is not None and len(xyz) != count)):
                raise ValueError("Expected six or more matched finite marks")
            count = len(xyz)
            rays = (xyz - origin) @ rotation
            if (rays[:, 2] <= 0).any() or np.linalg.norm(np.ptp(xyz, axis=0)) < 0.1:
                raise ValueError("Insufficient visible landmark span")
            pair.append((rotation, origin, rays))
        poses.append(pair)
    for i in range(len(WRISTS)):
        if max(Rotation.from_matrix(p[i][0] @ poses[0][i][0].T).magnitude() for p in poses) < np.deg2rad(10):
            raise ValueError("Insufficient change of wrist angle")

    def residual(x, *, raw=False):
        updates = [_pose(_correction(dx)) for dx in x.reshape(2, 6)]
        points = np.array([
            [rays @ (r @ dr).T + origin + r @ dt
             for (r, origin, rays), (dr, dt) in zip(pair, updates)]
            for pair in poses
        ])
        gaps = points[:, 0] - points[:, 1]
        if raw:
            return np.linalg.norm(gaps, axis=2).ravel()
        # Downweight common-mode arm deflection between poses. A 4 mm
        # residual costs about as much as 2 mm translation or 0.27 deg tilt.
        prior = x * np.tile([0.85] * 3 + [2.0] * 3, 2)
        # The printed surface and registered depth can differ in height.
        # Give the normal component less weight to preserve the 3D plane fit.
        gaps[:, :, 2] *= 0.65
        return np.r_[gaps.ravel(), 0.08 * (points[1:] - points[0]).ravel(), prior]

    start = np.zeros(12)
    result = least_squares(residual, start, loss="soft_l1", f_scale=0.004)
    updated = copy.deepcopy(candidate)
    before, after = residual(start, raw=True), residual(result.x, raw=True)
    if not result.success or np.median(after) >= np.median(before):
        raise ValueError("No improvement in paired landmark error")
    for name, dx in zip(WRISTS, result.x.reshape(2, 6)):
        if np.linalg.norm(dx[:3]) > np.deg2rad(2) or np.linalg.norm(dx[3:]) > 0.01:
            raise ValueError("Refinement exceeds small mount correction bounds")
        device = updated["devices"][name]
        delta = compose_pose(device["optical_correction"], _correction(dx))
        device["optical_correction"] = delta
        device["candidate_camera_in_palm"] = compose_pose(device["camera_in_palm"], delta)
    updated["refinement"] = {
        "observation_ids": [c["observation_id"] for c in captures],
        "before_m": before.tolist(), "after_m": after.tolist(),
    }
    return updated


def replay_registration(observation, candidate):
    """Recompose an archived observation on a copy, preserving capture-time FK."""
    if candidate.get("schema") != "rax.wrist-registration/1" or candidate.get("scope") != "relative_replay_only":
        raise ValueError("Invalid replay calibration")
    updated = copy.deepcopy(observation)
    for name in WRISTS:
        device = candidate["devices"][name]
        cam = updated["cameras"][name]
        _check_mount(cam, device, name)
        delta = device["optical_correction"]
        _pose(delta)
        for field in ("camera_in_palm", "camera_to_base"):
            cam[field] = compose_pose(cam[field], delta)
        cam["provenance"] = "Relative wrist calibration candidate for offline replay"
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("landmarks", type=Path)
    parser.add_argument("--refine", action="store_true", help="Read a prior fit and a list of stationary captures")
    args = parser.parse_args()
    fit = refine_pairs if args.refine else fit_pair
    result = fit(json.loads(args.observation.read_text()), json.loads(args.landmarks.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
