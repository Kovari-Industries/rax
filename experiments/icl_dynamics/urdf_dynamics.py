"""Vectorized offline URDF forward kinematics, geometric Jacobian, and gravity torque.

Conventions match Evo's Pinocchio (`evo_ik/src/agent_model.cpp`), KDL (`evo_hw/src/damiao_interface.cpp`),
and `auto_research_agent/api/dynamics_impedance.py`:
- Frame: `base_link` (`LOCAL_WORLD_ALIGNED`, linear rows 0..2 then angular rows 3..5).
- Gravity vector: `[0.0, 0.0, -9.81]` m/s^2 in `base_link`.
- Generalized gravity torque `tau_g(q)` is the actuator holding torque (`dU/dq`) required
  to counter gravity in `M(q) qdd + C(q, qd) qd + g(q) = tau`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np


GRAVITY_WORLD = np.array([0.0, 0.0, -9.81], dtype=np.float64)


@lru_cache(maxsize=1)
def _urdf_root(xml: bytes) -> ET.Element:
    """Share one read-only XML tree across both arms. File edits change the key."""
    return ET.fromstring(xml)


def _parse_vec3(text: Optional[str], default: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    vals = [float(x) for x in text.split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 floats, got {text!r}")
    return np.asarray(vals, dtype=np.float64)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw (R = Rz(yaw) @ Ry(pitch) @ Rx(roll))."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _rodrigues_batch(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Batch Rodrigues rotation matrices of shape (N, 3, 3) for unit `axis` and `angles` (N,)."""
    n = angles.shape[0]
    ax = axis / np.linalg.norm(axis)
    kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
    K = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    K2 = K @ K
    c = np.cos(angles)[:, None, None]
    s = np.sin(angles)[:, None, None]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    return eye + s * K[None, :, :] + (1.0 - c) * K2[None, :, :]


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert batch rotation matrices (N, 3, 3) to unit quaternions (N, 4) in xyzw order."""
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i in range(n):
        m = R[i]
        t = tr[i]
        if t > 0.0:
            s = 2.0 * np.sqrt(t + 1.0)
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        quat = np.array([x, y, z, w], dtype=np.float64)
        quat /= np.linalg.norm(quat)
        q[i] = quat
    return q


@dataclass(frozen=True)
class _URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_R: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True)
class _URDFLink:
    name: str
    mass: float
    com_local: np.ndarray


class URDFArmDynamics:
    """Vectorized kinematic and gravity-torque model parsed directly from an Evo URDF."""

    def __init__(
        self,
        urdf_path: str | Path,
        side: str,
        *,
        root_link: str = "base_link",
        tip_link: Optional[str] = None,
        include_subtree_masses: bool = True,
        gravity: Sequence[float] = GRAVITY_WORLD,
    ) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"Expected side 'left' or 'right', got {side!r}")
        self.urdf_path = Path(urdf_path)
        self.side = side
        self.root_link = root_link
        self.tip_link = tip_link or f"{side}_palm"
        self.include_subtree_masses = bool(include_subtree_masses)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.arm_joint_names = tuple(f"{side}_joint{i}" for i in range(1, 8))

        root = _urdf_root(self.urdf_path.read_bytes())

        self._links: Dict[str, _URDFLink] = {}
        for link_el in root.findall("link"):
            lname = link_el.attrib["name"]
            mass = 0.0
            com = np.zeros(3, dtype=np.float64)
            inert = link_el.find("inertial")
            if inert is not None:
                m_el = inert.find("mass")
                if m_el is not None:
                    mass = float(m_el.attrib["value"])
                o_el = inert.find("origin")
                if o_el is not None:
                    com = _parse_vec3(o_el.attrib.get("xyz"))
            self._links[lname] = _URDFLink(name=lname, mass=mass, com_local=com)

        self._joints: Dict[str, _URDFJoint] = {}
        self._parent_joint_of: Dict[str, _URDFJoint] = {}
        self._children_of: Dict[str, list[_URDFJoint]] = {}
        for j_el in root.findall("joint"):
            jname = j_el.attrib["name"]
            jtype = j_el.attrib["type"]
            parent = j_el.find("parent").attrib["link"]
            child = j_el.find("child").attrib["link"]
            orig = j_el.find("origin")
            xyz = _parse_vec3(orig.attrib.get("xyz") if orig is not None else None)
            rpy = _parse_vec3(orig.attrib.get("rpy") if orig is not None else None)
            ax_el = j_el.find("axis")
            ax = _parse_vec3(ax_el.attrib.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0))
            if np.linalg.norm(ax) > 0:
                ax = ax / np.linalg.norm(ax)
            joint = _URDFJoint(
                name=jname,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_xyz=xyz,
                origin_R=_rpy_to_matrix(rpy),
                axis=ax,
            )
            self._joints[jname] = joint
            self._parent_joint_of[child] = joint
            self._children_of.setdefault(parent, []).append(joint)

        # Build serial chain from root_link to tip_link
        chain: list[_URDFJoint] = []
        cur = self.tip_link
        while cur != self.root_link:
            if cur not in self._parent_joint_of:
                raise ValueError(f"Link {self.tip_link!r} is not reachable from {self.root_link!r}")
            j = self._parent_joint_of[cur]
            chain.append(j)
            cur = j.parent
        chain.reverse()
        self.chain: tuple[_URDFJoint, ...] = tuple(chain)

        chain_joint_names = [j.name for j in self.chain]
        for aname in self.arm_joint_names:
            if aname not in chain_joint_names:
                raise ValueError(f"Expected arm joint {aname!r} on chain {self.root_link}->{self.tip_link}")

        # Collect active traversal order covering the chain and (optionally) all descendant subtrees
        # of the arm joints so wrist/finger/camera masses are accounted for identically to Pinocchio.
        chain_links = {self.root_link} | {j.child for j in self.chain}
        self._traversal: list[_URDFJoint] = list(self.chain)
        seen_joints = {j.name for j in self.chain}

        if self.include_subtree_masses:
            # Traverse subtrees hanging off any arm joint child link (e.g. left_link1..left_link7)
            stack = [self._joints[aname].child for aname in self.arm_joint_names]
            visited_links = set()
            while stack:
                lk = stack.pop()
                if lk in visited_links:
                    continue
                visited_links.add(lk)
                for cj in self._children_of.get(lk, ()):
                    if cj.name not in seen_joints:
                        self._traversal.append(cj)
                        seen_joints.add(cj.name)
                    stack.append(cj.child)

        # Precompute descendant link sets for each of the 7 arm joints
        self._descendant_links: Dict[str, tuple[str, ...]] = {}
        allowed_links = None if self.include_subtree_masses else chain_links
        for aname in self.arm_joint_names:
            start_link = self._joints[aname].child
            desc: list[str] = []
            stack = [start_link]
            visited = set()
            while stack:
                lk = stack.pop()
                if lk in visited:
                    continue
                if allowed_links is not None and lk not in allowed_links:
                    continue
                visited.add(lk)
                if self._links[lk].mass > 0.0:
                    desc.append(lk)
                for cj in self._children_of.get(lk, ()):
                    stack.append(cj.child)
            self._descendant_links[aname] = tuple(desc)

    def _forward_all(
        self,
        q_arm: np.ndarray,
        *,
        extra_joints: Optional[Mapping[str, np.ndarray]] = None,
    ) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Compute world (R, p) for every traversed link in batch.

        Args:
            q_arm: shape (N, 7) arm joint positions in model coordinates.
            extra_joints: optional mapping e.g. `{"carriage_joint": arr(N,), "left_finger_joint1": arr(N,)}`.
        """
        q_arm = np.asarray(q_arm, dtype=np.float64)
        if q_arm.ndim != 2 or q_arm.shape[1] != 7:
            raise ValueError(f"Expected q_arm shape (N, 7), got {q_arm.shape}")
        n = q_arm.shape[0]
        arm_idx = {name: idx for idx, name in enumerate(self.arm_joint_names)}

        R_world: Dict[str, np.ndarray] = {
            self.root_link: np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        }
        p_world: Dict[str, np.ndarray] = {
            self.root_link: np.zeros((n, 3), dtype=np.float64)
        }

        for j in self._traversal:
            Rp = R_world[j.parent]
            pp = p_world[j.parent]
            # Parent -> joint origin frame
            R0 = np.einsum("nij,jk->nik", Rp, j.origin_R)
            p0 = pp + np.einsum("nij,j->ni", Rp, j.origin_xyz)

            if j.joint_type == "fixed":
                R_world[j.child] = R0
                p_world[j.child] = p0
                continue

            if j.name in arm_idx:
                q_val = q_arm[:, arm_idx[j.name]]
            elif extra_joints is not None and j.name in extra_joints:
                q_val = np.broadcast_to(np.asarray(extra_joints[j.name], dtype=np.float64), (n,))
            else:
                q_val = np.zeros(n, dtype=np.float64)

            if j.joint_type in ("revolute", "continuous"):
                Rj = _rodrigues_batch(j.axis, q_val)
                R_world[j.child] = np.einsum("nij,njk->nik", R0, Rj)
                p_world[j.child] = p0
            elif j.joint_type == "prismatic":
                R_world[j.child] = R0
                disp_local = q_val[:, None] * j.axis[None, :]
                p_world[j.child] = p0 + np.einsum("nij,nj->ni", R0, disp_local)
            else:
                raise ValueError(f"Unsupported joint type {j.joint_type!r} on {j.name!r}")

        return R_world, p_world

    def compute(
        self,
        q_arm: np.ndarray,
        *,
        carriage_m: float | np.ndarray = 0.0,
        finger_rad: float | np.ndarray = 0.0,
        wrist_model_map: Optional[Mapping[str, Mapping[str, float]]] = None,
        joint7_reversed_gravity_offset: Optional[float] = None,
        return_quat: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Compute batched FK, geometric Jacobian (N, 6, 7), and gravity torque (N, 7).

        Inputs are in encoder coordinates; if `wrist_model_map` is provided, kinematics are
        evaluated in model coordinates and Jacobian columns / gravity covectors are pulled
        back to encoder coordinates by virtual work.
        """
        q_raw = np.asarray(q_arm, dtype=np.float64)
        single = q_raw.ndim == 1
        q_in = q_raw[None, :] if single else q_raw
        if q_in.ndim != 2 or q_in.shape[1] != 7:
            raise ValueError(f"Expected q_arm shape (7,) or (N, 7), got {q_raw.shape}")
        n = q_in.shape[0]

        q_model = q_in.copy()
        scales = np.ones(7, dtype=np.float64)
        if wrist_model_map:
            for idx, jname in enumerate(self.arm_joint_names):
                if jname in wrist_model_map:
                    rule = wrist_model_map[jname]
                    sc = float(rule.get("scale", 1.0))
                    off = float(rule.get("offset", 0.0))
                    q_model[:, idx] = sc * q_in[:, idx] + off
                    scales[idx] = sc

        extra = {
            "carriage_joint": np.broadcast_to(np.asarray(carriage_m, dtype=np.float64), (n,)),
            f"{self.side}_finger_joint1": np.broadcast_to(np.asarray(finger_rad, dtype=np.float64), (n,)),
        }
        R_world, p_world = self._forward_all(q_model, extra_joints=extra)

        p_tip = p_world[self.tip_link]
        R_tip = R_world[self.tip_link]

        # Precompute world CoM for all massive links
        com_world: Dict[str, np.ndarray] = {}
        for lname, link in self._links.items():
            if link.mass > 0.0 and lname in R_world:
                com_world[lname] = p_world[lname] + np.einsum("nij,j->ni", R_world[lname], link.com_local)

        J = np.zeros((n, 6, 7), dtype=np.float64)
        tau_g = np.zeros((n, 7), dtype=np.float64)
        neg_g = -self.gravity  # [0, 0, +9.81]

        for idx, jname in enumerate(self.arm_joint_names):
            j = self._joints[jname]
            o_i = p_world[j.child]
            # World joint axis: R_child @ axis == R_origin @ axis for revolute
            z_i = np.einsum("nij,j->ni", R_world[j.child], j.axis)
            J[:, :3, idx] = np.cross(z_i, p_tip - o_i)
            J[:, 3:, idx] = z_i

            # Exact gravity holding torque dU/dq_i = sum_k m_k * (z_i x (com_k - o_i)) . (-g)
            acc = np.zeros(n, dtype=np.float64)
            for desc_link in self._descendant_links[jname]:
                m_k = self._links[desc_link].mass
                r_ik = com_world[desc_link] - o_i
                vel_com = np.cross(z_i, r_ik)
                acc += m_k * np.einsum("ni,i->n", vel_com, neg_g)
            tau_g[:, idx] = acc

        if joint7_reversed_gravity_offset is not None and np.isfinite(joint7_reversed_gravity_offset):
            q_cal = q_model.copy()
            q_cal[:, 6] = float(joint7_reversed_gravity_offset) - q_model[:, 6]
            R_cal, p_cal = self._forward_all(q_cal, extra_joints=extra)
            j7 = self._joints[self.arm_joint_names[6]]
            o7 = p_cal[j7.child]
            z7 = np.einsum("nij,j->ni", R_cal[j7.child], j7.axis)
            acc7 = np.zeros(n, dtype=np.float64)
            for desc_link in self._descendant_links[j7.name]:
                m_k = self._links[desc_link].mass
                com7 = p_cal[desc_link] + np.einsum("nij,j->ni", R_cal[desc_link], self._links[desc_link].com_local)
                acc7 += m_k * np.einsum("ni,i->n", np.cross(z7, com7 - o7), neg_g)
            tau_g[:, 6] = -acc7

        # Pull back by virtual work if encoder->model scale != 1
        J = J * scales[None, None, :]
        tau_g = tau_g * scales[None, :]

        out: Dict[str, np.ndarray] = {
            "palm_pos_m": p_tip[0] if single else p_tip,
            "palm_rot": R_tip[0] if single else R_tip,
            "jacobian_6x7": J[0] if single else J,
            "tau_gravity_nm": tau_g[0] if single else tau_g,
        }
        if return_quat:
            quat = _rotmat_to_quat_xyzw(R_tip)
            out["palm_quat_xyzw"] = quat[0] if single else quat
        return out
