from pathlib import Path
import json

import numpy as np
import pytest

from auto_research_agent.api.evo_kinematics import arm_joints, finite_difference_jacobian
from experiments.icl_dynamics.urdf_dynamics import URDFArmDynamics


PROD_URDF = Path("/home/benson/rax/.local-runtime/towel-fold/physical/production.urdf")
GRAVITY_FIT = Path(
    "/home/benson/evo_ws/src/evo/profile-runs/jetson-105/left-wrist-305g/"
    "j7-holding-torque-20261115/gravity-fit.json"
)


def _write_synthetic_urdf(path: Path) -> Path:
    """Minimal 7-DOF serial arm URDF for self-contained unit tests."""
    links = ['<link name="base_link"/>', '<link name="carriage_link"/>']
    joints = [
        """<joint name="carriage_joint" type="prismatic">
             <parent link="base_link"/><child link="carriage_link"/>
             <origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 0 -1"/>
           </joint>"""
    ]
    parent = "carriage_link"
    axes = [(0, 1, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, 1, 0)]
    for i, ax in enumerate(axes, start=1):
        lname = f"left_link{i}"
        jname = f"left_joint{i}"
        links.append(
            f"""<link name="{lname}">
                  <inertial>
                    <origin xyz="0.02 0.01 -0.05" rpy="0 0 0"/>
                    <mass value="{0.5 + 0.2 * i}"/>
                  </inertial>
                </link>"""
        )
        joints.append(
            f"""<joint name="{jname}" type="revolute">
                  <parent link="{parent}"/><child link="{lname}"/>
                  <origin xyz="0.03 {0.05 if i == 1 else 0.0} -0.12" rpy="0.05 -0.04 0.02"/>
                  <axis xyz="{ax[0]} {ax[1]} {ax[2]}"/>
                </joint>"""
        )
        parent = lname
    links.append(
        """<link name="left_hand">
             <inertial><origin xyz="0 0 -0.08" rpy="0 0 0"/><mass value="0.3"/></inertial>
           </link>
           <link name="left_palm"/>
           <link name="left_right_finger">
             <inertial><origin xyz="0.01 0 -0.04" rpy="0 0 0"/><mass value="0.05"/></inertial>
           </link>"""
    )
    joints.extend(
        [
            """<joint name="left_hand_joint" type="fixed">
                 <parent link="left_link7"/><child link="left_hand"/>
                 <origin xyz="0 0 -0.06" rpy="0 0 0"/>
               </joint>""",
            """<joint name="left_palm_joint" type="fixed">
                 <parent link="left_hand"/><child link="left_palm"/>
                 <origin xyz="0 0 -0.10" rpy="0 0 0"/>
               </joint>""",
            """<joint name="left_finger_joint1" type="revolute">
                 <parent link="left_hand"/><child link="left_right_finger"/>
                 <origin xyz="0.02 0 -0.08" rpy="0 0 0"/><axis xyz="0 1 0"/>
               </joint>""",
        ]
    )
    xml = "<robot name=\"test\">\n" + "\n".join(links + joints) + "\n</robot>\n"
    path.write_text(xml)
    return path


def test_synthetic_urdf_jacobian_gravity_and_virtual_work(tmp_path):
    urdf = _write_synthetic_urdf(tmp_path / "arm.urdf")
    dyn = URDFArmDynamics(urdf, "left", include_subtree_masses=True)
    names = arm_joints("left")
    rng = np.random.default_rng(7)
    wmap = {"left_joint5": {"scale": -1.0, "offset": 0.25}}

    for use_map in (None, wmap):
        q = rng.uniform(-0.8, 0.8, size=7)
        c = 0.22
        res = dyn.compute(q, carriage_m=c, wrist_model_map=use_map, return_quat=True)

        def fk(qdict):
            qa = np.array([qdict[n] for n in names], float)
            r = dyn.compute(qa, carriage_m=c, return_quat=True)
            return {"left_palm": {"position": r["palm_pos_m"], "quaternion_xyzw": r["palm_quat_xyzw"]}}

        j_fd = finite_difference_jacobian(fk, dict(zip(names, q)), "left", wrist_model_map=use_map)
        np.testing.assert_allclose(res["jacobian_6x7"], j_fd, atol=1e-7)

        # Verify tau_g == dU/dq by finite differences of total gravitational potential energy U(q)
        def potential_energy(q_enc):
            q_m = q_enc.copy()
            if use_map and "left_joint5" in use_map:
                q_m[4] = use_map["left_joint5"]["scale"] * q_enc[4] + use_map["left_joint5"]["offset"]
            Rw, pw = dyn._forward_all(q_m[None, :], extra_joints={"carriage_joint": np.array([c])})
            u = 0.0
            for lname, lk in dyn._links.items():
                if lk.mass > 0.0 and lname in Rw:
                    com = pw[lname][0] + Rw[lname][0] @ lk.com_local
                    u += -lk.mass * float(np.dot(dyn.gravity, com))
            return u

        eps = 1e-6
        du_dq = np.zeros(7)
        for i in range(7):
            qp, qm = q.copy(), q.copy()
            qp[i] += eps
            qm[i] -= eps
            du_dq[i] = (potential_energy(qp) - potential_energy(qm)) / (2.0 * eps)
        np.testing.assert_allclose(res["tau_gravity_nm"], du_dq, atol=1e-7)

    # Batch vs single consistency + reversed J7 offset check
    Q = rng.uniform(-0.8, 0.8, size=(12, 7))
    batch = dyn.compute(Q, joint7_reversed_gravity_offset=0.12)
    single = dyn.compute(Q[5], joint7_reversed_gravity_offset=0.12)
    np.testing.assert_allclose(batch["jacobian_6x7"][5], single["jacobian_6x7"], atol=1e-12)
    np.testing.assert_allclose(batch["tau_gravity_nm"][5], single["tau_gravity_nm"], atol=1e-12)


@pytest.mark.skipif(not PROD_URDF.exists(), reason="Host production.urdf unavailable")
def test_host_production_urdf_both_arms():
    rng = np.random.default_rng(123)
    for side in ("left", "right"):
        dyn = URDFArmDynamics(PROD_URDF, side, include_subtree_masses=False)
        names = arm_joints(side)
        q = rng.uniform(-0.7, 0.7, size=7)
        res = dyn.compute(q, carriage_m=0.3)

        def fk(qdict):
            qa = np.array([qdict[n] for n in names], float)
            r = dyn.compute(qa, carriage_m=0.3, return_quat=True)
            return {f"{side}_palm": {"position": r["palm_pos_m"], "quaternion_xyzw": r["palm_quat_xyzw"]}}

        j_fd = finite_difference_jacobian(fk, dict(zip(names, q)), side)
        np.testing.assert_allclose(res["jacobian_6x7"], j_fd, atol=1e-7)


@pytest.mark.skipif(not GRAVITY_FIT.exists(), reason="Host 305g gravity-fit.json unavailable")
def test_host_kdl_gravity_exact_parity():
    gfit = json.loads(GRAVITY_FIT.read_text())
    dyn = URDFArmDynamics(gfit["urdf"], "left", include_subtree_masses=False)
    for meas in gfit["measurements"]:
        for hold in meas["holds"]:
            q = np.asarray(hold["position_rad"], dtype=float)
            tau_j7 = dyn.compute(q)["tau_gravity_nm"][6]
            assert tau_j7 == pytest.approx(hold["urdf_nm"], abs=1e-5)
