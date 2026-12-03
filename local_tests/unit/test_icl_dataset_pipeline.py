from pathlib import Path

import numpy as np
import pytest

from auto_research_agent.api import dynamics_impedance as dyn_ref
from experiments.icl_dynamics.extract_proprio_tables import (
    compute_episode_arm_dataframe,
    extract_mcap_episode,
)
from experiments.icl_dynamics.urdf_dynamics import URDFArmDynamics
from local_tests.unit.test_icl_urdf_dynamics import _write_synthetic_urdf


def test_vectorized_physics_parity_and_strict_causality(tmp_path):
    urdf = _write_synthetic_urdf(tmp_path / "arm.urdf")
    urdf_dyn = URDFArmDynamics(urdf, "left", include_subtree_masses=False)
    cfg = dyn_ref.jetson105_default("left")

    n = 40
    rng = np.random.default_rng(11)
    stamps = 1000.0 + np.arange(n) * 0.02  # 50 Hz
    q = np.cumsum(rng.normal(0.0, 0.01, size=(n, 7)), axis=0)
    dq = rng.normal(0.0, 0.05, size=(n, 7))
    tau = rng.normal(0.0, 2.0, size=(n, 7))
    q_cmd = q + rng.normal(0.0, 0.015, size=(n, 7))
    dq_cmd = dq + rng.normal(0.0, 0.01, size=(n, 7))

    def build(q_in, dq_in, tau_in):
        return compute_episode_arm_dataframe(
            episode_id="syn",
            era="test",
            side="left",
            stamps_s=stamps,
            q=q_in,
            dq=dq_in,
            tau=tau_in,
            q_cmd=q_cmd,
            dq_cmd=dq_cmd,
            kp=np.broadcast_to(cfg.kq, (n, 7)),
            kd=np.broadcast_to(cfg.dq, (n, 7)),
            ff=np.broadcast_to(cfg.tau_ff_scale, (n, 7)),
            t_rotor=np.full((n, 7), 35.0),
            t_mos=np.full((n, 7), 32.0),
            carriage_m=np.full(n, 0.3),
            jaw_q=np.full(n, -0.05),
            jaw_dq=np.zeros(n),
            jaw_tau=np.full(n, 0.1),
            jaw_cmd=np.full(n, -0.02),
            has_damiao_telemetry=np.ones(n, dtype=bool),
            config=cfg,
            urdf_dyn=urdf_dyn,
            target_hz=50.0,
        )

    df = build(q, dq, tau)
    assert len(df) == n

    # Exact parity against dynamics_impedance.py reference on multiple rows
    for idx in (0, 12, 35):
        kin = urdf_dyn.compute(q[idx], carriage_m=0.3, finger_rad=-0.05)
        J = kin["jacobian_6x7"]
        tg = kin["tau_gravity_nm"]
        w_ref = dyn_ref.estimate_external_wrench(J, tau[idx], tg, dq[idx], cfg, damping=1e-2)
        s_ref = dyn_ref.predict_gravity_sag(J, tg, cfg)
        imp_ref = dyn_ref.compute_task_impedance(J, cfg)

        w_got = np.array(
            [
                df.loc[idx, "wrench_ana_fx"],
                df.loc[idx, "wrench_ana_fy"],
                df.loc[idx, "wrench_ana_fz"],
                df.loc[idx, "wrench_ana_tx"],
                df.loc[idx, "wrench_ana_ty"],
                df.loc[idx, "wrench_ana_tz"],
            ]
        )
        np.testing.assert_allclose(w_got, w_ref["wrench_base"], atol=1e-4, rtol=1e-4)
        assert df.loc[idx, "wrench_ana_res_nm"] == pytest.approx(
            w_ref["residual_torque_norm_nm"], abs=1e-4
        )
        sag_got = np.array([df.loc[idx, f"sag_ana_{j}"] for j in range(7)])
        np.testing.assert_allclose(sag_got, s_ref["joint_sag_rad"], atol=1e-5)
        k_got = np.array(
            [df.loc[idx, "k_trans_x"], df.loc[idx, "k_trans_y"], df.loc[idx, "k_trans_z"]]
        )
        np.testing.assert_allclose(k_got, imp_ref["K_trans"].diagonal(), rtol=1e-4)

    # Strict causality guard: corrupt future rows (> t_cut) and verify <= t_cut is bit-identical
    t_cut = 20
    q2, dq2, tau2 = q.copy(), dq.copy(), tau.copy()
    q2[t_cut + 1 :] += 1.5
    dq2[t_cut + 1 :] -= 3.0
    tau2[t_cut + 1 :] += 9.0
    df2 = build(q2, dq2, tau2)
    causal_cols = [
        c
        for c in df.columns
        if c.startswith(("ddq_", "approach_sign_", "dq_hist_", "dtau_hist_", "vel_rms_"))
    ]
    np.testing.assert_array_equal(
        df.loc[:t_cut, causal_cols].to_numpy(),
        df2.loc[:t_cut, causal_cols].to_numpy(),
    )


def test_corrupt_or_unindexed_mcap_skipped_gracefully(tmp_path):
    urdf = _write_synthetic_urdf(tmp_path / "arm.urdf")
    urdf_by_side = {
        "left": URDFArmDynamics(urdf, "left", include_subtree_masses=False),
        "right": URDFArmDynamics(urdf, "left", include_subtree_masses=False),
    }
    bad = tmp_path / "open_recording.mcap"
    bad.write_bytes(b"not a valid closed mcap file")
    dfs, jaws, meta = extract_mcap_episode(bad, era="test", urdf_by_side=urdf_by_side)
    assert dfs == [] and jaws == []
    assert meta["status"].startswith(("skipped", "error"))
