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


def test_joint_history_matches_evo_irregular_clock():
    from experiments.icl_dynamics.extract_proprio_tables import _compute_causal_features

    # Same trace and expected history as the companion Evo test
    # causal_lags_choose_prior_sample_and_rms_includes_both_endpoints.
    tick_us = np.array([1_000_000, 1_020_000, 1_200_000, 1_278_000, 1_281_000, 1_300_000, 1_401_000])
    scale = np.arange(1., 8.)
    q = np.array([1, 2, 3, 4, 5, 6, 8])[:, None] * scale
    v = q.copy()
    v[-1] = 0.
    out = _compute_causal_features(1_790_000_000 + tick_us / 1e6, q, v, 2 * q)
    for i, lags, rms in [(5, (2, 3, 5), np.sqrt(86/4)), (6, (0, 2, 6), 0.)]:
        for ms, value in zip((20, 100, 300), lags):
            np.testing.assert_array_equal(out[f"dq_hist_{ms}ms"][i], value * scale)
            np.testing.assert_array_equal(out[f"dtau_hist_{ms}ms"][i], 2 * value * scale)
        np.testing.assert_allclose(out["vel_rms_100ms"][i], rms * scale)

    # The runtime drops samples older than 400 ms, even for the 300 ms lag.
    out = _compute_causal_features(np.array([0., .400001]), q[:2], v[:2], q[:2])
    np.testing.assert_array_equal(out["dq_hist_300ms"][-1], np.zeros(7))


def test_mcap_uses_config_in_effect_at_each_tick(tmp_path):
    from mcap_ros2.writer import Writer
    from local_tests.unit.test_dynamics_impedance import config_message

    path = tmp_path / "config-change.mcap"
    urdf = URDFArmDynamics(_write_synthetic_urdf(tmp_path / "arm.urdf"), "left", include_subtree_masses=False)
    cfg = dyn_ref.jetson105_default("left")
    separator = "\n" + "=" * 80 + "\n"
    with path.open("wb") as stream, Writer(stream) as writer:
        state = writer.register_msgdef("sensor_msgs/msg/JointState",
            "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n" +
            separator + "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n" +
            separator + "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n")
        config = writer.register_msgdef("evo_interfaces/msg/DamiaoConfig",
            "evo_interfaces/ConfigJoint[] actuators" + separator + "MSG: evo_interfaces/ConfigJoint\n"
            "string joint_name\nuint8 configured_control_mode\nuint8 verified_control_mode\n"
            "bool control_mode_verified\nfloat64 mit_kp\nfloat64 mit_kd\nfloat64 mit_torque_feedforward_scale\n")
        for i in range(6):
            ns = 1_000_000_000 + i * 25_000_000
            if i in (2, 4):
                msg = config_message()
                joint = next(a for a in msg["actuators"] if a["joint_name"] == "left_joint4")
                joint.update(verified_control_mode=1 if i == 2 else 4, mit_kp=20., mit_kd=2.,
                             mit_torque_feedforward_scale=.25)
                writer.write_message("/left_arm/damiao/config", config, msg, log_time=ns - 1)
            header = dict(stamp=dict(sec=1, nanosec=ns % 1_000_000_000), frame_id="")
            writer.write_message("/joint_states", state, dict(header=header, name=cfg.joint_names,
                position=[.2] * 7, velocity=[0.] * 7, effort=[1.] * 7), log_time=ns)

    frames, _, meta = extract_mcap_episode(path, era="test", urdf_by_side={"left": urdf})
    assert meta["status"] == "ok" and meta["has_damiao_config"]["left"]
    df, = frames
    np.testing.assert_array_equal(df.kp_3, [40, 40, 20, 20, 0, 0])
    np.testing.assert_array_equal(df.kd_3, [5, 5, 2, 2, 0, 0])
    np.testing.assert_allclose(df.ff_3, [.43, .43, .25, .25, 0, 0])
    np.testing.assert_array_equal(df.mit_3, [True, True, True, True, False, False])
    assert abs(df.tau_g_3.iloc[0]) > .1
    np.testing.assert_allclose(df.sag_ana_3, (1 - df.ff_3) * df.tau_g_3 * df.mit_3 / df.kp_3.clip(lower=1),
                               rtol=1e-6)

    # The distillation pass must use the same modes for perturbed poses.
    from experiments.icl_dynamics.e6_data import manifold
    from experiments.icl_dynamics.phase2 import joints

    augmented = manifold(df, joints("q", "tau_g", "sag_ana"), np.random.default_rng(11), urdf.urdf_path)
    expected = np.tile([.57 / 40, .57 / 40, .75 / 20, .75 / 20, 0, 0], 2)
    np.testing.assert_allclose(augmented.sag_ana_3, augmented.tau_g_3 * expected, rtol=1e-6)


def test_corpus_row_ids_are_independent_of_worker_order():
    import pandas as pd
    from experiments.icl_dynamics.extract_proprio_tables import _corpus_tables

    frames, strokes = [], []
    for era, episode, side in [("later", "b", "right"), ("earlier", "c", "left"), ("later", "b", "left")]:
        key = dict(era=era, episode_id=episode, side=side)
        frames.append(pd.DataFrame(key | dict(stamp_s=[1., 2.])))
        strokes.extend(key | dict(start_s=t, stroke_idx=i) for i, t in enumerate([1., 2.]))
    a, j = _corpus_tables(frames, strokes)
    b, k = _corpus_tables(frames[::-1], strokes[::-1])
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(j, k)
    for table, stamp in [(a, "stamp_s"), (j, "start_s")]:
        assert table.set_index(["era", "episode_id", "side", stamp]).index.is_monotonic_increasing
        assert table.index.equals(pd.RangeIndex(6))
