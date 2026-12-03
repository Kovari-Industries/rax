"""The portable feature contract, task masks and offline verification protocol."""
import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import torch

from auto_research_agent.api.dynamics_impedance import jetson105_default
from experiments.icl_dynamics import phase2 as p, unified_small_model as u
from experiments.icl_dynamics.e6_students import MicroResMLPQuantile, OnlineRidgeStudent, export_student_json
from experiments.icl_dynamics.extract_proprio_tables import compute_episode_arm_dataframe
from experiments.icl_dynamics.urdf_dynamics import URDFArmDynamics
from local_tests.unit.test_icl_urdf_dynamics import _write_synthetic_urdf


@pytest.fixture(autouse=True)
def torch_state():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        yield
    torch.set_num_threads(threads)


@pytest.fixture
def urdf(tmp_path):
    path = _write_synthetic_urdf(tmp_path / "both.urdf")
    tree = ET.parse(path)
    for element in list(tree.getroot()):
        if element.get("name", "").startswith("left_"):
            right = ET.fromstring(ET.tostring(element).replace(b"left_", b"right_"))
            # Use different link masses to detect a swapped URDF during augmentation.
            for mass in right.iter("mass"):
                mass.set("value", str(2 * float(mass.get("value"))))
            tree.getroot().append(right)
    tree.write(path)
    return path


def test_exact_contract():
    def joint(*prefixes):
        return [f"{prefix}_{i}" for prefix in prefixes for i in range(7)]
    expected = (joint("q", "dq", "ddq", "tau_g", "kp", "kd", "ff", "sag_ana", "temp_max")
                + ["side_sign"] + joint("approach_sign", "dq_hist_20ms", "dq_hist_100ms",
                                        "dq_hist_300ms", "vel_rms_100ms"))
    assert list(u.UNIFIED_FEATURES) == expected and len(set(expected)) == 99
    forbidden = ["carriage_m", "palm_x", "palm_y", "palm_z", "palm_vx", "palm_vy", "palm_vz", *joint("tau")]
    assert set(expected).isdisjoint(forbidden)
    assert list(u.UNIFIED_TARGETS) == joint("q_err", "tau_free_res")


def test_fit_gravity_scale():
    g = np.tile([-2., 1., 3.], (7, 1)).T.copy()
    g[:, -1] = 0.
    slope = np.array([-.5, .45, .5, .55, 1.8, 2.5, .4])
    # This residual is orthogonal to gravity, but changes the mean of tau / tau_g.
    torque = g * slope + np.array([1., 2., 0.])[:, None]
    free = pd.DataFrame(g, columns=p.joints("tau_g"))
    free[p.joints("tau")] = torque
    np.testing.assert_allclose(u.fit_gravity_scale(free), [.1, .45, .5, .55, 1.8, 2., 1.])
    with pytest.raises(ValueError, match="free-space"):
        u.fit_gravity_scale(free.iloc[:0])


def test_signed_labels_and_frame_purity(urdf):
    count = 3
    q = np.tile(np.linspace(-.4, .3, 7), (count, 1))
    sag = np.linspace(-.01, .02, 7)
    command = q + sag
    zero = np.zeros(count)
    joint_zero = np.zeros_like(q)
    dynamics = URDFArmDynamics(urdf, "left", include_subtree_masses=False)
    gravity = dynamics.compute(q)["tau_gravity_nm"]
    scale = np.linspace(.44, .55, 7)
    residual = np.linspace(.05, .2, 7)
    free = scale * gravity + residual
    df = compute_episode_arm_dataframe(
        era="sysid_unloaded", episode_id="signed", side="left", stamps_s=np.arange(count) / 50.,
        q=q, q_cmd=command, dq=joint_zero, dq_cmd=joint_zero, tau=free, kp=joint_zero+10,
        kd=joint_zero, ff=joint_zero, t_rotor=joint_zero+24, t_mos=joint_zero+27,
        carriage_m=zero, jaw_dq=zero, jaw_q=zero, jaw_tau=zero, jaw_cmd=zero,
        has_damiao_telemetry=zero.astype(bool), config=jetson105_default("left"), urdf_dyn=dynamics)
    df["side"] = ["left", "right", "left"]
    df["t_rotor_0"], df["t_mos_0"] = [np.nan, 26., np.nan], [24., np.nan, np.nan]
    before = df.copy()
    frame = u.build_unified_frame(df, scale)
    pd.testing.assert_frame_equal(before, df)
    np.testing.assert_equal(frame.temp_max_0.to_numpy(), [24., 26., np.nan])
    np.testing.assert_equal(frame.side_sign.to_numpy(), [1., -1., 1.])
    err_hat = frame.loc[:, u.UNIFIED_TARGETS[:7]].to_numpy()
    np.testing.assert_allclose(err_hat, command - q, atol=1e-7)
    q_cmd_comp = command + err_hat
    np.testing.assert_allclose(q_cmd_comp - sag, command, atol=1e-7)
    tau_res_hat = frame.loc[:, u.UNIFIED_TARGETS[7:]].to_numpy()
    np.testing.assert_allclose(tau_res_hat, np.tile(residual, (count, 1)), atol=2e-6)
    external = np.array([0., -1., 0., 2., 0., 0., .5])
    np.testing.assert_allclose(free + external - (scale * gravity + tau_res_hat),
                               np.tile(external, (count, 1)), atol=2e-6)
    with pytest.raises(ValueError, match="arm"):
        u.build_unified_frame(df.assign(side="unknown"), scale)


def test_split_conformal_coverage_and_exact_rank():
    rng = np.random.default_rng(11)
    y = rng.normal(size=(10000, 2)) * [1, 3]
    band = np.broadcast_to([-.1, 0., .1], (*y.shape, 3))
    cal, test = slice(0, 4000), slice(4000, None)
    mask = np.ones((4000, 2), dtype=bool)
    mask[::2, 1] = False
    radius = u.compute_conformal_radius(band[cal], y[cal], mask=mask)
    scores = np.abs(y[cal]) - .1
    for j in range(2):
        v = np.sort(scores[mask[:, j], j])
        assert radius[j] == v[int(np.ceil(.8 * (len(v) + 1))) - 1]
    assert (np.abs(y[test]) <= .1).mean() < .1
    np.testing.assert_allclose((np.abs(y[test]) <= .1 + radius).mean(0), .8, atol=.025)
    np.testing.assert_array_equal(u.compute_conformal_radius(band[cal], y[cal]*0), [0., 0.])
    with pytest.raises(ValueError, match="Too few"):
        u.compute_conformal_radius(band[:2], y[:2])
    with pytest.raises(ValueError, match="mask"):
        u.compute_conformal_radius(band[cal], y[cal], mask=[True, False])


def test_masked_loss_and_ridge():
    pred = torch.zeros(3, 14, 3, requires_grad=True)
    hard = torch.full((3, 14), torch.nan)
    hard[0, :7], hard[1, 7:] = 1., -1.
    teacher = torch.zeros_like(pred)
    teacher[2] = 3.
    loss = u.masked_distillation_loss(pred, teacher, hard, torch.ones(14))
    loss.backward()
    assert torch.all(pred.grad[0, :7] < 0) and torch.all(pred.grad[1, 7:] > 0)
    assert not torch.any(pred.grad[0, 7:]) and not torch.any(pred.grad[1, :7])
    assert torch.all(pred.grad[2] < 0)  # Both tasks get soft labels on every perturbation.
    assert torch.all(pred.grad[2, :, 1].abs() > pred.grad[2, :, 0].abs())
    net = MicroResMLPQuantile(99, 14)
    ridge = OnlineRidgeStudent(net, ridge_alpha=.01)
    x = torch.ones(16, 99)
    base = net(x).detach()
    y = base[..., 1] + torch.arange(14) / 10
    torch.testing.assert_close(ridge(x, ridge.adapt(x[:0], y[:0])), base)
    adapted = ridge(x, ridge.adapt(x, y))
    torch.testing.assert_close(adapted[..., 1], y, atol=.002, rtol=0.)
    torch.testing.assert_close(adapted.diff(dim=-1), base.diff(dim=-1))


def test_export_radius_and_gravity_scale_contract(tmp_path):
    path = tmp_path / "student.json"
    net = MicroResMLPQuantile(99, 14)
    default = export_student_json(net, path)
    assert default["conformal_radius"] == [0.] * 14 and default["gravity_scale"] == []
    radius = np.linspace(0., .13, 14)
    scale = np.linspace(.44, .55, 7)
    export_student_json(net, path, conformal_radius=radius, gravity_scale=scale)
    schema = json.loads(path.read_text())
    assert schema["classes"] == []
    assert schema["schema_version"] == 1 and schema["conformal_radius"] == radius.tolist()
    assert schema["gravity_scale"] == scale.tolist()
    for invalid in (1., [], scale[:6], scale[:, None], [0., *scale[1:]], -scale,
                    scale*np.nan, np.full(7, np.inf), scale + 1j):
        with pytest.raises(ValueError, match="gravity_scale"):
            export_student_json(net, path, gravity_scale=invalid)
    for invalid in (0., [0.], np.zeros((14, 1)), -np.ones(14), radius*np.nan,
                    np.full(14, np.inf), radius + 1j):
        with pytest.raises(ValueError, match="conformal_radius"):
            export_student_json(net, path, conformal_radius=invalid)
    clf = MicroResMLPQuantile(4, 2, task="classification")
    for empty in (None, []):
        assert export_student_json(clf, path, conformal_radius=empty)["conformal_radius"] == []
    with pytest.raises(ValueError, match="Classification"):
        export_student_json(clf, path, conformal_radius=[0.])


def test_wrench_score_reconstructs_torque_and_counts_free_ticks():
    n = 5
    g = np.full((n, 7), 10.)
    scale = np.linspace(.4, .6, 7)
    residual = .5
    free_hat = scale * g + residual
    tau = free_hat.copy()
    tau[:, 2] += [0., 2., 3., -4., 10.]
    tau[0, 0] += 20.  # Tangential force does not trigger the normal-force check.
    query = pd.DataFrame(tau, columns=p.joints("tau"))
    query[p.joints("tau_g")] = g
    query["free"] = [True, True, True, True, False]
    jac = np.broadcast_to(np.eye(6, 7), (n, 6, 7))
    q = np.full((n, 14, 3), residual) + [-.25, 0., .25]
    radius = np.full(14, .75)
    score = u._score_quantiles(query, q, radius, "wrench", jac, scale)
    assert score["conformal_contact_false_alarm_rate"] == .5
    assert score["torque_rmse_nm"] == pytest.approx(np.sqrt(np.mean((tau - free_hat)**2)))
    q[:, u.TORQUE] += (g * scale)[..., None]
    assert u._score_quantiles(query, q, radius, "wrench", jac, scale, direct=True) == score


def test_recording_groups_follow_shared_arms_sessions_and_clocks():
    rows = pd.DataFrame({
        "episode_id": ["a__left_arm", "a__right_arm", "b", "b", "c", "independent"],
        "trial_session": ["", "trial", "trial", "", "", ""],
        "stamp_s": [1., 2., 5., 7., 6., 10.],
        "era": ["sysid_unloaded"] * 6,
    })
    groups = u._recording_groups(rows).to_numpy()
    assert np.all(groups[:5] == groups[0]) and groups[-1] != groups[0]


def _corpus(path, urdf, groups=4):
    parts = []
    def episode(era, name, side, start, temp=24., n=80):
        rng = np.random.default_rng(start)
        q = rng.uniform(-.5, .5, (n, 7)).astype(np.float32)
        tg = p._dynamics(urdf, side).compute(q)["tau_gravity_nm"]
        raw = set(u.UNIFIED_FEATURES) - {"side_sign", *p.joints("temp_max")}
        df = pd.DataFrame(0., index=np.arange(n), columns=sorted(raw), dtype=np.float32)
        df[p.joints("q")], df[p.joints("tau_g")] = q, tg
        df[p.joints("kp")] = 10.
        df[p.joints("tau")] = .5 * tg + (1000. if era == "dec_towel" else .2)
        df[p.joints("q_err")] = q * .01
        df[p.joints("t_rotor")], df[p.joints("t_mos")] = temp, np.nan
        df = df.assign(era=era, episode_id=name, side=side, trial_session="", stamp_s=start+np.arange(n)/50,
                       is_low_speed=np.arange(n)%3 != 0, is_known_freespace=era == "sysid_unloaded",
                       palm_z=.9, jaw_q=-.2, jaw_dq=0., carriage_m=.3)
        df.loc[~df.is_low_speed, p.joints("q_err")] = 500.
        df.loc[0, p.joints("q_err")] = np.nan
        if era == "sysid_unloaded":
            df.loc[::5, "is_known_freespace"] = False
            df.loc[~df.is_known_freespace, p.joints("tau")] = 1000.
        if era == "oct_damiao":
            df.loc[::5, "palm_z"] = .6
            df.loc[df.palm_z < .8, p.joints("tau")] = 1000.
        parts.append(df)

    for side in ("left", "right"):
        for i in range(groups):
            episode("dec_towel", f"dec{i}", side, 1000+100*i)
            episode("sysid_unloaded", f"sys__startup{i}__{side}_arm", side, 2000+100*i)
            episode("oct_damiao", f"oct{i}", side, 3000+100*i, temp=45. if i == 3 else 24., n=240)
    for i, name in enumerate((*u.sag.TRAIN_HOLDS, *u.sag.TEST_HOLDS)):
        episode("sysid_305g", f"loaded__{name}__snapshot", "left", 4000+100*i)
    pd.concat(parts, ignore_index=True).to_parquet(path / "arm_samples.parquet")


def test_full_plan_caps_final_fit_calibration_and_folds(tmp_path, urdf):
    _corpus(tmp_path, urdf, groups=6)
    index, _ = u._read_index(tmp_path / "arm_samples.parquet")
    # Give each stratum enough rows to exercise the full-mode limits.
    index = pd.concat([index] * 16, ignore_index=True)
    args = SimpleNamespace(quick=False, seed=5)
    train, cal, folds, _, thermal = u._plan(index, args)
    held = {query.group.iloc[0] for _, query in thermal}
    pool = index[index.clean & ~index.group.isin(held)]
    fit_pool, cal_pool = u._calibration_split(pool, args.seed)
    cal_pool = cal_pool[cal_pool.sag | cal_pool.free]
    assert train.equals(u._training_sample(fit_pool, 512, args.seed).index)
    assert cal.equals(u._training_sample(cal_pool, 512, args.seed).index)
    assert len(train) < len(fit_pool) and len(cal) < len(cal_pool)
    assert [task for task, _, _ in folds] == ["sag"] * 4 + ["wrench"] * 4
    for _, fit, query in folds:
        fold_pool = fit_pool[~fit_pool.group.isin(index.loc[query, "group"])]
        assert fit.equals(u._training_sample(fold_pool, 256, args.seed).index)


def test_quick_training_and_verification(tmp_path, urdf, monkeypatch):
    _corpus(tmp_path, urdf)
    calls = []
    class Teacher:
        def __init__(self, *, device, seed, mode, allow_auto_download):
            assert device == "cpu" and mode == "fast" and allow_auto_download is False

        def fit_predict(self, support, y, query):
            assert support.shape[1] == query.shape[1] == 99 and y.shape == (len(support), 7)
            sign = u.UNIFIED_FEATURES.index("side_sign")
            assert len(support) <= 16 and np.all(support[:, sign] == support[0, sign])
            assert np.all(query[:, sign] == support[0, sign])
            assert np.isfinite(y).all() and np.max(np.abs(y)) < 100  # No towel torque.
            calls.append((support, y, query))
            lo, mid, hi = np.quantile(y, [.1, .5, .9], axis=0)
            def repeat(v):
                return np.broadcast_to(v, (len(query), 7))
            return u.models.PredictionResult(repeat(mid), repeat(lo), repeat(mid), repeat(hi))

    monkeypatch.setattr(u, "KumoAdapter", Teacher)
    out = tmp_path / "export"
    u.main(["--phase1-dir", str(tmp_path), "--urdf", str(urdf), "--output-dir", str(out),
            "--device", "cpu", "--seed", "5", "--quick"])
    report = json.loads((out / "unified_small_model_results.json").read_text())
    schema = json.loads((out / "micro_dynamics_v1.json").read_text())
    assert schema["arch"] == "micro_resmlp" and (schema["hidden"], schema["n_blocks"]) == (64, 2)
    assert schema["feature_names"] == list(u.UNIFIED_FEATURES)
    assert len(schema["gravity_scale"]) == 7 and schema["gravity_scale"] == report["gravity_scale"]
    assert np.asarray(schema["golden_outputs"]).shape == (64, 14, 3)
    assert len(schema["conformal_radius"]) == 14 and schema["conformal_radius"] == report["conformal_radius"]
    assert max(schema["conformal_radius"][:7]) < .05 and max(schema["conformal_radius"][7:]) < 1.
    assert report["offline"] and report["peak_cuda_allocated_mib"] == report["peak_cuda_reserved_mib"] == 0
    assert len(calls) == 14  # Both arms in two folds, one raw-torque ablation and one final fit.
    path = tmp_path / "arm_samples.parquet"
    source = pd.read_parquet(path)
    index, _ = u._read_index(path)
    train_ids, _, folds, _, _ = u._plan(index, SimpleNamespace(quick=True, seed=5))
    def check_training_scale(ids, result):
        rows = source.loc[ids]
        free = rows[index.loc[ids, "free"]]
        np.testing.assert_allclose(result["gravity_scale"], u.fit_gravity_scale(free))

    check_training_scale(train_ids, report)
    for (_, fit_ids, _), fold in zip(folds, report["loso"], strict=True):
        check_training_scale(fit_ids, fold)
    # Each final arm gets one sag pass followed by one residual pass.
    final_calls = calls[-4:]
    for support, residual, query in final_calls[1::2]:
        side = "left" if support[0, u.UNIFIED_FEATURES.index("side_sign")] == 1 else "right"
        clean = source.loc[train_ids]
        clean = clean[clean.side.eq(side)]
        support_rows = clean.set_index("q_0").loc[support[:, 0]]
        g = support_rows[p.joints("tau_g")].to_numpy()
        np.testing.assert_allclose(residual, support_rows[p.joints("tau")] - g*report["gravity_scale"])
        n = len(clean)
        assert len(query) == 3*n
        np.testing.assert_array_equal(query[:n, 0], clean.q_0)
        assert (clean.era.eq("dec_towel") & ~clean.is_low_speed).any()
        arm = pd.DataFrame(query[n:], columns=u.UNIFIED_FEATURES)
        expected = p._dynamics(urdf, side).compute(arm[p.joints("q")].to_numpy())["tau_gravity_nm"]
        np.testing.assert_allclose(arm[p.joints("tau_g")], expected, atol=2e-5)
        mit = np.array(jetson105_default(side).mit)
        np.testing.assert_allclose(arm[p.joints("sag_ana")], np.where(mit, expected/10., 0.), atol=2e-5)
    def recordings(population):
        return {key.split("/")[-1].removesuffix("__left_arm").removesuffix("__right_arm")
                for key in population["episodes"]}
    cal = recordings(report["calibration"])
    train = recordings(report["training"])
    assert train.isdisjoint(cal)
    assert set("/".join(key.split("/")[:2]) for key in report["training"]["episodes"]) == {
        f"{era}/{side}" for era in u.GENERAL_ERAS for side in ("left", "right")}
    for fold in report["loso"]:
        assert {arm["side"] for arm in fold["arms"]} == {"left", "right"}
        for arm in fold["arms"]:
            assert recordings(arm["query"]).isdisjoint(cal | recordings(fold["training"]))
            assert {"calibrated_physics", "analytical", "unified"} <= arm["models"].keys()
            score = arm["models"]["unified"]
            assert score["conformal_coverage_80"] >= score["raw_coverage_80"]
            if fold["task"] == "sag":
                assert score["palm_3d_rmse_mm"] >= 0
            else:
                assert score["false_force_rms_n"] >= 0 and "direct_raw_tau" in arm["models"]
                assert 0. <= score["conformal_contact_false_alarm_rate"] <= 1.
    assert [r["k"] for r in report["payload"]["curve"]] == [0, 16, 64]
    for block in report["thermal"]:
        assert block["context"]["stamp_s"][1] < block["query"]["stamp_s"][0]
        assert recordings(block["query"]).isdisjoint(train | cal)
        assert [r["k"] for r in block["curve"]] == [0, 64, 128]
