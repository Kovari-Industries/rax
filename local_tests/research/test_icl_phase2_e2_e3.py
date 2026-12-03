"""Phase 2 contracts. All CPU fixtures are synthetic and independent of the host corpus."""
import itertools
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from auto_research_agent.api.dynamics_impedance import estimate_external_wrench, jetson105_default
from experiments.icl_dynamics import phase2 as p
from experiments.icl_dynamics import run_e2_gravity_sag as e2, run_e3_external_wrench as e3
from experiments.icl_dynamics.models import (CalibratedPhysicsAdapter, KumoTabularAdapter, LightGBMAdapter,
                                             MLPAdapter, PredictionResult, TabICLv2Adapter, project_torque_to_wrench,
                                             regression_metrics, select_context_indices)


def test_exact_feature_allowlists():
    banned = ("q_cmd_", "q_err_", "dq_err_", "sag_obs_", "wrench_ana_", "tau_ext_", "tau_g_loaded_")
    for hist, effort, hold in itertools.product((False, True), repeat=3):
        cols = e2.e2_features(hysteresis=hist, measured_effort=effort, hold_ablation=hold)
        assert not any(col.startswith(banned) for col in cols)
        assert set(cols).isdisjoint(p.joints("tau")) == (not effort)
        assert ("dtau_hist_100ms_0" in cols) == (effort and hist)
        assert ("approach_sign_6" in cols) == hist
        if hold and not hist and not effort:
            assert set(cols) == set(p.joints("q", "dq", "tau_g", "kp", "kd", "ff") + list(p.PALM))
    for temp in (True, False):
        cols = e3.e3_features(with_temp=temp)
        assert not any(c.startswith((*banned, "dtau_", "jaw_", "sag_", "dq_cmd_")) for c in cols)
        assert {c for c in cols if c.startswith("tau_")} == set(p.joints("tau_g"))
        assert ("t_mos_6" in cols) == temp
        assert len(cols) == len(set(cols))


def test_context_selection():
    rng = np.random.default_rng(8)
    x = pd.DataFrame(rng.normal(size=(80, 7)), columns=p.joints("q"))
    x["stamp_s"] = rng.permutation(len(x))
    uniform = select_context_indices(x, 16, seed=3)
    np.testing.assert_array_equal(uniform, select_context_indices(x, 16, seed=3))
    assert len(set(uniform)) == 16
    x.iloc[0, 0] = np.nan
    assert select_context_indices(x, 1, "pose_knn", query=x.iloc[[55]]).item() == 55
    q = x.iloc[[55]].assign(tau_0=1e20, q_err_4=-1e30)
    np.testing.assert_array_equal(select_context_indices(x, 6, "pose_knn", query=q),
                                  select_context_indices(x, 6, "pose_knn", query=x.iloc[[55]]))
    recent = select_context_indices(x, 5, "recency")
    np.testing.assert_array_equal(x.stamp_s.iloc[recent], np.arange(75, 80))
    domain = np.arange(len(x)) < 35
    for k in (0, 8, 16):
        idx = select_context_indices(x, 16, target_mask=domain, k_target=k)
        assert len(set(idx)) == 16 and domain[idx].sum() == k
    idx = select_context_indices(x, 16, strata=domain)
    assert domain[idx].sum() == 8
    with pytest.raises(ValueError):
        select_context_indices(x, 50, target_mask=domain, k_target=40)


def test_projection_matches_production_at_singular_and_regular_poses():
    rng = np.random.default_rng(3)
    J = rng.normal(size=(5, 6, 7))
    J[1, :2] = 0
    gravity, measured, dq = rng.normal(size=(3, len(J), 7))
    cfg = jetson105_default("left")
    residual = measured - gravity - cfg.coulomb_friction_nm * np.tanh(dq/.002)
    for damping in (.01, .13, 0.):
        expected = [estimate_external_wrench(j, t, g, v, cfg, damping)["wrench_base"]
                    for j, t, g, v in zip(J, measured, gravity, dq)]
        np.testing.assert_allclose(project_torque_to_wrench(J, residual, damping), expected, atol=2e-10)


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(41)
    x = pd.DataFrame(rng.normal(size=(120, 28)), columns=p.joints("dq", "tau_g", "ddq", "approach_sign"))
    y = .55*x[p.joints("tau_g")].to_numpy() + np.tanh(x[p.joints("dq")].to_numpy()/.002)*.15 + .2
    x["missing_sensor"] = np.nan
    x.loc[::5, "ddq_1"] = np.inf
    return x.iloc[:96], y[:96], x.iloc[96:], y[96:]


@pytest.mark.parametrize("model", [CalibratedPhysicsAdapter(alpha=1e-5),
                                   CalibratedPhysicsAdapter("full_ridge"), LightGBMAdapter(), MLPAdapter(epochs=3)])
def test_regressor_shapes_and_context_only_fit(model, regression_data):
    xc, y, xq, truth = regression_data
    r = model.fit_predict(xc, y, xq)
    assert r.pred.shape == truth.shape and np.isfinite(r.pred).all()
    assert r.fit_ms > 0 and r.predict_ms >= 0 and r.q10 is None
    if isinstance(model, CalibratedPhysicsAdapter) and model.mode == "per_joint":
        np.testing.assert_allclose(r.pred, truth, atol=5e-6)
        changed = xq.copy()
        changed["tau_g_1"] = 1e3
        np.testing.assert_allclose(model.fit_predict(xc, y, changed).pred[:, 0], r.pred[:, 0])


def test_metrics_and_interval_sharpness():
    y = np.array([[0., 0.], [2., 4.]])
    pred = np.array([[0., 0.], [2., 2.]])
    r = regression_metrics(y, pred, pred - .5, pred + .5)
    np.testing.assert_allclose(r["mae"], [0, 1])
    np.testing.assert_allclose(r["rmse"], [0, np.sqrt(2)])
    assert r["overall_rmse"] == 1 and r["r2"] == .75
    assert r["coverage_80"] == .75 and r["mean_interval_width"] == 1
    assert r["coverage_80_per_joint"] == [1., .5]
    assert regression_metrics(y*0, pred)["r2"] is None
    with pytest.raises(ValueError):
        regression_metrics(y, pred, pred+1, pred-1)


def test_teachers_with_all_missing_sensors():
    x = np.full((20, 3), np.nan)
    y = np.arange(140).reshape(20, 7)
    for teacher in (KumoTabularAdapter(), TabICLv2Adapter()):
        result = teacher.fit_predict(x, y, x[:2])
        for attr, level in (("q10", .1), ("pred", .5), ("q90", .9)):
            ref = np.broadcast_to(np.quantile(y, level, axis=0), (2, 7))
            np.testing.assert_allclose(getattr(result, attr), ref)


def test_query_labels_do_not_enter_residual_fit_or_intervals(tmp_path, monkeypatch, regression_data):
    xc, y, xq, truth = regression_data
    labels = p.joints("q_err")
    d = pd.concat([xc, xq]).assign(side="left", era="test", episode_id="train",
                                    stamp_s=np.arange(len(xc) + len(xq)), jaw_q=0., carriage_m=.3)
    d[labels] = np.vstack([y, truth])
    d.loc[xq.index, "episode_id"] = "test"
    args = SimpleNamespace(device="cpu", seed=0, quick=False, query_rows=len(xq),
                           urdf="fixture", arm_parquet=tmp_path / "test.parquet")
    trial = p.Trial("2.3", "residual", xc.index.to_numpy(), xq.index.to_numpy(),
                    ("teacher",), tuple(xc.columns), residual=True)
    raw = CalibratedPhysicsAdapter().fit_predict(xc, y, pd.concat([xc, xq])).pred

    class Teacher:
        def fit_predict(self, c, residual, q):
            assert list(c) == list(q) == list(xc)
            np.testing.assert_allclose(residual, y - raw[:len(xc)], atol=2e-6)
            center = np.tile(residual.mean(axis=0), (len(q), 1))
            return PredictionResult(center, center - .1, center, center + .2)

    monkeypatch.setattr(p, "_adapters", lambda *args: {"calibrated_physics": CalibratedPhysicsAdapter(),
                                                       "teacher": Teacher()})
    seen = []
    for poison in (0., 1e5):
        d.loc[xq.index, labels] = truth + poison
        d.to_parquet(args.arm_parquet, index=False)
        p.evaluate(args, [trial], "q_err", [], None, lambda _, q, r, m: seen.append(r))
    for attr in ("pred", "q10", "q50", "q90"):
        np.testing.assert_array_equal(getattr(seen[0], attr), getattr(seen[1], attr))
    expected = raw[len(xc):] + (y - raw[:len(xc)]).mean(axis=0)
    np.testing.assert_allclose(seen[0].pred, expected, atol=2e-6)
    np.testing.assert_allclose(seen[0].q10, expected - .1, atol=2e-6)
    np.testing.assert_allclose(seen[0].q90, expected + .2, atol=2e-6)


def test_temporal_and_episode_boundaries():
    d = pd.DataFrame(dict(episode_id=list("aaaabbbbcccc"), stamp_s=[0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10]))
    c, q = p.episode_split(d, ["a"])
    assert set(c.episode_id).isdisjoint(q.episode_id)
    assert set(c.stamp_s).isdisjoint(q.stamp_s)
    assert set(e3.causal_pool(d, d.iloc[4:6]).stamp_s) == {0, 1, 2}


@pytest.fixture
def corpus_index():
    parts = []
    def episode(era, ep, side, start, temp=25., n=600):
        rng = np.random.default_rng(start)
        part = pd.DataFrame(rng.normal(0, .3, (n, 7)), columns=p.joints("q"))
        parts.append(part.assign(era=era, side=side, episode_id=ep, stamp_s=start + np.arange(n)/50.,
                                 is_low_speed=np.arange(n)%2 == 0, is_known_freespace=era=="sysid_unloaded",
                                 palm_z=.9, jaw_q=-.3, jaw_dq=0., t_rotor_0=temp))
    for side in ("left", "right"):
        for i in range(6):
            episode("dec_towel", f"dec{i}", side, 100*i)
        for i in range(3):
            episode("oct_damiao", f"oct{i}", side, 1000+100*i, temp=[21., 24., 38.][i], n=1200)
        for i, name in enumerate(("staging6", "startup5", "startup8")):
            episode("sysid_unloaded", f"run__{name}__{side}", side, 2000+100*i)
    for i, name in enumerate((*e2.TRAIN_HOLDS, *e2.TEST_HOLDS, "gravity-hold-attended")):
        episode("sysid_305g", f"loaded__{name}__snapshot", "left", 3000+100*i)
    return pd.concat(parts, ignore_index=True)


def test_all_e2_suites_and_nested_transfer_budgets(corpus_index):
    d = corpus_index[corpus_index.is_low_speed]
    plans = e2.plan_trials(d, SimpleNamespace(quick=False, query_rows=30, seed=2))
    assert {s.suite for s in plans} == {"2.1", "2.2", "2.3", "2.4", "2.5"}
    direct = [s for s in plans if s.suite == "2.1" and s.variant == "state"]
    assert len(direct) == 8 and all(len(s.context) == 512 for s in direct)
    transfers = {}
    for t in plans:
        c, q = d.loc[t.context], d.loc[t.query]
        assert set(c.episode_id).isdisjoint(q.episode_id)
        assert set(c.stamp_s).isdisjoint(q.stamp_s)
        if t.suite == "2.2":
            assert {ep.split("__")[1] for ep in c.episode_id} == set(e2.TRAIN_HOLDS)
        if t.suite not in ("2.4", "2.5"):
            continue
        k = t.details["k_target"]
        assert len(c) == 384+k
        if t.suite == "2.5":
            assert (c.side == "right").sum() == k
        else:
            assert (c.era == q.era.iloc[0]).sum() == k
        if t.split in transfers:
            prev = transfers[t.split]
            np.testing.assert_array_equal(prev.query, t.query)
            np.testing.assert_array_equal(prev.context, t.context[:len(prev.context)])
        transfers[t.split] = t
    assert {t.details["k_target"] for t in transfers.values()} == {128, 256}


def test_all_e3_suites_and_strictly_causal_drift(corpus_index):
    d = corpus_index
    plans = e3.plan_trials(d, SimpleNamespace(quick=False, query_rows=32, seed=5))
    assert {s.suite for s in plans} == {"3.1", "3.2", "3.3", "3.4"}
    for t in plans:
        c, q = d.loc[t.context], d.loc[t.query]
        assert "sysid_305g" not in c.era.values
        if t.suite == "3.3":
            assert c.stamp_s.max() < q.stamp_s.min()
            if t.details["regime"] == "hot":
                assert q.t_rotor_0.min() >= max(30, t.details["hot_min_c"])
            if t.selection == "recency":
                prior = d[(d.episode_id == q.episode_id.iloc[0]) & (d.side == q.side.iloc[0])
                          & (d.stamp_s < q.stamp_s.min())]
                np.testing.assert_array_equal(c.index, prior.sort_values("stamp_s").tail(256).index)
            else:
                assert c.t_rotor_0.max() <= t.details["cool_max_c"]
        else:
            assert set(c.episode_id).isdisjoint(q.episode_id)
        if t.suite == "3.2":
            assert q.is_low_speed.all()
            if t.details["context_pool"] == "overlap_only":
                assert set(c.era) == {"sysid_unloaded"} and q.q_3.max() <= .52


def test_known_wrench_injection_and_interval_projection():
    J = np.broadcast_to(np.eye(6, 7), (15, 6, 7))
    free = np.full((15, 7), 3.)
    w, obs = e3.injection(J, free, 82)
    np.testing.assert_allclose(project_torque_to_wrench(J, obs-free, 0), w)
    low, high = e3.force_interval(J, obs, free-.1, free+.1)
    assert ((low <= w[:, :3]) & (w[:, :3] <= high)).all()
    np.testing.assert_allclose(high-low, .2/(1+.01**2))
    # Exhaustive signed-corner check for a coupled Jacobian.
    J = np.random.default_rng(6).normal(size=(1, 6, 7))
    corners = np.array(list(itertools.product([-.3, .8], repeat=7)))
    projected = project_torque_to_wrench(J, obs[:1] - corners)
    lo, hi = e3.force_interval(J, obs[:1], np.full((1,7), -.3), np.full((1,7), .8))
    np.testing.assert_allclose(lo[0], projected[:, :3].min(axis=0))
    np.testing.assert_allclose(hi[0], projected[:, :3].max(axis=0))


def test_sag_units_and_direction_metrics():
    y = np.tile(np.array([-.01, .01])[:, None], (1, 7))
    q = pd.DataFrame(np.column_stack([y, np.sign(y)]), columns=p.joints("q_err", "approach_sign"))
    q[p.joints("q_cmd")] = 0.
    J = np.broadcast_to(np.eye(6, 7), (2, 6, 7))
    r = e2.sag_metrics(SimpleNamespace(suite="2.2"), q, PredictionResult(y*2), J)
    assert r["palm_z_rmse_mm"] == 10
    assert r["palm_3d_rmse_mm"] == pytest.approx(10*np.sqrt(3))
    assert r["direction"]["J7"]["positive"]["sign_accuracy"] == 1
    assert r["direction"]["J4"]["predicted_separation_rad"] == .04
    assert r["direction"]["J4"]["matched_separation_sign_accuracy"] == 1


def test_kumo_batches_distinct_targets_chunks_and_reuses_weights(monkeypatch):
    import torch
    from experiments.icl_dynamics import benchmark_icl_orin as bench

    calls = []
    class FakeKumo(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["task"] == "regression" and kwargs["pretrained"]
            calls.append("load")

        def fit(self, xc, yc, **kwargs):
            assert xc.shape == (7, 8, 3) and yc.shape == (7, 8, 1)
            assert not torch.equal(yc[0], yc[1])
            assert kwargs["recipe"] == "fast" and kwargs["estimator_batch_size"] is None
            calls.append("fit")

        def predict(self, x):
            calls.append(x.shape[1])
            assert x.shape[0] == 7
            return SimpleNamespace(numerical=torch.arange(999).expand(7, x.shape[1], -1))

        def clear(self):
            calls.append("clear")

    monkeypatch.setitem(sys.modules, "sdm.models", SimpleNamespace(KumoTabular=FakeKumo))
    monkeypatch.setattr(bench, "_make_fast_controls_recipe",
                        lambda dtype, average_estimators: "fast" if not average_estimators else "wrong")
    x = np.arange(24).reshape(8, 3)
    y = np.ones((8, 7))
    for j in range(7):
        y[:, j] = np.roll([-1., 1., -1., 1., -1., 1., -1., 1.], j)
    adapter = KumoTabularAdapter(device="cpu", chunk_size=2)
    for _ in range(2):
        r = adapter.fit_predict(x, y, x[:5])
        for arr, value in ((r.q10, 99), (r.pred, 499), (r.q50, 499), (r.q90, 899)):
            np.testing.assert_array_equal(arr, np.full((5, 7), value))
    assert calls == ["load"] + ["fit", 2, 2, 1, "clear"]*2


def test_offline_kumo_cuda_when_cached(regression_data):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        hf_hub_download("nvidia/Kumo-Tabular", "small/regressor.pt", revision="v1.0.1", local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("Kumo-S checkpoint unavailable in local cache")
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    xc, y, xq, _ = regression_data
    adapter = KumoTabularAdapter(device="cuda", chunk_size=4)
    result = adapter.fit_predict(xc.iloc[:24], y[:24], xq.iloc[:5])
    for arr in (result.pred, result.q10, result.q50, result.q90):
        assert arr.shape == (5, 7) and np.isfinite(arr).all()
    assert (result.q10 <= result.q50).all() and (result.q50 <= result.q90).all()
