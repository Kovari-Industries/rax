"""Tests use recorded timestamps, isolated support sets and offline models."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.icl_dynamics import models as m, phase3_data as d
from experiments.icl_dynamics import run_e4_contact_onset as e4, run_e5_jaw_impedance as e5
from experiments.icl_dynamics.phase3_eval import folds
from local_tests.unit.test_icl_urdf_dynamics import _write_synthetic_urdf


def test_seldon_preprocess_uses_context_statistics_and_caps_columns():
    xc = np.tile([[-1.], [1.], [np.nan]], (1, 502))
    xc[:, 0] = 3
    xq = np.tile([[1e4], [-1e4], [np.inf]], (1, 502))
    with np.errstate(invalid="raise", divide="raise"):
        c, q = m._seldon_preprocess(xc, xq)
    assert c.dtype == q.dtype == np.float32 and c.shape == q.shape == (3, 500)
    np.testing.assert_allclose(c[:, 0], np.array([-1., 1., 0.]) / (np.sqrt(2/3) + 1e-6))
    np.testing.assert_allclose(q[:, -1], [4. + np.log1p(96.), -4. - np.log1p(96.), 0.])


def test_seldon_offline_cpu_regression():
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, (80, 3))
    y = np.column_stack([2*x[:, 0] - x[:, 1], 1e6 + .001*x[:, 2], np.full(len(x), .1)])
    adapter = m.SeldonMiniAdapter(device="cpu", batch_targets=1, chunk_size=5)
    result = adapter.fit_predict(x[:64], y[:64], x[64:])
    assert result.pred.shape == (16, 3) and np.isfinite(result.pred).all()
    for v in (result.q10, result.q50, result.q90):
        np.testing.assert_array_equal(v[:, 2], y[64:, 2])
    np.testing.assert_array_equal(result.pred, result.q50)
    assert (result.q10 <= result.q50).all() and (result.q50 <= result.q90).all()
    baseline = y[:64, :2].mean(axis=0)
    assert (abs(result.pred[:, :2] - y[64:, :2]).mean(0) < abs(baseline - y[64:, :2]).mean(0)).all()
    assert result.fit_ms > 0 and result.predict_ms > 0
    assert next(adapter._model.parameters()).device.type == "cpu"


def test_seldon_regression_without_network():
    x = np.arange(16)[:, None]
    adapter = m.SeldonMiniAdapter(device="cpu")
    constant = adapter.fit_predict(x, np.full((16, 2), .1), x[:3])
    empirical = adapter.fit_predict(np.ones_like(x), x, x[:3])
    for attr, level in (("q10", .1), ("q50", .5), ("q90", .9)):
        np.testing.assert_array_equal(getattr(constant, attr), np.full((3, 2), .1))
        np.testing.assert_allclose(getattr(empirical, attr), np.full((3, 1), np.quantile(x, level)))
    assert adapter._model is None


def test_seldon_offline_cpu_classifier():
    rng = np.random.default_rng(7)
    centers = np.array([[-3., 0.], [0., 3.], [3., 0.]])
    x = np.repeat(centers, 12, axis=0) + rng.normal(0, .1, (36, 2))
    y = np.repeat(["slip", "air", "cloth"], 12)
    classes = ("cloth", "unseen", "slip", "air")
    adapter = m.SeldonMiniClassifierAdapter(device="cpu", chunk_size=2)
    result = adapter.fit_predict_proba(x, y, centers, classes=classes)
    assert result.proba.shape == (3, 4) and result.classes == classes
    np.testing.assert_allclose(result.proba.sum(1), 1., atol=1e-6)
    np.testing.assert_array_equal(result.proba[:, 1], 0.)
    np.testing.assert_array_equal(result.pred_idx, [2, 3, 0])
    assert result.fit_ms > 0 and result.predict_ms > 0


def test_seldon_classifier_context_guards():
    x = np.arange(12)[:, None]
    adapter = m.SeldonMiniClassifierAdapter(device="cpu")
    for c, y, expected in [(x, [2]*12, [0, 1, 0]), (x*0, [1]*3 + [2]*9, [.25, .75, 0])]:
        result = adapter.fit_predict_proba(c, y, x[:2], classes=(1, 2, 3))
        np.testing.assert_allclose(result.proba, [expected, expected])
    with pytest.raises(ValueError, match="10"):
        adapter.fit_predict_proba(x*0, np.arange(12), x[:1])
    assert adapter._model is None


def test_phase3_host_inputs_and_workspace_outputs(tmp_path, monkeypatch):
    from experiments.icl_dynamics import phase3_eval as ev

    workspace, host = tmp_path / "workspace", tmp_path / "host"
    staged, output = workspace / "inputs", workspace / "out"
    staged.mkdir(parents=True)
    host.mkdir()
    monkeypatch.setattr(d, "REPO_ROOT", workspace)
    monkeypatch.setattr(d, "INPUTS", staged)
    monkeypatch.setattr(ev, "REPO_ROOT", workspace)
    monkeypatch.setattr(ev, "PHASE3", output)
    urdf = host / "production.urdf"
    monkeypatch.setattr(ev, "DEFAULT_URDF", urdf)
    monkeypatch.setattr(sys, "argv", ["e4", "--phase1-dir", str(host), "--phase3-dir", str(host),
                                     "--device", "cpu"])
    args = ev.arguments("e4_contact_onset")
    assert args.urdf == urdf and args.phase1_dir == args.phase3_dir == host
    assert args.out == output / "e4_contact_onset_results.json"
    (staged / "production.urdf").touch()
    assert ev.arguments("e4_contact_onset").urdf == staged / "production.urdf"
    assert d.input_path(host, "bags", d.DEFAULT_DEC_BAGS_DIR) == host / "bags"

    session = host / d.TRIAL5
    actions = session / "agent-workspace/output/t5-actions"
    actions.mkdir(parents=True)
    (actions / "t5-l-hover.json").write_text(json.dumps(
        {"before": {"source_us": 1000000}, "after": {"source_us": 2000000}}))
    (session / "mcp.jsonl").write_text("{}\n")
    rows, rejected = d.read_actions(host)
    assert not rejected and [row["action_name"] for row in rows] == ["t5-l-hover"]
    args.out = host / "result.json"
    with pytest.raises(ValueError, match="Output"):
        ev.finish({}, args)
    with pytest.raises(ValueError, match="Output"):
        d.build(host, host / "out", host)
    assert not args.out.exists() and not (host / "out").exists()


def test_kumo_permuted_table_columns_missing_class_and_chunk_cleanup(monkeypatch):
    from sdm.stype import Stype
    calls = []
    def fit(self, x, y, **kwargs):
        assert y.shape == (12, 1) and y.dtype == torch.long
        assert sorted(y.unique().tolist()) == [0, 1, 2]
        calls.append("fit")
    def predict(self, q):
        calls.append(len(q))
        return SimpleNamespace(columns={Stype.numerical: ("2", "0", "1")},
                               numerical=torch.tensor([[6., 3., 1.]]).expand(len(q), 3))
    class Model(torch.nn.Module):
        def clear(self):
            calls.append("clear")
    Model.fit, Model.predict = fit, predict
    monkeypatch.setattr("sdm.models.KumoTabular", lambda **kw: Model())
    x = np.arange(24).reshape(12, 2)
    classes = ("z", "missing", "x", "y")
    r = m.KumoClassifierAdapter(device="cpu", chunk_size=2).fit_predict_proba(
        x, np.tile(["x", "z", "y"], 4), x[:3], classes=classes)
    np.testing.assert_allclose(r.proba, np.tile([.3, 0, .1, .6], (3, 1)))
    np.testing.assert_array_equal(r.pred_idx, [3, 3, 3])
    assert r.classes == classes and calls == ["fit", 2, 1, "clear"]


@pytest.mark.parametrize("adapter", [m.KumoClassifierAdapter(), m.TabICLClassifierAdapter(),
                                    m.LogisticClassifierAdapter(), m.LightGBMClassifierAdapter(),
                                    m.MLPClassifierAdapter()])
def test_single_class_without_checkpoint(adapter):
    r = adapter.fit_predict_proba([[0], [1]], ["b", "b"], [[1], [3]], classes=("a", "b", "c"))
    np.testing.assert_array_equal(r.proba, [[0, 1, 0], [0, 1, 0]])
    assert r.proba.dtype == np.float32


def test_residual_ridge_decomposition_and_quantile_offsets():
    class Echo:
        def fit_predict(self, c, y, q):
            self.y = y
            p = np.full((len(q), 1), .5)
            return m.PredictionResult(p, p - .2, p, p + .2, 3., 4.)
    c = pd.DataFrame({"dq_0": np.linspace(-1, 1, 80), "tau_g_0": np.linspace(3, 4, 80)})
    q = c.iloc[::9] * 2
    y = (1.3 * c.tau_g_0 + np.sin(c.dq_0)).to_numpy()[:, None]
    base = m.CalibratedPhysicsAdapter()
    joined = base.fit_predict(c, y, pd.concat([c, q])).pred
    res = Echo()
    r = m.ResidualOverPhysicsAdapter(base, res).fit_predict(c, y, q)
    np.testing.assert_allclose(res.y, y - joined[:80], atol=3e-7)
    for v, delta in [(r.pred, .5), (r.q10, .3), (r.q50, .5), (r.q90, .7)]:
        np.testing.assert_allclose(v, joined[80:] + delta, atol=1e-6)
    assert r.fit_ms >= 3 and r.predict_ms >= 4


def jaw_raw(seconds=3.):
    t = np.arange(0, seconds, .02)
    q = -.4 + .29 * np.clip(t - .2, 0, 1)
    v = np.where((t >= .2)&(t < 1.2), .29, 0.)
    c = np.where(t >= .2, -.04, -.4)
    f = .02 + .52 * np.clip(t - .2, 0, 1)
    return np.column_stack([t, q, v, c, f])


def test_active_stroke_trims_300s_and_does_not_repeat():
    raw = jaw_raw(302)
    spans = d.segment_active_jaw_strokes(*raw.T, anchors=[(0, 2)])
    assert len(spans) == 1
    i, j = spans[0]
    assert raw[i, 0] == pytest.approx(.2)
    assert 1.79 <= raw[j - 1, 0] <= 1.81
    assert raw[j - 1, 0] - raw[i, 0] <= 8


def test_motion_only_and_recording_gaps():
    raw = jaw_raw()
    raw[:, 3] = -.04
    i, j = d.segment_active_jaw_strokes(*raw.T)[0]
    assert raw[i, 0] == pytest.approx(.2)
    gap = raw.copy()
    gap[40:, 0] += 100
    assert all(gap[b - 1, 0] - gap[a, 0] <= 8 for a, b in d.segment_active_jaw_strokes(*gap.T))
    opening = raw.copy()
    opening[48:, 3] = -.7
    assert d.segment_active_jaw_strokes(*opening.T)[0][1] == 48


def test_prefix_invariance_and_exact_partial_analytical():
    raw = jaw_raw()
    i, j = d.segment_active_jaw_strokes(*raw.T)[0]
    raw = raw[i:j]
    a = d.stroke_features(raw)
    b = raw.copy()
    b[raw[:, 0] > (raw[0, 0] + raw[-1, 0])/2, 1:] += 1.3
    changed = d.stroke_features(b)
    for prefix in ("p25", "p50", "t100ms", "t250ms", "t500ms"):
        for k in [k for k in a if k.startswith(prefix + "_")]:
            assert a[k] == changed[k] or (pd.isna(a[k]) and pd.isna(changed[k]))
    for prefix, elapsed in [("p50", (raw[-1, 0] - raw[0, 0])*.5), ("t100ms", .1)]:
        ana = d.jaw_analytical(raw[raw[:, 0] <= raw[0, 0] + elapsed])
        assert a[prefix + "_ana_prefix_label"] == ana["classification"]
        assert a[prefix + "_ana_prefix_stiffness"] == ana["jaw_stiffness_nm_rad"]
        assert a[prefix + "_ana_prefix_gap"] == ana["gap_at_peak_rad"]


def test_analytical_gap_uses_peak_not_final_position():
    raw = jaw_raw()[10:60]
    raw[:, 3] = -.02
    raw[:, 4] = np.linspace(.10, .40, len(raw))
    raw[-1, 1] = -.0441
    ana = d.jaw_analytical(raw)
    assert ana["gap_at_peak_rad"] == pytest.approx(.0011) and ana["classification"] == "empty"
    assert d.jaw_analytical(raw, -.01)["classification"] == "cloth_bite"


def test_z_cusum_prefix_latency_and_chunk_equivalence():
    t = np.arange(50) * .02
    tau = np.zeros((50, 7))
    pz = np.tile([1., 2., 0., 0., 0., 0., 0.], (50, 1))
    mid = np.zeros_like(tau)
    pred = m.PredictionResult(mid, mid - .1, mid, mid + .1)
    tau[12:, 0] = np.minimum(2., np.arange(38))
    def score(tau):
        z = e4.quantile_z(tau, pz, pred, epsilon=.001)
        np.testing.assert_allclose(z, tau[:, 0] / np.sqrt(.05))
        return z, e4.cusum(z)[0]
    z, s = score(tau)
    changed = tau.copy()
    changed[20:, 0] = -17
    z2, s2 = score(changed)
    np.testing.assert_array_equal(z[:20], z2[:20])
    np.testing.assert_array_equal(s[:20], s2[:20])
    head, state = e4.cusum(z[:20])
    np.testing.assert_array_equal(s, np.r_[head, e4.cusum(z[20:], state)[0]])
    hit = e4.alarms(t, s, 4.)
    assert 0 <= hit[0] - t[12] <= .0400001
    np.testing.assert_array_equal(hit[hit < t[20]], e4.alarms(t, s2, 4.)[:1])
    assert not len(e4.alarms(t[:12], s[:12], .5))


@pytest.mark.parametrize("key", ["episode_id", "session_id"])
def test_disjoint_groups_and_duplicate_recordings(key):
    rows = pd.DataFrame(dict(episode_id=list("abcde"), session_id=["A", "A", "C", "D", "E"],
                           era="dec", start_s=[0, 5, 0, 15, 20], end_s=[1, 6, 1, 16, 21]))
    for _, c, q in folds(rows, key):
        assert set(c.episode_id).isdisjoint(q.episode_id)
        assert set(c.session_id).isdisjoint(q.session_id)
        for row in q.itertuples():
            assert not (c.start_s.le(row.end_s)&c.end_s.ge(row.start_s)).any()


def test_classification_metrics_canonical_order_and_undefined_ranking():
    r = m.classification_metrics(["b", "a", "b", "a"], [[.8, .2], [.3, .7], [.2, .8], [.4, .6]], ("b", "a"),
                               positive_class="b")
    assert r["confusion_matrix"] == [[1, 1], [0, 2]]
    assert r["accuracy"] == r["balanced_accuracy"] == .75
    assert r["auroc"] == .5 and r["pr_auc"] == .75
    assert r["macro_f1"] == pytest.approx((2 / 3 + 4 / 5)/2)
    assert r["brier_score"] == pytest.approx((.2**2 + .3**2 + .8**2 + .4**2)/4)
    assert r["log_loss"] == pytest.approx(-np.log([.8, .7, .2, .6]).mean())
    r = m.classification_metrics([1, 1], [[0, 1], [0, 1]], (0, 1))
    assert r["auroc"] is None and r["pr_auc"] is None
    with pytest.raises(ValueError):
        m.classification_metrics([1], [[0, 0]], (0, 1))
    with pytest.raises(ValueError):
        m.classification_metrics(["unknown"], [[0, 1]], (0, 1))


def test_state_schemas_mcp_and_free_context(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)
    session = tmp_path / d.TRIAL5
    path = session / "agent-workspace/output/t5-actions"
    path.mkdir(parents=True)
    def state(time):
        return {"source_us": time * 1e6}
    (path / "t5-l-hover.json").write_text(json.dumps({"before": state(1), "result": {"final_state": state(2)}}))
    (path / "t5-pinch-seat.json").write_text(json.dumps({"start": {"state": state(3)}, "after": {"state": state(4)}}))
    lines = [dict(time=4, event="mcp_request", call_id=1, tool="evo_set_grip", arguments={"side": "left"}),
           dict(time=4.1, event="mcp_result", call_id=1, result=json.dumps({"action_id": "u"})),
           dict(time=5, event="mcp_result", call_id=2, result=json.dumps(
               {"action_id": "u", "state": "succeeded", "final_state": state(5)}))]
    (session / "mcp.jsonl").write_text("\n".join(map(json.dumps, lines)))
    actions, rejected = d.read_actions(tmp_path)
    assert not rejected and len(actions) == 3
    grip = next(a for a in actions if a["grip"])
    assert (grip["t_start"], grip["t_end"]) == (4, 5)
    t = np.arange(301) / 50
    arm = pd.DataFrame(dict(stamp_s=t, side="left", era="dec_towel_trial5", episode_id="ep", trial_session="",
                          palm_z=np.where(t < 3, 1., .5), tau_3=0., tau_0=-np.clip(t - 3, 0, 1)))
    events, rejected = d.contact_events(arm, actions)
    assert not rejected and set(events.label) == {"contact", "free_space"}
    row = events[events.label == "contact"].iloc[0]
    assert row.context_end_s == 2 and row.onset_est_s == pytest.approx(3.36)
    assert row.dj1_eff == pytest.approx(-1)


def test_injection_geometry_and_all_e4_suites(tmp_path):
    args = SimpleNamespace(quick=True, device="cpu", urdf=_write_synthetic_urdf(tmp_path / "arm.urdf"),
                         phase1_dir=tmp_path, phase3_dir=tmp_path)
    parts, events = [], []
    for ep in range(4):
        t = 100 * ep + np.arange(800) * .02
        g = pd.DataFrame(0., index=np.arange(len(t)), columns=e4.COLS)
        g = g.assign(stamp_s=t, episode_id=f"ep{ep}", era="sysid_unloaded", side="left",
                   trial_session="", is_known_freespace=True)
        for i in range(7):
            g[f"q_{i}"] = .2 * np.sin(t + i)
        parts.append(g)
        # Independent Dec recordings with explicit history for the real detector.
        dec = g.assign(era="dec_towel", episode_id=f"dec{ep}", trial_session=f"s{ep}", is_known_freespace=False)
        parts.append(dec)
        for label, a, b, name in [("free_space", 0, 5.5, "t5-l-hover"), ("contact", 6, 9, "t5-pinch-seat"),
                               ("free_space", 10, 13, "t5-pinch-pre")]:
            events.append(dict(session_id=f"s{ep}", episode_id=f"dec{ep}", action_name=name, label=label,
                               t_start=t[0] + a, t_end=t[0] + b, onset_est_s=np.nan))
    pd.concat(parts).to_parquet(tmp_path / "arm_samples.parquet")
    pd.DataFrame(events).to_parquet(tmp_path / "contact_events.parquet")
    r = e4.run(args)
    assert r["geometry_available"] and r["suite_4_1"][e4.PHYSICS]["events"] >= 4
    assert all(b["context_end_s"] < b["query_start_s"] for b in r["synthetic_blocks"])
    assert r["suite_4_2"]["models"]["logistic"]["n"] == 12
    assert r["suite_4_2"]["models"]["calibrated_physics_z"]["n"] == 8
    assert any(v["k"] == 8 for v in r["suite_4_3"])
    t = np.arange(60) * .02
    for kind, amp in e4.PROFILES:
        w, z, _ = e4.contact_profile(t, kind, amp)
        assert np.allclose(w[:, 2], -z*(150 if kind == "soft_cloth" else 1500))
        assert np.isclose(w[:, 2].max(), amp)
        if kind == "slip":
            assert w[8, 0] == pytest.approx(1.5)


def test_stress_recomputes_raw_baseline_and_excludes_calibration_rows():
    raw = jaw_raw()[10:90]
    arm = pd.DataFrame(0., index=np.arange(len(raw)), columns=d.ARM)
    row = d.stroke_features(raw, arm, 0.)
    g = pd.DataFrame([dict(row, side="left", era="oct_damiao", episode_id="a", session_id="",
                         is_loaded_bite=False, dec_physical_label="", start_s=i * 3, end_s=i * 3 + 1)
                    for i in range(12)])
    shifted = e5.perturb(g, .03, 1.25)
    assert shifted.p100_q_end.iloc[0] == pytest.approx(g.p100_q_end.iloc[0] + .03)
    assert shifted.p100_mean_tau.iloc[0] == pytest.approx(g.p100_mean_tau.iloc[0] * 1.25)
    assert g.q_start.iloc[0] == raw[0, 1]
    assert set(e5.features(g, "p50").columns).isdisjoint(d.ARM_CONTEXT_COLS)
    for k in (0, 3, 6, 10):
        cal, q = e5.calibration_queries(shifted, shifted, k)
        assert len(cal) == k and cal.index.intersection(q.index).empty
        if k:
            assert cal.end_s.max() < q.start_s.min()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_offline_cuda_adapters():
    assert all(os.environ[k] == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"))
    x = np.random.default_rng(3).normal(size=(36, 5))
    y = np.tile(["slide", "air", "cloth"], 12)
    for adapter in (m.KumoClassifierAdapter(size="small", device="cuda", recipe_mode="fast"),
                    m.TabICLClassifierAdapter(device="cuda"), m.SeldonMiniClassifierAdapter(device="cuda")):
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            result = adapter.fit_predict_proba(x, y, x[:5], classes=("cloth", "air", "slide"))
            assert result.proba.shape == (5, 3) and np.isfinite(result.proba).all()
            np.testing.assert_allclose(result.proba.sum(1), 1, atol=1e-6)
        assert torch.cuda.max_memory_allocated() <= 600 * 1024**2

    rng = np.random.default_rng(13)
    x = rng.normal(size=(512 + 256, 72)).astype(np.float32)
    y = 2*x[:512, :7] - x[:512, 7:14]
    adapter = m.SeldonMiniAdapter(device="cuda")
    torch.cuda.reset_peak_memory_stats()
    result = adapter.fit_predict(x[:512], y, x[512:])
    assert result.pred.shape == (256, 7) and np.isfinite(result.pred).all()
    assert (result.q10 <= result.pred).all() and (result.pred <= result.q90).all()
    assert next(adapter._model.parameters()).device.type == "cpu"
    assert torch.cuda.max_memory_allocated() <= 600 * 1024**2


def test_calibration_curves_have_common_queries_and_real_audit():
    raw = jaw_raw()[10:90]
    arm = pd.DataFrame(0., index=np.arange(len(raw)), columns=d.ARM)
    row = d.stroke_features(raw, arm, 0.)
    rows = []
    for era, base in [("oct_damiao", 0), ("dec_towel_trial5", 100)]:
        for i in range(14):
            air = i < 11
            physical = ("empty_air" if air else "cloth_retained") if base else ""
            rows.append(dict(row, era=era, side="left", start_s=base + 3 * i, end_s=base + 3 * i + 1,
                             episode_id=f"{era}/{i//3}", session_id=d.TRIAL5 if base else "",
                             ana_label="empty" if air else "cloth_bite", is_loaded_bite=not air,
                             dec_physical_label=physical, action_name="t5-p3-close" if i == 13 else str(i),
                             action_source="fixture"))
    strokes = pd.DataFrame(rows)
    transfer = e5.cross_era(strokes, {"logistic": m.LogisticClassifierAdapter()})
    assert transfer["verified_dec_closes"] == 14 and transfer["trial5_retained_observed"]
    curves = [r for r in transfer["results"] if r["direction"] == "oct_to_dec" and
              r["features"] == "jaw_only" and r["model"] == "analytical_fixed"]
    assert {r["k"] for r in curves} == {0, 2, 4, 8}
    assert len({r["n"] for r in curves}) == 1
    assert len([r for r in transfer["dec_audit"] if r["k"] == 0 and r["features"] == "jaw_only"]) == 14


def test_trial5_allowlist_and_phase1_schema(tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    # The reduced schema includes all seven SysID-only nullable columns.
    phase1, inputs, output = [tmp_path / name for name in ("phase1", "inputs", "phase3")]
    phase1.mkdir()
    bags = inputs / "bags" / d.RUN
    bags.mkdir(parents=True)
    raw = jaw_raw()
    frame = pd.DataFrame(raw, columns=d.RAW).assign(episode_id="ep", era="oct_damiao", side="left", trial_session="")
    for name in d.ARM:
        frame[name] = 0.
    loaded = {f"tau_g_loaded_{i}": np.nan for i in range(7)}
    frame.assign(**loaded).to_parquet(phase1 / "arm_samples.parquet", index=False)
    pd.DataFrame(columns=["episode_id", "side", "start_s", "end_s"]).to_parquet(phase1 / "jaw_strokes.parquet")
    (inputs / "production.urdf").touch()
    for i in (103, 104, 108):
        (bags / f"{d.RUN}_{i}.mcap").touch()
    seen = []
    def extract(path, **kwargs):
        seen.append(path.name)
        if path.stem.endswith("_104"):
            return [], [], {"status": "skipped_unindexed"}
        return [frame.assign(era=kwargs["era"])], [], {"path": str(path), "status": "ok", "rows": len(frame)}
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(d, "URDFArmDynamics", lambda *args, **kwargs: None)
    monkeypatch.setattr(d, "extract_mcap_episode", extract)
    manifest = d.build(phase1, output, inputs)
    assert seen == [f"{d.RUN}_{i}.mcap" for i in (103, 104)]
    assert [r["status"] for r in manifest["segments"]] == ["ok", "skipped_unindexed", "missing_segment"]
    assert manifest["trial5_arm_rows"] == len(frame)
    assert pq.read_schema(phase1 / "arm_samples.parquet") == pq.read_schema(output / "trial5_arm_samples.parquet")


def test_unknown_session_uses_recording_run_to_prevent_split_leakage():
    rows = pd.DataFrame(dict(episode_id=["a1", "a2", "b1"], recording_run=["a", "a", "b"],
                             session_id=["named", "", ""], era="oct_damiao",
                             start_s=[0., 3., 6.], end_s=[1., 4., 7.]))
    for ep, context, _ in folds(rows, "episode_id"):
        if ep in {"a1", "a2"}:
            assert context.episode_id.tolist() == ["b1"]


def test_matched_event_latency_obeys_preonset_refractory():
    t = np.arange(120) * .02
    onset = t[24]
    active = (t >= onset) & (t < onset + 1.3)
    free = np.zeros(len(t))
    free[10] = .8
    injected = free.copy()
    injected[active] = 2.
    record = (0, 0, t, injected, active, "soft_cloth", 2., onset)
    report = e4.onset_report({e4.ANALYTICAL: [(t, free)]}, {e4.ANALYTICAL: [record]})
    default = report[e4.ANALYTICAL]["default"]
    assert default["fp_per_min"] == pytest.approx(60 / (t[-1] - t[0]))
    assert default["median_latency_ms"] == pytest.approx((t[10] + 1. - onset) * 1000)
    assert default["recall"] == 1
