"""E6 export ABI, adaptation, split boundaries and offline CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from experiments.icl_dynamics import phase2 as p
from experiments.icl_dynamics import e6_runtime, models as m
from experiments.icl_dynamics import run_e2_gravity_sag as sag, run_e3_external_wrench as wrench
from experiments.icl_dynamics import run_e4_contact_onset as contact, run_e5_jaw_impedance as jaw
from experiments.icl_dynamics.e6_data import exclude_held, Fold
from experiments.icl_dynamics.e6_runtime import parse_trtexec
from experiments.icl_dynamics.e6_students import (FiLMContext, FiLMFast, FiLMMicroMLP, MicroResMLPQuantile,
                                                  OnlineRidgeStudent, TabMTiny, export_student_json,
                                                  export_student_onnx, kl_distill_loss, ort_session,
                                                  pack_film, quantile_pinball_loss)
from experiments.icl_dynamics.e6_training import ENSEMBLE, KUMO, SELDON, Teachers, fit_scalers, training_targets
from local_tests.unit.test_icl_urdf_dynamics import _write_synthetic_urdf


@pytest.fixture
def work():
    root = p.REPO_ROOT / ".local-data/phase4"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test-", dir=root) as td:
        yield Path(td)


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        yield
    torch.set_num_threads(threads)


def trained_modulation(net):
    with torch.no_grad():
        for layer in net.modulators:
            layer.weight.normal_(std=.1)


def portable_forward(schema, film=None):
    """Independent row-major f32 consumer of the weights and cached FiLM vectors."""
    weights = {v["name"]: np.asarray(v["values"], np.float32).reshape(v["shape"]) for v in schema["layers"]}
    def dense(x, layer):
        return x @ weights[layer + ".weight"].T + weights.get(layer + ".bias", 0.)

    def norm(x, layer):
        centered = x - x.mean(-1, keepdims=True)
        z = centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + np.float32(schema["layer_norm_eps"]))
        return z * weights[layer + ".weight"] + weights[layer + ".bias"]

    def silu(x):
        return x / (1 + np.exp(-x))

    def ensemble(x, layer):
        return dense(x * weights[layer + ".r"], layer + ".linear") * weights[layer + ".s"] + weights[layer + ".b"]

    x, mu, sd = (np.asarray(schema[k], np.float32) for k in ("golden_inputs", "x_mean", "x_std"))
    x = np.clip((x - mu) / sd, -10., 10.)
    tabm = schema["arch"] == "tabm_tiny"
    if tabm:
        h = x[:, None]
        for i in range(schema["n_layers"]):
            h = silu(norm(ensemble(h, f"layers.{i}"), f"norms.{i}"))
        raw = ensemble(h, "head")
    else:
        h = silu(norm(dense(x, "input"), "input_norm"))
        for i in range(schema["n_blocks"]):
            key = f"blocks.{i}"
            u = norm(h, key + ".norm")
            if film is not None:
                u = (1 + film[:, i, 0]) * u + film[:, i, 1]
            h = h + dense(silu(dense(u, key + ".up")), key + ".down")
        raw = dense(norm(h, "final_norm"), "head")
    if schema["task"] == "regression":
        lo, mid, hi = np.moveaxis(raw.reshape(*raw.shape[:-1], schema["d_out"], 3), -1, 0)
        raw = np.stack((mid - np.logaddexp(0, lo), mid, mid + np.logaddexp(0, hi)), -1)
        raw = raw * np.asarray(schema["y_std"], np.float32)[:, None] + np.asarray(schema["y_mean"], np.float32)[:, None]
    return raw.mean(1) if tabm else raw


@pytest.mark.parametrize("cls", [MicroResMLPQuantile, TabMTiny, FiLMMicroMLP])
def test_native_quantiles_and_export_roundtrip(cls, work):
    net = cls(9, 3).eval()
    net.x_mean.add_(3.)
    net.x_std.mul_(.37)
    net.y_mean.add_(.47)
    net.y_std.mul_(1.23)
    if cls == FiLMMicroMLP:
        trained_modulation(net)
    x = torch.cat((torch.randn(32, 9), torch.randn(32, 9) * 1e30))
    x[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    fast = net if cls != FiLMMicroMLP else FiLMFast(net)
    cx, cy = torch.randn(1, 16, 9), torch.randn(1, 16, 3)
    samples = (x,) if cls != FiLMMicroMLP else (x, pack_film(net.film_params(net.encode_context(cx, cy))))
    with torch.no_grad():
        y = fast(*samples)
    assert y.shape == (64, 3, 3) and y.isfinite().all() and (y.diff(dim=-1) >= 0).all()
    path = work / "fast.onnx"
    assert export_student_onnx(fast, path, samples) < 1e-5
    session = ort_session(path)
    for size in (1, 3, 64):
        inp = {"x": x[:size].numpy()}
        if cls == FiLMMicroMLP:
            inp["film"] = samples[1].detach().numpy()
        np.testing.assert_allclose(session.run(None, inp)[0], y[:size], atol=1e-5, rtol=0)

    path = work / "weights.json"
    export_student_json(net, path)
    spec = json.loads(path.read_text())
    assert spec["schema_version"] == 1 and spec["arch"] == cls.arch
    np.testing.assert_allclose(portable_forward(spec), spec["golden_outputs"], rtol=0, atol=1e-5)
    state = {name: torch.tensor(spec[name]) for name in ("x_mean", "x_std", "y_mean", "y_std")}
    for layer in spec["layers"]:
        values = torch.tensor(layer["values"])
        assert values.isfinite().all()
        state[layer["name"]] = values.reshape(layer["shape"])
    restored = cls(spec["d_in"], spec["d_out"], hidden=spec["hidden"])
    restored.load_state_dict(state, strict=True)
    inputs = torch.tensor(spec["golden_inputs"])
    assert inputs.shape == (64, 9)
    if cls == FiLMMicroMLP:
        np.testing.assert_allclose(portable_forward(spec, np.asarray(spec["golden_film_params"], np.float32)),
                                   spec["golden_film_outputs"], rtol=0, atol=1e-5)
        cx, cy = (torch.tensor(spec[n]) for n in ("golden_context_x", "golden_context_y"))
        z = restored.encode_context(cx, cy)
        torch.testing.assert_close(z, torch.tensor(spec["golden_z_cal"]), atol=1e-6, rtol=0)
        mod = restored.film_params(z)
        torch.testing.assert_close(pack_film(mod), torch.tensor(spec["golden_film_params"]), atol=1e-6, rtol=0)
        torch.testing.assert_close(restored.forward_fast(inputs, mod), torch.tensor(spec["golden_film_outputs"]),
                                   atol=1e-6, rtol=0)
        got = restored(cx[:, :0], cy[:, :0], inputs)
        torch.testing.assert_close(got, restored.forward_fast(inputs, restored.film_params(torch.zeros_like(z))),
                                   atol=0, rtol=0)
    else:
        got = restored(inputs)
    assert (got - torch.tensor(spec["golden_outputs"])).abs().max() < 1e-6


def test_film_latched_twenty_ticks_and_dynamic_empty_encoder(work):
    net = FiLMMicroMLP(8, 2)
    cx, cy = torch.randn(2, 16, 8), torch.randn(2, 16, 2)
    assert not pack_film(net.film_params(net.encode_context(cx, cy))).any()
    trained_modulation(net)
    z = net.encode_context(cx, cy)
    params = net.film_params(z)
    for x in torch.randn(20, 2, 8):
        torch.testing.assert_close(net.forward_fast(x, params), net(cx, cy, x), atol=1e-6, rtol=0)
    path = work / "context.onnx"
    assert export_student_onnx(FiLMContext(net), path, (cx, cy)) < 1e-5
    for k in (0, 1, 7, 16):
        x, y = cx[:, :k], cy[:, :k]
        outputs = ort_session(path).run(None, {"ctx_x": x.numpy(), "ctx_y": y.numpy()})
        for pred, ref in zip(outputs, FiLMContext(net)(x, y), strict=True):
            np.testing.assert_allclose(pred, ref.detach(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("cls", [TabMTiny, MicroResMLPQuantile])
def test_classifier_returns_unscaled_logits(cls, work):
    net = cls(7, 4, task="classification")
    x = torch.randn(11, 7)
    assert net(x).shape == (11, 4)
    assert export_student_onnx(net, work / "classifier.onnx", x) < 1e-5
    if cls == TabMTiny:
        first = net.layers[0]
        h = torch.stack([F.linear(x * first.r[i], first.linear.weight) * first.s[i] + first.b[i]
                         for i in range(4)], 1)
        torch.testing.assert_close(h, first(x[:, None]))


def test_online_ridge_recovers_linear_shift_without_gradients():
    net = MicroResMLPQuantile(2, 2)
    student = OnlineRidgeStudent(net, ridge_alpha=.001)
    x = torch.randn(128, 2) * .5
    y = net(x)[..., 1].detach() + x @ torch.randn(2, 2) + .8
    weights = student.adapt(x[:32], y[:32])
    assert weights.shape == (17, 2) and not weights.requires_grad
    pred = student.forward_fast(x[32:], weights)[..., 1]
    err = (net(x[32:])[..., 1] - y[32:]).square().mean().sqrt()
    assert (pred - y[32:]).square().mean().sqrt() < err / 10
    h = net.features(x[:32]).detach()
    a = student._basis(h)
    residual = y[:32] - net(x[:32])[..., 1].detach()
    times = []
    for _ in range(51):
        start = perf_counter_ns()
        actual = student.solve(a, residual)
        times.append((perf_counter_ns() - start) / 1e6)
    assert np.median(times) < 1.
    torch.testing.assert_close(actual, weights)
    basis = a.numpy().astype(np.float64)
    ref = np.linalg.solve(basis.T @ basis + .001 * np.eye(17), basis.T @ residual.numpy())
    np.testing.assert_allclose(actual, ref, atol=1e-6, rtol=0)
    assert not student.adapt(x[:0], y[:0]).any()
    assert all(v.grad is None for v in student.parameters())


def test_teacher_manifold_scalers_and_sessions_use_only_training(work):
    urdf = _write_synthetic_urdf(work / "arm.urdf")
    features = sag.e2_features()
    frame = pd.DataFrame(0., index=range(30), columns=list(features))
    frame[p.joints("kp")] = 4.
    frame[p.joints("ff")] = .3
    frame["jaw_q"] = 0.
    frame = frame.assign(side="left", era="dec_towel", stamp_s=np.arange(30.),
                         episode_id=np.repeat(["train", "same-session", "held"], 10),
                         session_id=np.repeat(["ok", "excluded", "excluded"], 10))
    held = frame.iloc[20:].copy()
    held["q_0"] = 1e6
    train = exclude_held(frame, held)
    assert set(train.episode_id) == {"train"}
    with pytest.raises(ValueError, match="overlap"):
        Fold("sag", "bad", features, ("q_0",), frame.iloc[10:20], held)
    class Spy:
        def predict(self, ctx, y, query, n_classes, residual):
            assert set(ctx.index) <= set(train.index) and set(query.index) == set(train.index)
            assert ctx.q_0.max() < 1 and query.q_0.max() < 1
            return {ENSEMBLE: np.zeros((len(query), 7, 3))}, {}
    y = np.arange(70, dtype=np.float32).reshape(10, 7)
    data = training_targets(train, y, features, Spy(), urdf=urdf, rng=np.random.default_rng(11), support_n=5)
    aug = data.augmented.copy()
    assert len(aug) == 2 * len(train)
    assert np.unique(aug.q_0).size == len(aug)
    kin = p.kinematics(aug.assign(side="left", jaw_q=0.), urdf)
    np.testing.assert_allclose(aug[p.joints("tau_g")], kin["tau_gravity_nm"])
    np.testing.assert_allclose(aug.sag_ana_3, .7 * aug.tau_g_3 / 4.)
    net = MicroResMLPQuantile(len(features), 7)
    fit_scalers(net, data.x, y)
    assert net.x_mean[features.index("q_0")] == 0
    np.testing.assert_allclose(net.y_mean, y.mean(0))


def test_distillation_losses_and_trtexec_units():
    pred = torch.tensor([[[1., 2., 4.]]])
    assert quantile_pinball_loss(pred, torch.tensor([[3.]])).item() == pytest.approx((.2 + .5 + .1) / 3)
    logits = torch.tensor([[1., 3.]])
    target = torch.tensor([[.75, .25]])
    expected = (target * (target.log() - (logits / 2).log_softmax(-1))).sum()
    torch.testing.assert_close(kl_distill_loss(logits, target), expected)
    line = "min = 0.01 ms, max = 0.9 ms, mean = 0.2 ms, median = 0.1 ms, percentile(99%) = 0.6 ms"
    stats = parse_trtexec("[I] GPU Compute Time: " + line + "\n[I] Latency: " + line)
    assert stats["gpu_compute_ms"]["percentile(99%)"] == .6 and stats["latency_ms"]["median"] == .1


def test_residual_teacher_memory_retry_preserves_joint_bases():
    rng = np.random.default_rng(2)
    x = pd.DataFrame(rng.normal(size=(40, 21)), columns=p.joints("q", "dq", "tau_g"))
    y = 3 * x[p.joints("tau_g")].to_numpy() + x[p.joints("dq")].to_numpy()
    class Mean:
        def fit_predict(self, support, target, query):
            if target.shape[1] > 1:
                raise torch.cuda.OutOfMemoryError()
            mid = np.tile(target.mean(0), (len(query), 1))
            return m.PredictionResult(mid, mid - .1, mid, mid + .1)
    teachers = Teachers("cpu", 0)
    teachers.reg = {KUMO: Mean(), SELDON: Mean()}
    pred, _ = teachers.predict(x.iloc[:32], y[:32], x.iloc[32:], residual=True)
    base = m.CalibratedPhysicsAdapter().fit_predict(x.iloc[:32], y[:32], x).pred
    np.testing.assert_allclose(pred[ENSEMBLE][..., 1], base[32:] + (y[:32] - base[:32]).mean(0), atol=1e-5)


def test_trtexec_single_tick_and_held_batch(monkeypatch, work):
    monkeypatch.setattr(Path, "is_file", lambda p: True)
    args = SimpleNamespace(device="cuda", quick=False)
    calls = []
    def execute(cmd, temp):
        calls.append(cmd)
        data = np.fromfile(temp / "x.bin", np.float32)
        (temp / "outputs.json").write_text(json.dumps([dict(name="y", values=data.tolist())]))
        (temp / "student.engine").write_bytes(b"engine")
        return "[I] GPU Compute Time: max = 0.3 ms, mean = 0.1 ms, median = 0.1 ms, percentile(95%) = 0.2 ms, percentile(99.0%) = 0.25 ms", 40.
    monkeypatch.setattr(e6_runtime, "_trt_process", execute)
    x = np.ones((1, 3), np.float32)
    held = np.zeros((5, 3), np.float32)
    result = e6_runtime._trt(args, work / "input.onnx", {"x": x}, {"y": x}, work, {"x": held})
    assert result["status"] == "ok" and result["p99_us"] == 250. and result["max_abs_error"] == 0.
    np.testing.assert_array_equal(result["held_outputs"].reshape(5, 3), held)
    assert "--iterations=2000" in calls[0] and "--shapes=x:1x3" in calls[0] and "--shapes=x:5x3" in calls[1]
    monkeypatch.setattr(e6_runtime, "_trt_process", lambda *args: ("invalid timing output", 42.))
    assert e6_runtime._trt(args, work / "input.onnx", {"x": x}, {"y": x}, work)["status"] == "error"


def test_quick_cpu_cli(work):
    # Small local corpus with the same episode/time/label contracts as the real
    # recordings. Constant state coordinates exercise unconditional teachers.
    urdf = _write_synthetic_urdf(work / "arms.urdf")
    doc = ET.parse(urdf)
    for el in list(doc.getroot()):
        if el.get("name", "").startswith("left_"):
            doc.getroot().append(ET.fromstring(ET.tostring(el).replace(b"left_", b"right_")))
    doc.write(urdf)
    columns = set(sag.e2_features(measured_effort=True)) | set(wrench.e3_features(True)) | set(contact.COLS)
    columns.update(p.joints("q_err") + wrench.WRENCH)
    parts = []
    def episode(era, ep, side, start, n, temp=24.):
        g = pd.DataFrame(0., columns=sorted(columns), index=np.arange(n))
        g = g.assign(era=era, episode_id=ep, side=side, trial_session="", stamp_s=start + np.arange(n) / 50,
                     jaw_dq=0., jaw_q=-.2, t_rotor_0=temp, palm_z=.9, is_low_speed=True,
                     is_known_freespace=era == "sysid_unloaded")
        g[p.joints("q_err")] = .01
        g[p.joints("tau")] = .15
        parts.append(g)
    for side in ("left", "right"):
        for i in range(5):
            episode("dec_towel", f"dec{i}", side, 100 * i, 96)
        for i in range(4):
            episode("sysid_unloaded", f"act__startup{i}__{side}_arm", side, 1000 + 100 * i, 1100)
    for i, name in enumerate((*sag.TRAIN_HOLDS, *sag.TEST_HOLDS)):
        episode("sysid_305g", f"loaded__{name}__snap", "left", 2000 + 100 * i, 64)
    for i, temp in enumerate((24., 24., 45.)):
        episode("oct_damiao", f"oct{i}", "left", 3000 + 100*i, 800, temp)
    pd.concat(parts, ignore_index=True).to_parquet(work / "arm_samples.parquet")
    pd.DataFrame(columns=["label", "session_id"]).to_parquet(work / "contact_events.parquet")
    labels = list(jaw.CLASSES) * 6
    strokes = pd.DataFrame(dict(episode_id=np.repeat(["jaw1", "jaw2", "jaw3"], 8), session_id="",
                                era="dec_towel", start_s=np.arange(24.), end_s=np.arange(24.)+.5,
                                ana_label=labels, cmd_start=0.))
    for prefix in ("t250ms", "p50"):
        for col in jaw.JAW_COLS:
            strokes[f"{prefix}_{col}"] = np.arange(24.) % 4 if col == "q_start" else .1
        strokes[f"{prefix}_ana_prefix_label"] = labels
    strokes.to_parquet(work / "jaw_strokes_clean.parquet")
    out = work / "out"
    subprocess.run([sys.executable, "-m", "experiments.icl_dynamics.run_e6_distillation", "--device", "cpu",
                    "--quick", "--phase1-dir", str(work), "--phase3-dir", str(work), "--urdf", str(urdf),
                    "--out-dir", str(out)], check=True,
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "HF_HUB_DISABLE_TELEMETRY": "1", "OPENBLAS_NUM_THREADS": "1"})
    report = json.loads((out / "e6_distillation_results.json").read_text())
    assert report["offline"] and report["quick"] and report["peak_torch_cuda_mib"] == 0
    assert {r["task"] for r in report["suite_6_1"]} == {"sag", "sag_effort", "wrench", "contact4", "jaw_p50", "jaw_t250ms"}
    for r in report["suite_6_1"] + report["suite_6_2"]:
        train = set(r["train"]["row_ids"])
        assert train.isdisjoint(r["query"]["row_ids"])
        for t in r.get("meta_tasks", []):
            assert set(t["support"] + t["query"]) <= train
            assert set(t["query"]).isdisjoint(t["support"])
    assert {r["task"] for r in report["suite_6_2"]} == {"payload", "cross_arm", "thermal"}
    for r in report["suite_6_3"]:
        assert all(v["iterations"] == 500 and v["p99_us"] > 0 for v in r["cpu"])
    assert len(list((out / "onnx").glob("*.onnx"))) == 6
    assert {p.stem for p in (out / "rust_export").glob("*.json")} == {
        "micro_resmlp_sag", "tabm_tiny_sag", "film_micro_mlp_sag", "micro_resmlp_wrench", "micro_resmlp_contact4"}
    assert ET.parse(out / "e6_pareto_frontier.svg").getroot().tag.endswith("svg")
