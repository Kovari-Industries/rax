"""Offline bank construction and classifier tests that use the research environment."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import numpy as np
import pytest

from auto_research_agent.api import icl_proprio as api
from local_tests.unit.test_icl_kumo_episodic_api import contact_window, jaw_close

DATA = Path(__file__).resolve().parents[2] / ".local-data"


def bank(names, classes):
    x = np.random.default_rng(37).normal(scale=.1, size=(12, len(names)))
    for i in range(4):
        x[i::4, i] += 3.
    return dict(feature_names=list(names), classes=list(classes), X=x.tolist(), y=list(classes) * 3)


def test_causal_jaw_prefix_matches_phase3():
    from experiments.icl_dynamics.phase3_data import prefix_stats

    samples = jaw_close()
    samples[-1] = {"stamp_s": .32}  # Outside the decision window, even its sensors can be absent.
    feat = api.extract_jaw_features(samples)
    prefix = samples[:-1]
    raw = [[s["stamp_s"], s["position_rad"], .25 if i else 0., s["command_rad"], s["effort_nm"]]
           for i, s in enumerate(prefix)]
    ref = prefix_stats(np.array(raw))
    assert tuple(feat) == api.JAW_FEATURES
    assert feat == pytest.approx({k: ref[k] for k in feat if k != "cmd_start"} | {"cmd_start": .1})
    assert feat["dur_s"] == .25 and feat["q_end"] == prefix[-1]["position_rad"]
    prefix[0]["velocity_rad_s"] = 2.
    assert api.extract_jaw_features(prefix)["max_dq"] == 2.
    with pytest.raises(ValueError, match="increasing"):
        api.extract_jaw_features([prefix[1], prefix[0]])
    assert api.extract_jaw_features(prefix[:1])["tau_slope_q"] == 0.


def test_lazy_load_and_fitted_context_lifecycle(monkeypatch):
    import torch
    from sdm import Stype

    fits, predictions = [], []

    class Spy(torch.nn.Linear):
        def fit(self, x, y, **kw):
            fits.append((x.cpu().tolist(), y.flatten().tolist()))
            self._cache = sorted(set(fits[-1][1]), reverse=True)

        def predict(self, q):
            predictions.append(q[0].tolist())
            slots = self._cache
            return SimpleNamespace(columns={Stype.numerical: list(map(str, slots))},
                                   numerical=torch.tensor([np.arange(1, len(slots) + 1).tolist()]))

        def clear(self):
            self._cache = None

    def load(reasoner):
        reasoner.model = Spy(1, 1)
        reasoner._recipe = None

    loader = Mock(side_effect=load)
    monkeypatch.setattr(api.KumoProprioReasoner, "_load", lambda self: loader(self))
    r = api.KumoProprioReasoner()
    assert r.model is None
    r.unload()
    loader.assert_not_called()
    jaw = bank(api.JAW_FEATURES, api.JAW_CLASSES)
    contact = bank(api.CONTACT_FEATURES, api.CONTACT_CLASSES)
    action = r.verify_jaw_grasp(jaw_close(), context_bank=jaw)
    assert action["cache_hit"] is False
    assert action["p_grasp"] == pytest.approx(.3)
    assert action["empty_vs_grasp_score"] == pytest.approx(-.4)
    assert action["recommended_action"] == "repinch"
    ref = weakref.ref(r.model)
    assert r.verify_jaw_grasp(jaw_close(), context_bank=deepcopy(jaw),
                              grasp_threshold=action["p_grasp"])["recommended_action"] == "proceed_lift"
    assert r.classify_contact_regime(contact_window(), context_bank=contact)["cache_hit"] is False
    assert r.verify_jaw_grasp(jaw_close(), context_bank=jaw)["cache_hit"] is True
    assert r.classify_contact_regime(contact_window(), context_bank=contact)["cache_hit"] is True
    assert len(fits) == 2 and len(predictions) == 5

    # Editing either a coefficient or a label in the same bank object invalidates the fit.
    jaw["X"][0][1] += .125
    assert not r.verify_jaw_grasp(jaw_close(), context_bank=jaw)["cache_hit"]
    jaw["y"][0] = "thick_bite"
    assert not r.verify_jaw_grasp(jaw_close(), context_bank=jaw)["cache_hit"]
    for count in (1, 2, 3, 4):
        closes = [jaw_close(.3 + .01 * j) for j in range(count)]
        result = r.verify_jaw_grasp(jaw_close(), context_bank=jaw, session_empty_samples=closes)
        assert (result["context_size"], result["cache_hit"]) == (len(jaw["y"]) + count, False)
        x, y = fits[-1]
        assert y[-count:] == [0] * count
        assert x[-1][api.JAW_FEATURES.index("q_end")] == pytest.approx(closes[-1][-2]["position_rad"])
        assert predictions[-1][api.JAW_FEATURES.index("gap_to_empty_end")] == pytest.approx(.3 + .005 * (count - 1))
        again = r.verify_jaw_grasp(jaw_close(), context_bank=jaw, session_empty_samples=closes)
        assert again["cache_hit"] and again["probs"] == result["probs"]
    assert len(jaw["X"]) == 12
    with pytest.raises(ValueError, match="one to four"):
        r.verify_jaw_grasp(jaw_close(), context_bank=jaw, session_empty_samples=[jaw_close()] * 5)
    # Replacing the stored labels also changes the effective class support.
    jaw["y"] = ["empty" if api.jaw_class(label) == "firm_grasp" else label for label in jaw["y"]]
    partial = r.verify_jaw_grasp(jaw_close(), context_bank=jaw)
    assert partial["supported_classes"] == list(api.JAW_CLASSES[:-1])
    assert partial["probs"]["firm_grasp"] == 0.
    loader.assert_called_once()
    r.unload()
    assert r.model is None and ref() is None
    assert not r.verify_jaw_grasp(jaw_close(), context_bank=jaw)["cache_hit"]
    assert loader.call_count == 2


def test_builder_skips_bad_rows_and_reproduces_banks(tmp_path):
    import pandas as pd

    samples = jaw_close()
    stroke = dict(raw_stamp_s=[s["stamp_s"] for s in samples], raw_jaw_dq=[.25] * len(samples),
                  raw_jaw_cmd=[s["command_rad"] for s in samples], raw_jaw_q=[s["position_rad"] for s in samples],
                  raw_jaw_tau=[s["effort_nm"] for s in samples], calibrated=True, corrupt=False)
    jaws = [stroke | {"dec_physical_label": label} for label in ("empty_air", "cloth_pinch", "thick_bite")]
    bad = stroke | {"dec_physical_label": "seated_empty"}
    jaws.extend([bad | {"calibrated": False}, bad | {"corrupt": True},
                 bad | {"raw_jaw_tau": [np.nan] * len(samples)}, bad | {"dec_physical_label": ""}])
    pd.DataFrame(jaws).to_parquet(tmp_path / "jaw_strokes_clean.parquet")
    event = dict(episode_id="recording", t_start=0., t_end=.25, label="free_space", calibrated=True)
    pd.DataFrame([event, event | {"episode_id": "other_104", "calibrated": False}]).to_parquet(
        tmp_path / "contact_events.parquet")
    telemetry = []
    for s in contact_window():
        row = dict(stamp_s=s["stamp_s"], episode_id="recording", side="left", sag_obs_mm_z=1.,
                   sag_ana_mm_z=.5, carriage_m=.3, jaw_q=0.)
        for j, axis in enumerate("xyz"):
            row["palm_" + axis] = s["pos_m"][j]
            row["palm_v" + axis] = s["vel_m_s"][j]
            row["wrench_ana_f" + axis] = s["wrench_base"][j]
        for j, tau in enumerate(s["tau_res_nm"]):
            row.update({f"q_{j}": 0., f"tau_ext_{j}": tau})
        telemetry.append(row)
    pd.DataFrame(telemetry).to_parquet(tmp_path / "arm_samples.parquet")
    paths = api.build_default_context_banks(tmp_path, tmp_path, tmp_path, max_per_class=1)
    saved = {k: path.read_bytes() for k, path in paths.items()}
    jaw, contact = (json.loads(saved[k]) for k in ("jaw", "contact"))
    assert jaw["y"] == ["empty", "thin_compliant", "firm_grasp"]
    assert jaw["supported_classes"] == jaw["y"]
    assert contact["supported_classes"] == contact["y"] == list(api.CONTACT_CLASSES)
    # Reuse an unmodified sensor window as a query for the generated free-space row.
    raw = [dict(s, z_score=0., q_err_m=.0005) for s in contact_window()]
    features = api.extract_contact_features(raw)
    np.testing.assert_allclose(contact["X"][0], [features[k] for k in api.CONTACT_FEATURES], atol=1e-10)
    assert jaw["feature_names"] == list(api.JAW_FEATURES)
    assert np.isfinite(contact["X"]).all()
    api.build_default_context_banks(tmp_path, tmp_path, tmp_path, max_per_class=1)
    assert saved == {k: path.read_bytes() for k, path in paths.items()}


@pytest.fixture
def live_reasoner(tmp_path, monkeypatch):
    import torch
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    args = ("nvidia/Kumo-Tabular", "small/classifier.pt")
    kw = dict(revision="v1.0.1", local_files_only=True)
    try:
        huggingface_hub.hf_hub_download(*args, **kw)
    except LocalEntryNotFoundError:
        pytest.skip("Pinned Kumo-S classifier is absent from the offline cache")
    download = Mock(wraps=huggingface_hub.hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    gpu_bytes = torch.cuda.memory_allocated() if torch.cuda.is_available() else None
    r = api.KumoProprioReasoner(context_dir=tmp_path)
    if gpu_bytes is not None:
        assert torch.cuda.memory_allocated() == gpu_bytes
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield r
        download.assert_called_once_with(*args, **kw)
    finally:
        if gpu_bytes is not None:
            loaded_bytes = torch.cuda.memory_allocated()
        r.unload()
        torch.set_num_threads(threads)
        if gpu_bytes is not None:
            post_unload_bytes = torch.cuda.memory_allocated()
            mib = 1024 * 1024
            # The first GEMM can leave a cuBLAS workspace allocated after unload.
            assert post_unload_bytes <= max(gpu_bytes, 16 * mib)
            if loaded_bytes > gpu_bytes + 32 * mib:
                assert post_unload_bytes < loaded_bytes - 32 * mib


@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.skipif(
    not (DATA / "phase3").is_dir(), reason="No local Phase 3 cache"))], ids=["synthetic", "phase3"])
def test_live_offline_kumo(real, live_reasoner, tmp_path):
    import torch

    r = live_reasoner
    if real:
        paths = api.build_default_context_banks(DATA / "phase1", DATA / "phase3", tmp_path)
        banks = [json.loads(paths[k].read_text()) for k in ("jaw", "contact")]
        for b in banks:
            assert max(b["y"].count(c) for c in b["classes"]) <= 16
    else:
        banks = [bank(api.JAW_FEATURES, api.JAW_CLASSES), bank(api.CONTACT_FEATURES, api.CONTACT_CLASSES)]

    assert r.model is None
    for b, classes, names, method in zip(banks, (api.JAW_CLASSES, api.CONTACT_CLASSES),
                                          (api.JAW_FEATURES, api.CONTACT_FEATURES),
                                          (r.verify_jaw_grasp, r.classify_contact_regime)):
        assert tuple(b["classes"]) == classes and tuple(b["feature_names"]) == names
        # Hold a row out. Exercise packaged default bank lookup on the warm call.
        b = deepcopy(b)
        query = dict(zip(names, b["X"].pop()))
        b["y"].pop()
        cold = method(query, context_bank=b)
        path = tmp_path / ("jaw_context_bank_v1.json" if classes == api.JAW_CLASSES else "contact_context_bank_v1.json")
        path.write_text(json.dumps(b))
        warm = method(query)
        assert cold["cache_hit"] is False and warm["cache_hit"] is True
        assert warm["context_size"] == len(b["X"])
        assert warm["supported_classes"] == [label for label in classes if label in b["y"]]
        p = warm["probs"]
        assert tuple(p) == classes and p == pytest.approx(cold["probs"])
        assert min(p.values()) >= 0 and sum(p.values()) == pytest.approx(1.)
        assert warm["label"] == max(p, key=p.get)
        assert warm["latency_ms"] > 0 and np.isfinite(warm["latency_ms"])
        assert warm["device"].startswith("cuda" if torch.cuda.is_available() else "cpu")
        if classes == api.JAW_CLASSES:
            assert warm["p_grasp"] == pytest.approx(p["thin_compliant"] + p["firm_grasp"])
        else:
            assert (warm["p_compliant"], warm["p_rigid"], warm["p_slip"]) == pytest.approx(list(p.values())[1:])
