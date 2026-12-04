"""Offline, episodic grasp and contact classification with a single Kumo-S classifier.

Build the default banks with `python -m experiments.icl_dynamics.icl_proprio`.
Each JSON bank has ordered feature_names, classes, X (rows) and y (class names).
Pass a bank dictionary or JSON path to either method, or set context_dir once.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

JAW_CLASSES = ("empty", "seated_empty", "thin_compliant", "firm_grasp")
CONTACT_CLASSES = ("free_space", "compliant_surface", "rigid_surface", "slip")
JAW_FEATURES = ("dur_s", "q_start", "q_end", "cmd_end", "delta_q", "delta_cmd", "cmd_minus_q_end",
                "cmd_minus_q_max", "gap_to_empty_end", "peak_tau", "mean_tau", "end_tau", "std_tau",
                "tau_p90", "max_dq", "min_dq", "mean_dq", "end_dq", "tau_slope_q", "tau_slope_t",
                "tau_energy", "max_drop_ratio", "settled_flag", "cmd_start")
# E4 regime_suite uses columns.difference (lexicographic order) and excludes dfz250.
CONTACT_FEATURES = ("dfz100", "fnorm", "fxy", "fxy_drop", "fz", "j1_delta", "j4_delta",
                    "palm_vz", "q_err_z", "stiffness_slope", *(f"tau_res_{j}" for j in range(7)),
                    "vel_rms", "z_contact")
LOCAL_DATA = Path(__file__).resolve().parents[2] / ".local-data"
DEFAULT_BANK_DIR = LOCAL_DATA / "phase5"


def jaw_class(label):
    """Translate a Phase 3 jaw label to its mechanical class."""
    label = {"empty_air": "empty", "cloth_pinch": "thin_compliant", "cloth_retained": "thin_compliant",
             "thick_bite": "firm_grasp"}.get(label, label)
    if label not in JAW_CLASSES:
        raise ValueError(f"Unknown jaw label {label!r}")
    return label


def contact_class(label):
    """Translate a Phase 3 regime label to its mechanical class."""
    label = {"soft_cloth": "compliant_surface", "rigid_table": "rigid_surface"}.get(label, label)
    if label not in CONTACT_CLASSES:
        raise ValueError(f"Unknown contact label {label!r}")
    return label


def _positive_seconds(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _prefix(samples, window_s):
    """Stop at the first stamp after the decision time. Never inspect its sensors."""
    _positive_seconds(window_s, "window_s")
    prefix = []
    last = -np.inf
    for sample in samples:
        stamp = float(sample["stamp_s"])
        if not np.isfinite(stamp) or stamp <= last:
            raise ValueError("stamp_s must be finite and strictly increasing")
        if not prefix:
            end = stamp + window_s
        if stamp > end:
            break
        prefix.append(sample)
        last = stamp
    if not prefix:
        raise ValueError("Expected at least one sample")
    return prefix


def _channel(samples, name, width=None):
    v = np.asarray([sample[name] for sample in samples], dtype=float)
    shape = (len(samples),) if width is None else (len(samples), width)
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError(f"{name} must contain finite samples with shape {shape}")
    return v


def jaw_statistics(raw):
    """E5 mechanical features on an already selected prefix (t, q, dq, cmd, effort)."""
    t, q, v, c, tau = np.asarray(raw, float).T
    f = abs(tau)
    t = t - t[0]

    def slope(x):
        return float(np.polyfit(x, f, 1)[0]) if np.ptp(x) > 1e-6 else np.nan

    tail = np.searchsorted(t, t[-1] - .3)
    drop = -np.diff(f) / np.maximum(f[:-1], .15)
    return dict(dur_s=t[-1], q_start=q[0], q_end=q[-1], cmd_end=c[-1], delta_q=q[-1] - q[0],
                delta_cmd=c[-1] - c[0], cmd_minus_q_end=c[-1] - q[-1], cmd_minus_q_max=max(c - q),
                gap_to_empty_end=-.043 - q[-1], peak_tau=max(f), mean_tau=f.mean(), end_tau=f[-1],
                std_tau=f.std(), tau_p90=np.quantile(f, .9), max_dq=max(v), min_dq=min(v),
                mean_dq=v.mean(), end_dq=v[-1], tau_slope_q=slope(q), tau_slope_t=slope(t),
                tau_energy=np.sum(.5*(f[:-1] + f[1:]) * np.diff(q)),
                max_drop_ratio=np.max(drop, initial=0.), settled_flag=float(t[-1] >= .3 and max(abs(v[tail:])) < .01))


def extract_jaw_features(jaw_samples, *, window_s=.25):
    rows = _prefix(jaw_samples, window_s)
    t, q, c, effort = (_channel(rows, k) for k in ("stamp_s", "position_rad", "command_rad", "effort_nm"))
    inferred = np.r_[0., np.diff(q) / np.diff(t)]
    v = np.array([s.get("velocity_rad_s", fallback) for s, fallback in zip(rows, inferred)], dtype=float)
    if v.shape != q.shape or not np.isfinite(v).all():
        raise ValueError("velocity_rad_s must be a finite scalar")
    features = jaw_statistics(np.column_stack((t, q, v, c, effort)))
    # A stationary jaw or a one-tick prefix has no measurable slope.
    for k in ("tau_slope_q", "tau_slope_t"):
        if np.isnan(features[k]):
            features[k] = 0.
    return dict(**features, cmd_start=c[0])


def extract_contact_features(window_samples, *, normal_axis=(0., 0., 1.), free_space_reference=None):
    """Summarize the last tick in the supplied contact window, in its normal frame.

    Start the window in free space, or pass a prior free-space sample with
    wrench_base and tau_res_nm from the same arm and sensor frame.
    E4 names containing z denote signed components along normal_axis. xy denotes
    the tangent plane. vel_rms is the RMS palm speed over the last 100 ms.
    q_err_m can be a base-frame 3-vector or a signed normal displacement.
    Missing optional normal error and calibrated z-score use zero.
    """
    rows = list(window_samples)
    if not rows:
        raise ValueError("Expected a contact window")
    t = _channel(rows, "stamp_s")
    if np.any(np.diff(t) <= 0):
        raise ValueError("stamp_s must be strictly increasing")
    axis = np.asarray(normal_axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
        raise ValueError("normal_axis must be a finite nonzero 3-vector")
    axis = axis / np.max(abs(axis))
    axis /= np.linalg.norm(axis)
    p = _channel(rows, "pos_m", 3)
    v = _channel(rows, "vel_m_s", 3)
    force = _channel(rows, "wrench_base", 6)[:, :3]
    tau = _channel(rows, "tau_res_nm", 7)
    if free_space_reference is None:
        force = force - force[0]
        tau = tau - tau[0]
    else:
        force = force - _channel([free_space_reference], "wrench_base", 6)[0, :3]
        tau = tau - _channel([free_space_reference], "tau_res_nm", 7)[0]
    normal = force @ axis
    tangent = np.linalg.norm(force - normal[:, None] * axis, axis=1)

    def lag(seconds):
        return max(0, t.searchsorted(t[-1] - seconds, side="right") - 1)

    a, h = lag(.1), lag(.2)
    dt = t[-1] - t[a]
    displacement = p[-1] - p[h]
    dx = displacement @ axis
    if abs(dx) <= 4 * np.finfo(float).eps * np.linalg.norm(displacement):
        dx = 0.  # Pure tangential motion can leave roundoff on the normal.
    dx_floor = dx if abs(dx) > .0005 else (-.0005 if dx < 0 else .0005)
    peak = tangent[t.searchsorted(t[-1] - .2, side="right"):].max()
    err = np.asarray(rows[-1].get("q_err_m", 0.), dtype=float)
    if err.shape == (3,):
        err = err @ axis
    if err.ndim != 0 or not np.isfinite(err):
        raise ValueError("q_err_m must be a finite scalar or base-frame 3-vector")
    data = dict(dfz100=(normal[-1] - normal[a]) / dt if dt else 0.,
                fnorm=np.linalg.norm(force[-1]), fxy=tangent[-1],
                fxy_drop=(peak - tangent[-1]) / max(.25, peak), fz=normal[-1],
                j1_delta=tau[-1, 0] - tau[h, 0], j4_delta=tau[-1, 3] - tau[h, 3],
                palm_vz=v[-1] @ axis, q_err_z=float(err), stiffness_slope=(normal[-1] - normal[h]) / dx_floor,
                vel_rms=np.sqrt(np.mean(np.sum(v[a:]**2, axis=1))), z_contact=float(rows[-1].get("z_score", 0.)))
    data.update({f"tau_res_{j}": value for j, value in enumerate(tau[-1])})
    return dict(zip(CONTACT_FEATURES, _feature_row(data, CONTACT_FEATURES)))


def _feature_row(features, names):
    missing = [k for k in names if k not in features]
    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")
    row = np.asarray([features[k] for k in names], dtype=float)
    if row.shape != (len(names),) or not np.isfinite(row).all():
        raise ValueError("Features must be finite scalars")
    return row.tolist()


def _jaw_row(episode, window_s):
    features = episode if isinstance(episode, Mapping) else extract_jaw_features(episode, window_s=window_s)
    return _feature_row(features, JAW_FEATURES)


class KumoProprioReasoner:
    """Keep one checkpoint and up to two fitted banks (normally jaw and contact)."""

    def __init__(self, device="auto", *, context_dir=DEFAULT_BANK_DIR):
        self.device = device
        self.context_dir = Path(context_dir)
        self.model = None
        self._contexts = OrderedDict()
        self._lock = Lock()

    def _load(self):
        # Match the Orin experiments' workspace budget on unified memory.
        os.environ.setdefault("SDM_CHUNK_MEMORY_FRACTION", "0.002")
        import torch
        import sdm.processing as sp
        from huggingface_hub import hf_hub_download
        from sdm.models import KumoTabular

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        path = hf_hub_download("nvidia/Kumo-Tabular", "small/classifier.pt", revision="v1.0.1",
                               local_files_only=True)
        # Build only parameter metadata before attaching the cached weights.
        model = KumoTabular(task="classification", size="small", pretrained=False, device="meta")
        (classifier,) = model.models.values()
        classifier.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True), assign=True)
        self._recipe = sp.Recipe(features=[sp.Standardize(eps=1e-6), sp.Clip(-10., 10.), sp.Cast(dtype)],
                                 target=[sp.AlignCategories(sort_by="value")],
                                 output=[sp.AverageEstimators(), sp.Softmax()])
        self.model = model.eval().to(device=device, dtype=dtype)

    def unload(self):
        """Release the fitted contexts and weights. The next call loads a fresh classifier."""
        with self._lock:
            if self.model is None:
                return
            import torch
            device = next(self.model.parameters()).device
            self._contexts.clear()
            self.model.clear()
            self.model = None
            self._recipe = None
            if device.type == "cuda":
                with torch.cuda.device(device):
                    gc.collect()
                    torch.cuda.empty_cache()

    def _predict(self, bank, task, row, extra, start):
        import torch

        names, classes, translate = ((JAW_FEATURES, JAW_CLASSES, jaw_class) if task == "jaw" else
                                     (CONTACT_FEATURES, CONTACT_CLASSES, contact_class))
        if bank is None:
            bank = self.context_dir / f"{task}_context_bank_v1.json"
        if isinstance(bank, (str, os.PathLike)):
            bank = json.loads(Path(bank).read_text())
        if tuple(bank["feature_names"]) != names:
            raise ValueError(f"Invalid {task} context bank feature_names or feature order")
        if "classes" in bank and tuple(map(translate, bank["classes"])) != classes:
            raise ValueError(f"Invalid {task} context bank classes or class order")
        x = np.array(bank["X"], dtype=np.float32, copy=True)
        y = [classes.index(translate(label)) for label in bank["y"]]
        if x.shape != (len(y), len(names)) or not y or not np.isfinite(x).all():
            raise ValueError("Context bank requires one finite feature row per label")
        if extra:
            x = np.concatenate((x, np.asarray(extra, dtype=np.float32)))
            # Express the gap at the decision time relative to each gripper's
            # empty closes. Leave the measured angles and efforts in native units.
            end, gap = names.index("q_end"), names.index("gap_to_empty_end")
            source = x[:len(y)]
            empty = np.asarray(y) == classes.index("empty")
            if empty.any():
                source[:, gap] = np.median(source[empty, end]) - source[:, end]
            session = x[len(y):]
            baseline = float(np.median(session[:, end]))
            session[:, gap] = baseline - session[:, end]
            row[gap] = baseline - row[end]
            y.extend([classes.index("empty")] * len(extra))
        digest = sha256(x.tobytes() + bytes(y)).digest()
        key = (task, digest)
        with self._lock, torch.inference_mode():
            if self.model is None:
                self._load()
            device = next(self.model.parameters()).device
            hit = key in self._contexts
            if hit:
                self._contexts.move_to_end(key)
                self.model._cache = self._contexts[key]
            else:
                if len(self._contexts) >= 2:
                    self._contexts.popitem(last=False)
                self.model.fit(torch.as_tensor(x, device=device), torch.tensor(y, device=device)[:, None],
                               recipe=self._recipe, num_estimators=1, estimator_batch_size=1,
                               generator=torch.Generator(device=device).manual_seed(42))
                # SDM stores the recipe state, class order and KV tensors together.
                # Switch this frozen handle under the lock to share the same weights.
                self._contexts[key] = self.model._cache
            out = self.model.predict(torch.tensor([row], dtype=torch.float32, device=device))
            from sdm import Stype
            slots = [int(s) for s in out.columns[Stype.numerical]]
            p = out.numerical[0].float().cpu().numpy().astype(float)
            if (sorted(slots) != sorted(set(y)) or p.shape != (len(slots),)
                    or not np.isfinite(p).all() or min(p) < 0 or p.sum() <= 0):
                raise ValueError("Invalid Kumo classifier probabilities or class columns")
            probs = dict.fromkeys(classes, 0.)
            probs.update((classes[i], float(v)) for i, v in zip(slots, p / p.sum()))
        return dict(label=max(probs, key=probs.get), probs=probs,
                    supported_classes=[classes[i] for i in sorted(slots)], context_size=len(y), cache_hit=hit,
                    latency_ms=(perf_counter() - start) * 1000., device=str(device))

    def verify_jaw_grasp(self, jaw_samples, *, window_s=.25, session_empty_samples=None,
                         context_bank=None, grasp_threshold=.5):
        """Supply up to four past empty closes as episodes or feature dictionaries.

        Their median endpoint sets the session's gap reference at this window.
        empty_vs_grasp_score is the signed posterior margin P(grasp) - P(empty).
        Both empty and seated_empty count toward P(empty).
        """
        start = perf_counter()
        _positive_seconds(window_s, "window_s")
        if not 0 <= grasp_threshold <= 1:
            raise ValueError("grasp_threshold must be in [0, 1]")
        row = _jaw_row(jaw_samples, window_s)
        extra = []
        if session_empty_samples is not None:
            closes = ([session_empty_samples] if isinstance(session_empty_samples, Mapping)
                      else list(session_empty_samples))
            if closes and isinstance(closes[0], Mapping) and "stamp_s" in closes[0]:
                closes = [closes]  # A single raw close.
            if not 1 <= len(closes) <= 4:
                raise ValueError("session_empty_samples requires one to four empty closes")
            extra = [_jaw_row(close, window_s) for close in closes]
        result = self._predict(context_bank, "jaw", row, extra, start)
        p = result["probs"]
        grasp = p["thin_compliant"] + p["firm_grasp"]
        return dict(**result, p_grasp=grasp, empty_vs_grasp_score=grasp - (p["empty"] + p["seated_empty"]),
                    recommended_action="proceed_lift" if grasp >= grasp_threshold else "repinch")

    def classify_contact_regime(self, window_samples_or_features, *, normal_axis=(0., 0., 1.),
                                context_bank=None, free_space_reference=None):
        """Raw windows start in free space unless a separate reference is supplied.

        Precomputed features must already use the same free-space reference.
        """
        start = perf_counter()
        features = window_samples_or_features
        if not isinstance(features, Mapping):
            features = extract_contact_features(features, normal_axis=normal_axis,
                                                free_space_reference=free_space_reference)
        elif free_space_reference is not None:
            raise ValueError("A free_space_reference can only be applied to raw contact samples")
        result = self._predict(context_bank, "contact", _feature_row(features, CONTACT_FEATURES), [], start)
        p = result["probs"]
        return dict(**result, p_compliant=p["compliant_surface"], p_rigid=p["rigid_surface"], p_slip=p["slip"])


def _eligible_rows(table):
    """Respect calibration and integrity flags when the source supplies them."""
    for key, expected in (("calibrated", True), ("is_calibrated", True),
                          ("uncalibrated", False), ("corrupt", False)):
        if key in table:
            table = table[table[key].eq(expected)]
    return table


def _jaw_bank_rows(phase3_dir):
    import pandas as pd
    from experiments.icl_dynamics.phase3_data import RAW

    table = _eligible_rows(pd.read_parquet(phase3_dir / "jaw_strokes_clean.parquet"))
    keys = ("stamp_s", "position_rad", "velocity_rad_s", "command_rad", "effort_nm")
    rows = []
    for stroke in table.itertuples(index=False):
        try:
            label = jaw_class(stroke.dec_physical_label)
            channels = [getattr(stroke, f"raw_{key}") for key in RAW]
            raw = np.column_stack(channels)
            if not np.isfinite(raw).all() or (np.diff(raw[:, 0]) <= 0).any():
                continue
            samples = [dict(zip(keys, tick)) for tick in raw]
            rows.append((label, _jaw_row(samples, .25)))
        except (TypeError, ValueError):
            continue
    return rows


def _contact_bank_rows(phase1_dir, phase3_dir, rng, limit):
    import pandas as pd
    from experiments.icl_dynamics.phase2 import joints, kinematics
    from experiments.icl_dynamics.run_e4_contact_onset import (
        REGIMES, PROFILES, contact_profile, recording_blocks_dec_paths,
    )

    events = _eligible_rows(pd.read_parquet(phase3_dir / "contact_events.parquet"))
    free = events[events.label.eq("free_space") & np.isfinite(events.t_start) &
                  np.isfinite(events.t_end) & events.t_end.gt(events.t_start)]
    manifest = phase3_dir / "contact_manifest.json"
    urdf = Path(json.loads(manifest.read_text()).get("urdf") or ".") if manifest.exists() else None
    use_jacobian = urdf is not None and urdf.is_file()
    windows = []
    columns = ["stamp_s", "side", "carriage_m", "jaw_q", "sag_obs_mm_z", "sag_ana_mm_z",
               "palm_x", "palm_y", "palm_z", "palm_vx", "palm_vy", "palm_vz",
               "wrench_ana_fx", "wrench_ana_fy", "wrench_ana_fz", *joints("q", "tau_ext")]
    for _, group in recording_blocks_dec_paths(phase1_dir, phase3_dir, free, columns=columns):
        t = group.stamp_s.to_numpy()
        i = 0
        while i < len(t):
            end = t.searchsorted(t[i] + .2, side="right")
            block = group.iloc[i:end]
            if (t[end - 1] - t[i] >= .16 and (np.diff(t[i:end]) > 0).all()
                    and np.diff(t[i:end]).max() <= .10):
                windows.append(block)
            i = end

    rows = []
    for idx in rng.permutation(len(windows)):
        block = windows[idx]
        t = block.stamp_s.to_numpy()
        p = block[["palm_x", "palm_y", "palm_z"]].to_numpy(dtype=float)
        v = block[["palm_vx", "palm_vy", "palm_vz"]].to_numpy(dtype=float)
        f = block[["wrench_ana_fx", "wrench_ana_fy", "wrench_ana_fz"]].to_numpy(dtype=float)
        tau = block[joints("tau_ext")].to_numpy()
        err = (block.sag_obs_mm_z - block.sag_ana_mm_z).to_numpy() / 1000.
        if not all(np.isfinite(a).all() for a in (p, v, f, tau, err, block[joints("q")].to_numpy())):
            continue
        jac = kinematics(block, urdf)["jacobian_6x7"] if use_jacobian else None
        # The common extractor uses the free-space first tick as the reference.
        for kind in REGIMES:
            amplitudes = [amp for name, amp in PROFILES if name == kind]
            load, indent, _ = contact_profile(t - t[0], kind, rng.choice(amplitudes) if amplitudes else 0.)
            force = load.copy()
            force[:, :3] += f
            torques = tau
            if use_jacobian:
                torques = torques + np.einsum("nji,nj->ni", jac, load)
            pos, vel = p.copy(), v.copy()
            pos[:, 2] += indent
            vel[1:, 2] += np.diff(indent) / np.diff(t)
            samples = [dict(stamp_s=s, pos_m=x, vel_m_s=u, wrench_base=w, tau_res_nm=r, q_err_m=e)
                       for s, x, u, w, r, e in zip(t, pos, vel, force, torques, err)]
            features = extract_contact_features(samples)
            rows.append((contact_class(kind), _feature_row(features, CONTACT_FEATURES)))
        if len(rows) >= limit * len(REGIMES):
            break
    source = "Audited Phase 3 free-space windows with matched E4 simulated loads and indentation."
    source += (" Injected joint torques use the recorded arm Jacobian." if use_jacobian else
               " Joint channels contain measured free-space residuals only (URDF unavailable).")
    return rows, source


def build_default_context_banks(phase1_dir, phase3_dir, output_dir, *, seed=42, max_per_class=16):
    """Build compact, deterministic banks and return their paths keyed by jaw and contact."""
    from tempfile import TemporaryDirectory

    if type(max_per_class) is not int or max_per_class < 1:
        raise ValueError("max_per_class must be a positive integer")
    phase1_dir, phase3_dir, output_dir = map(Path, (phase1_dir, phase3_dir, output_dir))
    rng = np.random.default_rng(seed)
    jaws = _jaw_bank_rows(phase3_dir)
    contacts, source = _contact_bank_rows(phase1_dir, phase3_dir, rng, max_per_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    with TemporaryDirectory(dir=output_dir) as tmp:
        for task, names, classes, rows, origin in (
            ("jaw", JAW_FEATURES, JAW_CLASSES, jaws, "Phase 3 physically labeled jaw closes, first 250 ms."),
            ("contact", CONTACT_FEATURES, CONTACT_CLASSES, contacts, source)
        ):
            if not rows:
                raise ValueError(f"No usable {task} context rows")
            selected = []
            for label in classes:
                indices = [i for i, (y, _) in enumerate(rows) if y == label]
                selected.extend(rng.permutation(indices)[:max_per_class])
            y, x = zip(*(rows[i] for i in selected))
            bank = dict(feature_names=names, classes=classes,
                        supported_classes=[label for label in classes if label in y], X=x, y=y, source=origin)
            path = output_dir / f"{task}_context_bank_v1.json"
            (Path(tmp) / path.name).write_text(json.dumps(bank, allow_nan=False, separators=(",", ":")) + "\n")
            paths[task] = path
        for path in paths.values():
            (Path(tmp) / path.name).replace(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build offline Kumo-S episodic context banks.")
    parser.add_argument("--phase1-dir", type=Path, default=LOCAL_DATA / "phase1")
    parser.add_argument("--phase3-dir", type=Path, default=LOCAL_DATA / "phase3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BANK_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=16)
    paths = build_default_context_banks(**vars(parser.parse_args(argv)))
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
