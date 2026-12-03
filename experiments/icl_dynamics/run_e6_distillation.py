"""E6 offline distillation, causal adaptation, and single-tick controls timing."""
from __future__ import annotations

import os

for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[_key] = "1"

import argparse
from collections import defaultdict
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import models as m
from . import phase2 as p
from . import run_e2_gravity_sag as sag
from . import run_e3_external_wrench as wrench
from .e6_data import arm_folds, classification_folds, exclude_held, sessions
from .e6_students import OnlineRidgeStudent
from .e6_training import (CompactGBDT, ENSEMBLE, KUMO, SELDON, Teachers, tensor, train_film,
                          train_gbdt, train_neural, training_targets)


def classification_score(labels, prob, classes, task):
    metrics = m.classification_metrics(labels, prob, tuple(range(len(classes))))
    if task == "contact4":
        pair = np.isin(labels, [1, 2])
        metrics["soft_rigid_accuracy"] = float((prob[pair, 1:3].argmax(1) + 1 == labels[pair]).mean()) if pair.any() else None
    else:
        binary = np.column_stack((prob[:, 0], prob[:, 1:].sum(1)))
        metrics["empty_vs_bite_auroc"] = m.classification_metrics(labels != 0, binary, (False, True))["auroc"]
    return metrics


def score(fold, pred, jac=None, name=""):
    if fold.classes:
        return classification_score(fold.labels(fold.query), pred, fold.classes, fold.task)
    if pred.ndim == 3:
        lo, mid, hi = np.moveaxis(pred, -1, 0)
        r = m.PredictionResult(mid, lo, mid, hi)
    else:
        r = m.PredictionResult(pred)
    if fold.task in ("wrench", "thermal"):
        return wrench.wrench_metrics(p.Trial("3.1", "", [], [], (), ()), fold.query, r, name, jac, None, 0)
    return sag.sag_metrics(p.Trial("2.1", "", [], [], (), ()), fold.query, r, jac)


def primary(task):
    if task == "contact4" or task.startswith("jaw"):
        return "macro_f1"
    return "false_force_rms_n" if task in ("wrench", "thermal") else "overall_rmse"


def retained(student, teacher, baseline, higher=False):
    sign = 1 if higher else -1
    gain = sign * (teacher - baseline)
    return 100 * sign * (student - baseline) / gain if gain > 0 else None


def provenance(frame):
    return dict(row_ids=frame.index.tolist(), episodes=sorted(frame.episode_id.unique()),
                sessions=sorted(sessions(frame)))


def aggregate_static(report):
    """Pool squared errors before taking the root. Pool class probabilities before scoring F1."""
    tasks = defaultdict(list)
    for fold in report["suite_6_1"]:
        tasks[fold["task"]].append(fold)
    summaries = {}
    for task, folds in tasks.items():
        counts = [len(fold["query"]["row_ids"]) for fold in folds]
        key = primary(task)
        clf = task in report["classification_pooled"]
        scores = {}
        if clf:
            scores = report["classification_pooled"][task]
        else:
            for name in folds[0]["metrics"]:
                if not all(name in fold["metrics"] for fold in folds):
                    continue
                rows = [fold["metrics"][name] for fold in folds]
                metrics = {}
                for metric in (key, "palm_3d_rmse_mm", "torque_rmse_nm"):
                    if metric in rows[0]:
                        metrics[metric] = float(np.sqrt(np.average([r[metric]**2 for r in rows], weights=counts)))
                joint = [r.get("torque", r) for r in rows]
                metrics["rmse_per_joint"] = np.sqrt(np.average(
                    np.square([r["rmse"] for r in joint]), axis=0, weights=counts)).tolist()
                if "coverage_80" in joint[0]:
                    metrics["coverage_80"] = float(np.average([r["coverage_80"] for r in joint], weights=counts))
                scores[name] = metrics
        comparisons = []
        for name, metrics in scores.items():
            if "/" not in name or name.endswith("/direct"):
                continue
            arch, recipe = name.split("/")
            gain = scores[arch + "/direct"][key] - metrics[key]
            row = dict(model=name, teacher=recipe, metric=key, direct_minus_distilled=gain,
                       improvement=-gain if clf else gain)
            for base, suffix in (("analytical_raw", "analytical"), ("calibrated_physics", "calibrated_physics")):
                row["pct_icl_gain_vs_" + suffix] = retained(
                    metrics[key], scores[recipe][key], scores[base][key], clf) if base in scores else None
            comparisons.append(row)
        summaries[task] = dict(n_folds=len(folds), n_query=sum(counts), metrics=scores, comparisons=comparisons)
    return summaries


@torch.inference_mode()
def predict(model, x):
    if isinstance(model, CompactGBDT):
        return model.predict(x)
    out = model(tensor(x))
    if model.task == "classification":
        out = out.softmax(-1)
    return out.numpy()


def static_suite(fold, teachers, args, exports, pooled):
    task, features = fold.task, list(fold.features)
    key = primary(task)
    clf = bool(fold.classes)
    n_out = len(fold.classes or fold.target)
    validation = None
    if task == "sag" and "micro_resmlp_sag" not in exports:
        # Select a distillation teacher on an inner recording. The outer query
        # is used only for reporting. All candidates see the same training set.
        ep = fold.train.episode_id.value_counts().idxmax()
        validation = fold.train[fold.train.episode_id == ep]
        fold = replace(fold, train=exclude_held(fold.train, validation))
    train, query = fold.train, fold.query
    residual = task == "wrench"
    y = fold.labels(train)
    data = training_targets(train, y, features, teachers, urdf=args.urdf, rng=np.random.default_rng(args.seed),
                            support_n=64 if clf else (16 if args.quick else 256),
                            n_classes=len(fold.classes), residual=residual)
    support = data.support_positions
    xc, yc, xq = data.x.iloc[support], y[support], query[features]
    # Test features enter a separate frozen-teacher evaluation after label generation.
    predictions, _ = teachers.predict(xc, yc, xq, len(fold.classes), residual)
    jac = None if clf else p.kinematics(query, args.urdf)["jacobian_6x7"]
    if clf:
        if task.startswith("jaw"):
            ids = [fold.classes.index(label) for label in query.analytical]
            predictions["analytical_raw"] = np.eye(n_out)[ids]
    else:
        predictions["analytical_raw"] = wrench.analytical_torque(query) if residual else query[p.joints("sag_ana")].to_numpy()
        predictions["calibrated_physics"] = m.CalibratedPhysicsAdapter().fit_predict(xc, yc, xq).pred
    metrics = {name: score(fold, pred, jac, name) for name, pred in predictions.items()}
    result = dict(task=task, split=fold.name, train=provenance(train), query=provenance(query),
                  teacher_context=xc.index.tolist(), augmentation_rows=len(data.augmented),
                  features=features, metrics=metrics, comparisons=[])
    if validation is not None:
        result.update(validation=provenance(validation), validation_rmse={})
    for arch in ("micro_resmlp", "tabm_tiny", "compact_gbdt"):
        recipes = ("direct", KUMO, SELDON, ENSEMBLE) if arch == "micro_resmlp" and task.startswith("sag") else ("direct", ENSEMBLE)
        selected_loss = float("inf")
        for recipe in recipes:
            student = (train_gbdt(data, recipe, n_out, args) if arch == "compact_gbdt" else
                       train_neural(arch, data, recipe, n_out, args))
            name = arch + "/" + recipe
            pred = predict(student, xq)
            predictions[name] = pred
            metrics[name] = score(fold, pred, jac)
            if recipe == "direct":
                continue
            acc = metrics[name][key]
            direct = metrics[arch + "/direct"][key]
            comparison = dict(model=name, metric=key, direct_minus_distilled=direct - acc,
                              improvement=(acc - direct if clf else direct - acc), teacher=recipe)
            for base, suffix in (("analytical_raw", "analytical"), ("calibrated_physics", "calibrated_physics")):
                comparison["pct_icl_gain_vs_" + suffix] = retained(
                    acc, metrics[recipe][key], metrics[base][key], clf) if base in metrics else None
            result["comparisons"].append(comparison)
            export_name = arch + "_" + task
            wanted = (task == "sag" or (task in ("wrench", "contact4") and arch == "micro_resmlp"))
            if not wanted or (export_name in exports and exports[export_name]["split"] != fold.name):
                continue
            if validation is not None and arch == "micro_resmlp":
                err = predict(student, validation[features])[..., 1] - fold.labels(validation)
                loss = float(np.sqrt(np.mean(err**2)))
                result["validation_rmse"][recipe] = loss
                if loss >= selected_loss:
                    continue
                selected_loss = loss
            exports[export_name] = dict(model=student, x=data.x, split=fold.name, metric=key,
                                        score=acc, recipe=recipe, classes=fold.classes,
                                        retention=comparison["pct_icl_gain_vs_analytical"], fold=fold, jac=jac)
    if task == "sag" and "film_micro_mlp_sag" not in exports:
        backbone = exports["micro_resmlp_sag"]["model"]
        film, audit = train_film(backbone, train, data, features, teachers, args)
        # Same static source support as teacher evaluation. Compute modulation once.
        with torch.inference_mode():
            cx, cy = tensor(xc)[None], tensor(yc)[None]
            modulation = film.film_params(film.encode_context(cx, cy))
            pred = film.forward_fast(tensor(xq), modulation).numpy()
        metrics["film_micro_mlp"] = score(fold, pred, jac)
        acc = metrics["film_micro_mlp"][key]
        exports["film_micro_mlp_sag"] = dict(model=film, x=data.x, split=fold.name, metric=key, score=acc,
                                              recipe=ENSEMBLE, classes=(), ctx=(cx, cy), fold=fold, jac=jac,
                                              retention=retained(acc, metrics[ENSEMBLE][key], metrics["analytical_raw"][key]))
        result["meta_tasks"] = audit
    if clf:
        for name, pred in predictions.items():
            pooled[task, name, fold.classes].append((fold.labels(query), pred))
    return result


def one_tick(call, repeats):
    call()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        call()
        times.append((perf_counter_ns() - start) / 1e3)
    return float(np.median(times))


def transfer_suite(fold, teachers, args):
    f = list(fold.features)
    train, q = fold.train, fold.query
    residual = fold.task == "thermal"
    y = fold.labels(train)
    data = training_targets(train, y, f, teachers, urdf=args.urdf, rng=np.random.default_rng(args.seed),
                            support_n=16 if args.quick else 256, residual=residual)
    base = train_neural("micro_resmlp", data, ENSEMBLE, len(fold.target), args)
    film, audit = train_film(base, train, data, f, teachers, args, residual)
    ridge = OnlineRidgeStudent(base)
    jac = p.kinematics(q, args.urdf)["jacobian_6x7"]
    source = train.iloc[data.support_positions]
    result = dict(task=fold.task, split=fold.name, train=provenance(train), query=provenance(q),
                  source_support=source.index.tolist(), meta_tasks=audit, results=[])
    for k in fold.budgets:
        cal = fold.cal.tail(k) if residual else fold.cal.iloc[:k]
        support = cal if residual else pd.concat([source, cal])
        xq, xc, yc = q[f], support[f], fold.labels(support)
        predictions, _ = teachers.predict(xc, yc, xq, residual=residual)
        # fit_predict reports separate synchronized context and query timings.
        # Measure a true B=1 query, independent of the evaluation batch length.
        _, timings = teachers.predict(xc, yc, xq.iloc[:1], residual=residual)
        physics = m.CalibratedPhysicsAdapter(temperature_basis=residual)
        predictions["calibrated_physics"] = physics.fit_predict(xc, yc, xq).pred
        r = physics.fit_predict(xc, yc, xq.iloc[:1])
        timings["calibrated_physics"] = dict(context_ms=r.fit_ms, predict_ms=r.predict_ms)
        with torch.inference_mode():
            cx, cy, x = tensor(cal[f]), tensor(fold.labels(cal)), tensor(xq)
            def film_update():
                return film.film_params(film.encode_context(cx[None], cy[None]))
            mod = film_update()
            weights = ridge.adapt(cx, cy)
            for name, update, fast in (
                ("static_micro_resmlp", None, base),
                ("film_micro_mlp", film_update, lambda v: film.forward_fast(v, mod)),
                ("online_ridge_micro_mlp", lambda: ridge.adapt(cx, cy), lambda v: ridge.forward_fast(v, weights)),
            ):
                predictions[name] = fast(x).numpy()
                context_ms = one_tick(update, 15) / 1000 if update is not None else 0.
                tick = x[:1]
                timings[name] = dict(context_ms=context_ms, predict_ms=one_tick(lambda: fast(tick), 50) / 1000)
        for name, timing in timings.items():
            result["results"].append(dict(k=k, model=name, calibration=cal.index.tolist(),
                                          fast_batch=1, device=args.device if name in (KUMO, SELDON) else "cpu",
                                          context_ms=timing["context_ms"], fast_us=1000 * timing["predict_ms"],
                                          metrics=score(fold, predictions[name], jac)))
    return result


def run(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda requires an available CUDA device")
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(4 if args.device == "cpu" else 1)
    teachers = Teachers(args.device, args.seed)
    exports, pooled = {}, defaultdict(list)
    report = dict(schema_version=1, offline=True, quick=args.quick, device=args.device, seed=args.seed,
                  machine=platform.machine(), torch_version=str(torch.__version__),
                  inputs=dict(phase1_dir=str(args.phase1_dir), phase3_dir=str(args.phase3_dir), urdf=str(args.urdf)),
                  suite_6_1=[], suite_6_2=[], classification_pooled={},
                  primary_metric="Sag: seven-joint RMSE. Wrench: RMS of force-vector norm. Classification: macro-F1.",
                  retention="100 * (student - baseline) / (teacher - baseline); null if teacher did not improve or no baseline exists.",
                  augmentation="Two perturbations per training row. Context, scaler and meta-query IDs index the training split.",
                  contact_frontend="Phase 3 causal calibrated-physics residuals at 200 ms after injected onset.",
                  contact_baseline="Phase 3 has no four-class analytical classifier. Its analytical alarm is binary.",
                  wrench_distillation="Fit both teachers on residuals over calibrated physics. Distill their rebased native torque quantiles.")
    with threadpool_limits(limits=2, user_api="blas"):
        for fold in arm_folds(args):
            print(f"E6 {fold.task} {fold.name}", flush=True)
            if fold.budgets:
                report["suite_6_2"].append(transfer_suite(fold, teachers, args))
            else:
                report["suite_6_1"].append(static_suite(fold, teachers, args, exports, pooled))
        for fold in classification_folds(args):
            print(f"E6 {fold.task} {fold.name}", flush=True)
            report["suite_6_1"].append(static_suite(fold, teachers, args, exports, pooled))
    for (task, model, classes), parts in pooled.items():
        y, prob = (np.concatenate(values) for values in zip(*parts))
        report["classification_pooled"].setdefault(task, {})[model] = classification_score(y, prob, classes, task)
    report["suite_6_1_summary"] = aggregate_static(report)
    for name, entry in exports.items():
        fold = entry["fold"]
        for row in report["suite_6_1_summary"][fold.task]["comparisons"]:
            arch, recipe = row["model"].split("/")
            if name == arch + "_" + fold.task and recipe == entry["recipe"]:
                entry["pooled_retention"] = row["pct_icl_gain_vs_analytical"]
    del teachers
    report["peak_torch_cuda_mib"] = torch.cuda.max_memory_allocated() / 1024**2 if args.device == "cuda" else 0.
    report["peak_torch_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2 if args.device == "cuda" else 0.
    if args.device == "cuda":
        torch.cuda.empty_cache()
    from .e6_runtime import deployment_suite, pareto
    path = args.out_dir / "e6_distillation_results.json"
    # Verify the complete set before publishing any model. Serialize publishers
    # on the output directory and replace the results index last.
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".e6-") as td:
        stage = Path(td)
        staged = argparse.Namespace(**(vars(args) | {"out_dir": stage}))
        report["suite_6_3"] = deployment_suite(staged, exports)
        report["pareto_points"] = pareto(staged, report)
        for row in report["suite_6_3"]:
            for key in ("path", "rust_json"):
                if key in row:
                    row[key] = str(args.out_dir / Path(row[key]).relative_to(stage))
        artifacts = [f for f in stage.rglob("*") if f.is_file()]
        index = stage / path.name
        index.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        directory_fd = os.open(args.out_dir, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            for artifact in [*artifacts, index]:
                dest = args.out_dir / artifact.relative_to(stage)
                dest.parent.mkdir(exist_ok=True, parents=True)
                artifact.replace(dest)
        finally:
            os.close(directory_fd)
    print(f"Saved {path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=p.PHASE1)
    parser.add_argument("--phase3-dir", type=Path, default=p.REPO_ROOT / ".local-data/phase3")
    parser.add_argument("--urdf", type=Path, default=p.DEFAULT_PROD_URDF)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out-dir", type=Path, default=p.REPO_ROOT / ".local-data/phase4")
    parser.add_argument("--quick", action="store_true", help="Use real teachers, smaller folds and 500 runtime ticks")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.out_dir.resolve().is_relative_to((p.REPO_ROOT / ".local-data/phase4").resolve()):
        parser.error("Write E6 artifacts under .local-data/phase4")
    run(args)


if __name__ == "__main__":
    main()
