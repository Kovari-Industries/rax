"""Offline jaw prefix, gripper drift, and cross-era transfer benchmarks."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .models import classification_metrics
from .phase3_data import (ARM_CONTEXT_COLS, JAW_COLS, PREFIXES, RAW, jaw_analytical, prefix_stats)
from .phase3_eval import arguments, classifiers, curves_svg, finish, folds, regressors, separate_context

CLASSES = ("empty", "cloth_bite", "high_friction_hitch", "slip_detected")
BINARY = ("empty", "loaded_bite")


def features(d, prefix, arm=False):
    names = list(JAW_COLS) + (list(ARM_CONTEXT_COLS) if arm else [])
    x = d[[f"{prefix}_{k}" for k in names]].copy()
    x.columns = names
    x["cmd_start"] = d.cmd_start
    return x


def _onehot(labels, classes):
    return np.eye(len(classes))[[classes.index(label) for label in labels]]


def _rare_map(labels):
    counts = labels.value_counts()
    # Preserve the binary endpoint. Pool sparse loaded subclasses with cloth bite.
    return {k: "cloth_bite" for k in CLASSES[2:] if counts.get(k, 0) < 4}


def _binary(y):
    return np.where(np.asarray(y) == "empty", "empty", "loaded_bite")


def prefix_classification(d, prefix, arm, adapters):
    x = features(d, prefix, arm)
    parts, split = defaultdict(list), []
    for ep, c, q in folds(d, "episode_id"):
        if c.empty:
            continue
        rare = _rare_map(c.ana_label)
        support = c.ana_label.value_counts().reindex(CLASSES, fill_value=0)
        yc, yq = c.ana_label.replace(rare), q.ana_label.replace(rare)
        split.append(dict(held=ep, train_episodes=sorted(c.episode_id.unique()),
                          n_train=len(c), n_query=len(q), rare_merge=rare, train_class_counts=support.to_dict(),
                          classes_under_four=support[support < 4].index.tolist()))
        labels = q[f"{prefix}_ana_prefix_label"].replace(rare)
        parts["analytical_prefix"].append((yq, _onehot(labels, CLASSES)))
        for name, adapter in adapters.items():
            p = adapter.fit_predict_proba(x.loc[c.index], yc, x.loc[q.index], classes=CLASSES).proba
            parts[name].append((yq, p))
    results = []
    for name, pairs in parts.items():
        y, p = (np.concatenate(v) for v in zip(*pairs))
        metrics = classification_metrics(y, p, CLASSES)
        b = classification_metrics(_binary(y), np.column_stack((p[:, 0], p[:, 1:].sum(axis=1))), BINARY)
        cm = np.asarray(metrics["confusion_matrix"])
        results.append(dict(model=name, n=len(y), prefix=prefix, features="jaw_plus_arm" if arm else "jaw_only",
                            **metrics, empty_vs_bite_auroc=b["auroc"], empty_vs_bite_f1=b["per_class_f1"]["loaded_bite"],
                            slip_precision=float(cm[3, 3] / cm[:, 3].sum()) if cm[:, 3].sum() else None,
                            slip_recall=float(cm[3, 3] / cm[3].sum()) if cm[3].sum() else None))
    return results, split


def prefix_regression(d, prefix, adapters):
    x = features(d, prefix)
    parts = defaultdict(list)
    for _, c, q in folds(d, "episode_id"):
        # Define folds before applying the stiffness filter, including clock exclusion.
        c, q = [g[np.isfinite(g.ana_stiffness_nm_rad) & g.ana_stiffness_nm_rad.gt(0)] for g in (c, q)]
        if c.empty or q.empty:
            continue
        y = q.ana_stiffness_nm_rad.to_numpy()
        ana = q[f"{prefix}_ana_prefix_stiffness"].to_numpy(float)
        parts["analytical_prefix"].append((y, np.log1p(ana), None, None))
        for name, adapter in adapters.items():
            r = adapter.fit_predict(x.loc[c.index], np.log1p(c.ana_stiffness_nm_rad), x.loc[q.index])
            parts[name].append((y, r.pred.ravel(), r.q10, r.q90))
    rows = []
    for name, pairs in parts.items():
        y, log_pred = (np.concatenate([p[j] for p in pairs]) for j in (0, 1))
        ok = np.isfinite(log_pred)
        yt = np.log1p(y[ok])
        err = log_pred[ok] - yt
        # Metrics use the inverse transform in physical units. Report missing
        # analytical fits explicitly instead of substituting zero stiffness.
        pred = np.expm1(log_pred[ok].astype(float))
        stats = dict(stiffness_mae_nm_rad=float(abs(pred - y[ok]).mean()) if ok.any() else None,
                     log_mae=float(abs(err).mean()) if ok.any() else None,
                     r2_log=float(1 - np.sum(err**2) / np.sum((yt - yt.mean())**2))
                     if len(yt) > 1 and np.ptp(yt) > 0 else None)
        coverage = None
        if pairs[0][2] is not None:
            coverage = float(np.mean(np.concatenate([(np.log1p(v) >= lo.ravel()) & (np.log1p(v) <= hi.ravel())
                                                     for v, _, lo, hi in pairs])))
        rows.append(dict(model=name, prefix=prefix, n_eligible=len(y), n_scored=int(ok.sum()),
                         coverage_80=coverage, **stats))
    return rows


def raw_ticks(row):
    return np.column_stack([row[f"raw_{k}"] for k in RAW])


def perturb(d, offset, gain):
    """Change the measured jaw zero and effort. Commands retain their reference."""
    out = d.copy()
    stats = []
    for _, row in d.iterrows():
        raw = raw_ticks(row)
        raw[:, 1] += offset
        raw[:, 4] *= gain
        f = prefix_stats(raw)
        f = {f"p100_{k}": v for k, v in f.items()}
        f.update(q_start=raw[0, 1], raw_jaw_q=raw[:, 1], raw_jaw_tau=raw[:, 4])
        stats.append(f)
    if stats:
        changed = pd.DataFrame(stats, index=d.index)
        out[changed.columns] = changed
    return out


def _air(d):
    # Oct has only an analytical proxy. A seated Dec empty is never an air calibration.
    return d.dec_physical_label.eq("empty_air") | (d.era.eq("oct_damiao") & d.ana_label.eq("empty"))


def _normalizer(c):
    if c.empty:
        return None
    return float(c.p100_q_end.median()), max(float(c.p100_mean_tau.median()), 1e-6)


def normalized(x, reference):
    """Two domain-relative inputs. The support empty closes supply both scales."""
    x = x.copy()
    x["q_end_minus_ctx_empty"] = np.nan if reference is None else x.q_end - reference[0]
    x["mean_tau_over_ctx_empty"] = np.nan if reference is None else x.mean_tau / reference[1]
    return x


def _binary_truth(d):
    return np.where(d.is_loaded_bite.astype(bool), "loaded_bite", "empty")


def calibration_queries(candidates, queries, k):
    """Freeze K chronological, earlier empty closes of the same physical gripper.

    Exclude overlapping copies and use one common query pool after the Kth close.
    """
    chosen = []
    for _, row in candidates.sort_values("start_s").iterrows():
        if len(chosen) == k:
            break
        if not chosen or row.start_s > chosen[-1].end_s:
            chosen.append(row)
    if len(chosen) != k:
        return candidates.iloc[:0], queries.iloc[:0]
    if not k:
        return candidates.iloc[:0], queries
    return candidates.loc[[r.name for r in chosen]], queries[queries.start_s > chosen[-1].end_s]


def calibration_plan(candidates, queries, budgets):
    """Compare all attainable K on the same query strokes."""
    plans = {}
    for k in budgets:
        cal, q = calibration_queries(candidates, queries, k)
        if not q.empty:
            plans[k] = (cal, q)
    if not plans:
        return {}
    common = plans[max(plans)][1]
    return {k: (cal, common) for k, (cal, _) in plans.items()}


def domain_predictions(source, cal, q, adapters, arm=False):
    """Return loaded probabilities. Source and target calibration labels stay distinct."""
    xs, xc, xq = (features(g, "p100", arm) for g in (source, cal, q))
    ys = np.r_[_binary_truth(source), np.repeat("empty", len(cal))]
    src_ref, ref = _normalizer(source[_air(source)]), _normalizer(cal)
    fixed = q.p100_ana_prefix_label.ne("empty").to_numpy(float)
    recal = fixed if not len(cal) else np.array([
        jaw_analytical(raw_ticks(row), ref[0])["classification"] != "empty" for _, row in q.iterrows()], float)
    predictions = {"analytical_fixed": fixed, "analytical_recalibrated": recal}
    for variant in ("direct", "normalized"):
        if variant == "direct":
            x, y = pd.concat([xs, xc]), xq
        else:
            x = pd.concat([normalized(xs, src_ref), normalized(xc, ref or src_ref)])
            y = normalized(xq, ref or src_ref)
        for name, adapter in adapters.items():
            predictions[f"{name}_{variant}"] = adapter.fit_predict_proba(x, ys, y, classes=BINARY).proba[:, 1]
    return predictions


def transfer_metrics(parts):
    results = []
    for key, pairs in parts.items():
        y, p = (np.concatenate(v) for v in zip(*pairs))
        metrics = classification_metrics(y, np.column_stack([1 - p, p]), BINARY)
        results.append(dict(**dict(key), n=len(y), empty_vs_bite_auroc=metrics["auroc"],
                            macro_f1=metrics["macro_f1"], balanced_accuracy=metrics["balanced_accuracy"],
                            n_empty=int((y == "empty").sum()), n_loaded=int((y != "empty").sum())))
    return results


def _record(parts, metadata, q, predictions):
    y = _binary_truth(q)
    for model, p in predictions.items():
        key = tuple(dict(**metadata, model=model).items())
        parts[key].append((y, p))


def drift_suite(d, adapters, quick):
    parts, eligible = defaultdict(list), defaultdict(int)
    offsets, gains = ((-.03, .03), (.75,)) if quick else ((-.03, -.015, .015, .03), (.75, 1.25))
    for offset in offsets:
        for gain in gains:
            shifted = perturb(d, offset, gain)
            for ep, source, test in folds(d, "episode_id"):
                if source.empty:
                    continue
                for (side, era), same in test.groupby(["side", "era"]):
                    target = shifted.loc[same.index]
                    air = shifted[_air(shifted) & shifted.side.eq(side) & shifted.era.eq(era)]
                    # Other episodes may supply earlier target-gripper air closes.
                    # The held episode may supply an initial calibration prefix.
                    air = air[(air.end_s < target.start_s.min()) | air.episode_id.eq(ep)]
                    plans = calibration_plan(air, target, (0, 3, 6, 10))
                    if not plans:
                        continue
                    train = separate_context(source, plans[max(plans)][0])
                    if train.empty:
                        continue
                    for k, (cal, q) in plans.items():
                        metadata = dict(delta_q=offset, gain=gain, k=k)
                        eligible[(offset, gain, k)] += len(q)
                        _record(parts, metadata, q, domain_predictions(train, cal, q, adapters))
    return dict(results=transfer_metrics(parts),
                coverage=[dict(delta_q=o, gain=g, k=k, eligible_queries=eligible[o, g, k])
                          for o in offsets for g in gains for k in (0, 3, 6, 10)],
                oct_empty_reference="analytical proxy", dec_empty_reference="verified empty_air only")


def cross_era(d, adapters):
    parts, coverage, audit = defaultdict(list), [], []
    oct_data = d[d.era.eq("oct_damiao")]
    dec = d[d.era.str.startswith("dec")]
    for direction, source, target in [("oct_to_dec", oct_data, dec), ("dec_to_oct", dec, oct_data)]:
        counts = defaultdict(int)
        for side, same in target.groupby("side"):
            if source.empty:
                continue
            plans = calibration_plan(same[_air(same)], same, (0, 2, 4, 8))
            for k, (cal, q) in plans.items():
                counts[k] += len(q)
                for arm in (False, True):
                    variant = "jaw_plus_arm" if arm else "jaw_only"
                    # At K=0 also score calibration-prefix events for the complete
                    # physical audit. The curve uses the same suffix at every K.
                    evaluate = same if direction == "oct_to_dec" and k == 0 else q
                    pred = domain_predictions(source, cal, evaluate, adapters, arm=arm)
                    use = evaluate.index.get_indexer(q.index)
                    _record(parts, dict(direction=direction, k=k, features=variant), q,
                            {name: p[use] for name, p in pred.items()})
                    if direction == "oct_to_dec":
                        for i, (_, row) in enumerate(evaluate.iterrows()):
                            audit.append(dict(session_id=row.session_id, episode_id=row.episode_id, side=side,
                                              action_name=row.action_name, physical_label=row.dec_physical_label,
                                              k=k, features=variant, q_end=row.p100_q_end,
                                              gap_at_end_rad=row.p100_gap_to_empty_end,
                                              gap_at_peak_rad=row.p100_ana_prefix_gap,
                                              analytical_label=row.ana_label, source=row.action_source,
                                              loaded_probabilities={model: float(p[i]) for model, p in pred.items()}))
        coverage.extend(dict(direction=direction, k=k, eligible_queries=counts[k]) for k in (0, 2, 4, 8))
    return dict(results=transfer_metrics(parts), coverage=coverage, dec_audit=audit,
                verified_dec_closes=len(dec), trial5_retained_observed=bool(
                    (dec.action_name.eq("t5-p3-close") & dec.dec_physical_label.eq("cloth_retained")).any()))


def run(args):
    d = pd.read_parquet(args.phase3_dir / "jaw_strokes_clean.parquet")
    include_seldon = getattr(args, "include_seldon", False)
    adapters = classifiers(args.device, args.quick, include_seldon)
    regress = regressors(args.device, args.quick, include_seldon)
    cls, reg, split = [], [], []
    for prefix in PREFIXES:
        rows, split = prefix_classification(d, prefix, False, adapters)
        cls.extend(rows)
        if prefix in ("p50", "p100"):
            cls.extend(prefix_classification(d, prefix, True, adapters)[0])
        reg.extend(prefix_regression(d, prefix, regress))
    labeled = d[d.is_loaded_bite.notna()]
    return dict(suite_5_1a=cls, suite_5_1b=reg, episode_folds=split,
                suite_5_2a=drift_suite(labeled, adapters, args.quick), suite_5_2b=cross_era(labeled, adapters),
                class_counts=d.ana_label.value_counts().to_dict(), strokes_by_era=d.era.value_counts().to_dict(),
                protocol="5.1 targets the full-stroke analytical estimator. Fractional cutoffs require the "
                         "segmented end time. Fixed-time cutoffs use only observed ticks. 5.2 keeps "
                         "original binary labels under perturbation and excludes unverified Dec strokes.")


def main():
    args = arguments("e5_jaw_impedance")
    with threadpool_limits(limits=2):
        report = run(args)
    finish(report, args)
    early, drift = defaultdict(list), defaultdict(list)
    for r in report["suite_5_1a"]:
        if r["prefix"].startswith("p") and r["features"] == "jaw_only":
            for label, key in (("AUC", "empty_vs_bite_auroc"), ("F1", "empty_vs_bite_f1")):
                early[f'{r["model"]} {label}'].append((int(r["prefix"][1:]), r[key]))
    results = pd.DataFrame(report["suite_5_2a"]["results"])
    if not results.empty:
        for (model, k), block in results.groupby(["model", "k"]):
            drift[model].append((k, block.balanced_accuracy.mean()))
    curves_svg(args.out.parent / "e5_jaw_impedance_curves.svg", [
        ("Early grasp classification", "Elapsed stroke (%)", "AUROC and bite F1", early, (25, 50, 75, 100)),
        ("Gripper drift calibration", "Earlier empty closes", "Mean balanced accuracy", drift, (0, 3, 6, 10))])


if __name__ == "__main__":
    main()
