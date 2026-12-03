"""E2. Estimate low-speed joint deflection and Cartesian palm sag offline."""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.icl_dynamics import phase2 as p
from experiments.icl_dynamics.models import regression_metrics


RESIDUAL_MODELS = ("kumo_s_fast", "lgbm", "mlp_direct", "seldon_mini")
TRAIN_HOLDS = ("train_a_holds", "train_c_holds_retry", "train_c_zero")
TEST_HOLDS = ("test_b_minus", "test_b_plus", "test_b_zero")


def e2_features(*, hysteresis=True, measured_effort=False, hold_ablation=False):
    """Exact allowlist. Instantaneous effort and torque history require online telemetry."""
    columns = p.joints("q", "dq", "tau_g", "kp", "kd", "ff") + list(p.PALM)
    if not hold_ablation:
        columns += p.joints("ddq", "sag_ana", "t_rotor", "t_mos")
        columns += ["palm_vx", "palm_vy", "palm_vz", "cond_J", "carriage_m",
                    "k_trans_x", "k_trans_y", "k_trans_z"]
    if hysteresis:
        columns += p.joints(*p.HISTORY)
    if measured_effort:
        columns += p.joints("tau")
        if hysteresis:
            columns += p.joints("dtau_hist_20ms", "dtau_hist_100ms", "dtau_hist_300ms")
    return tuple(columns)


def hold_group(frame, names):
    tokens = frame.episode_id.astype(str).str.split("__").str[1]
    found = set(tokens.unique())
    if set(names) - found:
        raise ValueError(f"Missing controlled holds: {set(names) - found}")
    return frame[tokens.isin(names)]


def plan_trials(frame, args):
    trials = []
    n = 48 if args.quick else 512
    dec = frame[frame.era == "dec_towel"]
    loaded = frame[frame.era == "sysid_305g"]
    train = hold_group(loaded, TRAIN_HOLDS)
    test = hold_group(loaded, TEST_HOLDS)
    attended = hold_group(loaded, ("gravity-hold-attended",))
    state = e2_features()

    def trial(suite, split, c, q, models, features=state, **kw):
        trials.append(p.Trial(suite, split, c, q.index.to_numpy(), models, features, **kw))

    def formulations(split, c, q, features):
        for residual in (False, True):
            trial("2.3", split, c, q, RESIDUAL_MODELS, features, residual=residual)

    held_dec = {}
    for side in ("left", "right"):
        arm = dec[dec.side == side]
        held_dec[side] = p.diverse_episodes(arm, 1 if args.quick else 4)
        for ep in held_dec[side]:
            pool, held = p.episode_split(arm, [ep])
            c = p.context_ids(pool, n, args.seed)
            q = p.query_sample(held, args.query_rows)
            split = f"dec_towel/{side}/{ep}"
            trial("2.1", split, c, q, (*p.DIRECT, "kumo_s_default"))
            trial("2.1", split, c, q, p.ABLATION, e2_features(measured_effort=True),
                  variant="+measured_effort")
            formulations(split, c, q, state)

    c = p.context_ids(train, n, args.seed, strata=train.episode_id)
    for name, held in (("test_b", test), ("gravity-hold-attended", attended)):
        q = p.query_sample(held, args.query_rows)
        split = f"sysid_305g/left/{name}"
        for history in (False, True):
            for effort in (False, True):
                features = e2_features(hysteresis=history, measured_effort=effort, hold_ablation=True)
                variant = ("with_hysteresis" if history else "no_hysteresis") + ("+measured_effort" if effort else "")
                trial("2.2", split, c, q, p.ABLATION, features, variant=variant)
        formulations(split, c, q, e2_features(hold_ablation=True))

    def transfer(suite, name, source, target_pool, held, budgets):
        # Refuse same-recording source rows on cross-arm transfer. Both arms share a clock.
        if set(source.episode_id.unique()) & set(held.episode_id.unique()):
            raise ValueError("Source context includes a held recording")
        n_src = 48 if args.quick else 384
        src = p.context_ids(source, n_src, args.seed)
        # One draw across all K gives nested target examples and a fixed source/query.
        tgt = p.context_ids(target_pool, max(budgets), args.seed + 1, strata=target_pool.episode_id)
        q = p.query_sample(held, args.query_rows)
        for k in budgets:
            trial(suite, name, np.r_[src, tgt[:k]], q, p.TRANSFER,
                  details=dict(k_target=k, n_source=n_src))

    budgets = (0, 16) if args.quick else (0, 16, 64, 128, 256)
    for side, eps in held_dec.items():
        target_pool, held = p.episode_split(dec[dec.side == side], eps)
        source = frame[(frame.era == "oct_damiao") & (frame.side == side)]
        transfer("2.4", f"oct_damiao_to_dec_towel/{side}", source, target_pool, held, budgets)
        if side == "right":
            source, _ = p.episode_split(dec[dec.side == "left"], eps)
            transfer("2.5", "dec_towel/left_to_right", source, target_pool, held,
                     [k for k in budgets if k <= 128])
    source = frame[(frame.era == "sysid_unloaded") & (frame.side == "left")]
    transfer("2.4", "sysid_unloaded_to_sysid_305g/left", source, train, test, budgets)
    return trials


def direction_metrics(query, y, pred):
    out = {}
    for j in (3, 6):
        direction = query[f"approach_sign_{j}"].to_numpy()
        values = {}
        for name, mask in (("positive", direction > 0), ("negative", direction < 0)):
            a, b = y[mask, j], pred[mask, j]
            values[name] = dict(n=len(a), observed_mean_rad=float(a.mean()) if len(a) else None,
                                predicted_mean_rad=float(b.mean()) if len(b) else None,
                                sign_accuracy=float(np.mean(np.sign(a) == np.sign(b))) if len(a) else None)
        pos, neg = values["positive"], values["negative"]
        if pos["n"] and neg["n"]:
            obs = pos["observed_mean_rad"] - neg["observed_mean_rad"]
            est = pos["predicted_mean_rad"] - neg["predicted_mean_rad"]
            values.update(observed_separation_rad=obs, predicted_separation_rad=est,
                          separation_sign_correct=bool(np.sign(obs) == np.sign(est)))
        # Match the commanded seven-joint pose for scoring only. The two direction
        # groups can otherwise differ in pose as well as in approach direction.
        pose = query[p.joints("q_cmd")].round(2)
        pairs = []
        for _, ix in pose.groupby(list(pose)).indices.items():
            plus, minus = ix[direction[ix] > 0], ix[direction[ix] < 0]
            if len(plus) and len(minus):
                pairs.append([arr[plus, j].mean() - arr[minus, j].mean() for arr in (y, pred)])
        values["matched_command_poses"] = len(pairs)
        if pairs:
            obs, est = np.asarray(pairs).T
            values["matched_separation_mae_rad"] = float(abs(obs - est).mean())
            values["matched_separation_sign_accuracy"] = float(np.mean(np.sign(obs) == np.sign(est)))
        out[f"J{j+1}"] = values
    return out


def sag_metrics(trial, query, result, J):
    y = query[p.joints("q_err")].to_numpy()
    metrics = regression_metrics(y, result.pred, result.q10, result.q90)
    observed_mm = 1000 * np.einsum("nij,nj->ni", J[:, :3], y)
    predicted_mm = 1000 * np.einsum("nij,nj->ni", J[:, :3], result.pred)
    delta_mm = predicted_mm - observed_mm
    metrics.update(mit_mean_joint_rmse_rad=float(np.mean(metrics["rmse"][2:])),
                   pos_force_shoulder_rmse_rad=float(np.sqrt(np.mean((result.pred[:, :2]-y[:, :2])**2))),
                   palm_3d_rmse_mm=float(np.sqrt(np.mean(np.sum(delta_mm**2, axis=1)))),
                   palm_z_rmse_mm=float(np.sqrt(np.mean(delta_mm[:, 2]**2))),
                   observed_palm_sag_mean_mm=observed_mm.mean(axis=0).tolist(),
                   predicted_palm_sag_mean_mm=predicted_mm.mean(axis=0).tolist())
    if trial.suite == "2.2":
        metrics["direction"] = direction_metrics(query, y, result.pred)
    return metrics


def adaptation_curves(report, path):
    """Save all exact curve points in JSON and draw one panel per transfer."""
    from xml.etree.ElementTree import Element, SubElement, ElementTree
    curves = defaultdict(lambda: defaultdict(list))
    for row in report["results"]:
        split = report["splits"][row["split_id"]]
        if split["suite"] in ("2.4", "2.5"):
            curves[split["split"]][row["model"]].append(
                [split["k_target"], row["metrics"]["overall_rmse"]])
    report["few_shot_rmse_rad"] = curves
    models = sorted({model for panel in curves.values() for model in panel})
    colors = dict(zip(models, ["#2354a3", "#b54a00", "#1b7853", "#8d4096", "#87600a", "#007281", "#6f4953"]))
    svg = Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(max(800, 132*len(models))),
                  height=str(80 + 195*len(curves)))
    def label(x, y, label_text, **attrs):
        SubElement(svg, "text", x=str(x), y=str(y), **attrs).text = label_text
    title = "Few-shot transfer | seven-joint RMSE (rad)"
    label(10, 21, title + (" | smoke test" if report["quick"] else ""))
    for i, model in enumerate(models):
        label(12 + 132*i, 48, model, fill=colors[model])
    for i, (name, panel) in enumerate(curves.items()):
        top = 78 + 195*i
        label(10, top, name)
        ymax = max(max(v for _, v in pts) for pts in panel.values()) or 1.
        budgets = sorted({k for pts in panel.values() for k, _ in pts})
        def x(k):
            return 76 + 680*k/max(budgets)
        def y(v):
            return top + 133 - 110*v/ymax
        for v in (0, ymax/2, ymax):
            label(4, y(v)+4, f"{v:.4f}")
            SubElement(svg, "path", d=f"M76 {y(v)} H756", stroke="#cccccc")
        for k in budgets:
            label(x(k), top+153, str(k))
        label(300, top+174, "Target context rows (K)")
        for model, pts in panel.items():
            pts.sort()
            points = " ".join(f"{x(k)},{y(v)}" for k, v in pts)
            SubElement(svg, "polyline", points=points, fill="none", stroke=colors[model])
            for k, v in pts:
                SubElement(svg, "circle", cx=str(x(k)), cy=str(y(v)), r="3", fill=colors[model])
    path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    report["few_shot_plot"] = str(path)


def print_loso_summary(report):
    """Show the state-only LOSO comparison with equal weight for each held episode."""
    groups = defaultdict(list)
    for row in report["results"]:
        split = report["splits"][row["split_id"]]
        if split["suite"] == "2.1" and split["variant"] == "state":
            m = row["metrics"]
            groups[split["split"].split("/")[1], row["model"]].append(
                [*m["rmse"], m["mit_mean_joint_rmse_rad"], m["pos_force_shoulder_rmse_rad"],
                 m["palm_3d_rmse_mm"], m["palm_z_rmse_mm"], m.get("coverage_80"), m.get("mean_interval_width")])
    print("\n2.1  Mean held-episode RMSE (rad, mm), 80% interval coverage (fraction) and width (rad)")
    print(f"{'Arm':<6} {'Model':<19}" + "".join(f"{v:>9}" for v in
          ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "MIT", "shoulder", "3D mm", "Z mm", "coverage", "width"]))
    for (side, model), rows in sorted(groups.items()):
        vals = np.mean(np.asarray(rows, float), axis=0)
        print(f"{side:<6} {model:<19}" + "".join(f"{v:9.4f}" if np.isfinite(v) else f"{'—':>9}" for v in vals))


def main():
    args = p.parser_for("e2_gravity_sag").parse_args()
    args.query_rows = (24 if args.quick else 256) if args.query_rows is None else args.query_rows
    if args.query_rows < 1:
        raise ValueError("--query-rows must be positive")
    index = p.read_index(args.arm_parquet, "q_err", ["dec_towel", "oct_damiao", "sysid_unloaded", "sysid_305g"],
                         low_speed=True)
    trials = plan_trials(index, args)
    del index
    jacobians = {}
    def score(trial, query, result, model):
        key = query.index.to_numpy().tobytes()
        if key not in jacobians:
            jacobians[key] = p.kinematics(query, args.urdf)["jacobian_6x7"]
        return sag_metrics(trial, query, result, jacobians[key])

    report = p.evaluate(args, trials, "q_err", p.joints("sag_ana", "approach_sign", "q_cmd"),
                        lambda q: q[p.joints("sag_ana")].to_numpy(), score)
    report.update(joint_order=[f"J{j}" for j in range(1, 8)], joint_unit="rad",
                  palm_axes=["x", "y", "z"], palm_unit="mm", matched_command_pose_resolution_rad=.01)
    plot = args.output_json.with_name(args.output_json.stem + "_few_shot.svg")
    adaptation_curves(report, plot)
    p.write_report(report, args.output_json, "overall_rmse")
    print_loso_summary(report)


if __name__ == "__main__":
    main()
