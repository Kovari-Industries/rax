"""Training-only target generation, distillation and episodic context training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.nn import functional as F

from . import models as m
from .e6_data import exclude_held, manifold
from .e6_students import FiLMMicroMLP, MicroResMLPQuantile, TabMTiny, kl_distill_loss, quantile_pinball_loss


KUMO, SELDON, ENSEMBLE = "kumo_s_fast", "seldon_mini", "ensemble_kumo_seldon"


class Teachers:
    def __init__(self, device, seed):
        chunk = 256 if device == "cuda" else 96
        self.reg = {KUMO: m.KumoTabularAdapter(device=device, seed=seed, chunk_size=chunk),
                    SELDON: m.SeldonMiniAdapter(device=device, seed=seed, batch_targets=4, chunk_size=chunk)}
        self.clf = {KUMO: m.KumoClassifierAdapter(device=device, seed=seed, chunk_size=128),
                    SELDON: m.SeldonMiniClassifierAdapter(device=device, seed=seed, chunk_size=128)}

    def predict(self, support, y, query, n_classes=0, residual=False):
        out, timing = {}, {}
        for name, adapter in (self.clf if n_classes else self.reg).items():
            if n_classes:
                r = adapter.fit_predict_proba(support, y, query, classes=range(n_classes))
                values = r.proba
            else:
                if residual:
                    adapter = m.ResidualOverPhysicsAdapter(m.CalibratedPhysicsAdapter(), adapter)
                try:
                    r = adapter.fit_predict(support, y, query)
                except torch.cuda.OutOfMemoryError:
                    # Retry outside the exception handler so the failed call's
                    # traceback no longer owns its activations.
                    r = None
                if r is None:
                    torch.cuda.empty_cache()
                    # Keep the joint-specific basis when splitting a residual
                    # teacher. Fit the seven physics offsets before splitting.
                    base = None
                    targets = y
                    if residual:
                        base = adapter.base_adapter.fit_predict(support, y, pd.concat([support, query]))
                        targets = y - base.pred[:len(y)]
                        adapter = adapter.residual_adapter
                    parts = [adapter.fit_predict(support, targets[:, j:j+1], query) for j in range(targets.shape[1])]
                    offset = 0. if base is None else base.pred[len(y):]
                    r = m.PredictionResult(*(np.column_stack([getattr(v, k) for v in parts]) + offset
                                             for k in ("pred", "q10", "q50", "q90")),
                                           fit_ms=sum(v.fit_ms for v in parts) + (base.fit_ms if base else 0.),
                                           predict_ms=sum(v.predict_ms for v in parts) + (base.predict_ms if base else 0.))
                values = np.stack((r.q10, r.q50, r.q90), axis=-1)
            out[name] = np.asarray(values, np.float32)
            timing[name] = dict(context_ms=r.fit_ms, predict_ms=r.predict_ms, query_rows=len(query))
        out[ENSEMBLE] = .5 * (out[KUMO] + out[SELDON])
        return out, timing


@dataclass
class TrainingSet:
    x: pd.DataFrame
    y: np.ndarray
    augmented: pd.DataFrame
    soft: dict
    support_positions: np.ndarray


def training_targets(training, y, features, teachers, *, urdf, rng, support_n, n_classes=0, residual=False):
    """No query frame or indices are accepted at this boundary."""
    x = training[list(features)]
    support = rng.choice(len(training), min(support_n, len(training)), replace=False)
    augmented = manifold(training, features, rng, urdf)
    soft, _ = teachers.predict(x.iloc[support], y[support], pd.concat([x, augmented]), n_classes, residual)
    return TrainingSet(x, y, augmented, soft, support)


def tensor(x, device="cpu"):
    a = np.asarray(x, dtype=np.float32)
    return torch.as_tensor(a if a.flags.writeable else a.copy(), device=device)


def fit_scalers(model, x, y):
    a = np.asarray(x, np.float64)
    good = np.isfinite(a)
    n = good.sum(0).clip(1)
    mean = np.where(good, a, 0).sum(0) / n
    std = np.sqrt((np.where(good, a - mean, 0)**2).sum(0) / n)
    model.x_mean.copy_(tensor(mean))
    model.x_std.copy_(tensor(np.where(std > 1e-6, std, 1.)))
    if model.task == "regression":
        model.y_mean.copy_(tensor(y.mean(0, dtype=np.float64)))
        model.y_std.copy_(tensor(y.std(0, dtype=np.float64).clip(1e-5)))


def soften(proba, temperature=2.):
    p = np.power(proba, 1 / temperature)
    return p / p.sum(-1, keepdims=True)


def train_neural(arch, data, recipe, n_out, args):
    torch.manual_seed(args.seed)
    clf = data.y.ndim == 1
    cls = MicroResMLPQuantile if arch == "micro_resmlp" else TabMTiny
    net = cls(data.x.shape[1], n_out, task="classification" if clf else "regression")
    fit_scalers(net, data.x, data.y)
    net.to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    x = tensor(data.x, args.device)
    y = torch.tensor(data.y, device=args.device)
    if recipe != "direct":
        aug = tensor(data.augmented, args.device)
        target = data.soft[recipe]
        soft = tensor(soften(target) if clf else target, args.device)
    rng = np.random.default_rng(args.seed)
    for _ in range(4 if args.quick else 100):
        for batch in np.array_split(rng.permutation(len(x)), max(1, (len(x) + 127) // 128)):
            pred = net(x[batch])
            loss = (F.cross_entropy(pred, y[batch]) if clf else
                    quantile_pinball_loss(pred / net.y_std[:, None], y[batch] / net.y_std))
            if recipe != "direct":
                ids = rng.choice(len(aug), len(batch))
                synthetic = net(aug[ids])
                if clf:
                    a = soft[len(x) + ids]
                    loss = .3 * (loss + F.cross_entropy(synthetic, a.argmax(-1))) + .7 * (
                        kl_distill_loss(pred, soft[batch]) + kl_distill_loss(synthetic, a))
                else:
                    loss = (.5 * loss + .5 * ((pred - soft[batch]) / net.y_std[:, None]).abs().mean()
                            + ((synthetic - soft[len(x) + ids]) / net.y_std[:, None]).abs().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return net.eval().cpu()


class CompactGBDT:
    """One small booster per quantile or one multiclass booster with soft targets."""
    def __init__(self, trees, n_out, classes, offsets):
        self.trees, self.n_out, self.classes, self.offsets = trees, n_out, classes, offsets

    def predict(self, x, threads=1):
        x = np.ascontiguousarray(x, dtype=np.float64)
        pred = [tree.predict(x, num_threads=threads, raw_score=True) for tree in self.trees]
        if self.classes:
            return softmax(pred[0], axis=1)
        return np.sort(np.column_stack(pred).reshape(len(x), self.n_out, 3) + self.offsets, axis=-1)


def train_gbdt(data, recipe, n_out, args):
    import lightgbm as lgb
    kd = recipe != "direct"
    clf = data.y.ndim == 1
    x = np.asarray(pd.concat([data.x, data.augmented]) if kd else data.x)
    n = len(data.y)
    params = dict(verbosity=-1, num_threads=4, deterministic=True, force_col_wise=True,
                  seed=args.seed, max_depth=5, num_leaves=24, min_data_in_leaf=min(12, max(2, n // 12)),
                  min_data_in_bin=1, learning_rate=.12)
    trees = []
    offsets = np.zeros((n_out, 3))
    def boost(labels, **options):
        ds = lgb.Dataset(x, label=labels)
        trees.append(lgb.train({**params, **options}, ds, num_boost_round=4 if args.quick else 80))

    if clf:
        labels = data.y
        objective = "multiclass"
        if kd:
            teacher = soften(data.soft[recipe])
            labels = np.r_[labels, teacher[n:].argmax(1)]
            hard = np.eye(n_out)[labels]
            def objective(logits, dataset):
                p, t = softmax(logits, axis=1), softmax(logits / 2, axis=1)
                grad = .3 * (p - hard) + .35 * (t - teacher)
                hess = .3 * p * (1 - p) + .175 * t * (1 - t)
                return grad, hess.clip(1e-5)
        boost(labels, num_class=n_out, objective=objective)
    else:
        for j in range(n_out):
            for idx, alpha in enumerate((.1, .5, .9)):
                if not kd:
                    boost(data.y[:, j], objective="quantile", alpha=alpha)
                    continue
                # Optimize the same piecewise-linear objective as the network.
                # Its subgradient has zero Hessian almost everywhere. Use a
                # fixed positive curvature in native units for boosting steps.
                target = data.soft[recipe][:, j, idx]
                offsets[j, idx] = np.median(target)
                scale = max(float(data.y[:, j].std()), 1e-5)
                aug_weight = n / (len(x) - n)
                def objective(value, dataset):
                    value = value + offsets[j, idx]
                    grad = np.sign(value - target) * aug_weight
                    grad[:n] = .5 * (np.sign(value[:n] - target[:n]) +
                                     (value[:n] > data.y[:, j]).astype(float) - alpha)
                    return grad, np.full(len(value), 1 / scale)
                boost(target, objective=objective)
    return CompactGBDT(trees, n_out, clf, offsets)


def train_film(backbone, training, data, features, teachers, args, residual=False):
    """Imitate changes in the ensemble prediction with different causal supports."""
    torch.manual_seed(args.seed)
    net = FiLMMicroMLP(backbone.d_in, backbone.d_out, hidden=backbone.hidden, n_blocks=backbone.n_blocks)
    net.load_state_dict(backbone.state_dict(), strict=False)
    net.to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    rng = np.random.default_rng(args.seed)
    tasks, audit = [], []
    def xy(frame):
        pos = training.index.get_indexer(frame.index)
        return tensor(frame[list(features)], args.device), tensor(data.y[pos], args.device)

    groups = [g.sort_values("stamp_s") for _, g in training.groupby("episode_id", observed=True) if len(g) >= 2]
    groups.sort(key=len, reverse=True)
    for g in groups[:2 if args.quick else 6]:
        # The teacher can use a static source support from other training episodes.
        # Target context and meta-query lie on opposite sides of a time boundary.
        cut = len(g) // 2
        query = g.iloc[cut:].iloc[:8 if args.quick else 64]
        local = g[g.stamp_s < query.stamp_s.min()]
        source = exclude_held(training, g)
        source = source[source.stamp_s < g.stamp_s.min()]
        source = source.sample(min(len(source), 8 if args.quick else 128), random_state=args.seed)
        for k in ((min(len(local), 16),) if args.quick else sorted({min(len(local), n) for n in (0, 16, 64)})):
            cal = local.tail(k)
            support = pd.concat([source, cal])
            if support.empty:
                continue
            yc = data.y[training.index.get_indexer(support.index)]
            soft, _ = teachers.predict(support[list(features)], yc, query[list(features)],
                                       residual=residual)
            tasks.append((*xy(cal), *xy(query), tensor(soft[ENSEMBLE], args.device)))
            audit.append(dict(support=support.index.tolist(), context=cal.index.tolist(), query=query.index.tolist()))
    if not tasks:
        raise ValueError("No training episode has disjoint context and meta-query rows")
    for _ in range(4 if args.quick else 60):
        for i in rng.permutation(len(tasks)):
            cx, cy, x, y, target = tasks[i]
            pred = net(cx[None], cy[None], x)
            scale = net.y_std[:, None]
            loss = .5 * (quantile_pinball_loss(pred / scale, y / net.y_std) +
                         ((pred - target) / scale).abs().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return net.eval().cpu(), audit
