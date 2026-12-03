"""Episode-disjoint data contracts for E6. Indices refer to the original tables."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from auto_research_agent.api.dynamics_impedance import jetson105_default
from . import phase2 as p
from . import run_e2_gravity_sag as sag
from . import run_e3_external_wrench as wrench
from . import run_e4_contact_onset as contact
from . import run_e5_jaw_impedance as jaw
from .phase3_eval import folds


@dataclass
class Fold:
    task: str
    name: str
    features: tuple
    target: tuple
    train: pd.DataFrame
    query: pd.DataFrame
    cal: pd.DataFrame | None = None
    budgets: tuple = ()
    classes: tuple = ()

    def __post_init__(self):
        # Avoid pandas attribute lookup for the index: each row keeps its original ID.
        assert_disjoint(self.train, self.query)
        if self.cal is not None:
            if set(self.query.index) & set(self.cal.index):
                raise ValueError("Calibration and query share rows")
            if self.task != "thermal":
                assert_disjoint(self.cal, self.query)
            elif self.cal.stamp_s.max() >= self.query.stamp_s.min():
                raise ValueError("Thermal calibration must precede the first query")

    def labels(self, frame):
        if self.classes:
            return np.array([self.classes.index(label) for label in frame[self.target[0]]])
        return frame[list(self.target)].to_numpy(np.float32)


def recording_ids(frame):
    return frame.episode_id.astype(str).str.replace(r"__(left|right)_arm$", "", regex=True)


def sessions(frame):
    return set(frame.session_id.dropna()) - {""}


def assert_disjoint(train, query):
    if (set(train.index) & set(query.index) or set(recording_ids(train)) & set(recording_ids(query))
            or sessions(train) & sessions(query)):
        raise ValueError("Training and held recordings, sessions or row IDs overlap")


def exclude_held(pool, held, registry=None):
    """Purge complete recordings, including session fragments and duplicate clocks."""
    metadata = pool if registry is None else registry
    held_meta = held if registry is None else registry[registry.episode_id.isin(held.episode_id)]
    excluded = metadata[metadata.session_id.isin(sessions(held_meta))]
    blocked = set(recording_ids(excluded)) | set(recording_ids(held))
    train = pool[~recording_ids(pool).isin(blocked)]
    for (era, _), rows in held_meta.groupby(["era", "episode_id"], observed=True):
        start, end = ((rows.stamp_s.min(), rows.stamp_s.max()) if registry is None else
                      (rows.start_s.min(), rows.end_s.max()))
        train = train[~(train.era.eq(era) & train.stamp_s.between(start, end))]
    return train


def arm_folds(args):
    path = args.phase1_dir / "arm_samples.parquet"
    meta = ["era", "episode_id", "trial_session", "side", "stamp_s", "is_low_speed",
            "is_known_freespace", "palm_z", "jaw_q", "jaw_dq", "t_rotor_0"]
    index = pd.read_parquet(path, columns=meta + p.joints("q_err", "tau", "q"))
    index.rename(columns={"trial_session": "session_id"}, inplace=True)
    for col in ("era", "episode_id", "session_id", "side"):
        index[col] = index[col].astype("category")
    registry = index.groupby(["era", "episode_id", "session_id"], observed=True, dropna=False).stamp_s.agg(
        start_s="min", end_s="max").reset_index()
    index = index[np.isfinite(index[p.joints("q") + ["stamp_s"]]).all(axis=1)]
    low = index[index.is_low_speed & np.isfinite(index[p.joints("q_err")]).all(axis=1)]
    dec = low[low.era == "dec_towel"]
    tor = index[np.isfinite(index[p.joints("tau")]).all(axis=1)]
    free = tor[(tor.era == "sysid_unloaded") & tor.is_known_freespace
               & tor.episode_id.astype(str).str.contains(r"__(?:staging|startup)", regex=True)]
    plans = []
    train_n = 32 if args.quick else 1024
    query_n = 12 if args.quick else 256

    def add(task, name, features, train, query, cal=None, budgets=()):
        if args.quick:
            train = train[train.episode_id.isin(p.diverse_episodes(train, 4))]
        train = p.query_sample(train, train_n)
        query = p.query_sample(query, query_n)
        target = "tau" if task in ("wrench", "thermal") else "q_err"
        plans.append(Fold(task, name, tuple(features), tuple(p.joints(target)), train, query, cal, budgets))

    for side in (("left",) if args.quick else ("left", "right")):
        for task, population in (("sag", dec), ("wrench", free)):
            arm = population[population.side == side]
            count = 1 if args.quick else 4
            for idx, ep in enumerate(p.diverse_episodes(arm, count)):
                held = arm[arm.episode_id == ep]
                train = exclude_held(arm, held, registry)
                name = f"{side}/{ep}"
                if task == "sag":
                    add(task, name, sag.e2_features(), train, held)
                    if args.quick or idx < 2:
                        add("sag_effort", name, sag.e2_features(measured_effort=True), train, held)
                else:
                    add(task, name, wrench.e3_features(), train, held)

    budgets = (0, 16) if args.quick else (0, 16, 64, 128)
    loaded = low[(low.era == "sysid_305g") & (low.side == "left")]
    ctx = sag.hold_group(loaded, sag.TRAIN_HOLDS)
    held = sag.hold_group(loaded, sag.TEST_HOLDS)
    src = low[(low.era == "sysid_unloaded") & (low.side == "left")]
    add("payload", "sysid_unloaded_to_sysid_305g", sag.e2_features(), exclude_held(src, held, registry), held,
        ctx.sample(max(budgets), random_state=args.seed), budgets)

    right = dec[dec.side == "right"]
    eps = p.diverse_episodes(right, 1 if args.quick else 4)
    held = right[right.episode_id.isin(eps)]
    pool = exclude_held(dec, held, registry)
    arm_budgets = tuple(k for k in budgets if k <= 64)
    add("cross_arm", "dec_towel/left_to_right", sag.e2_features(), pool[pool.side == "left"], held,
        pool[pool.side == "right"].sample(max(arm_budgets), random_state=args.seed), arm_budgets)

    for side in (("left",) if args.quick else ("left", "right")):
        arm = wrench.october_proxy(tor[tor.side == side])
        # Use the previous thermal experiment's hot blocks. A full window of 256
        # past same-recording rows must exist even at the smallest reported K.
        specs = wrench.thermal_trials(arm, SimpleNamespace(quick=False, query_rows=32, seed=args.seed))
        hot = [t for t in specs if t.selection == "recency" and t.details["regime"] == "hot"]
        for t in hot[:1] if args.quick else hot[:2]:
            q = arm.loc[t.query]
            ep = q.episode_id.iloc[0]
            # Exclude the full held recording from all static/meta training.
            episode = arm[arm.episode_id == ep]
            source = exclude_held(arm, episode, registry)
            source = source[(source.stamp_s < q.stamp_s.min()) & (source.t_rotor_0 <= t.details["cool_max_c"])]
            cal = episode[episode.stamp_s < q.stamp_s.min()].sort_values("stamp_s").tail(256)
            if len(cal) < 256 or source.empty:
                raise ValueError(f"Insufficient independent cool training or causal history for {t.split}")
            add("thermal", f"{t.split}/{q.index[0]}", wrench.e3_features(True), source, q, cal,
                (64,) if args.quick else (64, 128, 256))

    ids = np.unique(np.concatenate([g.index for fold in plans for g in (fold.train, fold.query, fold.cal)
                                    if g is not None]))
    columns = set(meta + p.joints("tau", "q_err", "sag_ana", "mit") + wrench.WRENCH)
    for fold in plans:
        columns.update(fold.features)
    data = p.read_selected(path, ids, columns).rename(columns={"trial_session": "session_id"})
    for fold in plans:
        fold.train, fold.query = data.loc[fold.train.index], data.loc[fold.query.index]
        if fold.cal is not None:
            fold.cal = data.loc[fold.cal.index]
    return plans


def classification_folds(args):
    events = pd.read_parquet(args.phase3_dir / "contact_events.parquet")
    recordings = contact.recording_blocks(args.phase1_dir, args.phase3_dir, events[events.label.eq("free_space")])
    if args.quick:
        recordings = ((ep, session, g.iloc[:1100]) for ep, session, g in recordings if not session)
    # Use the same causal calibrated-physics feature extractor on both sides.
    # Each row records the complete interval used for its support and its query.
    _, _, rows, _ = contact.synthetic_streams(SimpleNamespace(urdf=args.urdf, quick=False), recordings,
                                               contact.detectors("cpu", quick=True))
    features = tuple(rows.columns.difference(["episode_id", "session_id", "era", "side", "start_s", "end_s",
                                              "regime", "dfz250"]))
    found = False
    for ep, c, q in folds(rows, "episode_id"):
        c = c[~recording_ids(c).isin(recording_ids(q))]
        if any(c.regime.eq(label).sum() < 16 for label in contact.REGIMES):
            continue
        c = c.sample(frac=1, random_state=args.seed).groupby("regime").head(16)
        yield Fold("contact4", ep, features, ("regime",), c, q, classes=contact.REGIMES)
        found = True
        if args.quick:
            break
    if not found:
        raise ValueError("No independent contact fold with 16 training windows per class")

    strokes = pd.read_parquet(args.phase3_dir / "jaw_strokes_clean.parquet")
    for prefix in ("t250ms", "p50"):
        x = jaw.features(strokes, prefix).add_prefix("input_")
        splits = folds(strokes, "episode_id")
        if args.quick:
            splits = sorted(splits, key=lambda split: -len(split[2]))
        for ep, c, q in splits:
            if c.empty:
                continue
            mapping = jaw._rare_map(c.ana_label)
            def labeled(g):
                return g.join(x).assign(label=g.ana_label.replace(mapping),
                                        analytical=g[f"{prefix}_ana_prefix_label"].replace(mapping))
            yield Fold("jaw_" + prefix, ep, tuple(x), ("label",), labeled(c), labeled(q), classes=jaw.CLASSES)
            if args.quick:
                break


def manifold(training, features, rng, urdf, repeats=2):
    """All output indices identify the original *training* row, including duplicates."""
    x = pd.concat([training] * repeats).copy()
    if "q_0" not in features:
        f = list(features)
        x[f] = x[f] + rng.normal(size=(len(x), len(f))) * (.02 * training[f].std(ddof=0).fillna(0).to_numpy())
        return x[f]
    q, dq = p.joints("q"), p.joints("dq")
    x[q] = x[q] + rng.normal(0, .015, (len(x), 7))
    x[dq] = x[dq] + rng.normal(0, .03, (len(x), 7))
    kin = p.kinematics(x, urdf)
    j, tg = kin["jacobian_6x7"], kin["tau_gravity_nm"]
    x[p.joints("tau_g")] = tg
    x[list(p.PALM)] = kin["palm_pos_m"]
    x[["palm_vx", "palm_vy", "palm_vz"]] = (j[:, :3] @ x[dq].to_numpy()[..., None]).squeeze(-1)
    if "sag_ana_0" in features:
        config = jetson105_default(x.side.iloc[0])
        kp, ff = x[p.joints("kp")].to_numpy(), x[p.joints("ff")].to_numpy()
        # Legacy Phase 1 tables have no per-row control modes.
        mit = x[p.joints("mit")].to_numpy(bool) if "mit_0" in x else config.mit
        kq = np.where(mit, np.where(np.isfinite(kp) & (kp > 0), kp, config.kq),
                      config.pos_force_equiv_kp)
        feed = np.where(mit & np.isfinite(ff), ff, config.tau_ff_scale)
        x[p.joints("sag_ana")] = np.where(mit, (1 - feed) * tg / kq, 0.)
        x["cond_J"] = np.linalg.cond(j)
        compliance = (j[:, :3] / kq[:, None]) @ j[:, :3].transpose(0, 2, 1)
        x[["k_trans_x", "k_trans_y", "k_trans_z"]] = np.linalg.inv(
            compliance + 1e-5 * np.eye(3)).diagonal(axis1=1, axis2=2)
    return x[list(features)]
