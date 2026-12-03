"""Shared fold construction, offline model selection, reporting, and SVG curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

import numpy as np
import pandas as pd

from . import models as m
from .phase3_data import DEFAULT_URDF, PHASE1, PHASE3, REPO_ROOT, input_path, workspace_path


def separate_context(pool, query):
    """Exclude held recordings, sessions, and overlapping copies on the same clock."""
    context = pool[~pool.episode_id.isin(query.episode_id)]
    sessions = set(query.session_id.dropna()) - {""}
    context = context[~context.session_id.isin(sessions)]
    # Older segments can lack ledger tags. Group them by recording run when
    # either side has no session ID.
    if "recording_run" in pool:
        anonymous = query.loc[query.session_id.eq(""), "recording_run"]
        uncertain = context.session_id.eq("") & context.recording_run.isin(query.recording_run)
        context = context[~context.recording_run.isin(anonymous) & ~uncertain]
    for (era, _), group in query.groupby(["era", "episode_id"]):
        overlap = context.start_s.le(group.end_s.max()) & context.end_s.ge(group.start_s.min())
        context = context[~(context.era.eq(era) & overlap)]
    return context


def folds(frame, group):
    for key, query in frame.groupby(group, sort=True):
        yield key, separate_context(frame, query), query


def classifiers(device, quick, include_seldon=False):
    models = {"logistic": m.LogisticClassifierAdapter()}
    if not quick:
        models.update(lgbm=m.LightGBMClassifierAdapter(), mlp=m.MLPClassifierAdapter(),
                      kumo_s_cls=m.KumoClassifierAdapter(device=device),
                      kumo_m_cls=m.KumoClassifierAdapter(size="medium", device=device),
                      tabicl_v2_cls=m.TabICLClassifierAdapter(device=device))
    if not quick or include_seldon:
        models["seldon_mini_cls"] = m.SeldonMiniClassifierAdapter(device=device)
    return models


def regressors(device, quick, include_seldon=False):
    models = {"ridge": m.CalibratedPhysicsAdapter("full_ridge")}
    if not quick:
        models.update(lgbm=m.LightGBMAdapter(), mlp=m.MLPAdapter(),
                      kumo_s_reg=m.KumoTabularAdapter(device=device),
                      kumo_m_reg=m.KumoTabularAdapter(size="medium", device=device),
                      tabicl_v2_reg=m.TabICLv2Adapter(device=device))
    if not quick or include_seldon:
        models["seldon_mini_reg"] = m.SeldonMiniAdapter(device=device)
    return models


def arguments(name):
    import torch
    p = argparse.ArgumentParser(description=name)
    p.add_argument("--phase1-dir", type=Path, default=PHASE1)
    p.add_argument("--phase3-dir", type=Path, default=PHASE3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quick", action="store_true", help="CPU smoke with analytical and linear models")
    p.add_argument("--include-seldon", action="store_true", help="Also run Seldon-Mini in a quick suite")
    p.add_argument("--out", type=workspace_path)
    if name.startswith("e4"):
        p.add_argument("--urdf", type=Path, default=input_path(None, "production.urdf", DEFAULT_URDF))
    args = p.parse_args()
    if args.out is None:
        out_dir = args.phase3_dir if args.phase3_dir.resolve().is_relative_to(REPO_ROOT) else PHASE3
        args.out = workspace_path(out_dir / f"{name}_results.json")
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return args


def finish(report, args):
    import torch
    peak = torch.cuda.max_memory_allocated() / 1024**2 if args.device == "cuda" else None
    report.update(quick=args.quick, device=args.device, peak_cuda_mib=peak)
    out = workspace_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if peak is not None and peak > 600:
        raise RuntimeError(f"Peak CUDA allocation exceeded budget: {peak:.1f} MiB")
    print(args.out)


def curves_svg(path, panels):
    """Two-panel vector plot. Each line has its own color and printed legend."""
    legend_rows = max((len(lines) + 1) // 2 for _, _, _, lines, _ in panels)
    height = max(465, 365 + 15 * legend_rows)
    root = Element("svg", xmlns="http://www.w3.org/2000/svg", width="1080", height=str(height),
                   viewBox=f"0 0 1080 {height}")
    SubElement(root, "rect", width="1080", height="465", fill="white")
    colors = ["#155784", "#ae482b", "#20805c", "#7b4789", "#987326", "#276579", "#555555"]
    def label(x, y, value, size=13, **attrs):
        SubElement(root, "text", x=str(x), y=str(y), fill="#25323c",
                   **{"font-family": "sans-serif", "font-size": str(size), **attrs}).text = str(value)
    for panel, (title, xlabel, ylabel, lines, ticks) in enumerate(panels):
        x0, y0, w, h = 70 + panel * 538, 65, 420, 240
        label(x0, 28, title, 18)
        label(x0, y0 - 10, ylabel)
        label(x0 + w / 2, y0 + h + 43, xlabel, **{"text-anchor": "middle"})
        valid = {k: [(a, b) for a, b in points if a is not None and b is not None and np.isfinite([a, b]).all()]
                 for k, points in lines.items()}
        valid = {k: points for k, points in valid.items() if points}
        if not valid:
            label(x0, y0 + 100, "No eligible measurements")
            continue
        points = np.array([v for line in valid.values() for v in line])
        xmin, ymin = np.minimum(0, points.min(0))
        xmax, ymax = np.maximum(points.max(0), [xmin + 1, ymin + .01])
        if ticks is not None:
            xmin, xmax = ticks[0], ticks[-1]
        else:
            ticks = np.linspace(xmin, xmax, 5)
        def xy(x, y):
            return x0 + w*(x - xmin)/(xmax - xmin), y0 + h*(1 - (y - ymin)/(ymax - ymin))
        for tick in np.linspace(ymin, ymax, 5):
            _, y = xy(xmin, tick)
            SubElement(root, "path", d=f"M{x0} {y} h{w}", stroke="#dce3e7")
            label(x0 - 7, y + 4, f"{tick:.3g}", 11, **{"text-anchor": "end"})
        for tick in ticks:
            x, _ = xy(tick, ymin)
            label(x, y0 + h + 17, f"{tick:.3g}", 11, **{"text-anchor": "middle"})
        for i, (name, values) in enumerate(valid.items()):
            color = colors[i % len(colors)]
            style = {"stroke-dasharray": "4 3"} if name.endswith((" F1", "_normalized")) else {}
            pts = [xy(a, b) for a, b in values]
            SubElement(root, "polyline", points=" ".join(f"{x},{y}" for x, y in pts), fill="none", stroke=color, **style)
            for x, y in pts:
                SubElement(root, "circle", cx=str(x), cy=str(y), r="2.5", fill=color)
            x, y = x0 + (i%2)*212, 365 + 15*(i // 2)
            SubElement(root, "path", d=f"M{x} {y-3} h12", stroke=color, **style)
            label(x + 16, y, name, 10)
    ElementTree(root).write(workspace_path(path), encoding="utf-8", xml_declaration=True)
