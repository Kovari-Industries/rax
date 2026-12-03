"""Deployment export and isolated single-tick benchmarks. Worker imports no PyTorch."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import monotonic, perf_counter_ns, sleep
from xml.etree import ElementTree as ET

import numpy as np

os.environ["ORT_DISABLE_TELEMETRY"] = "1"


def _hwm():
    # ru_maxrss can include the parent image across fork/exec. VmHWM belongs to
    # the currently executing image. Linux reports this field in KiB.
    value = re.search(r"^VmHWM:\s+(\d+)", Path("/proc/self/status").read_text(), re.M)
    return int(value[1]) * 1024 / 1e6


def _worker(job):
    before = _hwm()
    threads = job["threads"]
    with np.load(job["sample"]) as sample:
        inputs = {key: sample[key] for key in sample if not key.startswith("ref_")}
        ref = [sample[k] for k in sample if k.startswith("ref_")]
    if job["kind"] == "gbdt":
        import lightgbm as lgb
        spec = json.loads(Path(job["path"]).read_text())
        trees = [lgb.Booster(model_str=s) for s in spec["boosters"]]
        offsets = np.asarray(spec.get("offsets", 0.))
        x = inputs["x"]
        def run():
            q = [tree.predict(x, num_threads=threads) for tree in trees]
            return [np.sort(np.column_stack(q).reshape(1, -1, 3) + offsets, axis=-1)]
    else:
        import onnxruntime as ort
        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(job["path"], opts, providers=["CPUExecutionProvider"])
        def run():
            return session.run(None, inputs)

    for _ in range(32):
        run()
    times = np.empty(job["iterations"])
    for i in range(len(times)):
        start = perf_counter_ns()
        run()
        times[i] = (perf_counter_ns() - start) / 1000
    peak = _hwm()
    error = float(np.max([abs(a - b).max() for a, b in zip(run(), ref, strict=True)]))
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return dict(threads=threads, iterations=len(times), p50_us=p50, p95_us=p95, p99_us=p99,
                max_us=times.max(), jitter_us=p99 - p50, peak_rss_mb=peak, incremental_hwm_mb=peak - before,
                max_abs_error=error, reference="LightGBM" if job["kind"] == "gbdt" else "PyTorch")


def parse_trtexec(output):
    stats = {}
    for title, key in (("GPU Compute Time", "gpu_compute_ms"), ("Latency", "latency_ms"),
                       ("Host Latency", "host_latency_ms"), ("Enqueue Time", "host_enqueue_ms")):
        line = re.search(r"(?:^|\] )" + title + r": ([^\n]+)", output, re.M)
        if line:
            stats[key] = {}
            for name, value in re.findall(r"(mean|median|min|max|percentile\([\d.]+%\))\s*=\s*([\d.eE+-]+)\s*ms", line[1]):
                if name.startswith("percentile"):
                    percentile = float(name.removeprefix("percentile(").removesuffix("%)"))
                    name = f"percentile({percentile:g}%)"
                stats[key][name] = float(value)
    gpu = stats.get("gpu_compute_ms", {})
    if not {"median", "percentile(99%)", "mean"} <= gpu.keys():
        raise ValueError("trtexec did not report GPU compute percentiles")
    # trtexec calls H2D + GPU compute + D2H 'Latency'. Enqueue Time is host-side.
    peaks = re.findall(r"Peak memory usage of TRT CPU/GPU memory allocators:.*?GPU (\d+) MiB", output)
    stats["peak_trt_allocator_mib"] = max(map(int, peaks)) if peaks else None
    wall = re.search(r"Total Host Walltime:\s+([\d.eE+-]+)\s+s", output)
    if wall:
        stats["total_host_walltime_s"] = float(wall[1])
    return stats


def _trt_process(cmd, temp):
    """Keep build diagnostics off the pipe. Sample the child's own RSS high-water mark."""
    log = temp / "trtexec.log"
    peak = 0.
    env = {**os.environ, "CUDA_MODULE_LOADING": "LAZY"}
    with log.open("w") as output, subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, cwd=temp, env=env) as proc:
        deadline = monotonic() + 240
        while proc.poll() is None:
            try:
                status = Path(f"/proc/{proc.pid}/status").read_text()
                hwm = re.search(r"^VmHWM:\s+(\d+)", status, re.M)
                if hwm:
                    peak = max(peak, int(hwm[1]) * 1024 / 1e6)
            except FileNotFoundError:
                pass
            if monotonic() >= deadline:
                proc.kill()
                raise subprocess.TimeoutExpired(cmd, 240)
            sleep(.01)
    message = log.read_text()
    if proc.returncode:
        raise ValueError(f"trtexec exit {proc.returncode}: {message[-3000:]}")
    return message, peak


def _trt(args, path, inputs, reference, temp, held_inputs=None):
    exe = Path("/usr/bin/trtexec")
    if args.device != "cuda" or not exe.is_file():
        return dict(status="skipped", reason="CPU run" if args.device != "cuda" else "trtexec unavailable")
    engine, outputs = temp / "student.engine", temp / "outputs.json"
    def shapes(values):
        return ",".join(k + ":" + "x".join(map(str, v.shape)) for k, v in values.items())

    def load_inputs(values):
        files = []
        for key, v in values.items():
            raw = temp / (key + ".bin")
            v.tofile(raw)
            files.append(f"{key}:{raw}")
        return "--loadInputs=" + ",".join(files)

    def read_outputs():
        actual = json.loads(outputs.read_text())
        return {row["name"]: np.asarray(row["values"], np.float32).ravel() for row in actual}

    ticks = 500 if args.quick else 2000
    cmd = [str(exe), f"--onnx={path}", "--fp16", f"--iterations={ticks}", "--warmUp=500",
           "--duration=0", "--noDataTransfers", "--avgRuns=1", "--percentile=95,99", "--monitorMemory",
           "--memPoolSize=workspace:16", "--maxAuxStreams=0", "--builderOptimizationLevel=0",
           f"--minShapes={shapes(inputs)}", f"--optShapes={shapes(inputs)}", f"--maxShapes={shapes(held_inputs or inputs)}",
           f"--shapes={shapes(inputs)}", load_inputs(inputs),
           f"--exportOutput={outputs}", f"--saveEngine={engine}"]
    try:
        log, rss = _trt_process(cmd, temp)
        stats = parse_trtexec(log)
        by_name = read_outputs()
        error = float(np.max([abs(by_name[k] - v.ravel()).max() for k, v in reference.items()]))
        if not np.isfinite(error):
            raise ValueError("Nonfinite TensorRT output")
        peak = stats["peak_trt_allocator_mib"]
        if peak is not None and peak > 600:
            raise ValueError(f"TensorRT peak allocation exceeded budget: {peak} MiB")
        gpu = stats["gpu_compute_ms"]
        p50, p95, p99 = [1000 * gpu[k] for k in ("median", "percentile(95%)", "percentile(99%)")]
        result = dict(status="ok", **stats, engine_size_bytes=engine.stat().st_size, max_abs_error=error,
                      parity_pass=error < 1e-5, p50_us=p50, p95_us=p95, p99_us=p99, max_us=1000 * gpu["max"],
                      jitter_us=p99 - p50, iterations_requested=ticks, peak_rss_mb=rss)
        if held_inputs:
            _trt_process([str(exe), f"--loadEngine={engine}", f"--shapes={shapes(held_inputs)}",
                          load_inputs(held_inputs), f"--exportOutput={outputs}", "--iterations=1",
                          "--warmUp=0", "--duration=0"], temp)
            result["held_outputs"] = read_outputs()["y"]
        return result
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as e:
        return dict(status="error", detail=str(e))


def deployment_suite(args, exports):
    import torch
    from .e6_students import FiLMContext, FiLMFast, FiLMMicroMLP, export_student_json, export_student_onnx
    from .e6_training import CompactGBDT, tensor

    rows = []
    for name, entry in exports.items():
        model = entry["model"]
        x = tensor(entry["x"])
        paths = {}
        if isinstance(model, CompactGBDT):
            path = args.out_dir / (name + ".json")
            path.write_text(json.dumps(dict(schema_version=1, arch="compact_gbdt", d_out=model.n_out,
                                            offsets=np.asarray(getattr(model, "offsets", 0.)).tolist(),
                                            feature_names=list(entry["x"]), boosters=[t.model_to_string() for t in model.trees])))
            leaves = [tree["num_leaves"] for t in model.trees for tree in t.dump_model()["tree_info"]]
            params = sum(2 * count - 1 for count in leaves)  # thresholds and leaf values
            graphs = [(name, None, {"x": x[:1]}, {"y": model.predict(x[:1])}, params)]
        else:
            path = args.out_dir / "rust_export" / (name + ".json")
            schema = export_student_json(model, path, x, feature_names=list(entry["x"]), classes=entry["classes"])
            paths["rust_json"] = str(path)
            x = tensor(schema["golden_inputs"])
            if isinstance(model, FiLMMicroMLP):
                cx, cy = entry["ctx"]
                ctx = FiLMContext(model)
                fast = FiLMFast(model)
                with torch.no_grad():
                    z, modulation = ctx(cx, cy)
                    q = fast(x, modulation)
                ctx_count = sum(p.numel() for layer in (model.encoder, model.gate, model.project, model.modulators)
                                for p in layer.parameters())
                total = sum(p.numel() for p in model.parameters())
                graphs = [("film_fast", fast, {"x": x, "film": modulation}, {"y": q}, total - ctx_count),
                          ("film_ctx_encoder", ctx, {"ctx_x": cx, "ctx_y": cy}, {"z_cal": z, "film": modulation}, ctx_count)]
            else:
                with torch.no_grad():
                    q = model(x)
                graphs = [(name, model, {"x": x}, {"y": q}, sum(p.numel() for p in model.parameters()))]
        for graph, module, samples, expected, count in graphs:
            onnx = module is not None
            if onnx:
                path = args.out_dir / "onnx" / (graph + ".onnx")
                parity = export_student_onnx(module, path, tuple(samples.values()))
                inputs = {k: v[:1].numpy() for k, v in samples.items()}
                with torch.no_grad():
                    ref = module(*(v[:1] for v in samples.values()))
                ref = ref if isinstance(ref, tuple) else (ref,)
                reference = {k: v.numpy() for k, v in zip(expected, ref, strict=True)}
            else:
                inputs, reference, parity = {"x": x[:1].numpy()}, expected, None
            row = dict(model=name, graph=graph, split=entry["split"], recipe=entry["recipe"],
                       metric=entry["metric"], accuracy=entry["score"], pct_icl_gain_vs_analytical=entry["retention"],
                       pooled_pct_icl_gain_vs_analytical=entry.get("pooled_retention"),
                       parameter_count=count, parameter_unit="coefficients" if onnx else "leaf values + thresholds",
                       path=str(path), **paths, export_max_abs_error=parity, cpu=[])
            with tempfile.TemporaryDirectory(dir=args.out_dir) as td:
                temp = Path(td)
                sample = temp / "sample.npz"
                np.savez(sample, **inputs, **{"ref_" + k: v for k, v in reference.items()})
                for threads in (1, 2):
                    job = dict(kind="onnx" if onnx else "gbdt", threads=threads, path=str(path.resolve()),
                               iterations=500 if args.quick else 10000, sample=str(sample))
                    proc = subprocess.run([sys.executable, str(Path(__file__).resolve())], input=json.dumps(job),
                                          text=True, capture_output=True, check=True,
                                          env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": str(threads)})
                    timing = json.loads(proc.stdout)
                    if not np.isfinite(timing["max_abs_error"]) or timing["max_abs_error"] > 1e-5:
                        raise ValueError(f"{graph} B=1 parity failure: {timing}")
                    gain = entry.get("pooled_retention")
                    timing["controls_gate_pass"] = (None if gain is None or graph == "film_ctx_encoder" or args.quick else
                                                    gain >= 95 and timing["p99_us"] <= 1000 and timing["peak_rss_mb"] <= 50)
                    row["cpu"].append(timing)
                if onnx:
                    held_inputs = None
                    if args.device == "cuda" and "x" in inputs:
                        fold = entry["fold"]
                        held_inputs = dict(inputs, x=fold.query[list(fold.features)].to_numpy(np.float32))
                    trt = _trt(args, path.resolve(), inputs, reference, temp.resolve(), held_inputs)
                    if "held_outputs" in trt:
                        from .run_e6_distillation import score
                        from scipy.special import softmax
                        try:
                            pred = trt.pop("held_outputs").reshape(len(fold.query), *reference["y"].shape[1:])
                            if fold.classes:
                                pred = softmax(pred, axis=1)
                            trt["accuracy"] = score(fold, pred, entry["jac"])[entry["metric"]]
                        except (ValueError, FloatingPointError) as exc:
                            trt.update(status="error", detail=f"Invalid held TensorRT output: {exc}")
                    row["trtexec"] = trt
            rows.append(row)
    return rows


def _historical(args, task):
    """Return measured B=1 E1 latencies and the prior TabICL accuracy with provenance."""
    family = "classification" if task == "contact4" else "regression"
    table = {}
    for name, file, key, recipe in (
        ("Kumo-S", "e1_benchmark", "kumo", "fast" if family == "classification" else "fast-7dof"),
        ("Seldon-Mini", "e1_seldon_mini", "seldon_mini", "1-target" if family == "classification" else "7-dof-batched"),
        ("TabICLv2", "e1_benchmark", "tabicl", None),
    ):
        source = args.phase1_dir / (file + ".json")
        if not source.is_file():
            continue
        rows = [r for r in json.loads(source.read_text())[key] if r.get("batch_q") == 1 and
                r.get("task") == family and r.get("recipe") == recipe and r.get("status") == "ok" and
                (key != "kumo" or r["family"] == "KumoTabular-small")]
        if rows:
            r = min(rows, key=lambda v: abs(v["n_ctx"] - 256))
            table[name] = (1000 * r["cached_predict"]["p99_ms"], str(source), r["n_ctx"])
    if task == "contact4":
        source = args.phase3_dir / "e4_contact_onset_results.json"
        if not source.is_file():
            return table, None, None
        rows = json.loads(source.read_text())["suite_4_3"]
        acc = [r["macro_f1"] for r in rows if r["k"] == 64 and r["model"] == "tabicl_v2_cls"]
    else:
        sag = task == "sag"
        source = args.phase1_dir / ("e2_gravity_sag_results.json" if sag else "e3_external_wrench_results.json")
        if not source.is_file():
            return table, None, None
        doc = json.loads(source.read_text())
        metric = "overall_rmse" if sag else "false_force_rms_n"
        acc = [r["metrics"][metric] for r in doc["results"] if r["model"] == "tabicl_v2" and
               doc["splits"][r["split_id"]]["suite"] == ("2.1" if sag else "3.1") and
               doc["splits"][r["split_id"]]["variant"] == "state" and doc["splits"][r["split_id"]]["selection"] == "uniform"]
    return table, float(np.mean(acc)) if acc else None, str(source)


def pareto(args, report):
    from .e6_training import KUMO, SELDON
    panels = {"sag": "Seven-joint sag RMSE (rad, lower is better)",
              "wrench": "Free-space force RMS (N, lower is better)",
              "contact4": "Contact macro-F1 (higher is better)"}
    points = []
    for task in panels:
        deployed = [r for r in report["suite_6_3"] if r["model"].endswith("_" + task) and r["graph"] != "film_ctx_encoder"]
        for r in deployed:
            label = r["graph"].removesuffix("_" + task)
            for timing in r["cpu"]:
                backend = "LGBM" if label == "compact_gbdt" else "ORT"
                points.append(dict(task=task, label=f"{label} {backend} {timing['threads']}t", x=timing["p99_us"],
                                   y=r["accuracy"], split=r["split"], runtime="LightGBM" if label == "compact_gbdt" else "ORT"))
            trt = r.get("trtexec", {})
            if trt.get("status") == "ok":
                points.append(dict(task=task, label=label + " TRT FP16", x=1000 * trt["gpu_compute_ms"]["percentile(99%)"],
                                   y=trt["accuracy"], runtime="TRT FP16", split=r["split"]))
        history, tab_acc, source = _historical(args, task)
        split = next(r for r in report["suite_6_1"] if r["task"] == task and r["split"] == deployed[0]["split"])
        for name, (us, file, k) in history.items():
            metric = deployed[0]["metric"]
            val = tab_acc if name == "TabICLv2" else split["metrics"][{"Kumo-S": KUMO, "Seldon-Mini": SELDON}[name]][metric]
            if val is not None:
                points.append(dict(task=task, label=name, x=us, y=val, runtime="E1 CUDA B=1",
                                   targets=1 if name == "TabICLv2" or task == "contact4" else 7,
                                   timing_source=file, n_ctx=k, accuracy_source=source if name == "TabICLv2" else split["split"]))
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1050", height="910",
                     viewBox="0 0 1050 910", **{"font-family": "sans-serif", "font-size": "13"})
    def text(x, y, value, **style):
        ET.SubElement(svg, "text", x=str(x), y=str(y), **style).text = value
    text(20, 27, "E6 controls latency and accuracy" + (" | CPU smoke run" if args.quick else ""), **{"font-size": "21"})
    text(20, 50, "Lines join nondominated points. E1 supplies teacher latency. TabICLv2 uses single-target timing and prior LOSO accuracy.")
    colors = ["#00726d", "#9b4a00", "#31418a", "#aa406a", "#506427", "#795a88", "#8a6141"]
    for i, (task, title) in enumerate(panels.items()):
        panel = [point for point in points if point["task"] == task]
        top = 82 + 275 * i
        text(20, top, title, **{"font-weight": "bold"})
        limits = np.log10([min(v["x"] for v in panel), max(v["x"] for v in panel)])
        lo, hi = np.floor(limits[0]), max(np.ceil(limits[1]), np.floor(limits[0]) + 1)
        low, high = min(v["y"] for v in panel), max(v["y"] for v in panel)
        gap = max((high - low) * .08, .000001)
        low, high = low - gap, high + gap
        def px(log_x):
            return 83 + 546 * (log_x - lo) / (hi - lo)
        def py(y):
            return top + 185 - 156 * (y - low) / (high - low)
        for v in np.linspace(low, high, 4):
            text(12, py(v) + 4, f"{v:.4g}")
            ET.SubElement(svg, "path", d=f"M80 {py(v)} H630", stroke="#d7dbdd")
        for e in range(int(lo), int(hi) + 1):
            text(px(e) - 10, top + 211, f"10^{e}")
        text(240, top + 233, "p99 per tick (μs, log scale)")
        frontier = []
        best = -np.inf
        for point in sorted(panel, key=lambda point: point["x"]):
            value = point["y"] if task == "contact4" else -point["y"]
            if value > best:
                frontier.append(f"{px(np.log10(point['x']))},{py(point['y'])}")
                best = value
        ET.SubElement(svg, "polyline", points=" ".join(frontier), fill="none", stroke="#718088")
        for n, point in enumerate(panel):
            x, y = px(np.log10(point["x"])), py(point["y"])
            color = colors[n % len(colors)]
            node = ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="4", fill=color)
            ET.SubElement(node, "title").text = f"{point['label']}: {point['x']:.3f} μs, {point['y']:.5g}"
            text(656, top + 20 + n * 15, f"{point['label']}   {point['x']:.1f} μs   {point['y']:.5g}", fill=color)
    ET.ElementTree(svg).write(args.out_dir / "e6_pareto_frontier.svg", encoding="utf-8", xml_declaration=True)
    return points


if __name__ == "__main__":
    print(json.dumps(_worker(json.load(sys.stdin)), allow_nan=False))
