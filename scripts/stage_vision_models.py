#!/usr/bin/env python3
"""Download and compile local TensorRT vision models (RF-DETR, DINOv3, SAM 2.1).

Run once on the robot host (e.g. Jetson Thor) so agent sessions use warm GPU
TensorRT engines with zero downloads during runs:

    .venv/bin/python scripts/stage_vision_models.py
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rax.service.vision import find_tensorrt_python  # noqa: E402
from rax.storage_root import vision_models_dir  # noqa: E402

MODEL_SOURCES = {
    'rfdetr': {
        'name': 'rfdetr_small',
        'repo': 'onnx-community/rfdetr_small-ONNX',
        'subdir': 'rfdetr_small',
        'files': ['config.json', 'preprocessor_config.json', 'onnx/model.onnx'],
        'input_hw': [512, 512],
        'engine': 'engines/rfdetr_small.engine',
        'onnx': 'onnx/rfdetr_small/model.onnx',
        'normalize': True,
        'fp16': False,  # TF32/FP32 avoids FP16 attention overflow while staying ~31 ms on Orin.
    },
    'dinov3': {
        'name': 'dinov3_vits16',
        'repo': 'onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX',
        'subdir': 'dinov3_vits16',
        'files': [
            'config.json',
            'preprocessor_config.json',
            'onnx/model.onnx',
            'onnx/model.onnx_data',
        ],
        'input_hw': [576, 576],
        'patch_size': 16,
        'num_register_tokens': 4,
        'engine': 'engines/dinov3_vits16.engine',
        'onnx': 'onnx/dinov3_vits16/model.onnx',
        'trt_onnx': 'onnx/dinov3_vits16/model_trt.onnx',
        'normalize': True,
        'precision': 'fp16_mixed',  # FP16 MatMul/Conv + FP32 LayerNorm/Softmax/RoPE avoids NaN overflow (~14 ms).
    },
    'sam': {
        'name': 'sam2.1_hiera_tiny',
        'repo': 'onnx-community/sam2.1-hiera-tiny-ONNX',
        'subdir': 'sam2_tiny',
        'files': [
            'config.json',
            'preprocessor_config.json',
            'onnx/vision_encoder.onnx',
            'onnx/vision_encoder.onnx_data',
            'onnx/prompt_encoder_mask_decoder.onnx',
            'onnx/prompt_encoder_mask_decoder.onnx_data',
        ],
        'input_hw': [1024, 1024],
        'mask_hw': [256, 256],
        'encoder_engine': 'engines/sam2_tiny_encoder.engine',
        'decoder_engine': 'engines/sam2_tiny_decoder.engine',
        'encoder_onnx': 'onnx/sam2_tiny/vision_encoder.onnx',
        'decoder_onnx': 'onnx/sam2_tiny/prompt_encoder_mask_decoder.onnx',
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_sources(root: Path, selected: list[str], *, force: bool = False):
    onnx_root = root / 'onnx'
    onnx_root.mkdir(parents=True, exist_ok=True)
    for key in selected:
        spec = MODEL_SOURCES[key]
        dest = onnx_root / spec['subdir']
        dest.mkdir(parents=True, exist_ok=True)
        for rel in spec['files']:
            out = dest / Path(rel).name
            if out.is_file() and out.stat().st_size > 0 and not force:
                print(f'cached {out.relative_to(root)} ({out.stat().st_size / 1e6:.1f} MB)')
                continue
            url = f"https://huggingface.co/{spec['repo']}/resolve/main/{rel}"
            print(f'downloading {url} ...', flush=True)
            tmp = out.with_suffix(out.suffix + '.part')
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(out)
            print(f'  saved {out.relative_to(root)} ({out.stat().st_size / 1e6:.1f} MB)', flush=True)


def run_trtexec(trtexec: str, onnx_path: Path, engine_path: Path, shapes: list[str], *, fp16: bool = True) -> dict:
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        trtexec,
        f'--onnx={onnx_path}',
        f'--saveEngine={engine_path}',
        *(['--fp16'] if fp16 else []),
        *shapes,
        '--warmUp=500',
        '--duration=2',
        '--iterations=20',
    ]
    print('running:', ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + '\n' + proc.stderr
    if proc.returncode != 0 or not engine_path.is_file():
        raise RuntimeError(f'trtexec failed for {onnx_path.name}:\n{combined[-2000:]}')
    lat = {}
    m_lat = re.search(r'Latency:.*median = ([0-9.]+) ms.*percentile\(99%\) = ([0-9.]+) ms', combined)
    if m_lat:
        lat['trtexec_median_ms'] = float(m_lat.group(1))
        lat['trtexec_p99_ms'] = float(m_lat.group(2))
    m_gpu = re.search(r'GPU Compute Time:.*median = ([0-9.]+) ms', combined)
    if m_gpu:
        lat['trtexec_gpu_median_ms'] = float(m_gpu.group(1))
    return lat


def rewrite_split_to_sequence(src_onnx: Path, dst_onnx: Path) -> Path:
    """Replace dynamo SplitToSequence + SequenceAt pairs with TensorRT-supported Split."""
    script = """
import sys, onnx
from onnx import helper
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src, load_external_data=False)
g = m.graph
consts = {}
for init in g.initializer:
    if init.data_location != onnx.TensorProto.EXTERNAL:
        consts[init.name] = onnx.numpy_helper.to_array(init)
for n in g.node:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value":
                consts[n.output[0]] = onnx.numpy_helper.to_array(a.t)
seq_consumers = {}
for n in g.node:
    if n.op_type == "SequenceAt":
        seq_consumers.setdefault(n.input[0], []).append((int(consts[n.input[1]]), n))
new_nodes = []
for n in g.node:
    if n.op_type == "SequenceAt":
        continue
    if n.op_type == "SplitToSequence":
        consumers = sorted(seq_consumers[n.output[0]], key=lambda x: x[0])
        assert [c[0] for c in consumers] == list(range(len(consumers)))
        axis = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "axis"), 0)
        new_nodes.append(helper.make_node(
            "Split", inputs=list(n.input), outputs=[c[1].output[0] for c in consumers],
            name=f"{n.name}_split", axis=axis,
        ))
    else:
        new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, dst)
"""
    uv = shutil.which('uv')
    cmd = ([uv, 'run', '--with', 'onnx', 'python', '-c', script, str(src_onnx), str(dst_onnx)]
           if uv else [sys.executable, '-c', script, str(src_onnx), str(dst_onnx)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst_onnx.is_file():
        raise RuntimeError(f'ONNX rewrite failed for {src_onnx.name}:\n{proc.stderr[-1500:]}')
    return dst_onnx


def build_dinov3_mixed_fp16(onnx_path: Path, engine_path: Path, input_hw: list[int]) -> dict:
    """Build FP16 TensorRT engine while pinning LayerNorm/Softmax/RoPE trig ops to FP32."""
    trt_py = find_tensorrt_python()
    if not trt_py:
        raise RuntimeError('No host Python with tensorrt is available for mixed-precision build')
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(input_hw[0]), int(input_hw[1])
    script = """
import json, sys, time
from pathlib import Path
import tensorrt as trt
onnx_p, eng_p, h, w = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(net, logger)
if not parser.parse_from_file(onnx_p):
    errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
    raise RuntimeError("TRT ONNX parse failed: " + "; ".join(errs[:5]))
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
profile = builder.create_optimization_profile()
profile.set_shape("pixel_values", (1, 3, h, w), (1, 3, h, w), (1, 3, h, w))
config.add_optimization_profile(profile)
fp32_types = {trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX}
for i in range(net.num_layers):
    layer = net.get_layer(i)
    if layer.type in fp32_types or layer.name in ("node_cos", "node_sin"):
        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
t0 = time.perf_counter()
plan = builder.build_serialized_network(net, config)
if plan is None:
    raise RuntimeError("TensorRT failed to build DINOv3 mixed-FP16 engine")
eng_p.write_bytes(bytes(plan))
print(json.dumps({"build_s": round(time.perf_counter() - t0, 2)}))
"""
    proc = subprocess.run(
        [trt_py, '-c', script, str(onnx_path), str(engine_path), str(h), str(w)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not engine_path.is_file():
        raise RuntimeError(f'DINOv3 mixed-FP16 build failed:\n{proc.stderr[-2000:]}')
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith('{'):
            return json.loads(line)
    return {}


def build_engines(root: Path, selected: list[str], *, force: bool = False) -> dict:
    trtexec = shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
    if not Path(trtexec).is_file():
        raise FileNotFoundError('trtexec not found on this host')
    metrics = {}
    if 'rfdetr' in selected:
        spec = MODEL_SOURCES['rfdetr']
        eng = root / spec['engine']
        if force or not eng.is_file():
            h, w = spec['input_hw']
            metrics['rfdetr'] = run_trtexec(
                trtexec, root / spec['onnx'], eng,
                [f'--minShapes=pixel_values:1x3x{h}x{w}',
                 f'--optShapes=pixel_values:1x3x{h}x{w}',
                 f'--maxShapes=pixel_values:1x3x{h}x{w}'],
                fp16=bool(spec.get('fp16', True)),
            )
    if 'dinov3' in selected:
        spec = MODEL_SOURCES['dinov3']
        eng = root / spec['engine']
        trt_onnx = root / spec['trt_onnx']
        if force or not trt_onnx.is_file():
            rewrite_split_to_sequence(root / spec['onnx'], trt_onnx)
        if force or not eng.is_file():
            metrics['dinov3'] = build_dinov3_mixed_fp16(trt_onnx, eng, spec['input_hw'])
    if 'sam' in selected:
        spec = MODEL_SOURCES['sam']
        enc = root / spec['encoder_engine']
        dec = root / spec['decoder_engine']
        metrics['sam'] = {}
        if force or not enc.is_file():
            h, w = spec['input_hw']
            metrics['sam']['encoder'] = run_trtexec(
                trtexec, root / spec['encoder_onnx'], enc,
                [f'--minShapes=pixel_values:1x3x{h}x{w}',
                 f'--optShapes=pixel_values:1x3x{h}x{w}',
                 f'--maxShapes=pixel_values:1x3x{h}x{w}'],
            )
        if force or not dec.is_file():
            metrics['sam']['decoder'] = run_trtexec(
                trtexec, root / spec['decoder_onnx'], dec,
                [
                    '--minShapes=input_points:1x1x1x2,input_labels:1x1x1,input_boxes:1x0x4,'
                    'image_embeddings.0:1x32x256x256,image_embeddings.1:1x64x128x128,image_embeddings.2:1x256x64x64',
                    '--optShapes=input_points:1x1x4x2,input_labels:1x1x4,input_boxes:1x1x4,'
                    'image_embeddings.0:1x32x256x256,image_embeddings.1:1x64x128x128,image_embeddings.2:1x256x64x64',
                    '--maxShapes=input_points:1x1x16x2,input_labels:1x1x16,input_boxes:1x1x4,'
                    'image_embeddings.0:1x32x256x256,image_embeddings.1:1x64x128x128,image_embeddings.2:1x256x64x64',
                ],
            )
    return metrics


def benchmark_staged_engines(root: Path, selected: list[str], *, warmup: int = 3, iterations: int = 15) -> dict:
    """Measure staged engines under the host TensorRT Python. No model downloads or builds."""
    if warmup < 1 or iterations < 1:
        raise ValueError("warmup and iterations must be positive")
    python = find_tensorrt_python()
    if not python:
        return {'models': {}, 'warning': 'Warm benchmark skipped: host TensorRT Python unavailable'}
    cmd = [python, '-m', 'rax.service.vision_worker', '--benchmark', str(root.resolve()),
           str(warmup), str(iterations), *selected]
    proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"Vision benchmark failed: {proc.stderr.strip()[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _save_manifest(path, manifest):
    tmp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_manifest(root: Path, metrics: dict | None = None) -> Path:
    manifest_path = root / 'manifest.json'
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    models = dict(existing.get('models') or {})
    metrics = metrics or {}

    for key, spec in MODEL_SOURCES.items():
        if key in ('rfdetr', 'dinov3'):
            eng = root / spec['engine']
            if not eng.is_file():
                continue
            cfg_path = root / 'onnx' / spec['subdir'] / 'config.json'
            cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
            precision = spec.get('precision') or ('fp16' if spec.get('fp16', True) else 'tf32')
            entry = {
                'name': spec['name'],
                'repo': spec['repo'],
                'engine': spec['engine'],
                'engine_sha256': sha256_file(eng),
                'engine_bytes': eng.stat().st_size,
                'precision': precision,
                'input_hw': spec['input_hw'],
                'normalize': spec['normalize'],
                **({k: spec[k] for k in ('patch_size', 'num_register_tokens') if k in spec}),
                **({'id2label': cfg['id2label']} if 'id2label' in cfg else {}),
                **(metrics.get(key) or {}),
            }
            previous = models.get(key, {})
            if previous.get('engine_sha256') == entry['engine_sha256']:
                entry = {**previous, **entry}
            entry['engine_mb'] = entry['engine_bytes'] / 1e6
            models[key] = entry
            if key == 'dinov3':
                models.pop('dinov2', None)
        elif key == 'sam':
            enc = root / spec['encoder_engine']
            dec = root / spec['decoder_engine']
            if not (enc.is_file() and dec.is_file()):
                continue
            previous = models.get('sam', {})
            entry = {
                'name': spec['name'],
                'repo': spec['repo'],
                'encoder_engine': spec['encoder_engine'],
                'encoder_sha256': sha256_file(enc),
                'encoder_bytes': enc.stat().st_size,
                'decoder_engine': spec['decoder_engine'],
                'decoder_sha256': sha256_file(dec),
                'decoder_bytes': dec.stat().st_size,
                'precision': 'fp16',
                'input_hw': spec['input_hw'],
                'mask_hw': spec['mask_hw'],
                **(metrics.get('sam') or {}),
            }

            if all(previous.get(k) == entry[k] for k in ('encoder_sha256', 'decoder_sha256')):
                entry = {**previous, **entry}
            # Either half can be rebuilt independently. Retain build timings for the other half.
            for part in ('encoder', 'decoder'):
                if previous.get(part + '_sha256') == entry[part + '_sha256'] and part in previous:
                    entry[part] = {**previous[part], **entry.get(part, {})}
            entry['engine_mb'] = (entry['encoder_bytes'] + entry['decoder_bytes']) / 1e6
            models['sam'] = entry

    manifest = {
        **existing,
        'schema': 'rax.vision-models/1',
        'staged_at_unix_s': round(time.time(), 3),
        'models': models,
    }
    _save_manifest(manifest_path, manifest)
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=vision_models_dir(),
                        help='Target staging directory (default: RAX_VISION_MODELS_DIR or ~/.local/share/rax/vision-models)')
    parser.add_argument('--models', nargs='+', choices=(*MODEL_SOURCES, 'dinov2'))
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--benchmark-only', action='store_true', help='Refresh host metrics for staged engines')
    parser.add_argument('--force', action='store_true', help='Re-download and/or rebuild existing engines')
    args = parser.parse_args(argv)
    if args.models and 'dinov2' in args.models and not args.benchmark_only:
        parser.error('Legacy dinov2 engines support --benchmark-only')

    root = args.dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.stage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _stage(root, args, parser)


def _stage(root, args, parser):
    manifest = root / 'manifest.json'
    selected = args.models or list(MODEL_SOURCES)
    if not args.benchmark_only:
        if not args.skip_download:
            download_sources(root, selected, force=args.force)
        metrics = {} if args.skip_build else build_engines(root, selected, force=args.force)
        write_manifest(root, metrics)
    if not manifest.is_file():
        parser.error('--benchmark-only requires a staged manifest')
    data = json.loads(manifest.read_text())
    if args.benchmark_only and not args.models:
        selected = [*MODEL_SOURCES, 'dinov2']
    if args.models and args.benchmark_only and set(selected) - data['models'].keys():
        parser.error('Requested model is missing from the staged manifest')
    staged = [key for key in selected if key in data['models']]
    if staged:
        result = benchmark_staged_engines(root, staged)
        if result.get('warning'):
            print(result['warning'], file=sys.stderr)
            if args.benchmark_only:
                return 1
        else:
            data['host'] = result['host']
            for key, measured in result['models'].items():
                data['models'][key].update(measured, benchmark_host=result['host'])
            _save_manifest(manifest, data)
    elif args.benchmark_only:
        parser.error('No staged engines to benchmark')
    print(f'Staged manifest: {manifest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
